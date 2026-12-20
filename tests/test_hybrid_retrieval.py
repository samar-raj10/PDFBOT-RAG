import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda


class HybridRetrievalTests(unittest.TestCase):
    def test_preprocessor_lowercases_removes_punctuation_and_stopwords(self):
        self.assertEqual(
            app.preprocess_text("THE Orchid, grows!"),
            ["orchid", "grows"],
        )
        self.assertIsInstance(app.STOP_WORDS, frozenset)
        self.assertEqual(
            app.preprocess_text("It is not safe without protection."),
            ["not", "safe", "without", "protection"],
        )

    def test_ensemble_uses_configured_bm25_and_dense_weights(self):
        documents = [
            Document(page_content="orchid flowers grow in shade"),
            Document(page_content="quartz crystals are hard"),
        ]
        bm25 = app.create_bm25_retriever(documents)
        vector = RunnableLambda(
            lambda query: [documents[0] if "orchid" in query else documents[1]]
        )

        ensemble = app.build_hybrid_retriever(
            vector,
            bm25,
            bm25_weight=0.4,
            dense_weight=0.6,
        )

        self.assertEqual(ensemble.weights, [0.6, 0.4])
        self.assertIs(ensemble.retrievers[0], vector)
        self.assertIs(ensemble.retrievers[1], bm25)
        retrieved = ensemble.invoke("orchid flowers")
        self.assertTrue(retrieved)
        self.assertTrue(
            all(isinstance(document, Document) for document in retrieved)
        )

    def test_hybrid_context_is_capped_and_keeps_sparse_keyword_hits(self):
        query = "What does TCP orderly release do?"
        dense_documents = [
            Document(page_content=f"Dense-only unrelated passage {index}")
            for index in range(1, 5)
        ]
        keyword_documents = [
            Document(
                page_content=(
                    f"TCP orderly release passage {index} explains remaining "
                    "buffered data is sent before connection termination."
                )
            )
            for index in range(1, 5)
        ]
        bm25 = app.create_bm25_retriever(dense_documents + keyword_documents)
        vector = RunnableLambda(lambda _: dense_documents)
        hybrid = app.build_hybrid_retriever(vector, bm25)

        retrieved = app.retrieve_context_documents(hybrid, query)

        self.assertEqual(len(retrieved), app.RETRIEVAL_K)
        self.assertTrue(
            any("buffered data" in document.page_content for document in retrieved)
        )
        self.assertTrue(
            any("Dense-only" in document.page_content for document in retrieved)
        )

    def test_missing_bm25_cache_falls_back_to_vector_retriever(self):
        vector = RunnableLambda(lambda query: [Document(page_content=query)])

        with tempfile.TemporaryDirectory() as directory:
            missing_cache = app.load_bm25_retriever(
                Path(directory) / "missing-bm25.json"
            )
        selected = app.build_hybrid_retriever(vector, missing_cache)

        self.assertIs(selected, vector)

    def test_bm25_cache_round_trip_rebuilds_retriever_from_json(self):
        documents = [
            Document(
                page_content="orchid flowers grow in shade",
                metadata={"chunk_id": 0},
            ),
            Document(
                page_content="quartz crystals are hard",
                metadata={"chunk_id": 1},
            ),
        ]
        retriever = app.create_bm25_retriever(documents)

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "bm25_documents.json"
            app.save_bm25_retriever(retriever, cache_path)
            restored = app.load_bm25_retriever(cache_path)
            payload = json.loads(cache_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual([doc.page_content for doc in restored.docs], [
            doc.page_content for doc in documents
        ])
        self.assertEqual(restored.docs[0].metadata, {"chunk_id": 0})

    def test_session_rebuilds_cache_after_tokenizer_version_changes(self):
        documents = [Document(page_content="not safe without protection")]
        stale_retriever = app.create_bm25_retriever(documents)
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "bm25_documents.json"
            app.save_bm25_retriever(stale_retriever, cache_path)
            session_state = {
                "_bm25_source_fingerprint": "source-fingerprint",
                "_bm25_tokenizer_version": app.BM25_TOKENIZER_VERSION - 1,
                "_bm25_retriever": stale_retriever,
            }
            streamlit_stub = SimpleNamespace(session_state=session_state)
            with (
                patch.object(app, "BM25_CACHE_PATH", cache_path),
                patch.object(app, "st", streamlit_stub),
            ):
                restored = app._session_bm25_retriever("source-fingerprint")

        self.assertIsNot(restored, stale_retriever)
        self.assertEqual(
            session_state["_bm25_tokenizer_version"],
            app.BM25_TOKENIZER_VERSION,
        )
        self.assertIn("not", restored.preprocess_func("not safe"))

    def test_ingestion_persists_bm25_documents_and_source_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "bm25_documents.json"
            manifest_path = Path(directory) / "rag_index_manifest.json"
            upload = SimpleNamespace(
                name="notes.pdf",
                getvalue=lambda: b"fake pdf bytes",
            )
            with (
                patch.object(app, "BM25_CACHE_PATH", cache_path),
                patch.object(app, "RAG_MANIFEST_PATH", manifest_path),
                patch.object(app, "get_pdf_text", return_value="sample text"),
                patch.object(app, "get_text_chunks", return_value=["sample chunk"]),
                patch.object(app, "embed_store"),
            ):
                count, bm25, fingerprint = app.process_pdf_documents(
                    [upload],
                    "Google AI",
                    "test-key",
                )
                restored = app.load_bm25_retriever(cache_path)
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(count, 1)
        self.assertEqual(bm25.docs[0].page_content, "sample chunk")
        self.assertEqual(restored.docs[0].page_content, "sample chunk")
        self.assertEqual(manifest["source_fingerprint"], fingerprint)
        self.assertEqual(manifest["source_files"][0]["name"], "notes.pdf")


if __name__ == "__main__":
    unittest.main()
