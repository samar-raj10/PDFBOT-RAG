import unittest
import tempfile
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app as rag_app
import evaluate_rag as evaluator
from langchain_community.vectorstores import FAISS
from evaluate_rag import (
    _answer_context_precision,
    _is_abstention,
    _load_checkpoint,
    _question_batches,
    _retrieval_metrics,
    _token_scores,
    _with_rate_limit_retries,
    _write_report,
)


class EvaluationMetricTests(unittest.TestCase):
    def test_retrieval_scores_use_ranked_evidence_matches(self):
        metrics = _retrieval_metrics(
            ["irrelevant text", "the green fox crosses the river"],
            ["The green fox crosses the river"],
            relevance_threshold=0.8,
        )

        self.assertEqual(metrics["precision_at_k"], 0.5)
        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertEqual(metrics["hit_at_k"], 1.0)
        self.assertEqual(metrics["mrr_at_k"], 0.5)
        self.assertEqual(metrics["ndcg_at_k"], 0.6309297535714575)

    def test_answer_token_scores_and_context_proxy(self):
        scores = _token_scores("A green fox", "green fox crosses")

        self.assertAlmostEqual(scores["precision"], 2 / 3)
        self.assertAlmostEqual(scores["recall"], 2 / 3)
        self.assertAlmostEqual(scores["f1"], 2 / 3)
        self.assertEqual(
            _answer_context_precision("The green fox", ["a green fox crosses"]),
            1.0,
        )

    def test_abstention_phrase_is_detected_without_punctuation_sensitivity(self):
        self.assertTrue(_is_abstention("Answer is not available in the context."))
        self.assertFalse(_is_abstention("The context contains the answer."))

    def test_questions_are_split_into_batches_of_at_most_ten(self):
        batches = _question_batches(list(range(23)), 10)

        self.assertEqual([len(batch) for batch in batches], [10, 10, 3])
        self.assertEqual([index for batch in batches for index in batch], list(range(23)))

    def test_rate_limit_retries_after_five_seconds(self):
        attempts = 0

        def operation():
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise evaluator.ResourceExhausted(
                    "429 generate_content requests per minute; retry in 5 seconds"
                )
            return "success"

        with patch.object(evaluator.time, "sleep") as sleep:
            result = _with_rate_limit_retries(operation, "test operation")

        self.assertEqual(result, "success")
        self.assertEqual(attempts, 3)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [5.0, 5.0],
        )

    def test_non_rate_limit_resource_exhaustion_is_not_retried(self):
        operation = Mock(
            side_effect=evaluator.ResourceExhausted("daily billing quota exhausted")
        )

        with patch.object(evaluator.time, "sleep") as sleep:
            with self.assertRaises(evaluator.ResourceExhausted):
                _with_rate_limit_retries(operation, "test operation")

        operation.assert_called_once()
        sleep.assert_not_called()

    def test_checkpoint_resumes_matching_dataset_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "checkpoint.json"
            report = {
                "schema_version": 1,
                "run_signature": "matching-inputs",
                "cases": [{"dataset_index": 0, "answer": "saved"}],
            }
            _write_report(checkpoint_path, report)

            resumed = _load_checkpoint(checkpoint_path, "matching-inputs", 2)

            self.assertEqual(resumed["cases"][0]["answer"], "saved")
            with self.assertRaisesRegex(ValueError, "does not match"):
                _load_checkpoint(checkpoint_path, "different-inputs", 2)

    def test_evaluation_resumes_without_repeating_saved_questions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf_path = root / "input.pdf"
            dataset_path = root / "dataset.json"
            output_path = root / "report.json"
            pdf_path.write_bytes(b"mock pdf bytes")
            dataset_path.write_text(json.dumps([
                {"question": "question one", "expected_answer": "answer one"},
                {"question": "question two", "expected_answer": "answer two"},
            ]), encoding="utf-8")

            document = SimpleNamespace(page_content="supporting evidence", metadata={})
            vector_store = Mock()
            vector_store.similarity_search_with_score.return_value = [(document, 0.1)]
            first_chain = Mock()

            def fail_on_second_question(payload):
                if payload["question"] == "question two":
                    raise RuntimeError("simulated interruption")
                return "answer one"

            first_chain.invoke.side_effect = fail_on_second_question
            resumed_chain = Mock()
            resumed_chain.invoke.return_value = "answer two"
            command_args = [
                "evaluate_rag.py",
                "--pdf", str(pdf_path),
                "--dataset", str(dataset_path),
                "--output", str(output_path),
                "--batch-delay-seconds", "0",
                "--question-delay-seconds", "2",
            ]

            with (
                patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}),
                patch.object(evaluator.time, "sleep") as sleep,
                patch.object(rag_app, "get_pdf_text", return_value="corpus text"),
                patch.object(rag_app, "get_text_chunks", return_value=["chunk"]),
                patch.object(
                    evaluator,
                    "GoogleGenerativeAIEmbeddings",
                    return_value=object(),
                ),
                patch.object(FAISS, "from_texts", return_value=vector_store),
                patch.object(
                    rag_app,
                    "get_conversation",
                    side_effect=[first_chain, resumed_chain],
                ),
                patch.object(sys, "argv", command_args),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    evaluator.main()

                partial_report = json.loads(output_path.read_text(encoding="utf-8"))
                self.assertEqual(partial_report["status"], "incomplete")
                self.assertEqual(partial_report["progress"]["completed_questions"], 1)

                evaluator.main()

            self.assertEqual(resumed_chain.invoke.call_count, 1)
            self.assertEqual(
                resumed_chain.invoke.call_args.args[0]["question"],
                "question two",
            )
            final_report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(final_report["status"], "completed")
            self.assertEqual(final_report["progress"]["completed_questions"], 2)
            self.assertEqual(
                [case["dataset_index"] for case in final_report["cases"]],
                [0, 1],
            )
            self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [2.0],
            )

    def test_hybrid_evaluation_uses_separate_default_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf_path = root / "input.pdf"
            dataset_path = root / "dataset.json"
            baseline_path = root / "rag_evaluation_results.json"
            hybrid_path = root / "rag_hybrid_evaluation_results.json"
            pdf_path.write_bytes(b"mock pdf bytes")
            dataset_path.write_text(json.dumps([
                {
                    "question": "Where is the evidence?",
                    "expected_answer": "supported answer",
                    "relevant_contexts": ["supporting evidence"],
                },
            ]), encoding="utf-8")
            baseline_path.write_text("baseline report stays untouched", encoding="utf-8")

            document = SimpleNamespace(
                page_content="supporting evidence",
                metadata={"chunk_id": 0},
            )
            vector_store = Mock()
            vector_retriever = Mock()
            bm25_retriever = Mock()
            hybrid_retriever = Mock()
            chain = Mock()
            chain.invoke.return_value = "supported answer"
            command_args = [
                "evaluate_rag.py",
                "--pdf", str(pdf_path),
                "--dataset", str(dataset_path),
                "--retrieval-mode", "hybrid",
                "--batch-delay-seconds", "0",
                "--question-delay-seconds", "0",
            ]

            with (
                patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}),
                patch.object(evaluator, "DEFAULT_OUTPUT", str(baseline_path)),
                patch.object(evaluator, "HYBRID_DEFAULT_OUTPUT", str(hybrid_path)),
                patch.object(rag_app, "get_pdf_text", return_value="corpus text"),
                patch.object(rag_app, "get_text_chunks", return_value=["chunk"]),
                patch.object(
                    evaluator,
                    "GoogleGenerativeAIEmbeddings",
                    return_value=object(),
                ),
                patch.object(FAISS, "from_texts", return_value=vector_store),
                patch.object(
                    vector_store,
                    "as_retriever",
                    return_value=vector_retriever,
                ),
                patch.object(
                    rag_app,
                    "create_bm25_retriever",
                    return_value=bm25_retriever,
                ) as create_bm25,
                patch.object(
                    rag_app,
                    "build_hybrid_retriever",
                    return_value=hybrid_retriever,
                ) as build_hybrid,
                patch.object(
                    rag_app,
                    "retrieve_context_documents",
                    return_value=[document],
                ) as retrieve_contexts,
                patch.object(rag_app, "get_conversation", return_value=chain),
                patch.object(sys, "argv", command_args),
            ):
                evaluator.main()

            report = json.loads(hybrid_path.read_text(encoding="utf-8"))
            self.assertEqual(baseline_path.read_text(encoding="utf-8"), "baseline report stays untouched")
            self.assertEqual(report["status"], "completed")
            self.assertEqual(
                report["architecture"]["retrieval_mode"],
                "hybrid",
            )
            self.assertEqual(
                report["architecture"]["retrieval"],
                "EnsembleRetriever_weighted_reciprocal_rank_fusion",
            )
            self.assertIsNone(report["cases"][0]["retrieved_contexts"][0]["score"])
            create_bm25.assert_called_once()
            self.assertEqual(create_bm25.call_args.kwargs["k"], 4)
            build_hybrid.assert_called_once_with(vector_retriever, bm25_retriever)
            retrieve_contexts.assert_called_once_with(
                hybrid_retriever,
                "Where is the evidence?",
                limit=4,
            )


if __name__ == "__main__":
    unittest.main()
