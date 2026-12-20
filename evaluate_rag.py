"""Evaluate the existing PDF RAG pipeline against a labeled JSON dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, TypeVar

import app as rag_app
from dotenv import load_dotenv
from google.api_core.exceptions import ResourceExhausted
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS




EMBEDDING_MODEL = "models/gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OUTPUT = "rag_evaluation_results.json"
HYBRID_DEFAULT_OUTPUT = "rag_hybrid_evaluation_results.json"
MAX_BATCH_SIZE = 10
DEFAULT_BATCH_DELAY_SECONDS = 5.0
DEFAULT_QUESTION_DELAY_SECONDS = 5.0
RATE_LIMIT_RETRY_DELAY_SECONDS = 5.0
MAX_RATE_LIMIT_RETRIES = 3
ABSTENTION_TEXT = "answer is not available in the context"
_Result = TypeVar("_Result")
_RATE_LIMIT_INDICATORS = (
    "per minute",
    "perminute",
    "rate limit",
    "too many requests",
    "retry in",
    "retry_delay",
)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _token_scores(predicted: str, expected: str) -> dict[str, float]:
    predicted_tokens = _tokens(predicted)
    expected_tokens = _tokens(expected)
    if not predicted_tokens or not expected_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    expected_counts: dict[str, int] = {}
    for token in expected_tokens:
        expected_counts[token] = expected_counts.get(token, 0) + 1
    predicted_counts: dict[str, int] = {}
    for token in predicted_tokens:
        predicted_counts[token] = predicted_counts.get(token, 0) + 1
    overlap = sum(
        min(count, expected_counts.get(token, 0))
        for token, count in predicted_counts.items()
    )
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(expected_tokens)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _evidence_recall(retrieved_text: str, evidence_text: str) -> float:
    evidence_tokens = _tokens(evidence_text)
    if not evidence_tokens:
        return 0.0
    retrieved = set(_tokens(retrieved_text))
    return sum(token in retrieved for token in evidence_tokens) / len(evidence_tokens)


def _retrieval_metrics(
    retrieved_texts: list[str],
    relevant_contexts: list[str],
    relevance_threshold: float,
) -> dict[str, Any]:
    evidence_scores = [
        [
            _evidence_recall(retrieved_text, evidence)
            for retrieved_text in retrieved_texts
        ]
        for evidence in relevant_contexts
    ]
    covered = [
        any(score >= relevance_threshold for score in scores)
        for scores in evidence_scores
    ]
    relevant_by_rank = [
        any(
            evidence_scores[evidence_index][rank] >= relevance_threshold
            for evidence_index in range(len(relevant_contexts))
        )
        for rank in range(len(retrieved_texts))
    ]
    retrieved_count = len(retrieved_texts)
    relevant_count = sum(relevant_by_rank)
    reciprocal_rank = next(
        (1 / (rank + 1) for rank, relevant in enumerate(relevant_by_rank) if relevant),
        0.0,
    )
    dcg = sum(
        1 / math.log2(rank + 2)
        for rank, relevant in enumerate(relevant_by_rank)
        if relevant
    )
    ideal_relevant = min(relevant_count, retrieved_count)
    ideal_dcg = sum(1 / math.log2(rank + 2) for rank in range(ideal_relevant))
    return {
        "precision_at_k": relevant_count / retrieved_count if retrieved_count else 0.0,
        "recall_at_k": sum(covered) / len(relevant_contexts) if relevant_contexts else 0.0,
        "hit_at_k": float(any(relevant_by_rank)),
        "mrr_at_k": reciprocal_rank,
        "ndcg_at_k": dcg / ideal_dcg if ideal_dcg else 0.0,
        "relevant_chunks_at_k": relevant_count,
        "gold_evidence_count": len(relevant_contexts),
        "covered_evidence_count": sum(covered),
        "evidence_recall_by_context": [
            max(scores, default=0.0) for scores in evidence_scores
        ],
    }


def _answer_context_precision(answer: str, contexts: list[str]) -> float:
    answer_terms = {
        token for token in _tokens(answer) if token not in ENGLISH_STOP_WORDS
    }
    if not answer_terms:
        return 0.0
    context_terms = {
        token
        for context in contexts
        for token in _tokens(context)
        if token not in ENGLISH_STOP_WORDS
    }
    return len(answer_terms & context_terms) / len(answer_terms)


def _is_abstention(answer: str) -> bool:
    return ABSTENTION_TEXT in " ".join(_tokens(answer))


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _summarize(report: dict[str, Any], elapsed_seconds: float) -> None:
    cases = report["cases"]
    retrieval_keys = (
        "precision_at_k", "recall_at_k", "hit_at_k", "mrr_at_k", "ndcg_at_k"
    )
    answer_keys = (
        "answer_exact_match", "answer_token_precision", "answer_token_recall",
        "answer_token_f1", "answer_context_token_precision",
    )
    labeled_retrieval = [
        case["metrics"]["retrieval"]
        for case in cases
        if "retrieval" in case["metrics"]
    ]
    answer_metrics = [
        case["metrics"]["answer"]
        for case in cases
        if "answer" in case["metrics"]
    ]
    latencies = [case["latency_seconds"] for case in cases]
    retrieval_summary = {
        key: _mean([metrics[key] for metrics in labeled_retrieval])
        for key in retrieval_keys
    }
    answer_summary = {
        key: _mean([metrics[key] for metrics in answer_metrics])
        for key in answer_keys
    }
    abstention_cases = [
        case["metrics"]["abstention_correct"]
        for case in cases
        if "abstention_correct" in case["metrics"]
    ]
    report["summary"] = {
        "dataset_questions": report["dataset_question_count"],
        "completed_questions": len(cases),
        "retrieval_labeled_questions": len(labeled_retrieval),
        "answer_labeled_questions": len(answer_metrics),
        "abstention_labeled_questions": len(abstention_cases),
        "retrieval_metrics_macro_average": retrieval_summary,
        "answer_metrics_macro_average": answer_summary,
        "abstention_accuracy": _mean(abstention_cases),
        "latency_seconds": {
            "mean": _mean(latencies),
            "median": statistics.median(latencies) if latencies else None,
            "p95": _percentile(latencies, 0.95),
        },
        "pdf_processing_seconds": report.get("pdf_processing_seconds"),
        "chunking_seconds": report.get("chunking_seconds"),
        "index_build_seconds": report.get("index_build_seconds"),
        "total_elapsed_seconds": elapsed_seconds,
    }


def _load_dataset(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    examples = data.get("examples") if isinstance(data, dict) else data
    if not isinstance(examples, list) or not examples:
        raise ValueError("Dataset must be a non-empty JSON array or an object with an 'examples' array.")

    for index, example in enumerate(examples):
        if not isinstance(example, dict):
            raise ValueError(f"Dataset item {index} must be a JSON object.")
        if not isinstance(example.get("question"), str) or not example["question"].strip():
            raise ValueError(f"Dataset item {index} must have a non-empty 'question'.")
        expected_answer = example.get("expected_answer")
        if expected_answer is not None and not isinstance(expected_answer, str):
            raise ValueError(f"Dataset item {index} 'expected_answer' must be a string.")
        relevant_contexts = example.get("relevant_contexts", [])
        if not isinstance(relevant_contexts, list) or any(
            not isinstance(context, str) or not context.strip()
            for context in relevant_contexts
        ):
            raise ValueError(f"Dataset item {index} 'relevant_contexts' must be an array of non-empty strings.")
        should_abstain = example.get("should_abstain")
        if should_abstain is not None and not isinstance(should_abstain, bool):
            raise ValueError(f"Dataset item {index} 'should_abstain' must be true or false.")
    return examples


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        json.dump(report, temporary, indent=2, ensure_ascii=False, allow_nan=False)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_checkpoint(
    path: Path,
    run_signature: str,
    dataset_count: int,
) -> dict[str, Any] | None:
    if not path.exists():
        return None

    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ValueError(
            f"Existing output is not a resumable checkpoint: {path}. "
            "Use --restart or choose another --output."
        )
    if report.get("run_signature") != run_signature:
        raise ValueError(
            f"Existing checkpoint does not match the current PDFs, dataset, or settings: {path}. "
            "Use --restart or choose another --output."
        )

    cases = report.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"Checkpoint has no valid cases list: {path}.")
    completed_indices: set[int] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError(f"Checkpoint contains an invalid case: {path}.")
        index = case.get("dataset_index")
        if not isinstance(index, int) or index < 0 or index >= dataset_count:
            raise ValueError(f"Checkpoint contains an invalid dataset index: {path}.")
        if index in completed_indices:
            raise ValueError(f"Checkpoint contains duplicate completed questions: {path}.")
        completed_indices.add(index)
    report["cases"] = sorted(cases, key=lambda case: case["dataset_index"])
    return report


def _question_batches(indices: list[int], batch_size: int) -> list[list[int]]:
    return [
        indices[start:start + batch_size]
        for start in range(0, len(indices), batch_size)
    ]


def _is_rate_limit_error(error: ResourceExhausted) -> bool:
    message = str(error).casefold()
    return any(indicator in message for indicator in _RATE_LIMIT_INDICATORS)


def _with_rate_limit_retries(
    operation: Callable[[], _Result],
    operation_name: str,
) -> _Result:
    retries = 0
    while True:
        try:
            return operation()
        except ResourceExhausted as error:
            if not _is_rate_limit_error(error) or retries >= MAX_RATE_LIMIT_RETRIES:
                raise
            retries += 1
            print(
                f"Rate limit while {operation_name}; retry "
                f"{retries}/{MAX_RATE_LIMIT_RETRIES} in "
                f"{RATE_LIMIT_RETRY_DELAY_SECONDS:g} seconds."
            )
            time.sleep(RATE_LIMIT_RETRY_DELAY_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark this repository's current PDF RAG pipeline."
    )
    parser.add_argument("--pdf", action="append", required=True, help="PDF path; repeat for multiple files.")
    parser.add_argument("--dataset", required=True, help="JSON evaluation dataset.")
    parser.add_argument(
        "--retrieval-mode",
        choices=("dense", "hybrid"),
        default="dense",
        help="Retrieval strategy to evaluate (default: dense).",
    )
    parser.add_argument(
        "--output",
        help=(
            "Combined JSON report path (defaults to rag_evaluation_results.json "
            "for dense or rag_hybrid_evaluation_results.json for hybrid)."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of context chunks to retrieve (default: 4).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=MAX_BATCH_SIZE,
        help=f"Questions per sequential batch (1-{MAX_BATCH_SIZE}, default: {MAX_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--batch-delay-seconds",
        type=float,
        default=DEFAULT_BATCH_DELAY_SECONDS,
        help="Pause between batches (default: 5 seconds; use 0 to disable).",
    )
    parser.add_argument(
        "--question-delay-seconds",
        type=float,
        default=DEFAULT_QUESTION_DELAY_SECONDS,
        help="Pause between questions (default: 5 seconds; use 0 to disable).",
    )
    parser.add_argument(
        "--relevance-threshold",
        type=float,
        default=0.8,
        help="Evidence-token recall required to label a retrieved chunk relevant (default: 0.8).",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Ignore any existing checkpoint and start a fresh evaluation.",
    )
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1.")
    if not 0 < args.relevance_threshold <= 1:
        parser.error("--relevance-threshold must be greater than 0 and at most 1.")
    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        parser.error(f"--batch-size must be between 1 and {MAX_BATCH_SIZE}.")
    if not math.isfinite(args.batch_delay_seconds) or args.batch_delay_seconds < 0:
        parser.error("--batch-delay-seconds must be a non-negative number.")
    if not math.isfinite(args.question_delay_seconds) or args.question_delay_seconds < 0:
        parser.error("--question-delay-seconds must be a non-negative number.")

    pdf_paths = [Path(path) for path in args.pdf]
    for pdf_path in pdf_paths:
        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            parser.error(f"PDF does not exist or is not a .pdf file: {pdf_path}")
    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        parser.error(f"Dataset file not found: {dataset_path}")
    default_output = (
        HYBRID_DEFAULT_OUTPUT
        if args.retrieval_mode == "hybrid"
        else DEFAULT_OUTPUT
    )
    output_path = Path(args.output or default_output)
    if (
        args.retrieval_mode == "hybrid"
        and output_path.resolve() == Path(DEFAULT_OUTPUT).resolve()
    ):
        parser.error(
            "Hybrid evaluation cannot overwrite the dense baseline report; "
            "choose a different --output path."
        )
    try:
        examples = _load_dataset(dataset_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(f"Could not load evaluation dataset: {exc}")

    app_path = Path(rag_app.__file__).resolve()
    protected_inputs = {
        dataset_path.resolve(),
        app_path,
        *(path.resolve() for path in pdf_paths),
    }
    if output_path.resolve() in protected_inputs:
        parser.error("--output must not overwrite the dataset, a PDF, or app.py.")

    try:
        input_manifest = {
            "pdf_files": [
                {
                    "path": str(path.resolve()),
                    "sha256": _sha256_file(path),
                }
                for path in pdf_paths
            ],
            "dataset_file": {
                "path": str(dataset_path.resolve()),
                "sha256": _sha256_file(dataset_path),
            },
            "rag_app_file": {
                "path": str(app_path),
                "sha256": _sha256_file(app_path),
            },
        }
    except OSError as exc:
        parser.error(f"Could not fingerprint evaluation inputs: {exc}")

    architecture: dict[str, Any] = {
        "chunker": "RecursiveCharacterTextSplitter",
        "chunk_size": 1000,
        "chunk_overlap": 100,
        "embedding_model": EMBEDDING_MODEL,
        "vector_store": "FAISS",
        "retrieval": (
            "similarity_search"
            if args.retrieval_mode == "dense"
            else "EnsembleRetriever_weighted_reciprocal_rank_fusion"
        ),
        "generation_model": GENERATION_MODEL,
        "generation_temperature": 0.3,
        "top_k": args.k,
        "relevance_threshold": args.relevance_threshold,
    }
    if args.retrieval_mode == "hybrid":
        architecture.update({
            "retrieval_mode": "hybrid",
            "bm25_weight": rag_app.BM25_WEIGHT,
            "dense_weight": rag_app.DENSE_WEIGHT,
            "candidate_k": args.k,
        })
    signature_data = {
        "inputs": input_manifest,
        "architecture": architecture,
    }
    run_signature = hashlib.sha256(
        json.dumps(signature_data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    try:
        checkpoint = None if args.restart else _load_checkpoint(
            output_path,
            run_signature,
            len(examples),
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(f"Cannot resume evaluation: {exc}")

    report: dict[str, Any]
    if checkpoint is None:
        report = {
            "schema_version": 1,
            "run_signature": run_signature,
            "status": "running",
            "stage": "initializing",
            "architecture": architecture,
            "inputs": input_manifest,
            "dataset_question_count": len(examples),
            "cases": [],
            "resume_note": (
                "Completed questions are reused on restart. PDF extraction, chunking, "
                "and in-memory index construction run again for each resumed process."
            ),
            "metric_definitions": {
                "retrieval_relevance": (
                    "A retrieved chunk is relevant when it contains at least the configured "
                    "fraction of the normalized tokens in any annotated relevant_context."
                ),
                "retrieval_metrics": (
                    "Precision@k, recall@k, hit@k, MRR@k, and binary nDCG@k use that "
                    "lexical evidence-match rule."
                ),
                **(
                    {
                        "faiss_score": (
                            "Raw FAISS L2 distance; lower is closer, not a probability."
                        )
                    }
                    if args.retrieval_mode == "dense"
                    else {
                        "hybrid_retrieval_score": (
                            "EnsembleRetriever returns fused rank order, not a per-document "
                            "score; retrieved_contexts.score is null."
                        )
                    }
                ),
                "answer_metrics": (
                    "Exact match and token precision/recall/F1 compare generated and expected "
                    "answers after lowercase alphanumeric tokenization."
                ),
                "answer_context_token_precision": (
                    "Lexical grounding proxy: fraction of non-stopword answer tokens found "
                    "in retrieved contexts. This is not a semantic faithfulness score."
                ),
                "latency": "Per-question elapsed retrieval plus generation time; excludes index construction.",
            },
            "limitations": [
                "Evidence matching and answer overlap are lexical metrics; they do not replace human review or semantic LLM-judge evaluation.",
                "Use the same PDFs, dataset labels, and settings when comparing baseline and future variants.",
                "Each evaluation calls the configured Google embedding and generation APIs and may incur usage charges.",
            ],
        }
    else:
        report = checkpoint
        report["resume_count"] = report.get("resume_count", 0) + 1
        print(
            f"Resuming evaluation: {len(report['cases'])} of {len(examples)} "
            "questions already completed."
        )

    if len(report["cases"]) == len(examples):
        report["status"] = "completed"
        report["stage"] = "completed"
        report["progress"] = {
            "completed_questions": len(examples),
            "total_questions": len(examples),
            "current_batch": None,
            "next_question_number": None,
        }
        _write_report(output_path, report)
        print(f"Evaluation already complete: {output_path}")
        return

    load_dotenv()
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        parser.error("Set GOOGLE_API_KEY in the root .env file or process environment.")

    report["status"] = "running"
    report["stage"] = "reading_pdfs"
    report["architecture"] = {
        **architecture,
        "batch_size": args.batch_size,
        "batch_delay_seconds": args.batch_delay_seconds,
        "question_delay_seconds": args.question_delay_seconds,
        "rate_limit_retry_delay_seconds": RATE_LIMIT_RETRY_DELAY_SECONDS,
        "max_rate_limit_retries": MAX_RATE_LIMIT_RETRIES,
    }
    report["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.perf_counter()
    stage = "reading_pdfs"
    completed_indices = {
        case["dataset_index"] for case in report["cases"]
    }
    pending_indices = [
        index for index in range(len(examples)) if index not in completed_indices
    ]

    def save_progress(batch_number: int | None) -> None:
        completed = {
            case["dataset_index"] for case in report["cases"]
        }
        next_index = next(
            (index for index in range(len(examples)) if index not in completed),
            None,
        )
        report["progress"] = {
            "completed_questions": len(completed),
            "total_questions": len(examples),
            "current_batch": batch_number,
            "batch_size": args.batch_size,
            "next_question_number": next_index + 1 if next_index is not None else None,
        }
        _summarize(report, time.perf_counter() - started)
        report["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_report(output_path, report)

    save_progress(None)
    try:
        pdf_processing_started = time.perf_counter()
        with ExitStack() as stack:
            pdf_handles = [stack.enter_context(path.open("rb")) for path in pdf_paths]
            corpus_text = rag_app.get_pdf_text(pdf_handles)
        report["pdf_processing_seconds"] = time.perf_counter() - pdf_processing_started
        if not corpus_text.strip():
            raise ValueError("No extractable text found in the supplied PDFs.")

        stage = "chunking"
        report["stage"] = stage
        save_progress(None)
        chunking_started = time.perf_counter()
        chunks = rag_app.get_text_chunks(corpus_text, "Google AI")
        report["chunking_seconds"] = time.perf_counter() - chunking_started
        if not chunks:
            raise ValueError("The PDF corpus produced no text chunks.")

        stage = "building_index"
        report["stage"] = stage
        save_progress(None)
        embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=api_key,
        )
        build_started = time.perf_counter()
        vector_store = _with_rate_limit_retries(
            lambda: FAISS.from_texts(chunks, embedding=embeddings),
            "building the FAISS index",
        )
        hybrid_retriever = None
        if args.retrieval_mode == "hybrid":
            vector_retriever = vector_store.as_retriever(
                search_kwargs={"k": args.k}
            )
            bm25_documents = [
                Document(page_content=chunk, metadata={"chunk_id": chunk_id})
                for chunk_id, chunk in enumerate(chunks)
            ]
            bm25_retriever = rag_app.create_bm25_retriever(
                bm25_documents,
                k=args.k,
            )
            hybrid_retriever = rag_app.build_hybrid_retriever(
                vector_retriever,
                bm25_retriever,
            )
        report["index_build_seconds"] = time.perf_counter() - build_started
        chain = rag_app.get_conversation("Google AI", vectorstore=vector_store, api_key=api_key)
        if chain is None:
            raise RuntimeError("The app did not create a conversation chain for the Google AI model.")

        stage = "evaluating"
        batches = _question_batches(pending_indices, args.batch_size)
        for batch_number, batch in enumerate(batches, start=1):
            report["stage"] = "evaluating"
            save_progress(batch_number)
            print(
                f"Starting batch {batch_number}/{len(batches)} "
                f"({len(batch)} questions)."
            )
            for question_position, index in enumerate(batch):
                example = examples[index]
                question = example["question"]
                query_started = time.perf_counter()
                if args.retrieval_mode == "hybrid":
                    if hybrid_retriever is None:
                        raise RuntimeError(
                            "Hybrid retrieval was selected but the retriever was not built."
                        )
                    retriever = hybrid_retriever
                    documents = _with_rate_limit_retries(
                        lambda: rag_app.retrieve_context_documents(
                            retriever,
                            question,
                            limit=args.k,
                        ),
                        f"retrieving question {index + 1}",
                    )
                    retrieval_scores = [None] * len(documents)
                else:
                    retrieved = _with_rate_limit_retries(
                        lambda: vector_store.similarity_search_with_score(
                            question,
                            k=args.k,
                        ),
                        f"retrieving question {index + 1}",
                    )
                    documents = [item[0] for item in retrieved]
                    retrieval_scores = [item[1] for item in retrieved]
                retrieval_seconds = time.perf_counter() - query_started

                generation_started = time.perf_counter()
                answer = _with_rate_limit_retries(
                    lambda: chain.invoke({"context": documents, "question": question}),
                    f"generating answer for question {index + 1}",
                )
                generation_seconds = time.perf_counter() - generation_started
                answer_text = answer if isinstance(answer, str) else str(answer)
                retrieved_texts = [document.page_content for document in documents]
                case_metrics: dict[str, Any] = {}
                relevant_contexts = example.get("relevant_contexts", [])
                if relevant_contexts:
                    case_metrics["retrieval"] = _retrieval_metrics(
                        retrieved_texts,
                        relevant_contexts,
                        args.relevance_threshold,
                    )
                expected_answer = example.get("expected_answer")
                if expected_answer:
                    token_scores = _token_scores(answer_text, expected_answer)
                    case_metrics["answer"] = {
                        "answer_exact_match": float(
                            " ".join(_tokens(answer_text)) == " ".join(_tokens(expected_answer))
                        ),
                        "answer_token_precision": token_scores["precision"],
                        "answer_token_recall": token_scores["recall"],
                        "answer_token_f1": token_scores["f1"],
                        "answer_context_token_precision": _answer_context_precision(
                            answer_text,
                            retrieved_texts,
                        ),
                    }
                if "should_abstain" in example:
                    case_metrics["abstention_correct"] = float(
                        _is_abstention(answer_text) == example["should_abstain"]
                    )

                report["cases"].append({
                    "dataset_index": index,
                    "id": example.get("id", f"question-{index + 1}"),
                    "question": question,
                    "expected_answer": expected_answer,
                    "relevant_contexts": relevant_contexts,
                    "should_abstain": example.get("should_abstain"),
                    "answer": answer_text,
                    "latency_seconds": retrieval_seconds + generation_seconds,
                    "retrieval_latency_seconds": retrieval_seconds,
                    "generation_latency_seconds": generation_seconds,
                    "metrics": case_metrics,
                    "retrieved_contexts": [
                        {
                            "rank": rank,
                            "score": float(score) if score is not None else None,
                            "text": document.page_content,
                            "metadata": document.metadata,
                        }
                        for rank, (document, score) in enumerate(
                            zip(documents, retrieval_scores),
                            start=1,
                        )
                    ],
                })
                save_progress(batch_number)
                print(
                    f"Saved question {index + 1}/{len(examples)} "
                    f"({len(report['cases'])}/{len(examples)} completed)."
                )

                has_more_in_batch = question_position + 1 < len(batch)
                has_more_batches = batch_number < len(batches)
                if has_more_in_batch or has_more_batches:
                    delay = args.question_delay_seconds
                    if has_more_batches and not has_more_in_batch:
                        delay = max(delay, args.batch_delay_seconds)
                    if delay:
                        report["stage"] = (
                            "waiting_between_questions"
                            if has_more_in_batch
                            else "waiting_between_batches"
                        )
                        save_progress(batch_number)
                        print(f"Waiting {delay:g} seconds before the next question.")
                        time.sleep(delay)

        report["status"] = "completed"
        report["stage"] = "completed"
    finally:
        if len(report["cases"]) != len(examples):
            report["status"] = "incomplete"
            report["stage"] = stage
        else:
            report["status"] = "completed"
            report["stage"] = "completed"
        save_progress(None)

    print(f"Evaluation complete: {output_path}")


if __name__ == "__main__":
    main()
