# RAG evaluation

`evaluate_rag.py` evaluates either the original dense-only baseline or the
app's current hybrid retriever. Both modes reuse the app's PDF extraction,
chunking, and answer chain, and keep the same dataset, metrics, batching,
pacing, and resumable checkpoints. Hybrid mode also uses the app's BM25
tokenizer and ensemble configuration.

Dense-only is the default and writes `rag_evaluation_results.json`. Hybrid mode
combines FAISS and BM25 with the app's configured ensemble weights and writes
to `rag_hybrid_evaluation_results.json`, leaving the baseline report untouched.
Each run builds its indexes in memory once, then queries them for every
evaluation question.

## Requirements

- Python with the packages in `requirements.txt` installed (`pip install -r requirements.txt`).
- A Google AI API key with access to the app's configured embedding and generation models.
- A `.env` file in the repository root with `GOOGLE_API_KEY=your-key`.
- One or more text-based PDFs.
- A JSON evaluation dataset with questions, expected answers, and evidence passages.
- Evaluation calls Google APIs and may incur usage charges. The evaluator loads
  `GOOGLE_API_KEY` from `.env` (or the process environment); it is not written to the report.

Install the requirements listed above, including the app's BM25 dependency; the
evaluator adds no separate evaluation-only package. Scanned/image-only PDFs
need OCR before evaluation.

## Prepare a dataset

Copy `evaluation_dataset.example.json` to your own JSON file and replace the
sample questions and answers. Each item supports:

- `id` (optional): stable question identifier.
- `question` (required): question passed to the existing RAG chain.
- `expected_answer` (optional): reference answer for answer-overlap metrics.
- `relevant_contexts` (optional): one or more exact evidence passages from the
  PDFs for retrieval metrics. Include complete, distinguishing passages.
- `should_abstain` (optional): expected true/false abstention label.

The dataset can be a JSON array or an object containing an `examples` array.
Keep this dataset unchanged when evaluating future retrieval variants.

## Run

Add your key to the root `.env` file, then run from the repository root in PowerShell:

```powershell
python evaluate_rag.py --pdf ".\path\to\document.pdf" --dataset ".\my-evaluation.json"
```

Add `--pdf` once for every PDF. The default command above runs the dense
baseline. To evaluate hybrid retrieval on the same inputs:

```powershell
python evaluate_rag.py --pdf ".\path\to\document.pdf" `
  --dataset ".\my-evaluation.json" --retrieval-mode hybrid
```

Hybrid mode defaults to `rag_hybrid_evaluation_results.json`; it will not allow
that report to overwrite `rag_evaluation_results.json`. An explicit alternate
path can be supplied with `--output`. Optional settings:

```powershell
python evaluate_rag.py --pdf ".\document.pdf" --dataset ".\my-evaluation.json" `
  --retrieval-mode hybrid --output ".\hybrid-results.json" --k 4 `
  --relevance-threshold 0.8 `
  --batch-size 10 --question-delay-seconds 5 --batch-delay-seconds 5
```

`--retrieval-mode` accepts `dense` (default) or `hybrid`. `--k` defaults to 4;
in hybrid mode it sets each retriever's candidate count and the maximum number
of fused chunks passed to the answer chain. The hybrid report records fused
rank order; `score` is null because `EnsembleRetriever` does not expose a
per-document fusion score. A retrieved chunk is labeled relevant when at least
the configured fraction of the tokens in any gold evidence passage occur in
that chunk. The default threshold is 0.8.

## Batches and resume

Questions run sequentially in batches of at most 10 (`--batch-size` accepts
1-10). By default, the evaluator waits five seconds between each question and
at least five seconds between batches. Set `--question-delay-seconds` and
`--batch-delay-seconds` to adjust the pauses; use `0` to disable a pause.

If Gemini returns a recognizable per-minute rate-limit error, the affected
operation (index embedding, query retrieval, or answer generation) is retried
up to three times, waiting five seconds between retries. Other quota errors
are surfaced immediately. Pacing and retries can reduce transient rate-limit
failures, but cannot bypass a depleted daily quota or guarantee availability.

The JSON output is also the checkpoint. It is atomically updated after each
completed question, so rerunning the same command resumes with the next
unfinished question and skips saved answers. The evaluator checks hashes of the PDFs, dataset, and `app.py`, as well as
model and retrieval settings, before resuming. If any of those inputs/settings
changed, it refuses to mix results; choose a new `--output` or use `--restart`
to intentionally start over.

If every question is already complete, rerunning the same command does not
repeat API calls. Resume reuses completed question results, but PDF extraction,
chunking, and in-memory index construction are repeated. An interrupted API
call is not marked complete and will be retried on the next run.

## Report metrics

- Retrieval: macro-averaged precision@k, recall@k, hit@k, MRR@k, and binary
  nDCG@k over questions with `relevant_contexts`.
- Answer: macro-averaged normalized exact match, token precision, token recall,
  token F1, and answer-context token precision over questions with
  `expected_answer`.
- Abstention: accuracy over questions with `should_abstain`.
- Performance: index-build time, per-question retrieval and generation time,
  and mean/median/p95 per-question latency.

Answer-context token precision is only a lexical grounding proxy; evidence
matching and answer overlap do not measure semantic faithfulness or correctness.
Review the per-question answers and retrieved passages alongside the aggregate
scores. If a run fails after report initialization, the JSON report is still
written with `status: "incomplete"` and its completed cases; the exception is
also raised in the console.
