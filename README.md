# RAGPDF

A Streamlit application for asking questions about one or more PDF files. The
app combines Gemini dense embeddings and FAISS vector search with BM25 keyword
search, then uses a Gemini chat model to answer from the retrieved PDF text.
The repository also contains a labeled evaluation dataset and a resumable
dense-only benchmark runner for comparing the original baseline.

> **Roadmap:** Reranking and Redis semantic caching are planned. The standalone
> evaluator intentionally remains dense-only to preserve the original baseline.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Setup](#setup)
- [Run the PDF chat app](#run-the-pdf-chat-app)
- [Evaluate the baseline](#evaluate-the-baseline)
- [Evaluation metrics and limitations](#evaluation-metrics-and-limitations)
- [Project files](#project-files)
- [Security and generated data](#security-and-generated-data)
- [Tests](#tests)

## Features

- Upload multiple PDFs through a Streamlit interface.
- Ask questions grounded in the uploaded PDF text.
- Combine BM25 keyword retrieval and FAISS dense retrieval using weighted
  reciprocal-rank fusion.
- Persist the FAISS index and BM25 document corpus so PDFs do not need to be
  parsed again after an app restart.
- Instruct the model to say when an answer is not available in the context.
- View the conversation and download conversation history as CSV.
- Run a labeled evaluation with retrieval, answer-overlap, abstention, and
  latency metrics.
- Save evaluation progress after each completed question and resume after an
  interruption.

## Architecture

The current chat pipeline is:

1. Extract text from PDF pages with PyPDF2.
2. Split the combined text into chunks of 1,000 characters with 100 characters
   of overlap.
3. Embed chunks with `models/gemini-embedding-001` and create BM25 keyword
   documents using a lowercase, punctuation-removing, English stop-word
   tokenizer.
4. Persist the FAISS index and the BM25 document corpus locally.
5. Retrieve up to four results from each retriever and combine them with
   `EnsembleRetriever`. The default weights are 0.5 BM25 and 0.5 dense, with
   dense results breaking exact rank ties. The app passes only the top four
   fused chunks to the answer chain; the sidebar lets you adjust the weights.
6. Pass those documents to `gemini-3.5-flash-lite` (temperature 0.3) to
   generate an answer.

Click **Submit & Process** after uploading PDFs to build and persist both
retrieval indexes. The app can reuse them after a restart. If a BM25 cache is
missing, it warns and falls back to dense vector retrieval. The evaluation
runner separately uses the original dense-only retrieval baseline.

## Requirements

- Python 3.10 or newer.
- The packages listed in [`requirements.txt`](requirements.txt).
- `rank-bm25` for BM25 keyword search.
- scikit-learn's `ENGLISH_STOP_WORDS` for the tokenizer stop-word set.
- A Google AI API key with access to the configured embedding and generation
  models.
- Text-based PDFs. Scanned PDFs require OCR before use.

Google API calls are made for embedding and generation and may incur charges
or be subject to quota limits.

## Setup

From the repository root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For evaluation, create or edit the root `.env` file and add your key:

```text
GOOGLE_API_KEY=your-google-ai-api-key
```

`.env` is ignored by Git. Do not commit API keys.

## Run the PDF chat app

With the virtual environment activated:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Enter the Google API key in the
sidebar, upload one or more PDFs, click **Submit & Process**, and ask a
question. Adjust the BM25 weight in the sidebar; the dense weight is the
remainder to 1.0. The app uses the key entered in its sidebar; the evaluator
separately reads `GOOGLE_API_KEY` from `.env` or the process environment.

## Evaluate dense baseline and hybrid search

The repository includes
[`evaluation_dataset.example.json`](evaluation_dataset.example.json), currently
containing 42 labeled questions. Review or copy the dataset to a file of your
own:

```powershell
Copy-Item .\evaluation_dataset.example.json .\my-evaluation.json
```

Each dataset entry can include:

| Field | Purpose |
| --- | --- |
| `id` | Optional stable question identifier |
| `question` | Required question sent to the RAG pipeline |
| `expected_answer` | Optional reference answer for answer metrics |
| `relevant_contexts` | Optional gold evidence passages for retrieval metrics |
| `should_abstain` | Optional expected abstention label (`true` or `false`) |

Run the dense-only baseline evaluation from the project root:

```powershell
python evaluate_rag.py `
  --pdf ".\path\to\document.pdf" `
  --dataset ".\my-evaluation.json"
```

To evaluate the hybrid retriever against the same PDFs and dataset, select
`--retrieval-mode hybrid`:

```powershell
python evaluate_rag.py `
  --pdf ".\path\to\document.pdf" `
  --dataset ".\my-evaluation.json" `
  --retrieval-mode hybrid
```

Repeat `--pdf` for each PDF. Dense mode remains the default and writes
`rag_evaluation_results.json`; hybrid mode writes
`rag_hybrid_evaluation_results.json` by default, so it does not overwrite the
baseline. Both reports use the same batching, checkpoint/resume behavior, and
metrics. Choose another location with `--output`.

### Batching, pacing, and resume

- Questions run sequentially in batches of at most 10.
- The default pause between questions is 5 seconds. The batch-boundary pause
  is also 5 seconds by default. Configure them with
  `--question-delay-seconds` and `--batch-delay-seconds`.
- Recognizable per-minute Gemini rate-limit errors are retried up to three
  times, with a 5-second delay between retries. Other quota errors are surfaced
  immediately; pacing cannot bypass a depleted daily quota.
- The JSON report is also the checkpoint and is atomically updated after each
  completed question. Rerunning the same command resumes with the next
  unfinished question and skips saved answers.
- Resume validates the PDFs, dataset, `app.py`, and evaluation settings. If
  they changed, use a different `--output` or explicitly start fresh with
  `--restart`.
- Resuming rebuilds the in-memory PDF index, but does not repeat completed
  question calls.

Useful options:

```powershell
python evaluate_rag.py `
  --pdf ".\path\to\document.pdf" `
  --dataset ".\my-evaluation.json" `
  --output ".\baseline-results.json" `
  --k 4 `
  --batch-size 10 `
  --question-delay-seconds 5 `
  --batch-delay-seconds 5 `
  --relevance-threshold 0.8
```

Use `python evaluate_rag.py --help` to see all options. See
[`EVALUATION.md`](EVALUATION.md) for dataset preparation, detailed metric
definitions, and additional run guidance.

## Evaluation metrics and limitations

The combined JSON report includes run configuration, per-question answers,
retrieved contexts, retrieval scores, timings, and aggregate metrics:

- **Retrieval:** precision@k, recall@k, hit@k, MRR@k, and nDCG@k for questions
  with labeled evidence.
- **Answer:** normalized exact match, token precision, token recall, token F1,
  and answer-context token precision for questions with reference answers.
- **Abstention:** accuracy for questions with `should_abstain` labels.
- **Performance:** PDF processing, chunking, index construction, retrieval,
  generation, and per-question latency measurements.

Evidence matching and answer overlap use lexical comparisons; answer-context
token precision is a grounding proxy, not a semantic faithfulness score. Use
human review alongside aggregate metrics and keep the PDFs, labels, and settings
the same when comparing future variants. Questions are evaluated independently;
conversation history is not included in the generation prompt.

## Project files

| Path | Description |
| --- | --- |
| [`app.py`](app.py) | Streamlit PDF question-answering application |
| [`evaluate_rag.py`](evaluate_rag.py) | Baseline benchmark, rate-limit pacing, retry, and resume logic |
| [`evaluation_dataset.example.json`](evaluation_dataset.example.json) | Labeled evaluation questions and evidence |
| [`EVALUATION.md`](EVALUATION.md) | Detailed evaluation instructions and metric notes |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| [`.gitignore`](.gitignore) | Excludes local environments, secrets, indexes, caches, and generated reports |
| `faiss.index/` | Generated FAISS index (local, ignored by Git) |
| `bm25_documents.json` | Generated BM25 corpus cache (local, ignored by Git) |
| `rag_index_manifest.json` | Source-PDF fingerprint for persisted indexes (local, ignored by Git) |

## Security and generated data

- Never put an API key in source code or commit `.env`.
- PDF text and questions are sent to Google services for embeddings and answer
  generation. Only evaluate documents you are permitted to share with those
  services.
- `rag_evaluation_results.json` includes answers and retrieved PDF passages.
  The FAISS index, BM25 corpus, manifest, and evaluation report are ignored by
  Git, but remain on disk; protect or remove them according to your
  data-handling requirements.
- BM25 documents are cached as JSON rather than Python pickle, avoiding unsafe
  pickle deserialization. Keep the local FAISS cache trusted; LangChain's FAISS
  loader uses its pickle-backed document store.

## Tests

Run the evaluation tests with:

```powershell
python -m unittest discover -s tests -v
```
