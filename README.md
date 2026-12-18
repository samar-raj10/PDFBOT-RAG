# RAGPDF

A Streamlit application for asking questions about one or more PDF files. The
current baseline uses Gemini embeddings, a local FAISS vector index, and a
Gemini chat model to answer from retrieved PDF text. The repository also
contains a labeled evaluation dataset and a resumable benchmark runner for
measuring the baseline before future retrieval changes.

> **Baseline scope:** Hybrid search, reranking, and Redis semantic caching are
> planned, but are not implemented in the current app.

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
3. Embed chunks with `models/gemini-embedding-001`.
4. Store the embeddings in FAISS and retrieve the four nearest chunks for a
   question.
5. Pass those chunks to `gemini-3.5-flash-lite` (temperature 0.3) to generate
   an answer.

The chat app currently rebuilds and saves the FAISS index when a question is
submitted. The evaluation runner builds its index once per run and reuses it
for all questions in that run.

## Requirements

- Python 3.10 or newer.
- The packages listed in [`requirements.txt`](requirements.txt).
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
sidebar, upload one or more PDFs, and ask a question. The app uses the key
entered in its sidebar; the evaluator separately reads `GOOGLE_API_KEY` from
`.env` or the process environment.

## Evaluate the baseline

The repository includes
[`evaluation_dataset.example.json`](evaluation_dataset.example.json), currently
containing 42 labeled questions. Review or copy it to a dataset file of your
own before running a benchmark:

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

Run the evaluation from the project root:

```powershell
python evaluate_rag.py `
  --pdf ".\path\to\document.pdf" `
  --dataset ".\my-evaluation.json"
```

Repeat `--pdf` for each PDF. The default report is
`rag_evaluation_results.json`; choose another location with `--output`.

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

## Security and generated data

- Never put an API key in source code or commit `.env`.
- PDF text and questions are sent to Google services for embeddings and answer
  generation. Only evaluate documents you are permitted to share with those
  services.
- `rag_evaluation_results.json` includes answers and retrieved PDF passages.
  The FAISS index and evaluation report are ignored by Git, but remain on disk;
  protect or remove them according to your data-handling requirements.

## Tests

Run the evaluation tests with:

```powershell
python -m unittest discover -s tests -v
```
