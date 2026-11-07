# TrustQA V1

Multi-document question answering with source-verified answers for heterogeneous
PDFs (digital, scanned, mixed and table-heavy). Implementation follows the frozen
*TrustQA V1 Final Architecture & Implementation Specification*; progress, decisions
and actual test results are tracked in [`PROJECT_STATE.md`](PROJECT_STATE.md).

**Status:** Phase 3 of 8 complete in the development sandbox (foundation, shared
data contract, PDF ingestion and extraction, normalization and chunking).
Retrieval, generation and verification are not implemented yet.

## Requirements

- Python **3.11 or 3.12** (only 3.12.3 has been exercised so far).
- **Tesseract OCR executable**, installed separately from Python packages.
  `pytesseract` is only a wrapper and does not install Tesseract.
- Internet access to PyPI and the Hugging Face Hub for the first download of the
  embedding, reranker and NLI models (from Phase 2/4 onward).

### Install Tesseract

| OS | Command |
| --- | --- |
| Ubuntu/Debian | `sudo apt-get install tesseract-ocr tesseract-ocr-eng` |
| macOS (Homebrew) | `brew install tesseract` |
| Windows | Install the UB Mannheim build, then add its folder to `PATH` or set `TRUSTQA__OCR__TESSERACT_CMD` in `.env` |

Extra languages: install the matching language pack and set `ocr.languages`
(e.g. `eng+deu`).

## Install TrustQA

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# CPU-only laptops: install the CPU build of torch FIRST, otherwise PyPI torch
# on Linux pulls several GB of CUDA libraries.
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt      # PROPOSED pins, see header of that file
pip install -e ".[dev]"

cp .env.example .env                 # then fill in your LLM API key
python scripts/check_environment.py --network
```

Phase 1 itself only needs `pydantic`, `pyyaml`, `python-dotenv` and `pytest`:

```bash
pip install pydantic==2.14.2 PyYAML==6.0.3 python-dotenv==1.2.4 pytest==9.2.0
pip install -e . --no-deps
```

> **Dependency status:** the versions in `requirements.txt` resolve without
> conflicts (pip dry-run, Linux x86_64, Python 3.12.3) but have **not** been
> installed and tested together. They become "tested" only after the full test
> suite passes on the target machine.

## Ingest PDFs (Phase 2)

```bash
python scripts/process_pdf.py report.pdf scan.pdf          # Docling (default) + Tesseract fallback
python scripts/process_pdf.py report.pdf --parser pymupdf  # basic-extraction baseline (ablation)
python scripts/process_pdf.py --demo /tmp/trustqa_demo     # generate one PDF per category and process them
python scripts/process_pdf.py report.pdf --json --force    # machine-readable, re-process
```

Validated records are written to `data/extracted/<doc_id>/` as `document.jsonl`,
`pages.jsonl`, `elements.jsonl` and `tables.jsonl`. The registry lives at
`data/extracted/registry.jsonl`, and a canonical copy of each PDF at
`data/uploads/<doc_id>.pdf`. From Python:

```python
from trustqa.ingestion.pipeline import process_pdf
result = process_pdf("report.pdf")        # ProcessingResult: document, pages, elements, tables
```

**First Docling run:** Docling downloads its layout and table models from the
Hugging Face Hub on first use. Without network access it fails, and TrustQA falls
back to PyMuPDF extraction with an explicit `PARSER_FALLBACK` warning on the
document. For offline machines, pre-download the models and set
`ingestion.docling.artifacts_path`.

## Chunk processed documents (Phase 3)

```bash
python scripts/chunk_documents.py              # every processed document
python scripts/chunk_documents.py DOC_ab12...  # specific documents
```

Each document gets `chunks.jsonl` (parent chunks for generation context, child
chunks for indexing) and `chunks_manifest.json` (config, tokenizer, input hashes,
exclusions) next to its extraction outputs.

Parent chunks target 300–800 tokens with 80-token overlap inside long paragraphs.
Child chunks are capped at 448 tokens so that query plus chunk fit the 512-token
models.

Token counts use the `BAAI/bge-small-en-v1.5` tokenizer. If it can't be loaded,
a labelled estimate is used instead: `tokenizer_id` starts with `approx-` and the
manifest records `tokenizer_exact: false`. Re-chunk with the real tokenizer before
indexing.

## Run the API and the UI (Phase 7)

Two processes, both bound to `127.0.0.1` only. The **API process owns every model**
(embedder, reranker, NLI; the LLM runs in Ollama); the Streamlit UI never loads a
model and only calls the API.

Prerequisites: Ollama running with the D-01 model
(`ollama pull qwen3:4b-instruct-2507-q4_K_M`), the embedder, reranker and NLI
weights in the local Hugging Face cache, and Tesseract on PATH. `GET /health`
reports each of these without loading anything.

```powershell
# terminal 1: backend  (http://127.0.0.1:8000, docs at http://127.0.0.1:8000/docs)
.venv\Scripts\python.exe scripts\run_api.py

# terminal 2: frontend (http://127.0.0.1:8501)
.venv\Scripts\python.exe scripts\run_ui.py
```

Close other memory-heavy applications first: answering a question peaks at about
4 GB of RAM (Known issue 22). Processing a PDF takes minutes on the target CPU,
answering roughly one to several minutes; both run as background jobs.

**Endpoints** (full schema at `/openapi.json`):

| Method and path | What it does |
| --- | --- |
| `GET /health` | Ollama + model digest, cached model weights, index current/stale/empty, free RAM, Tesseract, job counts |
| `POST /documents/upload` | Stage and validate PDFs (multipart `files`, repeatable; PDF only; size and page limits) |
| `POST /documents/process` | Job: ingest the staged uploads, then index them |
| `POST /ingest` | Alias: upload + process in one request |
| `GET /documents`, `GET /documents/{doc_id}` | Document manager: status, index state, every extraction warning |
| `GET /documents/{doc_id}/pages/{n}/image?bbox=x0,y0,x1,y1` | Page PNG (rotation applied) with the given evidence boxes drawn |
| `POST /index/refresh` | Job: bring the index in line with all processed documents |
| `POST /retrieve` | Job: hybrid retrieval only |
| `POST /ask_trustqa` | Job: retrieve, generate, verify (main question route) |
| `POST /query` | Alias of `/ask_trustqa` |
| `GET /jobs`, `GET /jobs/{job_id}` | Poll jobs: `queued` / `running` / `done` / `failed`, current `stage`, result or error |

Jobs run one at a time (`limits.max_concurrent_jobs: 1`); further jobs queue
(at most `api.max_queued_jobs`, then HTTP 429). Jobs are kept in memory and are
lost on restart; documents, extraction records and the index are on disk.

Example with curl:

```bash
curl -F "files=@report.pdf" -F "files=@scan.pdf" http://127.0.0.1:8000/ingest
curl -H "Content-Type: application/json" -d "{\"question\": \"What was the revenue?\"}" http://127.0.0.1:8000/ask_trustqa
curl http://127.0.0.1:8000/jobs/JOB_...     # repeat until state is done or failed
```

**Reading the results.** Every score is an *uncalibrated* heuristic score, not
a probability; calibrated confidence stays empty until Phase 8. A claim shows its
semantic status (NLI + numbers) and, when extraction quality changed it, the
quality-adjusted status with the action and reason. The decision trace lists rule
outcomes from the verifier, not model reasoning. In the source viewer a region is
highlighted only where a bounding box was recorded; otherwise the page and the
extracted passage are shown and the region is marked unavailable.

## Configuration

All settings live in [`configs/default.yaml`](configs/default.yaml) and are
validated at load time. You can override them in three ways, applied in this
order (later wins):

1. A second YAML file, passed via `load_config(path=...)` or the `TRUSTQA_CONFIG` env var.
2. An overrides dict passed to `load_config(overrides=...)`.
3. Environment variables such as `TRUSTQA__RETRIEVAL__RERANKER_TOP_K=10`.

Secrets are read only from environment variables or `.env`. They are never stored
in YAML. Resource limits (upload size, pages per PDF, timeouts, concurrency) are in
the `limits:` section. Exceeding a limit raises an explicit error; documents are
never silently truncated.

## Run tests

```bash
pytest                       # everything
pytest -m "not integration"  # unit tests only
```

Tests that need model downloads or the Tesseract executable carry the
`requires_models` / `requires_tesseract` markers and are skipped with a reason
when unavailable.

API and UI tests (Phase 7) use fake models and a mocked Ollama, so they load
nothing. The real-model end-to-end API test is opt-in:

```powershell
$env:TRUSTQA_RUN_E2E_TESTS = "1"; .venv\Scripts\python.exe -m pytest tests\integration\test_api_live.py -s
```

## Data contract (summary)

The contract lives in `src/trustqa/schemas/schema.py` (Pydantic v2, `schema_version`
`"1.0"`):

- **Pages:** numbered from 1.
- **Bounding boxes:** `[x0, y0, x1, y1]` in PDF points (1/72 inch), measured from the top-left of the displayed page.
- **IDs:** derived from content and nested by level, for example `DOC_<16 hex>_P12_C3`.

All records persist as JSONL via `trustqa.io.jsonl`. See `PROJECT_STATE.md` for the full contract.
