# TrustQA V1: developer guide

The project overview is in the [README](../README.md). This guide covers local installation, every
CLI, the API, the evaluation framework and the configuration in detail.

Multi-document question answering with source-verified answers for heterogeneous
PDFs (digital, scanned, mixed and table-heavy). Implementation follows the frozen
*TrustQA V1 Final Architecture & Implementation Specification*; progress, decisions
and actual test results are tracked in [`PROJECT_STATE.md`](../PROJECT_STATE.md).

**Status:** Phases 1–7 are implemented, approved and committed: ingestion,
chunking, hybrid retrieval, grounded generation with a local LLM, independent
verification, and the FastAPI and Streamlit interfaces. Phase 8 stage A, the
evaluation framework, is complete, and the real evaluation run `eval2` (50
team-verified questions over 5 PDFs, 10 variants) and the six demonstrations
have been run. See [Evaluation](#evaluation-phase-8). For the hosted demo
profile (Groq + smaller models), see [Deploy the live demo](../README.md#deploy-the-live-demo-free).

## Requirements

- Python **3.12** (verified: 3.12.10 on Windows 11, the target laptop). The
  pinned `numpy==2.5.4` needs Python 3.12 or newer.
- **Tesseract OCR executable**, installed separately from Python packages.
  `pytesseract` is only a wrapper and does not install Tesseract.
- Internet access to PyPI and the Hugging Face Hub for the first download of the
  Docling, embedding, reranker and NLI models.
- **Ollama 0.40.14** with the D-01 model `qwen3:4b-instruct-2507-q4_K_M`
  (`ollama pull qwen3:4b-instruct-2507-q4_K_M`). No API key is needed.
- About 16 GB of RAM. Answering a question peaks at about 4 GB in the Python
  process plus 3.9 GB in Ollama (Known issues 22 and 52).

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

cp .env.example .env                 # optional: the local Ollama model needs no key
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

## Evaluation (Phase 8)

The evaluation is a **script** over the library pipeline. It does not use the
API. Everything it writes goes to `data/eval/`, which is git-ignored apart from
the templates. The repository's own `data/extracted` and `data/indexes` are
never touched.

**1. Prepare the gold data.** Follow [`docs/annotation_guide.md`](annotation_guide.md):

```powershell
copy data\eval\dataset.example.yaml data\eval\dataset.yaml       # then edit it
# PDFs -> data\eval\documents\ ; questions -> data\eval\gold\questions.jsonl
#   (start from docs\annotation\questions.template.jsonl: 50 empty records)
.venv\Scripts\python.exe scripts\validate_gold.py --manifest data\eval\dataset.yaml
```

The gold schema is `trustqa-gold-1.1` (Part V §5); `1.0` records stay valid.
Per question it stores:

- an answer type: answerable, unanswerable, false premise or contradictory;
- evidence pages with passages, regions and table/cell references;
- atomic expected claims with labels;
- numerical operands, formula, expected result and tolerance;
- structured conflicts with the expected interpretation;
- tags.

The validator checks the schema, maps each filename to its `doc_id` (SHA-256),
and checks every page reference, bounding box, quote and formula against the
PDFs. It exits with 1 on any error.

With a second annotator (a subset is enough), it reports agreement and lists the
disagreements; `--write-adjudication-template` writes an empty decision for each.
Scoring refuses to run until every disagreement has an adjudication decision.

**2. Plan.** This step loads no model:

```powershell
.venv\Scripts\python.exe scripts\run_eval.py variants
.venv\Scripts\python.exe scripts\run_eval.py plan --manifest data\eval\dataset.yaml [--default-subsets]
```

`plan` prints a runtime range per variant and a proposed schedule. The ranges are
estimates built from earlier measured stage times plus the stated assumptions.

**3. Run.** The run is resumable: re-running the same command skips finished
questions and continues interrupted ones.

```powershell
# smoke test first (one question per category), then the full base run
.venv\Scripts\python.exe scripts\run_eval.py run --run-id pilot1 --variants trustqa_full --questions Q001 Q011 Q021 Q031 Q041 Q046
.venv\Scripts\python.exe scripts\run_eval.py run --run-id pilot1 --variants trustqa_full
# ablations that only change verification: no new LLM call
.venv\Scripts\python.exe scripts\run_eval.py run --run-id pilot1 --variants verify_nli_only no_verification citations_unvalidated no_abstention quality_aware_off
# retrieval ablations, retrieval only (no LLM)
.venv\Scripts\python.exe scripts\run_eval.py run --run-id pilot1 --variants retrieval_dense retrieval_bm25 retrieval_no_rerank --until retrieval
.venv\Scripts\python.exe scripts\run_eval.py status --run-id pilot1
```

Useful options: `--retry-errors` re-runs failed questions, `--categories scanned`
selects categories, and `--default-subsets` runs each re-ingestion ablation on
its suggested category.

Each question's raw output is saved atomically after every stage in
`data/eval/runs/<run_id>/<variant>/questions/<qid>.json`. It holds the evidence,
the per-stage retrieval lists, the generated answer and claims with LLM usage,
and the full verification report (statuses, NLI, numerical checks, citations,
conflicts, decision traces), plus timings and any error.

`manifest.json` records the git commit (and whether the tree was dirty),
versions, the configuration hash and model ids per variant, and every
invocation. The gold file is recorded by path and SHA-256 only. A changed
configuration for an existing run id is refused.

Processed documents live in fingerprinted workspaces under
`data/eval/workspaces/`, and are reused across runs.

**4. Score.**

```powershell
.venv\Scripts\python.exe scripts\run_eval.py evaluate --manifest data\eval\dataset.yaml --run-id pilot1
```

This writes `evaluation/metrics.json`, `report.md` and `per_question.csv`. Every
metric is either measured (with `n` and a 95% bootstrap interval) or marked
**not computable** with the reason.

Ground truth is the human annotation; no LLM-as-judge is used. Every report
labels its automatic proxies:

- answer correctness: numeric match, else exact match or token F1 ≥ 0.5;
- the claim alignment to the expected claims: token F1 ≥ 0.5 with equal numbers;
- the conflict-kind keyword mapping.

Reports also state, for each ablation, exactly what it changes, and that the
results come from a small pilot.

| Group | Metrics | Needs |
| --- | --- | --- |
| Retrieval | Recall@K, Precision@K, nDCG@K (K = 1, 3, 5), MRR, page level | gold evidence pages |
| Answer quality | exact match, token F1 (delivered and generated), numerical accuracy | gold answers / `numeric_answer` |
| Answer quality (numbers) | operand recall and grounded numerical accuracy (the system used the gold operands) | `numeric_answer.operands` |
| Evidence and citations | claim support rate (system), citation precision and recall, document/page/region correctness, unsupported claim rate (system; gold-labelled) | gold pages (+ bbox), expected claims / claim judgements |
| Verification | claim-level classification (per-class P/R/F1, macro-F1, kappa) and expected-claim recall; contradiction detection P/R; conflict interpretation accuracy and source recall | `expected_claims` (judgements as fallback), `conflict` |
| Abstention | abstention accuracy, coverage, selective accuracy, ECE and Brier of the uncalibrated score, optional calibration with document-grouped cross-validation (labelled pilot) | `answer_type` |
| Document processing | CER, WER, table structure accuracy, extraction-failure detection | manually checked references |
| Performance | per-stage and total latency, uncached generation time, OCR and parse time per document, tokens; cost not applicable (local model) | — |

The ablations (`run_eval.py variants`) are:

| # | Ablation | Variants | Extra LLM calls |
| --- | --- | --- | --- |
| 1 | Basic RAG vs complete TrustQA | `basic_rag` (dense top-5, plain prompt, same LLM and settings, no verification) vs `trustqa_full` | 1 per question |
| 2 | Basic vs layout-aware parsing | `parsing_basic` (PyMuPDF workspace) | re-ingest + 1 per question |
| 3 | Dense vs BM25 vs hybrid | `retrieval_dense`, `retrieval_bm25` | none with `--until retrieval` |
| 4 | Reranking vs none | `retrieval_no_rerank` | none with `--until retrieval` |
| 5 | Flattened vs structured tables | `tables_flattened` (tables linearised to text) | re-index + 1 per question |
| 6 | No verification vs NLI | `no_verification` vs `verify_nli_only` | none (derived / replay) |
| 7 | NLI vs NLI + numbers | `verify_nli_only` vs `trustqa_full` | none (replay) |
| 8 | Generated vs validated citations | `citations_unvalidated` | none (derived) |
| 9 | No abstention vs evidence-based | `no_abstention` | none (derived) |
| 10 | Clean vs degraded OCR | `ocr_degraded` (rasterised, blurred, noisy copies) | re-ingest + 1 per question |
| 11 | Consistent vs conflicting documents | `corpus_consistent` (conflicting documents removed) | 1 per question |

Two further variants carry over from earlier phases: `quality_aware_off`
(Known issue 30) and `index_section_path` (D-25).

**5. Claim judgements (optional).** Export the claims, label them, add the file
to `claim_judgements` in `dataset.yaml`, and run `evaluate` again:

```powershell
.venv\Scripts\python.exe scripts\run_eval.py export-claims --run-id pilot1 --out data\eval\gold\claim_judgements.jsonl
```

## Demonstrations (Phase 8)

```powershell
.venv\Scripts\python.exe scripts\run_demo.py --list
.venv\Scripts\python.exe scripts\run_demo.py table --pdf data\eval\documents\report.pdf --question "What was ...?" --check   # inputs only
.venv\Scripts\python.exe scripts\run_demo.py table --pdf data\eval\documents\report.pdf --question "What was ...?"
.venv\Scripts\python.exe scripts\run_demo.py conflicting --synthetic %TEMP%\trustqa_demo    # SYNTHETIC PDFs: mechanics only
```

There are six demonstrations: `digital`, `scanned`, `table`, `multi_document`,
`insufficient` and `conflicting`. Each one processes its PDFs in its own folder
(`data/eval/demos/<name>/`), answers with the real models, and saves
`demo_<name>.json`. It then reports whether the outcome it is meant to show
happened, and exits with 2 if it did not.

**All six need your real documents** for the final demonstration. The synthetic
PDFs only show that the scripts run.

## Dependencies

Runtime and development packages are pinned in `requirements.txt`, and loose
floors are in `pyproject.toml`. Installed and verified versions on the target
laptop are listed in `PROJECT_STATE.md` §6. Phase 8 added **no** package: metrics
and calibration use plain Python and numpy, the degraded-OCR copies use PyMuPDF,
Pillow and numpy, and the dataset manifest uses PyYAML.

## Reproducibility notes

- **LLM.** One fixed local model (D-01), identified by its digest, with
  temperature 0 and seed 42. Every raw response is cached under
  `data/llm_cache/` (D-29). Temperature 0 is not fully deterministic in Ollama,
  so the cache, not the seed, is what makes a re-run reproduce the outputs.
- **Runs.** Each run records the git commit and dirty files, package versions,
  Tesseract, the full configuration per variant (frozen after first use), the
  workspace fingerprints and index build ids. It also records the observed model
  revisions and digests, the gold file's SHA-256 and every invocation's command
  line.
- **Workspaces.** These are keyed by a fingerprint of the corpus (SHA-256 per
  PDF) and the ingestion, chunking and index settings. Code changes do **not**
  change the fingerprint; use a new `--workspace-root` after changing pipeline
  code.
- **Statistics.** Bootstrap intervals and calibration folds use seed 42.
  Degraded PDFs are deterministic for their seed.

## Known limitations

- **Pilot-scale results.** The evaluation run `eval2` (50 questions, 5 PDFs) and
  the six demonstrations were run with the real models; see `PROJECT_STATE.md`
  §7.11 and [demos.md](demos.md). Ablations 2, 5, 10 and 11 were not run.
- **Uncalibrated scores.** Scores and thresholds are uncalibrated
  (`uncalibrated-heuristic-v1`). `FinalAnswer.confidence` stays empty. The
  optional cross-validated calibration on about 50 questions is a labelled pilot
  estimate.
- **Small sample.** With 50 questions, confidence intervals are wide.
- **Retrieval relevance is page level.** Region correctness needs gold bounding
  boxes.
- **No CER/WER without references.** CER/WER, table structure accuracy and
  extraction-failure detection need manually checked references. Docling's
  built-in OCR time cannot be separated from its parse time.
- **Heavy runs.** The laptop takes about 1.5–2 min per question, RAM is tight
  (Known issue 22), and paging can multiply any stage.
- **Earlier known issues still apply.** Docling header misses (11), keyword-based
  conflict explanations (40), binding heuristics (32); see `PROJECT_STATE.md` §9.

## Configuration

All settings live in [`configs/default.yaml`](../configs/default.yaml) and are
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

API, UI and evaluation tests (Phases 7–8) use fake models and a mocked or
scripted LLM, so they load nothing. The evaluation tests use SYNTHETIC documents
and gold labels from `tests/eval_builders.py`. The real-model end-to-end API test is opt-in:

```powershell
$env:TRUSTQA_RUN_E2E_TESTS = "1"; .venv\Scripts\python.exe -m pytest tests\integration\test_api_live.py -s
```

## Data contract (summary)

The contract lives in `src/trustqa/schemas/schema.py` (Pydantic v2, `schema_version`
`"1.1"`; `1.0` records are still readable):

- **Pages:** numbered from 1.
- **Bounding boxes:** `[x0, y0, x1, y1]` in PDF points (1/72 inch), measured from the top-left of the displayed page.
- **IDs:** derived from content and nested by level, for example `DOC_<16 hex>_P12_C3`.

All records persist as JSONL via `trustqa.io.jsonl`. See `PROJECT_STATE.md` for the full contract.
