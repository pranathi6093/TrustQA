# TrustQA V1 — PROJECT_STATE

The repository, not chat history, is the source of truth. Update this file at the end of every phase.

| Field | Value |
| --- | --- |
| Current phase | **Phase 3 — Normalization, quality propagation and chunking: implemented, verified on the target laptop (2026-11-04), awaiting review** |
| Last updated | 2026-11-04 |
| Schema version | `1.1` (additive; 1.0 records still readable) |
| Authoritative spec | TrustQA V1 Final Architecture & Implementation Specification (frozen) + master plan Part 0 register and Part V additions |

## 1. Phase tracker

| # | Phase | Status |
| --- | --- | --- |
| 1 | Foundation and shared schema | Implemented; delivered as `trustqa_phase1.zip` |
| 2 | PDF ingestion and extraction | Implemented; delivered as `trustqa_phase2.zip` (real Docling conversion still unverified) |
| 3 | Normalization, quality and chunking | Implemented; sandbox 379 passed, 1 skipped; **laptop 2026-11-04: full suite 380 passed, 0 skipped, incl. real Docling** (§7.1); awaiting review |
| 4 | Embeddings and hybrid retrieval (+ index lifecycle) | Not started |
| 5 | Grounded answer generation | Not started (blocked on D-01) |
| 6 | Independent verification engine | Not started |
| 7 | FastAPI and Streamlit interface | Not started |
| 8 | Evaluation and final integration | Not started |

## 2. Repository tree (after Phase 3)

```
.env.example                 .gitignore              README.md            PROJECT_STATE.md
pyproject.toml               requirements.txt        requirements-lock.proposed.txt
configs/default.yaml         (Phase 2 adds: ingestion.*, ocr.psm/min_word_confidence/low_page_confidence)
data/{uploads,extracted,indexes,logs,eval}/.gitkeep
scripts/
  check_environment.py       packages, Tesseract, config, HF reachability
  process_pdf.py             Phase 2 sample processing script (--demo, --parser, --json, --force)
  chunk_documents.py         Phase 3: chunk processed documents (all or by doc_id, --json)
src/trustqa/
  __init__.py  config.py  environment.py  exceptions.py  ids.py  logging_utils.py
  io/{__init__,jsonl}.py
  schemas/{__init__,schema,consistency}.py         (schema 1.1 since Phase 3)
  ingestion/                                        PHASE 2
    __init__.py              package docstring (entry points)
    types.py                 engine-neutral drafts: Word, DraftElement, RawCell, RawTable, PageNative, ClassificationResult
    warnings.py              warning-code catalogue + make_warning
    validation.py            validate_pdf, open_pdf
    registry.py              DocumentRegistry (hash IDs, duplicates, status, upload copy)
    pymupdf_extractor.py     read_page_native; baseline extract_blocks / extract_tables
    classifier.py            compute_signals, classify_page
    coordinates.py           rotation / origin / pixel conversions, bbox normalization, area utils
    docling_parser.py        build_pipeline_options, DoclingParser, map_docling_document
    ocr.py                   TesseractOCR (full page or regions)
    numbers.py               parse_number, resolve_column_locale, is_ocr_suspect_token
    tables.py                normalize_table, merge_multipage, render_markdown
    quality.py               assess_page, assess_document, text_recall
    pipeline.py              IngestionPipeline, ProcessingResult, process_pdf
  chunking/                                         PHASE 3
    tokenization.py          HFTokenCounter (real tokenizer), ApproxTokenCounter (labelled estimate), get_token_counter
    normalize.py             normalize_text, find_exclusions (furniture, repeated boilerplate, empty)
    segmentation.py          sentence_spans, windows (token budget + overlap, exact offsets)
    chunker.py               order_items, QualityContext, units, sections, parent/child, table row groups, records
    traceability.py          verify_chunks, TraceabilityError
    pipeline.py              create_chunks (spec §10), chunk_document, chunk_all, load_chunks
  retrieval/ generation/ verification/ api/ ui/ evaluation/   package boundaries only
tests/
  conftest.py  factories.py  pdf_factory.py  docling_builders.py  chunk_builders.py  fixtures/.gitkeep
  unit/test_{schema_valid,schema_invalid,jsonl,config,ids,consistency,logging_and_errors,environment}.py
  unit/ingestion/test_{coordinates,validation,registry,classifier,numbers,tables,pymupdf_extractor,ocr,docling_adapter}.py
  unit/chunking/test_{normalize,tokenization,segmentation,chunker}.py
  integration/test_{contract_chain,ingestion_pipeline,process_pdf_script,chunking_pipeline}.py
```

## 3. Implemented functionality

### Phase 1

- **Shared data contract** (`schemas/schema.py`) — 10 top-level record types plus nested models. All models use Pydantic v2 with `extra="forbid"` and `validate_assignment=True`, a schema-version stamp, and a `record_type` discriminator.
- **Cross-record consistency checks** (`schemas/consistency.py`):
  - the page exists for each record;
  - the page is within `page_count`;
  - document identity matches the registry;
  - bboxes fall within page bounds (1 pt tolerance);
  - IDs are unique.
- **JSONL I/O** (`io/jsonl.py`):
  - Every record is re-validated before write.
  - Full writes are atomic; appends fsync.
  - The version and record type are checked on read.
  - Malformed lines either raise (with the line number) or are collected and logged, never dropped silently.
  - Duplicate IDs are detected.
- **Configuration** (`config.py` + `configs/default.yaml`):
  - The agreed retrieval and chunking defaults are set.
  - Layering order is default YAML → override YAML → overrides dict → `TRUSTQA__…` env vars.
  - Cross-field validation is enforced.
  - Unknown keys are rejected.
  - Secrets are read from the environment only.
- **Logging**: console plus rotating file, plain or JSON-lines output, redaction of secret env values, and a `stage_timer` for per-stage latency.
- **Exceptions**: a stable `code` plus `details` for every failure class the spec names: config, dependency, schema/provenance, JSONL, PDF validation (encrypted/empty/corrupted), resource limits, extraction/OCR, timeouts, index/stale evidence, model load, LLM output and verification.
- **Environment diagnostics**:
  - installed package versions;
  - the Tesseract executable and its languages;
  - Hugging Face reachability;
  - a clear error when Tesseract is missing.

### Phase 2 — PDF ingestion and extraction

- **Validation** (`validation.py`): missing files, non-PDFs (no `%PDF-` header), 0-byte files, zero-page PDFs, corrupted files (open or per-page load failure), password-protected files, and the upload-size and page-count limits each raise a typed error. Owner-password-only encryption is readable and gets a `PDF_OWNER_PASSWORD` warning. Structural repair on load gets a `PDF_REPAIRED` warning. Pages are never silently dropped.
- **Registration** (`registry.py`): streamed SHA-256 hash, `doc_id = DOC_<16 hex>`, duplicate detection by full hash regardless of filename, sequential `DOC_###` display label, canonical copy at `uploads_dir/<doc_id>.pdf`, and an atomic JSONL registry with status updates (REGISTERED → PROCESSING → PROCESSED / PROCESSED_WITH_WARNINGS / FAILED).
- **Page classification** (`classifier.py`): eight independent signals feed documented, ordered rules.
  - The signals are: character and word counts, printable ratio, replacement and private-use character ratio, a script-agnostic garbage-token ratio, image coverage (union area), text-area coverage, the invisible render-mode-3 layer, and rendered ink.
  - The rules decide the page type, the OCR scope (`none`, `full_page` or `regions`) and whether to discard a broken text layer.
  - Text length alone and non-ASCII ratio alone never decide.
- **PyMuPDF** (`pymupdf_extractor.py`): native text, words, image regions, invisible-text counts and ink ratio for every page, plus the basic-extraction baseline: blocks, font-size heading heuristic, and ruling-line tables with cell text re-read from words.
- **Docling** (`docling_parser.py`): pipeline options built against the installed API, with Tesseract pinned as the OCR engine, a `document_timeout`, a configurable accelerator, and support for an offline `artifacts_path`. The converter is created lazily. The mapper turns a `DoclingDocument` into drafts:
  - titles and section headers become headings with levels;
  - paragraphs, list items, captions, footnotes, formulas, and page headers and footers (FURNITURE layer) are kept;
  - table captions and footnotes are stored on the table rather than duplicated;
  - spanning cells and column-header flags are preserved;
  - OCR is attributed per item and per table (D-06);
  - a self-check withholds boxes that do not align with the native text.
- **Tesseract OCR** (`ocr.py`): renders the displayed page at `render_dpi` and OCRs either the full page or only the text-free image regions. Pixel boxes are converted to points. Word confidences are averaged per paragraph (raw score scaled to [0, 1], not calibrated). Numeric tokens with low confidence or digit/letter confusion are flagged, never altered. Timeouts and a missing Tesseract executable become explicit warnings.
- **Tables** (`tables.py`, `numbers.py`):
  - Raw text is kept verbatim. Merged cells keep their anchor text, with spans recorded and covered slots set to `None`.
  - Multi-level headers are flattened with " / ".
  - Units come only from explicit header or cell text. A unit stated in the caption is reported but never pushed into columns.
  - Number parsing is deterministic: accounting negatives, footnote markers, %, currency and space-separated thousands are handled. OCR-suspect values (`1O5`) and locale-ambiguous values (`1,234`) stay unparsed unless an unambiguous cell in the same column decides the locale.
  - Output is Markdown plus a structured `TableData`.
  - Multipage merging is conservative: it requires the same column count and either an identical repeated header or a bottom-of-page to top-of-next-page continuation.
- **Quality** (`quality.py`): `NO_TEXT_EXTRACTED`, `PARSER_TEXT_MISMATCH` (Docling recovering less than 60% of native tokens on DIGITAL pages) and `BLANK_DOCUMENT`, alongside the warnings raised by the stages themselves (catalogue in `ingestion/warnings.py`).
- **Pipeline** (`pipeline.py`):
  - **Stages:** validate → register → classify every page → Docling (or the baseline, or an explicitly warned fallback) → OCR only where needed and not already done → multipage merge → normalize → quality.
  - **Record building:** contract records are built with page-scoped IDs, document-wide reading order, and section paths tracked from headings.
  - **Ordering:** tables are placed by vertical position on the page, and OCR elements are inserted by position.
  - **Checks and output:** cross-record consistency checks run before JSONL is persisted.
  - **Duplicates and re-runs:** duplicate uploads return the stored records, and `force=True` re-processes (output is deterministic).
  - **Batches:** `process_many` runs sequentially and returns each failure in place.
- **Sample script** (`scripts/process_pdf.py`): human or JSON summaries per document and page; `--demo DIR` generates and processes one PDF per category; exit code 1 if any file failed.

### Phase 3 — Normalization, quality propagation and chunking

- **Persistence integration** (`chunking/pipeline.py`): `chunk_document(doc_id)` reads the Phase 2 JSONL outputs with strict validation (both 1.0 and 1.1 records), then writes `chunks.jsonl` and `chunks_manifest.json` atomically. The manifest records the chunker version, schema version, tokenizer id and whether counts are exact, the chunking config, the SHA-256 of each input file, counts, and every exclusion with its reason. `create_chunks(...)` is the I/O-free spec §10 contract, and `chunk_all` reports per-document failures in place.
- **Normalization** (`normalize.py`):
  - NFC, never NFKC, so `x²` and `½` are preserved.
  - Ligatures are expanded explicitly; soft hyphens, zero-width characters and control characters are removed.
  - `infor- mation` becomes `infor-mation`: the space goes, the hyphen stays, because compounds can't be told apart from split words without a dictionary.
  - Whitespace is collapsed. Normalization is idempotent.
  - Source records are never modified.
- **Exclusions**, recorded and never silent:
  - `page_header` and `page_footer` elements (`exclude_furniture`);
  - identical short lines (digits masked, at most 120 characters) that repeat on at least 50% of pages in documents of 3 or more pages (`drop_repeated_boilerplate`; the PyMuPDF path has no furniture labels);
  - elements that are empty after normalization.
- **Quality propagation:** element and table warnings are copied unchanged into chunk provenance. Page warnings of severity warning or error are added on the matching page, and document warnings are added with `page_num=None`. Info-level page warnings are not propagated. OCR method, OCR confidence, engine version and bbox travel with every text span.
- **Section-aware chunking** (`chunker.py`):
  - **Order:** document order is reconstructed with the same table-placement rule ingestion used, and is tested against `PageRecord.text_representation`.
  - **Sections:** a section is a run of units sharing a `section_path`, and chunks never cross a section boundary. Short sections stay short.
  - **Headings:** heading-only sections are carried into the next text of the same or a descendant section, skipping that section's tables. Headings are glued to the content that follows them, and when that content must be cut, the heading's token cost is reserved so a heading is never left alone.
- **Parent/child chunks** (D-07):
  - **Parents** are packed from whole units up to `max_chunk_tokens` (800).
  - **Long units** are cut into sentence windows with `overlap_tokens` (80) of overlap. Overlap is used only inside a cut unit; paragraph boundaries need none.
  - **Children** are the indexed units, capped at `child_max_tokens = model_max_input_tokens − reserved_query_tokens = 448`. A parent that already fits has exactly one identical child.
  - **Links:** `parent_chunk_id` and `child_chunk_ids` point both ways; `related_chunks` lists the previous and next child.
  - **Forced cuts:** a sentence longer than the budget is cut at word boundaries (`FORCED_SPLIT`, info). Anything that still exceeds the budget carries `CHUNK_EXCEEDS_MODEL_INPUT`.
- **Table-aware chunking:**
  - **Parents:** a table is always its own parent chunk, never split at parent level, with the full `TableData`.
  - **Children:** when the whole table exceeds the child budget, children are row groups. Each repeats the caption and header rows (so units stay visible), adds a `[table_id rows a-b of N]` line, and carries an exact sub-`TableData` with header cells and re-indexed body cells.
  - **Boundaries:** groups never cut a row or a vertical row span.
  - **Row ranges:** each child records its rows in `Relationships.table_row_range` (schema 1.1), and children cover all rows contiguously.
  - **Pages:** a child's provenance and `page_nums` contain only the pages its rows come from.
- **Stable chunk IDs:** `{doc_id}_P{first page}_C{ordinal}`, numbered in document order (each parent, then its children). Output is deterministic: re-chunking produces byte-identical `chunks.jsonl`.
- **Traceability gate** (`traceability.py`), run before anything is persisted:
  - provenance pages and bboxes are valid;
  - text spans tile the chunk text exactly, and each span is verbatim normalized text of its `source_element_id` on the same page;
  - table chunks match the source table (headers, units, caption, rows for the range, cell raw text at the original position);
  - parent/child links are symmetric, text children are contained in their parent, and table row ranges are contiguous;
  - every non-excluded element and every table is covered by a parent;
  - any child over budget is flagged.
- **Sample script** (`scripts/chunk_documents.py`).

## 4. Data contract (schema `1.1`)

Schema history: `1.0` (Phase 1), `1.1` (Phase 3). Phase 2 produces `DocumentRecord`, `PageRecord`, `ElementRecord` and `TableRecord`; Phase 3 produces `ChunkRecord`.

**1.1 change (additive):** `Relationships.table_row_range: Optional[(start, end)]` gives half-open BODY-row indices into the source `TableRecord`'s `TableData.rows`. It requires exactly one `table_id`, and it is rejected on records stamped `1.0`. JSONL readers accept `SUPPORTED_SCHEMA_VERSIONS = ("1.0", "1.1")`; new records are stamped `1.1`.

**Chunk conventions (Phase 3):**

- **Text chunk provenance:** one entry per piece. `source_element_id` is set, and `char_start`/`char_end` locate the piece in the chunk text; pieces are joined with `"\n\n"`.
- **Table chunk provenance:** the table's per-page entries for the pages its rows come from.
- **Table child `structured_data`:** header cells keep their indices; body cells are re-indexed from 0. The original grid row is `cell.row + table_row_range[0]` for body cells.
- **`tokenizer_id`:** names the tokenizer actually used. Values starting with `approx-` are estimates.

### 4.1 Conventions

| Convention | Rule |
| --- | --- |
| Page numbers | 1-based everywhere (`PageNum` = strict int ≥ 1) |
| Bounding boxes | `[x0, y0, x1, y1]`, `x0 ≤ x1`, `y0 ≤ y1`, finite, ≥ 0 |
| Units | PDF points (1/72 inch); never pixels |
| Origin | Top-left of the page **as displayed** (after `/Rotate`), y grows downward; matches PyMuPDF's default page space |
| Conversions (implemented Phase 2) | PyMuPDF text and image boxes are unrotated, so they are mapped with `× page.rotation_matrix`, **verified against rendered ink at 0/90/180/270°**. Docling bottom-left boxes: `y' = page_height − y`. Tesseract pixels: × `72 / render_dpi` + crop offset. Docling on rotated pages: verified on the 90° demo page only (laptop, 2026-11-04, §7.1: every native word inside Docling's converted box); still guarded by a size check and a native-text alignment self-check. |
| Missing data | `None` = not available or not applicable; never invented |
| OCR confidence | Raw engine score rescaled to [0,1], **not calibrated**. Must be `None` for non-OCR methods (enforced). |
| Table values | `rows` keep raw extracted strings; numeric parses go in `TableCell.parsed_value`; units only if present in the source |
| Hashes | Lower-case hex SHA-256 of raw file bytes |

### 4.2 Identifier scheme (generated only via `trustqa/ids.py`)

| ID | Format | Example |
| --- | --- | --- |
| doc_id | `DOC_` + first 16 hex chars of the SHA-256 (D-03, approved) | `DOC_9f2c…` |
| display_label | `DOC_###`, cosmetic only, never a key | `DOC_001` |
| page_id | `{doc_id}_P{page}` | `DOC_…_P12` |
| element / table / chunk | `{doc_id}_P{first page}_{E/T/C}{n}` | `DOC_…_P12_C3` |
| query / answer / index build | `Q_<token>` / `ANS_<token>` / `IDX_<token>` | |
| evidence | `EV_<query token>_<sha256(chunk_id)[:12]>`: deterministic per (query, chunk) | |
| claim / citation / conflict | `{answer_id}_CL{n}` / `{claim_id}_CIT{n}` / `{answer_id}_CF{n}` | |

### 4.3 Models

| Record (`record_type`) | Key fields | Enforced invariants |
| --- | --- | --- |
| `DocumentRecord` (`document`) | `document: DocumentMeta`, size, `page_count`, status, `is_encrypted`, `pdf_metadata` (untrusted), `duplicate_of`, warnings | DUPLICATE requires `duplicate_of`; a document can't duplicate itself |
| `PageRecord` (`page`) | `page_num`, `width_pt`/`height_pt`/`rotation`, `page_type` ∈ DIGITAL/SCANNED/MIXED/UNKNOWN, `classification_signals`, reasons, `extraction_methods`, `ocr_applied_by`, child IDs, warnings | `page_id` must equal `{doc_id}_P{page_num}`; `ocr_applied_by` must be an OCR method; child IDs belong to the document |
| `ElementRecord` (`element`) | single `Provenance`, `Content`, `Relationships`, `reading_order`, `heading_level` | ID encodes the page; never table content; `heading_level` only for headings |
| `TableRecord` (`table`) | `provenance: list` (one per page region), `Content` with `TableData` | `structured_data.table_id == table_id`; provenance pages == `page_nums` |
| `ChunkRecord` (`chunk`) | `chunk_level` parent/child, `provenance: list`, `Content`, `Relationships`, `token_count`, `tokenizer_id` | ID encodes the first page; relationships stay within one document; parents have no parent; children have no children; table chunks list `table_ids` |
| `EvidenceRecord` (`evidence`) | `query_id`, `chunk_id`, provenance and content copied from the chunk, `RetrievalScores` (per-stage rank and score), `index_build_id` | ID scoped to the query; at least one retriever; each rank paired with its score |
| `ClaimRecord` (`claim`) | `answer_id`, `claim_index`, `text`, `cited_evidence_ids`, `is_numerical`, `is_material` | `claim_id` format; no duplicate citations. **Status is not stored here.** |
| `CitationRecord` (`citation`) | `claim_id`, `evidence_id`, `doc_id`, `page_num`, `bbox`, `validation: CitationValidation` | `is_valid` ⇔ all existence and page checks pass ∧ not stale ∧ region not contradicting ∧ `supports_claim is True`; invalid citations must list reasons |
| `VerificationResult` (`verification`) | `status` (SUPPORTED/CONTRADICTED/INSUFFICIENT_EVIDENCE), supporting/contradicting evidence IDs, `NLIResult[]`, `NumericalCheck[]`, `citation_ids`, `quality_warnings`, `decision_trace` | SUPPORTED needs supporting evidence and no failed numeric check; CONTRADICTED needs contradicting evidence |
| `FinalAnswer` (`final_answer`) | `overall_status` (VERIFIED/PARTIALLY_SUPPORTED/INSUFFICIENT_EVIDENCE), claims, verifications, citations, evidence, `ConflictRecord[]`, warnings, `GenerationMetadata`, `confidence` + `calibration_method`, `index_build_id`, `stage_timings_s` | See the invariant list below |

`FinalAnswer` invariants:

- Every reference resolves within the answer.
- Evidence comes from this query and this index build.
- `abstained` is true exactly when the status is INSUFFICIENT_EVIDENCE, and abstention requires a reason.
- VERIFIED requires all of:
  - every material claim is SUPPORTED;
  - at least one citation exists;
  - every citation is valid;
  - there are no unresolved conflicts.
- PARTIALLY_SUPPORTED requires at least one SUPPORTED claim.
- A citation to missing evidence is allowed only if its validation flags it.
- `confidence` is rejected unless `calibration_method` is set.

Nested models:

- `DocumentMeta`, `Provenance`, `ExtractionWarning` (`code` is UPPER_SNAKE).
- `Content`, `TableData`, `TableCell` (0-based grid indices: header rows first, then body rows).
- `Relationships`, `PageSignals`, `RetrievalScores`, `CitationValidation`.
- `NLIResult`: complete softmax over the three normalized labels, sum = 1; `premise_strategy` is single, concatenated or aggregated.
- `NumericOperand` (value, verbatim `raw_text`, unit, evidence ID, page, table ID, row/col, period), `NumericalCheck`, `ConflictRecord`, `GenerationMetadata`.

Numeric fields use strict types: booleans and numeric strings are rejected, and so are NaN and infinity.

### 4.4 Documented deviations from the spec's §5.3 illustrative record

| Deviation | Reason |
| --- | --- |
| `provenance` is a **list** on table, chunk and evidence records; a single object on element records | Chunks and tables can span pages, regions and engines. A single object would drop page or method provenance (rule 5). Each entry keeps the §5.3 fields unchanged. |
| `TableData.rows` are raw **strings**, not numbers | Spec §4.4: preserve original values and never repair uncertain digits or locale formats. Numeric interpretation goes in `cells[].parsed_value`. |
| Added `record_type` discriminator | Mixed JSONL files must be decodable unambiguously |
| Added `ElementRecord` and `ConflictRecord` | Reading-order layout blocks are needed for chunking; conflicts need first-class records for display and evaluation |
| Claim status lives in `VerificationResult`, not `ClaimRecord` | Keeps Phase 5 generator output separate from Phase 6 independent verification (spec §7.6) |
| `Relationships` gains `parent_chunk_id`, `child_chunk_ids`, `source_element_ids`, `table_ids`, `section_path` | Parent/child chunking and exact links back to page, table and element evidence (spec §6.1) |

## 5. Public function signatures

```python
# trustqa.config
load_config(path: Path | None = None, overrides: Mapping | None = None,
            env: Mapping[str, str] | None = None, root: Path = REPO_ROOT,
            load_dotenv_file: bool = True) -> TrustQAConfig            # raises ConfigError
get_secret(env_var: str, env: Mapping[str, str] | None = None) -> str   # raises ConfigError
PathsConfig.resolved(root) -> PathsConfig; PathsConfig.ensure_dirs() -> None
LimitsConfig.max_upload_bytes -> int; GenerationConfig.is_configured -> bool

# trustqa.io.jsonl
write_jsonl(path, records: Iterable[RecordBase], mode: Literal["w","a"] = "w") -> int
read_jsonl(path, model: type[RecordBase] | None = None,
           on_error: Literal["raise","collect"] = "raise",
           check_unique_ids: bool = True) -> JSONLReadResult  # .records, .errors[MalformedLine], .ok
iter_jsonl(path, model=None) -> Iterator[RecordBase]           # raises MalformedRecordError

# trustqa.schemas.consistency
check_records_against_pages(records, pages, documents=None, tolerance=1.0) -> list[str]
check_unique_ids(records) -> list[str]
bbox_within_page(bbox, width_pt, height_pt, tolerance=1.0) -> bool
assert_consistent(problems: list[str]) -> None                  # raises ProvenanceError

# trustqa.ids
sha256_file(path) -> str; sha256_bytes(data) -> str
make_doc_id(file_hash) ; make_display_label(ordinal) ; make_page_id(doc_id, page_num)
make_element_id / make_table_id / make_chunk_id(doc_id, page_num, ordinal)
make_query_id(token=None) ; make_answer_id(token=None) ; make_index_build_id(token=None)
make_evidence_id(query_id, chunk_id) ; make_claim_id(answer_id, i)
make_citation_id(claim_id, i) ; make_conflict_id(answer_id, i)

# trustqa.logging_utils
setup_logging(level="INFO", log_dir=None, json_format=False, ...) -> Logger
get_logger(name) -> Logger
stage_timer(stage, logger=None, sink: MutableMapping[str,float] | None = None)  # context manager

# trustqa.environment
collect_report(tesseract_cmd=None, check_network=False) -> EnvironmentReport
check_tesseract(cmd=None) -> TesseractStatus
require_tesseract(cmd=None, languages="eng") -> TesseractStatus  # raises DependencyError
```

Phase 2 public API:

```python
# trustqa.ingestion.pipeline
process_pdf(path, config: TrustQAConfig | None = None, *, force=False, parser=None) -> ProcessingResult  # spec §10
class IngestionPipeline(config=None, registry=None, docling=None, ocr=None):
    process_pdf(path, force: bool = False, parser: "docling"|"pymupdf"|None = None) -> ProcessingResult
    process_many(paths) -> list[ProcessingResult | Exception]      # sequential
    load_processed(doc_id) -> ProcessingResult | None
    output_dir(doc_id) -> Path                                     # extracted_dir/<doc_id>/
ProcessingResult: document, pages, elements, tables, parser_used, is_duplicate, output_dir, timings_s;
                  .records(), .warning_codes()

# trustqa.ingestion.validation
validate_pdf(path, limits: LimitsConfig) -> PDFInspection   # raises PDFValidationError / EmptyPDFError /
                                                             # CorruptedPDFError / EncryptedPDFError / ResourceLimitExceeded
open_pdf(path) -> ContextManager[pymupdf.Document]

# trustqa.ingestion.registry
DocumentRegistry(registry_path, uploads_dir=None): register(inspection, copy_upload=True) -> RegistrationResult,
    update(doc_id, status, extra_warnings=None) -> DocumentRecord, get(doc_id), find_by_hash(h), all()

# trustqa.ingestion.classifier
classify_page(native: PageNative, cfg: ClassificationConfig) -> tuple[PageSignals, ClassificationResult]

# trustqa.ingestion.docling_parser
build_pipeline_options(ing, ocr, limits, models) -> PdfPipelineOptions
DoclingParser(ing, ocr, limits, models).convert(path) -> DoclingParse     # raises ExtractionError
map_docling_document(dl_doc, natives, version, ocr_enabled, usable_text_pages) -> MappedDocling

# trustqa.ingestion.ocr
TesseractOCR(cfg: OCRConfig, page_timeout_s).ocr_page(page, page_num, regions=None) -> OCRResult

# trustqa.ingestion.tables / numbers
normalize_table(raw: RawTable, table_id, cfg: TablesConfig) -> NormalizedTable   # .data, .markdown, .warnings_by_page
merge_multipage(tables, page_heights, cfg) -> list[RawTable]
parse_number(raw, locale=None) -> NumberParse ; resolve_column_locale(parses) -> "en"|"de"|None

# trustqa.ingestion.pymupdf_extractor
read_page_native(page, page_num) -> PageNative
extract_blocks(doc, page_nums, table_bboxes) -> dict[int, list[DraftElement]]
extract_tables(page, page_num) -> list[RawTable]
```

Output files per document: `extracted_dir/<doc_id>/{document,pages,elements,tables}.jsonl`; registry: `extracted_dir/registry.jsonl`.

Phase 3 public API:

```python
# trustqa.chunking.pipeline
create_chunks(document, pages, elements, tables, config=None, counter=None) -> ChunkingResult   # spec §10, no I/O;
                                                                                                # raises TraceabilityError
chunk_document(doc_id, config=None, counter=None, write=True) -> ChunkingResult  # reads extracted JSONL, writes
                                                                                  # chunks.jsonl + chunks_manifest.json
chunk_all(config=None, counter=None) -> list[ChunkingResult | Exception]
load_chunks(doc_id, config=None) -> list[ChunkRecord]
ChunkingResult: doc_id, chunks, exclusions, tokenizer_id, tokenizer_exact, warnings, output_dir, manifest;
                .parents, .children

# trustqa.chunking.tokenization
get_token_counter(cfg: ChunkingConfig, cache_dir=None) -> TokenCounter   # memoised; raises ModelLoadError if the
                                                                          # tokenizer is unavailable and approx disabled
TokenCounter protocol: .tokenizer_id, .is_exact, .count(text) -> int ;  HFTokenCounter, ApproxTokenCounter

# trustqa.chunking.normalize / segmentation / chunker / traceability
normalize_text(text) -> str ; find_exclusions(elements, page_count, cfg) -> list[Exclusion]
sentence_spans(text) -> list[(start, end)] ; windows(text, counter, budget, overlap) -> list[Window]
order_items(elements, tables) -> list[ElementRecord | TableRecord]
table_slice(data: TableData, start, end, fallback_page) -> TableData
verify_chunks(chunks, document, pages, elements, tables, excluded_ids, child_budget) -> list[str]
```

Per-document outputs: `extracted_dir/<doc_id>/chunks.jsonl` and `chunks_manifest.json`.

Remaining spec §10 functions (`build_index`, `retrieve`, `generate_answer`, `verify_answer`, `ask_trustqa`) are not implemented yet. They will consume and produce the records above.

## 6. Dependencies and models

Status legend:

- **Resolved**: pip dry-run found no conflicts.
- **Installed**: present in the sandbox venv.
- **Tested**: exercised by passing tests.

| Package | Pin | Status (sandbox, 2026-11-03) |
| --- | --- | --- |
| pydantic 2.14.2, pyyaml 6.0.3, python-dotenv 1.2.4, pytest 9.2.0 | as listed | Installed, tested |
| pymupdf | 2.1 | Installed, tested (native text, words, images, texttrace, rendering, rotation matrix, `find_tables`, encryption flags) |
| pytesseract | 0.3.13 | Installed, tested against the real Tesseract 5.3.4 executable |
| docling-core | 2.105.0 | Installed, tested (documents built in tests, iterated and mapped). **Now a declared direct dependency.** |
| pillow | 13.0.0 | Installed, tested (OCR renders). **Now a declared direct dependency** (imported by `ingestion.ocr`). |
| numpy | 2.5.4 | Installed, tested |
| docling (+ docling-slim 2.145.0, docling-parse 7.24.2, docling-ibm-models 4.0.4) | 2.145.0 | Installed. Options and the failure path are tested; **real conversion is untested** (models unavailable). |
| transformers 5.22.1 (+ tokenizers 0.23.3) | 5.22.1 | Installed; tested in Phase 3 (`AutoTokenizer.from_pretrained` on a locally built WordPiece tokenizer, offline path; the real BGE tokenizer could not be downloaded) |
| torch 2.15.0, pandas 3.1.0, onnxruntime 1.31.1, rapidocr 3.10.0 | transitive | Installed as Docling dependencies; not exercised. rapidocr is installed but deliberately never used (D-06). |
| faiss-cpu, rank-bm25, sentence-transformers, sentencepiece, fastapi, uvicorn, streamlit, httpx | see requirements.txt | Resolved only |

Install footprint: the Docling + torch install used about 6 GB of disk in the sandbox (PyPI torch on Linux includes CUDA libraries). On the target laptop (Windows, CPU-only torch `2.15.0+cpu`) the `.venv` is **1.76 GB**.

**System requirement:** Tesseract executable (sandbox: 5.3.4 with `eng` and `osd`; target laptop: **5.4.0.20240606** with `eng` and `osd`, see §6.2).

**Models:**

| Purpose | Model | Status |
| --- | --- | --- |
| Layout | `docling-project/docling-layout-heron` (from Docling's `LayoutOptions` default) | Not downloadable in the sandbox. **Laptop: downloaded (164 MB) and exercised** by the real conversion test and the demo run (2026-11-04) |
| Tables | Docling TableFormer, `ACCURATE` mode (`docling-project/docling-models`) | Not downloadable in the sandbox. **Laptop: downloaded (342 MB) and exercised** (2026-11-04) |
| Chunking tokenizer | `BAAI/bge-small-en-v1.5` tokenizer | Unavailable in the sandbox (labelled estimate `approx-wordpiece-v1` used there). **Laptop: downloaded (0.9 MB, tokenizer files only) and used**: every demo chunk manifest has `tokenizer_exact: true` (2026-11-04) |
| Embeddings / reranker / NLI | unchanged from Phase 1 | Not yet needed (Phase 4) |
| Generator | primary LLM | Undecided (D-01) |

### 6.1 Installed-API findings (introspected, not assumed)

| Library | Finding | Consequence |
| --- | --- | --- |
| docling 2.145.0 | `PdfPipelineOptions.ocr_options` defaults to `OcrAutoOptions` (auto engine; rapidocr is installed) | TrustQA always pins `TesseractCliOcrOptions` or `TesseractOcrOptions` |
| docling | `document_timeout` exists; converter construction is lazy; `ConversionResult.confidence.pages[n].ocr_score` defaults to NaN | `limits.parse_timeout_s` is mapped to `document_timeout`; a finite `ocr_score` is stored as a supporting signal only |
| docling (sandbox) | `convert()` fails after about 1.5 s with `huggingface_hub…LocalEntryNotFoundError` | Explicit `PARSER_FALLBACK`, demonstrated end to end |
| docling-core 2.105.0 | `iterate_items()` omits the FURNITURE layer (page header and footer) by default | BODY and FURNITURE layers are passed explicitly |
| pymupdf 2.1 | `Table.extract()` corrupted text (`"1,234.5"` became `"12345\n, ."`, spaces dropped); the table bbox stopped at the text, not the border; no span information | Cell text is re-read from words inside each cell rectangle; spans are never inferred (`POSSIBLE_MERGED_CELL` info) |
| pymupdf 2.1 | `get_text()` and `get_image_info()` return unrotated coordinates on rotated pages; `Document.is_encrypted` is False for owner-only encryption | Rotation matrix applied everywhere; encryption detected from the trailer `/Encrypt` |
| docling 2.145.0 (laptop, real models) | TableFormer flagged **no** column-header cells on the `table_heavy` demo table (PyMuPDF baseline finds the header row on the same PDF) | Header row stored as body data, `NO_TABLE_HEADER` + `MISSING_UNIT` raised, unit `USD m` lost; see §9 item 11 |
| docling 2.145.0 (laptop) | Docling's Tesseract CLI orientation detection (OSD) prints `OSD failed … Too few characters` on short scanned pages, only to stderr | Conversion continues and OCR text is produced; not surfaced as a TrustQA warning; see §9 item 12 |
| huggingface_hub (Windows) | Cache symlinks unsupported without Developer Mode (`UserWarning`) | Cache works in a degraded mode that may duplicate files; see §9 item 13 |

### 6.2 Target laptop environment (verified 2026-11-04)

| Item | Value |
| --- | --- |
| OS | Windows 11 Home Single Language 10.0.26200, AMD64 |
| CPU / GPU | AMD Ryzen 7 7730U, 8 cores / 16 threads; AMD Radeon integrated graphics (no CUDA, so CPU-only) |
| RAM / disk | 14.8 GB usable RAM; about 87 GB free on C: |
| Python | 3.12.10, venv at `.venv` (3.11 lacks a wheel for the pinned `numpy==2.5.4`, which needs Python ≥ 3.12) |
| Packages | `pip install -r requirements.txt` + `pip install -e ".[dev]"`; all 21 pins installed exactly; `pip check`: no broken requirements. Indirect packages differing from the Linux lock: `pyarrow` 26.0.1 (lock 26.0.0), `soupsieve` 4.0 (lock 3.0.4); CUDA/`triton` packages absent, `colorama`/`pywin32` added |
| Tesseract | 5.4.0.20240606 (UB Mannheim build) at `C:\Program Files\Tesseract-OCR`, on the user PATH; languages `eng`, `osd` |
| Model cache | `C:\Users\depka\.cache\huggingface\hub` (`paths.model_cache_dir: null`, library default); about 506 MB added by this verification |

## 7. Tests and actual results

Command: `python -m pytest` from the repository root. Run on 2026-11-03 in the assistant sandbox:

- Linux x86_64, CPython 3.12.3, 1 CPU, about 3 GB RAM.
- Tesseract 5.3.4.
- Hugging Face Hub unreachable.

**Full suite: 312 passed, 1 skipped, 0 failed.** That breaks down as 289 passed and 1 skipped with `-m "not integration"`, plus 23 passed with `-m integration`. The skip is `test_real_docling_conversion`, skipped because the Docling layout and table models need the Hugging Face Hub. It will run on a networked machine.

| File | Tests | Covers |
| --- | --- | --- |
| Phase 1 files (schema, jsonl, config, ids, consistency, logging, environment, contract chain) | 169 | unchanged; still passing after the config additions |
| unit/ingestion/test_coordinates.py | 13 | Pure rotation equals PyMuPDF's matrix at 0/90/180/270; converted boxes enclose **rendered ink**; origin, pixel and normalization handling; union area |
| unit/ingestion/test_validation.py | 12 | Valid; empty; zero-page; non-PDF; missing; corrupted; truncated (rejected or flagged as repaired); password-protected; owner-only; size and page limits |
| unit/ingestion/test_registry.py | 4 | Hash-derived ID; duplicate under a new filename; same ID in a fresh registry; persistence and status |
| unit/ingestion/test_classifier.py | 16 | Digital, scanned, mixed, blank, vector-only, garbage layer, replacement chars despite high text volume, embedded OCR layer (used or re-OCR'd), Chinese/Hindi/Greek and math notation not garbage, short clean text |
| unit/ingestion/test_numbers.py | 36 | Unambiguous formats; **OCR-corrupted numbers** (`1O5`, `l2`, `4S`, `1,O00`, `2O2S`, `\|00`) never corrected; ambiguous locales not guessed; placeholders; column locale resolution |
| unit/ingestion/test_tables.py | 20 | **Merged cells**, **multi-level headers**, **missing units**, caption unit not applied, cell units, OCR-suspect cell, locale resolution, irregular, out-of-bounds and empty tables, no header, Markdown escaping, **multipage**: repeated header, positional, non-merge cases, disabled, 3-page chain |
| unit/ingestion/test_pymupdf_extractor.py | 7 | Native signals; scanned image box; invisible layer; rotated dimensions; baseline headings and levels; exact cell text (regression for the `extract()` corruption); no table text duplicated as prose |
| unit/ingestion/test_ocr.py | 6 | **Real Tesseract**: full page text, confidence and point coordinates; region-only OCR; degraded scan flagged; missing Tesseract; timeout; suspect and uncertain numbers kept verbatim |
| unit/ingestion/test_docling_adapter.py | 9 (1 skipped) | Tesseract pinned (never auto), timeout, engine and language options; layout roles, bottom-left to top-left conversion, furniture; table spans and headers with caption not duplicated; OCR attribution on/off; misaligned boxes withheld; unrotated-size mapping; unmappable size |
| integration/test_ingestion_pipeline.py | 19 | Digital, scanned, mixed, table-heavy, multipage table, garbage layer, embedded layer, rotated, blank, duplicate and force, encrypted (not registered), `process_many`, `process_pdf`; **Docling path with real docling-core documents**: per-page fallback, **no double OCR** (Tesseract call count = 0), Tesseract when Docling OCR is empty, region-only Tesseract on mixed pages, explicit fallback, `FAILED` status without fallback. Every test re-validates, re-reads JSONL and runs cross-record checks. |
| integration/test_process_pdf_script.py | 2 | Sample script as a real subprocess: JSON output, exit code 1 when one of two files fails, human-readable output |

Failures found and fixed during Phase 2:

1. **Code bug:** CJK text has no spaces, so a whole sentence looked like one over-long "garbage token" and the page would have been needlessly OCR'd. Fixed: the over-long-token rule now applies to ASCII runs only.
2. **Test expectation (four cases):** float32 PyMuPDF rectangles needed a 1e-3 tolerance; `"$1,200"` is genuinely ambiguous (moved to the ambiguous cases); an inserted image keeps its aspect ratio (1 pt tolerance); a table without `structured_data` is rejected with a more specific message than the test expected.

**Sample script run** (`python scripts/process_pdf.py --demo DIR`, default Docling configuration, sandbox): exit 0. Seven documents were processed and each fell back explicitly with a `PARSER_FALLBACK` warning naming `LocalEntryNotFoundError`. Results:

- **scanned:** OCR mean confidence 0.9581.
- **mixed:** native text plus Tesseract on the image region.
- **table_heavy:** units `[None, "USD m", None]`.
- **multipage_table:** pages [1, 2], 28 × 2, units `[None, "EUR"]`.
- **rotated:** rotation 90.
- **garbage_layer:** `GARBAGE_TEXT_LAYER`, with the page OCR'd instead.

**File provenance note:** `scripts/process_pdf.py`, `tests/integration/test_process_pdf_script.py` and the `ingestion/__init__.py` docstring were found in the sandbox at the start of this turn without a visible authoring step in the conversation. They were reviewed line by line (no network, `eval` or unexpected process calls; the only subprocess runs the sample script) and accepted.

Phase 3 results (2026-11-03, same sandbox). **Full suite: 379 passed, 1 skipped, 0 failed.** That breaks down as 344 passed and 1 skipped with `-m "not integration"`, plus 35 passed with `-m integration`. The skip is unchanged: the real Docling conversion.

| File | Tests | Covers |
| --- | --- | --- |
| unit/chunking/test_normalize.py | 17 | NFC, ligatures, soft hyphen, hyphen-space join (hyphen kept), no NFKC (`x²`, `½`), control chars, idempotence; furniture exclusion on/off; repeated boilerplate (`Page # of 4`); boilerplate rule skipped below 3 pages; empty-after-normalization |
| unit/chunking/test_tokenization.py | 9 | **Real HF path offline** with a locally built WordPiece tokenizer (exact count 7, `model_max_length` 512); labelled fallback; failure memoised; fallback disabled raises `ModelLoadError`; estimator determinism |
| unit/chunking/test_segmentation.py | 8 | Sentence ends vs abbreviations (`Fig.`, `e.g.`, `Dr.`), decimals, initials, CJK; windows within budget, bounded overlap, no gaps, always advancing; forced word-boundary cuts |
| unit/chunking/test_chunker.py | 21 | **Long paragraphs** (about 2,700 tokens split into parents of at most 800 and children of at most 448, with overlap present; heading kept with the first window); whole paragraphs never cut; **short sections** not merged; heading carry into a descendant and over a table; trailing heading; **missing headings** (empty section path, cross-page text chunk); **large tables** (200 rows: row groups with header, units and caption in each, contiguous ranges, exact rows, OCR-suspect cell preserved); vertical span never split; small table gets one identical child; oversized row flagged; **multipage table** provenance per child; **empty extraction** and furniture-only; quality propagation (element, page and document warnings; info not propagated; OCR confidence and method kept); full attribution; deterministic stable IDs and links; verifier catches altered text, dropped content and altered table rows; `create_chunks` raises when traceability fails |
| integration/test_chunking_pipeline.py | 12 | PDF to chunks: **every digital chunk span occurs literally in its PDF page's text**; manifest (config 300/800/80, child budget 448, approximate tokenizer flagged, input hashes); byte-identical re-chunk; scanned OCR provenance in chunks; `GARBAGE_TEXT_LAYER` propagation; table PDF; **3-page, 4-column table PDF** (pages [1, 2, 3], contiguous child ranges, at most 448 tokens); blank PDF gives an empty `chunks.jsonl`; `order_items` reproduces ingestion page order; schema-1.0 extraction records still chunk; `chunk_all` failure in place; chunk script as a subprocess |

Failures found and fixed during Phase 3:

1. **Code (chunker):** a heading followed by a table became a lone 4-token chunk, found in the smoke run. Fixed by carrying headings over the section's tables into the following text.
2. **Code (chunker):** a heading before a *long* paragraph was still left alone, because the first window already filled the budget. Found by `test_long_paragraph_…`. Fixed by gluing headings to the following content and reserving their token cost when windowing, at both levels.
3. **Code (segmentation):** an overlap that left no room for the next sentence could produce windows holding only the overlap. Fixed in review, before any test failure, by requiring room for the next unit, which guarantees progress.
4. **Test expectation:** the estimator counts "research" as 2 tokens per its documented rule; the test assumed 1.

**Script run** (`process_pdf.py --demo --parser pymupdf`, then `chunk_documents.py`): both exited 0, and all 8 documents were chunked with the estimate tokenizer flagged. Results:

- The 3-page table gave 1 table parent of **990 tokens** (tables are never split at parent level, see Known issues) and 3 row-group children of at most **443** tokens.
- All other documents gave 1–2 parents with one child each, at 41–185 tokens.

### 7.1 Target laptop verification (2026-11-04)

Environment as in §6.2: Windows 11, CPython 3.12.10, Tesseract 5.4.0, CPU only, network access allowed, no HF offline variables set. All commands use `.venv\Scripts\python.exe` from the repository root.

| Command | Result |
| --- | --- |
| `pytest -m "not integration"` with `HF_HUB_OFFLINE=1` (2026-11-03, before Tesseract was installed) | 338 passed, 7 skipped, 35 deselected (6 skips: Tesseract missing; 1: offline) |
| same, after installing Tesseract (2026-11-03) | **344 passed, 1 skipped, 35 deselected** (skip: offline Docling test) |
| `scripts/check_environment.py --network` | exit 0; config ok; Tesseract 5.4.0 with `eng`, `osd`; HF Hub reachable; all 21 packages at their pinned versions |
| `pytest` (full suite, network) | **380 passed, 0 failed, 0 skipped** in 150.9 s; 5 warnings (Docling deprecations, HF symlink notices) |
| `scripts/process_pdf.py --demo DIR` (default Docling parser, `TRUSTQA__PATHS__*` set to a temp folder outside the repo) | exit 0 in 82.8 s; 7 documents, all `parser_used = docling` |
| `scripts/chunk_documents.py --json` (same paths) | exit 0 in 18.8 s (includes the one-off tokenizer download); 7 documents chunked |

**`test_real_docling_conversion` passed** (63.4 s including the first model download). It is the first real Docling conversion in the project.

Test-file change made before this run: `tests/unit/ingestion/test_docling_adapter.py` now skips the real-conversion test when Tesseract is missing or `HF_HUB_OFFLINE` is set (previously it ran and failed when the Hub was reachable but Tesseract was absent).

**Demo run, per document** (real Docling, Tesseract pinned):

| PDF | Status | Page types | OCR | Warnings |
| --- | --- | --- | --- | --- |
| digital | PROCESSED | p1, p2 DIGITAL | none | none |
| scanned | PROCESSED | p1 SCANNED | `docling_ocr` (confidence `None`, D-11) | none |
| mixed | PROCESSED | p1 MIXED | `docling` + `docling_ocr` | none |
| table_heavy | PROCESSED_WITH_WARNINGS | p1 DIGITAL | none | table: `NO_TABLE_HEADER`, `MISSING_UNIT`, `IRREGULAR_ROW_LENGTH`, `OCR_SUSPECT_NUMBER` (the planted `1O5`, kept verbatim) |
| multipage_table | PROCESSED | p1, p2 DIGITAL | none | `MULTIPAGE_TABLE_MERGED`, `REPEATED_HEADER_REMOVED`; table pages [1, 2], 28 × 2, headers `Item`, `Amount (EUR)`, units `[None, "EUR"]` |
| rotated | PROCESSED | p1 DIGITAL, rotation 90 | none | none |
| garbage_layer | PROCESSED_WITH_WARNINGS | p1 SCANNED | `tesseract_ocr` (mean confidence 0.9583) | `GARBAGE_TEXT_LAYER`: Docling output discarded, page OCR'd once (D-06) |

- **No `PARSER_FALLBACK` and no `COORDINATE_SYSTEM_MISMATCH`** on any document. Every element has a bbox, and all bboxes lie within their page.
- **Docling on a rotated page:** on the 90° demo page, independently checked against PyMuPDF native words mapped with `page.rotation_matrix`, every native word lies inside Docling's converted box (paragraph 23/23, heading 2/2). This is one synthetic case, not a general proof.
- **table_heavy:** the same PDF through the PyMuPDF baseline gives headers `Region`, `Revenue (USD m)`, `Staff` and units `[None, "USD m", None]`. Docling detected the 4 × 3 grid but flagged no header cells, so the header row stayed as body data (§9 item 11).
- **Docling parse time (CPU):** 39.4 s for the first document (includes model loading), then 2.4–12.0 s per document (1–2 pages each).

**Chunking with the real tokenizer:** all 7 manifests have `tokenizer_exact: true` and `tokenizer_id = BAAI/bge-small-en-v1.5`. Each document gave 1–2 parents and 1–2 children. The **largest child is 186 tokens** (budget 448) and the largest parent is 186 tokens. No `CHUNK_EXCEEDS_MODEL_INPUT` or `FORCED_SPLIT` flags. The demo documents are small, so the 448 budget and row-group splitting were not stressed by real-tokenizer data in this run (they are covered by the test suite).

**After the D-05 config change and the new table-header guard test (2026-11-04):**

| Command | Result |
| --- | --- |
| `pytest -m "not integration"` with `HF_HUB_OFFLINE=1` | **344 passed, 2 skipped, 35 deselected** (both skips: the two real-Docling tests, offline) |
| `pytest tests/unit/ingestion/test_docling_adapter.py -k real_docling` (network) | **2 passed**: `test_real_docling_conversion`, `test_real_docling_table_header_never_silently_lost` |

The full suite was not re-run after these changes; the integration tests last passed in the 380-test run above. `tests/unit/test_config.py` now expects the new default `models.device == "cpu"`.

**Downloads** (all to `C:\Users\depka\.cache\huggingface\hub`; total about 506 MB): `docling-project/docling-layout-heron` 164 MB, `docling-project/docling-models` 342 MB, `BAAI/bge-small-en-v1.5` 0.9 MB (tokenizer files only; the embedding weights are not downloaded yet).

## 8. Decision register

| ID | Decision | Status |
| --- | --- | --- |
| D-01 | Primary LLM provider and exact model ID | **OPEN**: still undecided (2026-11-04); required before Phase 5 |
| D-02 | Coordinate convention | **Verified for PyMuPDF and Tesseract**, including rotation against rendered ink. **Docling on rotated pages: verified on the 90° demo page only** (laptop, 2026-11-04, §7.1); other rotations and real-world PDFs are untested, so the size check and alignment self-check stay in place. |
| D-03 | `doc_id` = `DOC_` + 16 hex chars of the SHA-256 | **APPROVED (2026-11-04).** `doc_id` = `DOC_` + the first 16 hex characters of the file's SHA-256. `DOC_###` is a display label only, never a key. |
| D-04 | NLI model `cross-encoder/nli-deberta-v3-large` | Candidate; unverified |
| D-05 | Resource limits | **APPROVED and applied to `configs/default.yaml` (2026-11-04).** Target machine: Windows 11, CPU only (Ryzen 7 7730U, 8 cores / 16 threads, no CUDA), 14.8 GB usable RAM, about 87 GB free disk (measured 2026-11-04). Changes: `limits.parse_timeout_s` 900 → 1800 and `limits.max_pages_per_pdf` 300 → 200 (measured Docling CPU time was about 2–6 s per synthetic page, so a 300-page PDF could exceed 900 s); `models.device` `auto` → `cpu` (explicit, no GPU); `ingestion.docling.num_threads` 4 → 6 (8 physical cores, leaving headroom). Unchanged: `max_upload_mb` 50, `ocr_page_timeout_s` 120, `max_concurrent_jobs` 1, `max_loaded_models` 1 and `model_load_timeout_s` 600, to be revisited once embedder, reranker and NLI memory is measured in Phases 4 and 6. Peak memory has not been measured yet. |
| D-06 | Docling OCR vs Tesseract | **RESOLVED.** Docling OCRs with pinned Tesseract. An item or table is `docling_ocr` when it has no native-text support under its box and lies on a bitmap or a page with no text layer. TrustQA's Tesseract runs only on pages or regions that need OCR and got no Docling OCR output. Broken text layers are discarded together with Docling's output for that page, and the page is OCR'd once. Proven by a call-count test. |
| D-07 | 512-token model limit vs 800-token chunks | **APPROVED (2026-11-04): parent chunks 300/800/80; child chunks capped at 448 (512 − 64).** `min/max/overlap` = 300/800/80 are unchanged and govern **parent** chunks (generation context). **Child** chunks, the units that get embedded, reranked and NLI-checked, are capped at `model_max_input_tokens (512) − reserved_query_tokens (64) = 448`, so query or claim plus chunk fit a 512-token cross-encoder and nothing is silently truncated. 512 comes from the model cards and is to be verified against `tokenizer.model_max_length` in Phase 4. |
| D-08 | Page classes, ablation groups, benchmark categories | Adopted |
| D-09 | `rrf_k = 60` | Initial value |
| D-10 | Docling failure handling | `ingestion.fallback_to_pymupdf: true` (default) gives an explicit `PARSER_FALLBACK` warning and `PROCESSED_WITH_WARNINGS`. With `false`, the error is raised and the document is marked `FAILED`. A page with native text but no Docling output falls back per page with `DOCLING_PAGE_EMPTY`. |
| D-11 | `ocr_confidence` for `docling_ocr` items | `None`. The DoclingDocument carries no per-item OCR confidence, so none is invented; Docling's page `ocr_score` is stored in `PageSignals.extra`. |
| D-12 | PyMuPDF baseline scope | Used only for the parsing ablation and as a warned fallback. Headings use a documented font-size heuristic; tables are ruling-line only and never infer spans. |
| D-13 | Unit handling | Units only from explicit header or cell text. A caption unit is reported (`TABLE_LEVEL_UNIT_IN_CAPTION`), not applied. A `-` cell is treated as a placeholder, not zero. |
| D-14 | Schema 1.1 | Additive `Relationships.table_row_range`; 1.0 records remain valid and readable |
| D-15 | Tokenizer unavailable | Real tokenizer from the local cache first, then one download attempt, outcome memoised. Otherwise the deterministic estimate `approx-wordpiece-v1`, labelled in every chunk's `tokenizer_id`, plus an `APPROXIMATE_TOKEN_COUNTS` warning in the result and manifest. It is uncalibrated and errs towards over-counting. Can be disabled (`allow_approximate_tokenizer: false`, which then raises). |
| D-16 | Normalization | NFC, explicit ligatures, invisible and control characters removed, hyphen-space join with the hyphen kept, whitespace collapsed. No NFKC. |
| D-17 | Exclusions | Furniture and repeated boilerplate are excluded from chunks by default, but always recorded in the manifest. They are never deleted from extraction records. |
| D-18 | Overlap policy | `overlap_tokens` applies only where a unit must be cut (sentence windows). Cuts at paragraph or section boundaries carry no overlap. |
| D-19 | Tables | Each table is its own parent (whole, unsplit, even above 800 tokens) with children as row groups that repeat caption and headers, respect row spans, and record `table_row_range`. A table also ends the current text chunk. |
| D-20 | Short sections and headings | Section boundaries are never crossed to reach the 300-token minimum. Heading-only sections are carried into the next same-or-descendant text, so headings are never lone chunks in front of content. |

## 9. Known issues and risks

1. **Token counts were estimates in the sandbox.** Every chunk produced there has `tokenizer_id = approx-wordpiece-v1(...)`. On the laptop the real `BAAI/bge-small-en-v1.5` tokenizer is now cached and used (`tokenizer_exact: true`, §7.1). Any chunks produced with the estimate must still be regenerated before indexing (Phase 4); the manifest's `tokenizer_exact` flag makes this detectable.
2. **The 512 limit is unverified.** `model_max_input_tokens: 512` and `reserved_query_tokens: 64` are configured from the model cards, not measured. Phase 4 must read `model_max_length` from each loaded tokenizer and fail loudly if any is smaller.
3. **Table parents can exceed 800 tokens** (990 seen in the demo), because tables are never split at parent level (D-19). Generation (Phase 5) must budget parent context and may need to pass only the retrieved row-group child plus the header context for very large tables.
4. **Real Docling output is verified only on the 7 synthetic demo PDFs** (laptop, §7.1). Conversion, OCR attribution, multipage tables and rotated-page coordinates behaved as designed there. Real-world PDFs (heading levels, list structure, table spans) are still untested and may produce different section paths.
5. **OCR'd pages lack headings.** Tesseract output has no heading roles, so text from scanned pages inherits section paths only from earlier digital headings or Docling.
6. **Heading carry over tables.** The carried heading is joined to the text after the table, so the chunk text skips the table between them. Provenance spans make this explicit, and the table chunk keeps the same section path.
7. **Boilerplate is heuristic.** Detection uses exact matches with digits masked, so near-duplicates (dates, names) are not caught. False positives are limited by the 120-character and 50%-of-pages thresholds and are listed in the manifest.
8. **Chunk text is normalized.** Citations in Phase 6 must compare against normalized source text; `normalize_text` is the single shared definition.
9. **Phase 2 thresholds are still untuned**, and the PyMuPDF baseline limitations listed in Phase 2 still apply.
10. **Sandbox disk and persistence.** About 3 GB of disk is free and files are not kept between conversations, so commit after each phase. (The project now also runs on the target laptop, §6.2.)
11. **Docling may miss table header rows.** On the `table_heavy` demo table, TableFormer flagged no column-header cells, so the header row became body data, the headers were empty and the unit `USD m` was lost. TrustQA raised `NO_TABLE_HEADER` and `MISSING_UNIT` rather than guessing (D-13), so nothing is silent, but table units and header context in chunks are degraded for such tables. The PyMuPDF baseline gets this table right. **Decision (2026-11-04): no ingestion change yet; revisit with real PDFs.** Guard test `test_real_docling_table_header_never_silently_lost` (real Docling, fallback disabled) requires either the correct headers and `USD m` unit or both `NO_TABLE_HEADER` and `MISSING_UNIT` warnings, so a missed header can never be silent. **Status: OPEN.**
12. **Docling OSD failures are not surfaced.** Docling's Tesseract orientation detection fails on short scanned pages (`OSD failed … Too few characters`, stderr only; seen on the scanned and garbage-layer demos). OCR text is still produced, but a rotated *scan* might not be auto-corrected, and TrustQA records no warning for it.
13. **Hugging Face cache on Windows.** Symlinks are unsupported without Developer Mode, so `huggingface_hub` uses a degraded cache that may store duplicate files. Functionally fine; affects disk use only.
14. **Docling deprecation warnings.** Docling 2.145.0 emits `DeprecationWarning`s for `force_full_page_ocr` and `generate_table_images` from its own defaults (TrustQA sets neither). Re-check when Docling is upgraded.

## 10. Exact next steps (Phase 4, on approval)

1. **DONE (2026-11-04, results in §6.2 and §7.1).** ~~Laptop verification (outstanding since Phase 2):~~ run `pytest`, `scripts/check_environment.py --network` and `scripts/process_pdf.py --demo DIR` followed by `scripts/chunk_documents.py`. Record the real Docling results and the real-tokenizer chunk statistics here.
2. **Tokenizer gate:** before indexing, load `BAAI/bge-small-en-v1.5`. If any document's manifest has `tokenizer_exact: false` (or a different tokenizer or chunking config), re-chunk it. Verify `model_max_length ≥ model_max_input_tokens` for the embedder, reranker and NLI tokenizers.
3. `retrieval/embeddings.py`: lazy BGE-small loading (configured device, CPU fallback, model revision recorded), batched, normalized embeddings of **child** chunks only. Decide whether to prefix section paths to the indexed text (from `relationships.section_path`, never stored in chunk text) and treat that as an ablation switch.
4. `retrieval/faiss_index.py` (inner product over normalized vectors) and `retrieval/bm25_index.py` (deterministic tokenization), both keyed by `chunk_id`, persisted with an index manifest: `index_build_id`, embedding model and revision, the chunk manifests' input hashes, and the chunking config.
5. `retrieval/fusion.py` (RRF, `rrf_k = 60`) and `retrieval/reranker.py` (`BAAI/bge-reranker-base`, query plus child text within 512 tokens); `retrieve(query) -> list[EvidenceRecord]` with per-stage ranks and scores, `index_build_id`, evidence IDs from `make_evidence_id`, and provenance copied from the child chunk.
6. Index lifecycle: add, delete and rebuild per document; stale-index detection by comparing the chunk-manifest hashes; `StaleEvidenceError` for evidence from an older build.
7. Tests: deterministic BM25; RRF maths; FAISS/BM25 consistency (same chunk IDs); add, delete and rebuild; stale detection; evidence provenance equal to the chunk's; model-dependent tests marked `requires_models`.
