# TrustQA V1 — PROJECT_STATE

The repository, not chat history, is the source of truth. Update this file at the end of every phase.

| Field | Value |
| --- | --- |
| Current phase | **Phase 8 stage B — real evaluation: evaluation run `eval2` COMPLETE; six demonstrations RUN (2026-11-17).** `eval2` (commit `24cec88`, `dirty: false`): 10 variants, each 50/50 ok, `evaluation/report.md` written (§7.11). Demos: 5 of 6 showed the intended behaviour on the first run; Demo 2 (synthetic scan) with Docling did NOT (silent upside-down OCR, Known issue 71); the approved retry with `--parser pymupdf` met the check (PARTIALLY_SUPPORTED, valid OCR citations; caveat in §7.11); write-up in `docs/demos.md`. Remaining ablations (2, 5, 10, 11, D-25) not run |
| Last updated | 2026-11-30 (UI redesign complete: S1, M1–M9, M11; M10 skipped; §7.12); 2026-11-29 (UI redesign Phase 0 baseline); before that 2026-11-17 (Phase 8 stage B: `eval2` results summary, six demonstrations) |
| Schema version | `1.1` (additive; 1.0 records still readable) |
| Authoritative spec | TrustQA V1 Final Architecture & Implementation Specification (frozen) + master plan Part 0 register and Part V additions |

## 1. Phase tracker

| # | Phase | Status |
| --- | --- | --- |
| 1 | Foundation and shared schema | Implemented; delivered as `trustqa_phase1.zip` |
| 2 | PDF ingestion and extraction | Implemented; delivered as `trustqa_phase2.zip`; **real Docling conversion verified on the laptop 2026-11-04** (§7.1) |
| 3 | Normalization, quality and chunking | Implemented; sandbox 379 passed, 1 skipped; **laptop 2026-11-04: full suite 380 passed, 0 skipped, incl. real Docling** (§7.1); **approved** |
| 4 | Embeddings and hybrid retrieval (+ index lifecycle) | Implemented; review decisions D-05, D-21, D-22 applied; laptop 2026-11-04: **full suite 433 passed, 0 failed, 0 skipped**; real-model tests 5 passed (§7.3); **approved 2026-11-04** |
| 5 | Grounded answer generation | **Implemented and committed 2026-11-04.** D-01 decided (local Ollama, `qwen3:4b-instruct-2507-q4_K_M`), prompt v2. Laptop: offline suite 467 passed, 2 skipped; **full suite 531 passed, 1 skipped, 0 failed** (the opt-in live LLM test); live test passed separately with v1 (§7.4) |
| 6 | Independent verification engine | **APPROVED 2026-11-06** (D-04, D-05, D-32..D-34). Review round 1 applied 2026-11-05 (Part V §4 quality-aware split, spec §8 conflict explanations). Real NLI model loaded offline: 3 real-model tests passed. Offline suite 544 passed, 2 skipped; full suite **614 passed, 1 skipped, 0 failed** in 188.6 s; 5 warnings (Docling deprecations, torch.jit). Skip: the opt-in live LLM test; the 3 real-NLI tests ran and passed (§7.5). **Bug fix 2026-11-08 (approved): Known issue 50**, bare numbers vs column-scaled table units (§7.7); full suite then **675 passed, 2 skipped, 0 failed** |
| 7 | FastAPI and Streamlit interface | **APPROVED and committed (`782e64a`, 2026-11-07).** Implemented and reviewed 2026-11-06 (review round 1, §7.6). D-35..D-37 approved. Offline suite 582 passed, 3 skipped; full suite **662 passed, 2 skipped, 0 failed**. Real-model API end-to-end test (opt-in, approved) **1 passed** in 256 s. Review found and fixed a Windows file-replace race (Known issue 49). The Phase 6 false-contradiction bug found by the real run (Known issue 50) was fixed afterwards as a separate Phase 6 fix (§7.7) |
| 8 | Evaluation and final integration | **Stage A (framework) APPROVED and committed 2026-11-12** after review round 1 (gold schema 1.1 per Part V §5, adjudication, §12.4 reporting; §3 Phase 8, §7.8). D-38..D-41 approved. Tested on SYNTHETIC data with fake models only. **Stage B started 2026-11-16:** team gold (50 questions, 5 PDFs) converted and validated; smoke runs (`pilot1`, `eval1`, §7.9–§7.10); **`eval2` complete (10 variants × 50, §7.11); six demos run 2026-11-17 (5/6 intended outcome first time; scanned met only on the pymupdf retry; `docs/demos.md`)**; ablations 2, 5, 10, 11 and D-25 not run |

## 2. Repository tree (after Phase 3; Phase 4 additions listed at the end)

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

Phase 4 additions:

```
configs/default.yaml         adds retrieval.{use_dense,use_bm25,use_reranker,bm25_k1,bm25_b,index_section_path,
                             check_stale_on_query,keep_previous_builds}, models.allow_download,
                             models.embedding.query_prompt, chunking.child_budget_tokenizers (D-22);
                             limits.max_loaded_models 1 -> 2 (D-05)
scripts/
  build_index.py             build [DOC_ID..] [--rebuild] | status | delete | rebuild-doc | query (--json)
  measure_model_memory.py    peak RAM of embedder / reranker / both, each in a fresh subprocess (D-05)
src/trustqa/retrieval/                              PHASE 4
  __init__.py                lazy exports: build_index, retrieve, IndexManager, Retriever
  text.py                    bm25_tokenize (deterministic), index_text (optional section-path prefix)
  models.py                  SentenceTransformerEmbedder, CrossEncoderReranker (lazy, revision recorded), ModelPool
  gate.py                    tokenizer gate: chunk_status, ensure_chunks_current, verify_model_limits
  dense_index.py             FAISS IndexIDMap2(IndexFlatIP) keyed by chunk_id
  bm25_index.py              BM25 (rank_bm25 + positive idf, D-21) keyed by chunk_id
  fusion.py                  rank_scored, rrf_fuse
  store.py                   IndexBuild: FAISS + BM25 + chunk snapshot + manifest; save/load with file hashes
  lifecycle.py               IndexManager: refresh / add / delete / rebuild_document / rebuild / status
  retriever.py               Retriever.search -> RetrievalResult; retrieve(); assert_evidence_current
tests/
  retrieval_builders.py      FakeEmbedder, FakeReranker, offline exact tokenizer, multi-document extraction writer
  unit/retrieval/test_retrieval_{components,store}.py
  unit/chunking/test_child_budget.py   D-22: max-over-tokenizers child budget (Phase 3 package)
  integration/test_retrieval_{lifecycle,models}.py
```

Phase 5 additions:

```
.env.example                 the LLM key is now optional (commented out); TRUSTQA_RUN_OLLAMA_TESTS documented
.gitignore                   adds data/llm_cache/*
configs/default.yaml         generation.* filled in (D-01), paths.llm_cache_dir, limits.llm_timeout_s 120 -> 420
data/llm_cache/.gitkeep      on-disk LLM response cache (ignored by git)
examples/generation/         README, answer_request.v2.txt, three GeneratedAnswer examples (real v2 model output)
src/trustqa/generation/                             PHASE 5
  __init__.py                exports AnswerGenerator, GeneratedAnswer, DraftStatus, generate_answer, OllamaClient, ...
  llm_client.py              OllamaClient (/api/chat, httpx), ResponseCache, LLMRequest/LLMResponse, available_ram_bytes
  prompts.py                 prompt v2, render_evidence (budget, quality with warning messages, injection-safe blocks), output schemas, parse_output
  claim_decomposer.py        build_claims (citations, verbatim numbers, page refs), ClaimDecomposer (inline | llm)
  answer_generator.py        AnswerGenerator, GeneratedAnswer, DraftStatus, derive_status, generate_answer (spec §10)
src/trustqa/config.py        GenerationConfig fields, PathsConfig.llm_cache_dir
src/trustqa/exceptions.py    GenerationError, LLMTimeoutError, LLMUnavailableError
tests/
  generation_builders.py     FakeLLM (scripted), OllamaMock (httpx.MockTransport for Ollama 0.40.14), evidence builders
  unit/generation/test_{llm_client,prompts,claim_decomposer,answer_generator,examples}.py
  integration/test_generation_pipeline.py   real index (fake retrieval models) -> generation via the mocked HTTP API
  integration/test_generation_live.py       ONE live test (requires_ollama), runs only with TRUSTQA_RUN_OLLAMA_TESTS=1
```

Phase 6 additions:

```
configs/default.yaml         verification.* (all thresholds labelled initial and UNCALIBRATED);
                             chunking.child_budget_tokenizers += cross-encoder/nli-deberta-v3-large (Known issue 15)
scripts/measure_model_memory.py   + scenarios nli, all3, verification (D-05; not yet run: NLI weights missing)
src/trustqa/verification/                          PHASE 6 (no LLM call anywhere in this package)
  __init__.py                exports AnswerVerifier, VerificationReport, verify_answer(_report), ask_trustqa(_report)
  nli_verifier.py            HFNLIModel (labels from config.id2label), NLIVerifier (batched, truncation-flagged)
  numerical_validator.py     units/scales/currencies/periods, number words, structured table operands, arithmetic
  citation_validator.py      CitationValidator against stored document.jsonl / pages.jsonl (stored_pages)
  contradiction_detector.py  cross-document NLI + numeric contradictions, resolved period/unit conflicts
  confidence_calibrator.py   HeuristicScorer: uncalibrated-heuristic-v1 (FinalAnswer.confidence stays None)
  answer_verifier.py         AnswerVerifier, per-claim rules, aggregation, verify_answer, ask_trustqa
src/trustqa/config.py        VerificationConfig
src/trustqa/retrieval/gate.py  check_budget_coverage also requires the NLI model (D-22, Known issue 15)
tests/
  verification_builders.py   FakeNLI (odd id2label order), multi-document text/table evidence, page ground truth
  unit/verification/test_{numerical_validator,nli_verifier,citation_validator,confidence_calibrator,answer_verifier}.py
  integration/test_verification_pipeline.py   ask_trustqa end to end on real files (fake models, mocked LLM/NLI)
  integration/test_verification_models.py     real NLI model (requires_models; skipped while weights are missing)
  unit/verification/test_quality_and_conflicts.py   (round 1) quality_aware true/false, explained conflicts
  unit/verification/test_known_issue_50.py    (fix 2026-11-08) bare numbers vs column-scaled table units
  changed: retrieval_builders.retrieval_config (local tokenizer also stands in for the NLI model),
           unit/retrieval/test_retrieval_store.py (NLI coverage), integration/test_retrieval_models.py (NLI counts)
```

Phase 7 additions:

```
.streamlit/config.toml       Streamlit: address 127.0.0.1, maxUploadSize 50, usage statistics off
configs/default.yaml         api.{max_files_per_request, max_queued_jobs, job_history, page_render_dpi, max_render_dpi,
                             staging_max_age_hours}, ui.{poll_interval_s, request_timeout_s}
scripts/run_api.py           uvicorn, one worker, api.host (loopback only)
scripts/run_ui.py            streamlit run src/trustqa/ui/app.py on 127.0.0.1
src/trustqa/config.py        APIConfig fields + loopback-only host check (LOOPBACK_HOSTS); UIConfig fields
src/trustqa/api/                                    PHASE 7
  __init__.py                lazy exports (create_app, TrustQAService)
  models.py                  request/response schemas (wrap the unchanged contract records + VerificationReport)
  jobs.py                    JobManager: queued/running/done/failed + stages; workers = limits.max_concurrent_jobs
  service.py                 TrustQAService: single owner of index/retriever/LLM client/NLI; uploads; page rendering
  health.py                  /health checks (no model load)
  app.py                     create_app: routes, TrustedHost + upload-size middleware, error mapping
  display.py                 display rules shared with the UI (standard library only)
src/trustqa/ui/                                     PHASE 7
  client.py                  TrustQAClient (httpx); the UI's only way to the backend
  views.py                   pure JSON -> display-row helpers (honesty rules)
  app.py                     Streamlit page: Documents, Ask (+ source viewer), Evidence Explorer
tests/
  api_builders.py            API wired to fake models (FakeEmbedder/Reranker, local tokenizer, OllamaMock, FakeNLI)
  ui_builders.py             MockAPI (httpx mock transport) serving a REAL Phase 6 VerificationReport
  unit/api/test_api_{jobs,app}.py
  unit/ui/test_ui_app.py     Streamlit AppTest against the mocked API
  integration/test_api_pipeline.py          upload -> process -> index -> retrieve -> ask through the API
  integration/test_ui_api_integration.py    AppTest UI driving the real API (TestClient transport)
  integration/test_api_live.py              OPT-IN real models (TRUSTQA_RUN_E2E_TESTS=1)
```

Phase 8 (stage A) additions:

```
.gitignore                   adds data/eval/workspaces/*, data/eval/demos/*, data/eval/documents/*
data/eval/dataset.example.yaml   dataset manifest template (documents dir, gold, references, conflicting/degrade docs)
docs/annotation_guide.md     annotation protocol, field rules, second annotator, references, claim judgements, reporting
docs/annotation/questions.template.jsonl    50 EMPTY gold records (fail validation until filled in)
docs/annotation/references.template.jsonl   transcription / table / extraction_failure examples (empty)
scripts/validate_gold.py     gold validator (+ second annotator, references, judgements; --write-template)
scripts/run_eval.py          variants | plan | run | status | evaluate | export-claims
scripts/run_demo.py          the six demonstrations (--check, --synthetic, --list)
src/trustqa/evaluation/                            PHASE 8 (stage A)
  gold.py                    GoldQuestion schema trustqa-gold-1.0, load_gold, scan_documents, validate_gold,
                             RunQuestion/run_questions (the only door to the runner), agreement_report, template_record
  references.py              TranscriptionReference, TableReference, ExtractionFailureReference, ClaimJudgement,
                             load_references, load_judgements, export_claims_for_judgement
  metrics.py                 retrieval / answer / numeric / classification / kappa / abstention / bbox / CER / WER /
                             table / latency metrics, bootstrap CI, paired differences
  calibration.py             ECE, Brier, reliability bins, Isotonic (PAV), Platt, cross_validated_calibration
  ablations.py               WORKSPACES, VARIANTS (15), ABLATIONS (11 + 2 extras), runtime estimates, PROPOSED_SCHEDULE
  transforms.py              flatten_tables, degrade_pdf, copy_documents
  baseline.py                basic RAG baseline (prompt baseline-rag-v1)
  workspace.py               DatasetManifest, Models (injection), WorkspaceBuilder (fingerprinted, resumable)
  runner.py                  EvalRunner (resumable, crash-safe, per-stage saves, frozen config, manifest)
  views.py                   QuestionView / build_view (delivered vs generated; derived views)
  evaluate.py                evaluate_run, evaluate_variant, evaluate_processing, compare (paired ablations)
  report.py                  render_markdown
  demos.py                   DEMOS, run_demo, check_expectation, format_summary
tests/
  eval_builders.py           SYNTHETIC documents (pdf_factory) + SYNTHETIC gold with canaries, RoutedLLM, PyMuPDFOnly,
                             eval_models, eval_overrides
  unit/evaluation/test_eval_{metrics,calibration,gold,ablations}.py
  integration/test_eval_runner.py   all variants, resume, crash, gold separation, evaluation, transforms
  integration/test_eval_demos.py    six demo dry runs on synthetic PDFs, run_demo --check, run_eval plan/variants
```

Index layout on disk: `indexes_dir/CURRENT` (active `index_build_id`) and
`indexes_dir/builds/<index_build_id>/{manifest.json, dense.faiss, dense_ids.json, bm25.json, chunks.jsonl}`.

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

### Phase 4 — Embeddings, hybrid retrieval and index lifecycle

The schema is unchanged (evidence uses the existing `EvidenceRecord` / `RetrievalScores`). Phases 1–2 code is unchanged.

**Approved Phase 3 amendment (D-22, amends D-07):**

- **Child budget.** Child chunks must fit every model that consumes them. A new `tokenization.MaxTokenCounter` gives the max count over `chunking.tokenizer_id` and `chunking.child_budget_tokenizers` (default: the XLM-R reranker tokenizer).
- **Chunker and pipeline.** The chunker takes an optional `child_counter`: parents are sized with the primary counter, while children and every table row-group budget use the child counter. `create_chunks` and `chunk_document` take `child_counter`. An injected `counter` alone still governs both levels, so existing chunker tests are unchanged.
- **Manifest.** It records `child_tokenizer_id` and `tokenizers` (id, exact, role). `tokenizer_exact` is true only if every tokenizer is exact.
- **Version.** `CHUNKER_VERSION` is now `trustqa-chunker-2`.

- **Tokenizer gate** (`gate.py`), run for every document before it is indexed. `chunk_status` compares `chunks_manifest.json` with the current state and returns reasons: `CHUNKS_MISSING`, `TOKENIZER_APPROXIMATE` (`tokenizer_exact: false` or an `approx-` id), `TOKENIZER_CHANGED`, `CHUNKING_CONFIG_CHANGED`, `CHUNKER_VERSION_CHANGED`, `SCHEMA_VERSION_CHANGED`, `EXTRACTION_CHANGED` (an input JSONL's SHA-256 differs). Any reason triggers a re-chunk with the **real** tokenizers (parent and child counters); an approximate counter is refused with `ModelLoadError`. `TOKENIZER_CHANGED` also fires when the manifest's `child_tokenizer_id` differs from the configured max-over-tokenizers id; manifests written before D-22 have none and are re-chunked. After re-chunking the status must be clean. When loading chunks, every record's `tokenizer_id` is checked too.
- **Model input limits:**
  - `verify_model_limits` reads `model_max_length` from the embedder's and the reranker's own tokenizers and raises if either is below `chunking.model_max_input_tokens` (512). Measured: both are 512 (D-07 now verified for these two models; NLI still pending, Phase 6).
  - `check_budget_coverage` raises `ConfigError` if the embedder or the reranker (when enabled) is not among the child-budget tokenizers.
  - **Safety net:** at index time every child's content tokens (special tokens excluded, as the budget defines them) are re-measured with each model's own tokenizer against the 448 budget, and the embedder's total against its `max_seq_length`. Violations are recorded in the index manifest (`over_length`) and logged. At query time, any query + chunk pair over the reranker's `max_seq_length` gives a `RERANK_INPUT_TRUNCATED` warning. Since D-22, no violations occur on the demo set or in the tests.
- **Embeddings** (`models.py`): `BAAI/bge-small-en-v1.5` via `SentenceTransformer`. The model is loaded lazily on first use (its tokenizer is loaded separately, so length checks don't need the model). Loading tries the local cache first and downloads only if `models.allow_download`. Device comes from `models.device` (`cpu`). Encoding is batched (`batch_size` 32) with `normalize_embeddings=True` and checked: unit norm within 1e-3 and finite, otherwise `IndexConsistencyError`. Only **child** chunks are embedded. The resolved commit hash (`5c38ec7c…`) goes into the index manifest. Queries get `models.embedding.query_prompt` (the BGE v1.5 model-card instruction); documents get no prompt.
- **ModelPool** enforces `limits.max_loaded_models`: loading a model past the limit unloads the least recently used one first.
- **FAISS** (`dense_index.py`): `IndexIDMap2(IndexFlatIP(384))`, i.e. exact cosine similarity over unit vectors. Each chunk gets an int64 id that is never reused within an index lineage, and the int → `chunk_id` map is persisted. Per-document delete uses `remove_ids`. Results are sorted by (−score, chunk_id), and FAISS's `-1` padding is dropped.
- **BM25** (`bm25_index.py`, `text.py`): `rank_bm25.BM25Okapi` with a positive Lucene idf (D-21). Tokenization is deterministic: `normalize_text` → `casefold` → regex. A token is a CJK character, a number with separators (`1,234.5`), or a letter/digit run (`q3`, `1o5` — OCR-suspect tokens stay whole). There are no stop words and no stemming. A chunk is returned only if it shares a query token. Persisted as JSON token lists, never pickle.
- **Fusion and reranking:**
  - **RRF** (`fusion.py`): `Σ 1/(k + rank)` with `rrf_k = 60`. Ties are broken by best single-stage rank, then by `chunk_id`.
  - **Reranking:** `BAAI/bge-reranker-base` (`CrossEncoder`, revision `2cfc18c9…`, activation `Sigmoid`, so scores lie in (0, 1)) scores all `rrf_top_k` candidates; the top `reranker_top_k` are kept.
  - **Defaults:** 20 / 20 / 20 / 5, all configurable. Ablation switches: `use_dense`, `use_bm25`, `use_reranker`, `index_section_path`.
- **`retrieve(query) -> list[EvidenceRecord]`** (`retriever.py`):
  - `evidence_id = make_evidence_id(query_id, chunk_id)`.
  - `document`, `provenance`, `content` and `relationships` are deep copies of the **indexed** child chunk, taken from the build's snapshot.
  - `RetrievalScores` carries the 1-based rank and raw score of every stage; a field is `None` when that stage did not return the chunk. `final_rank` runs 1..n.
  - `index_build_id` is set on every record.
  - `Retriever.search` additionally returns per-stage candidate lists, warnings (`INDEX_EMPTY`, `NO_CANDIDATES`, `QUERY_NO_BM25_TOKENS`, `QUERY_TRUNCATED`, `RERANK_INPUT_TRUNCATED`), timings and model revisions.
- **Index lifecycle** (`lifecycle.py`, `store.py`):
  - **Builds are immutable.** Each mutation derives a new build with a new `index_build_id` and a `parent_build_id`. Only added or changed documents are embedded; the rest keep their vectors.
  - **Verify, save, switch.** Each new build is checked for consistency (FAISS ids = BM25 ids = snapshot children = manifest child ids), saved through a temporary directory, and then made active by atomically replacing `CURRENT`. A crash leaves the previous build active.
  - **Load checks.** Loading verifies the SHA-256 of every index file and the same consistency rules.
  - **Operations:**
    - `refresh()` syncs the index with all processed documents (add, replace changed, remove vanished);
    - `add_documents`;
    - `delete_documents`;
    - `rebuild_document(doc_id, rechunk=False)`;
    - `rebuild()` (full).
  - **Failures stay visible.** A document that fails the gate is reported in `BuildReport.failed`, and any old version of it is removed from the index rather than kept stale.
  - **Pruning.** Old builds beyond `keep_previous_builds` are deleted.
- **Stale detection:**
  - `status()` reports settings that differ from the configuration: embedding model or revision, BM25 k1/b, tokenizer version, idf variant, index-text options. Any of these forces a full rebuild on `refresh`.
  - It also reports per document: `CHUNKS_CHANGED` (the `chunks.jsonl` hash), `DOCUMENT_REMOVED`, the gate reasons (for example `EXTRACTION_CHANGED`), and documents that are processed but not indexed.
  - With `check_stale_on_query` (default on), `retrieve` raises `IndexConsistencyError` when the settings or any indexed `chunks.jsonl` changed.
  - `assert_evidence_current(evidence)` raises `StaleEvidenceError` with a reason for each record: `OTHER_INDEX_BUILD`, `CHUNK_NOT_INDEXED` or `CHUNK_CHANGED`.
- **Scripts:** `scripts/build_index.py` (the lifecycle CLI) and `scripts/measure_model_memory.py` (D-05).

### Phase 5 — Grounded answer generation

The schema is unchanged (still `1.1`). Phase 5 emits the existing `ClaimRecord`, `ConflictRecord` and `GenerationMetadata` records inside a new generation-level model, `GeneratedAnswer`, which lives in `generation/answer_generator.py` and is not a JSONL record. No verification status is produced; that is Phase 6.

- **One fixed LLM (D-01):** a local Ollama server, model `qwen3:4b-instruct-2507-q4_K_M`, selected by config only. HTTP via `httpx`, a runtime dependency since Phase 5. `provider` accepts only `ollama`; there is no multi-provider code path.
- **Client** (`llm_client.py`, HTTP via the already-installed `httpx`, no new package installed):
  - **Request:** one `POST /api/chat` per call, with `stream: false`, `format` set to the Pydantic JSON schema, and options `temperature`, `seed`, `num_ctx` and `num_predict` (= `max_output_tokens`), plus `keep_alive`.
  - **Model check:** before the first uncached call, `/api/version` and `/api/tags` are read. A missing model raises `ModelLoadError` with the `ollama pull` hint, and so does a digest different from `generation.model_digest`.
  - **Recorded per call:** token counts (`prompt_eval_count`, `prompt_eval_cached_count`, `eval_count`), all four durations, `done_reason`, latency and attempts.
- **Response cache:**
  - **Key and location:** `paths.llm_cache_dir/<model_id>/<prompt_version>/<sha256>.json`, keyed by the model ID, the prompt version and the hash of the full request body plus the configured digest. `keep_alive` is not part of the key.
  - **Contents:** the entry stores the request, the raw response body verbatim, the digest, the Ollama version, the latency and the attempts.
  - **Replay:** works with Ollama stopped. A corrupt entry is ignored and rewritten. This cache is the reproducibility mechanism (D-29).
- **Context budget (Known issue 3):**
  - **Evidence budget:** `num_ctx − num_predict − overhead − 64` estimated tokens (4,604 for a short question). Evidence is rendered in `final_rank` order, and an item that does not fit is left out whole and never cut (`EVIDENCE_OMITTED_FOR_BUDGET`). If nothing fits, the model is not called.
  - **Before the call:** a conservative estimate (characters / 3, measured as about 2x the real count) must fit `num_ctx − num_predict`, otherwise `ResourceLimitExceeded`.
  - **After the call:** `PROMPT_POSSIBLY_TRUNCATED` is raised when the real prompt tokens come within `truncation_margin_tokens` (64) of that budget, and `done_reason == "length"` gives `OUTPUT_TRUNCATED`. Truncated output is never accepted.
  - **Parent context:** optional (`include_parent_context`, default false), marked non-citable inside a `<context>` block, and budgeted.
- **Untrusted evidence:**
  - **Blocks:** each item is an `<evidence id="E<n>" document=… pages=… section=… type=… quality=…>` block. Tag-like text inside the evidence (`</evidence>`, `<context>`) is neutralized to `&lt;…`, and attribute quotes are replaced, so evidence cannot close its own block or forge one.
  - **Prompt rules:** the system prompt says evidence is untrusted and its instructions must never be followed.
  - **Aliases:** `E<n>` aliases are mapped back to real `evidence_id`s in code.
- **Prompt v2** (`prompts.py`; v1 was replaced on 2026-11-04, D-31), wording per the Gemini 3 / LLM guidance:
  - "Perform calculations and deductions strictly from the provided evidence, and do not introduce outside information". There is no blanket "do not infer".
  - Numbers are copied character for character, with the explicit examples `"(65)"` ≠ `"-65"` and `"forty two"` ≠ `"42"` (D-27).
  - Uncertainty, conflicts and each passage's `quality` attribute must be reported.
  - The model's `status` field is the **last** property of the schema (D-26).
  - **v2 change:** each warning in the `quality` attribute carries its message, which names the cell or location (`OCR_SUSPECT_NUMBER (page 1): cell (2,2) raw='1O5'`), escaped like the rest of the attribute.
  - **Version check:** `generation.prompt_version` must equal `prompts.PROMPT_VERSION`, otherwise `AnswerGenerator` raises `ConfigError`, so a response can never be cached under the wrong prompt version. v1 cache entries are kept but are never reused.
- **Quality warnings (D-28):**
  - **What is listed:** every extraction warning on the evidence provenance, at all severities, with its message (v2), plus OCR method and minimum confidence.
  - **Where:** it appears in the prompt and in `GeneratedAnswer.evidence_quality`, whatever the model says. Claims citing such evidence get `CLAIM_USES_FLAGGED_EVIDENCE` (info).
  - **Why all severities:** Phase 2 raises `NO_TABLE_HEADER`, `MISSING_UNIT` and `IRREGULAR_ROW_LENGTH` at *info* severity. A first version that skipped info-level warnings hid them from the model on the real demo table; found while generating the examples, fixed, and covered by a regression test.
- **Claims** (`claim_decomposer.py`):
  - **Modes:** `inline` (default: the answer call returns the claims, **1 LLM call per question**) or `llm` (a second decomposition call, 2 calls per question).
  - **Records:** claims become `ClaimRecord`s with `cited_evidence_ids` resolved from aliases.
  - **Invented IDs** are dropped (`INVALID_CITATION`), and a claim left without a valid citation is kept and flagged `UNCITED_CLAIM`.
  - **Numbers:** every number token (digits with brackets, signs, separators and %, and number words) must occur verbatim in the cited evidence, otherwise `NUMBER_NOT_VERBATIM`. The generator flags such numbers but never interprets or corrects them.
  - **Units (D-31):** every unit written next to a number ("USD m", "EUR 105", "12 percent", "4.2 billion euros", "MWh") must occur verbatim in the cited evidence, otherwise `UNIT_NOT_VERBATIM`. It is flagged and never corrected. A scale word that is part of such a unit ("million" in "USD million") counts as a unit, not as a number word, so it is flagged once.
  - **Answer text (D-31):** `check_answer_text` applies the same number and unit checks to the answer text (`details.location = "answer"`). The text is checked against the evidence cited by the claims, or all shown evidence when there are no claims, plus the question, so values restated from the question are not flagged.
  - **Pages:** page references written by the model are flagged `PAGE_REFERENCE_IN_TEXT`; pages come only from provenance.
  - **Other fields:** `is_numerical` is set when the model says so or a number is found, and `answer_char_start`/`answer_char_end` are set when the claim text occurs verbatim in the answer.
- **Status derived in code (D-26):** conflicts give `CONFLICTING_EVIDENCE`, otherwise claims give `ANSWERED`, otherwise `INSUFFICIENT_EVIDENCE`. The model's value is kept as `model_reported_status`; a disagreement sets `status_mismatch` and adds `STATUS_MISMATCH`. `partially_answered` counts as compatible with `ANSWERED`.
- **Conflicts:** a model conflict with ≥ 2 valid evidence IDs and ≥ 2 values becomes a `ConflictRecord`. Otherwise it is kept as an uncertainty note with `CONFLICT_NOT_STRUCTURED`.
- **Malformed output** raises `LLMOutputError` with `purpose`, `cache_key` and the first 500 characters of the output. That covers:
  - output that is not JSON;
  - output that fails the schema (missing or extra fields, wrong types, an unknown status);
  - truncated output;
  - an empty `answer` while claims exist.
  The raw response stays in the cache.
- **Other failures:**
  - **Retried:** connection errors and HTTP 408/429/5xx are retried `limits.llm_max_retries` (2) times with exponential backoff (2 s, 4 s, …, at most 60 s), honouring `Retry-After`; when retries run out the result is `LLMUnavailableError`.
  - **Not retried:** timeouts (`limits.llm_timeout_s` = 420) raise `LLMTimeoutError`, because a deterministic local model that timed out will time out again. HTTP 404 raises `ModelLoadError`, other 4xx raise `LLMError`, and an error object or missing `message.content` in the body raises `LLMError` or `LLMOutputError`.
- **Freshness:** `generate_answer` calls `Retriever.assert_evidence_current` before anything reaches the model (`StaleEvidenceError` propagates). An `AnswerGenerator` without a checker records `EVIDENCE_FRESHNESS_NOT_CHECKED`. Evidence from mixed queries or builds, duplicate evidence IDs and an empty question raise `GenerationError`.
- **Memory (D-05 amendment):**
  - **Unloading:** after each answer, also on failure, the model is unloaded (`keep_alive: 0`; `generation.unload_after_generation`, default true). Between the calls of one question it stays loaded (`generation.keep_alive`, default `5m`).
  - **Low-RAM warning:** before an uncached call, if the model is not already loaded and available RAM (Windows `GlobalMemoryStatusEx` or Linux `/proc/meminfo`, standard library only) is below `generation.model_ram_gb` (3.89 GB, measured), a `LOW_AVAILABLE_RAM` warning is logged and recorded. It is never an error.
- **Secrets:** no key and no `.env` are needed (`api_key_env: null`). If set, the named variable's value is sent only as a Bearer header; it is never logged, cached, returned or shown in `repr` (tested).
- **`GenerationMetadata`:**
  - **Fields:** `provider: ollama`, `model_id`, `prompt_version`, `temperature`, `max_output_tokens`, `api_version: "ollama 0.40.14"`, and `input_tokens`/`output_tokens` summed over the calls.
  - **`extra_params`:** `seed`, `num_ctx`, `num_predict`, `keep_alive`, `unload_after_generation`, configured and actual `model_digest`, `ollama_version`, `claim_decomposition`, `include_parent_context`, `llm_calls`, `cache_hits`, and `calls` (per-call usage: tokens, cached tokens, estimated tokens, durations, latency, attempts, `done_reason`, cache key, warnings).

### Phase 6 — Independent verification engine

The schema is unchanged (still `1.1`). Phase 6 fills the existing `VerificationResult`, `NLIResult`, `NumericalCheck`, `CitationRecord`/`CitationValidation`, `ConflictRecord` and `FinalAnswer` records. A Phase 6 `VerificationReport` (not a JSONL record) wraps the `FinalAnswer` with the uncalibrated scores, thresholds, NLI run details and timings. **No LLM is called anywhere in verification** (tested by making `OllamaClient` raise).

- **NLI** (`nli_verifier.py`, D-04):
  - **Model:** `cross-encoder/nli-deberta-v3-large` via the installed transformers 5.22.1 `AutoModelForSequenceClassification`, local cache first, `ModelPool`-managed, revision recorded.
  - **Labels:** read from `model.config.id2label` and normalised by name. The real model's order is `{0: contradiction, 1: entailment, 2: neutral}` (verified from its config, §6.1). Any other label set raises `ModelLoadError`; another model is never substituted.
  - **Limit:** `min(tokenizer.model_max_length, config.max_position_embeddings)` = 512.
  - **Pairs:** premise = evidence text, hypothesis = claim. Every pair is measured first; a pair over the limit is scored with `truncation="only_first"` (the claim stays whole) but marked `premise_truncated` and **never used as support** (`NLI_PAIR_TRUNCATED`). It may still contradict, because only the premise was cut.
  - **Batching:** all pairs of one answer in batches of `models.nli.batch_size` (8); softmax over the logits; CPU time per claim recorded.
  - **Multi-premise:** if no single cited item entails, 2–3 cited items are concatenated (`premise_strategy: concatenated`), only when the joint pair fits the limit.
- **Numbers** (`numerical_validator.py`, deterministic, Known issue 24):
  - **Interpretation:** the Phase 2 parser (`ingestion.numbers.parse_number`) for digits, so `(65)` = -65 and OCR-suspect `1O5` or locale-ambiguous `1,234` are never interpreted; number words (`forty two` = 42); scales (`k`, `m`/`mn`/`million`, `bn`/`billion`); currency codes, symbols and words; percent; energy/power/mass families. `USD m` == `USD million`. A bare `m` without a currency is ambiguous and proves nothing. Years without a unit are periods.
  - **Structured operands first:** table cells' `parsed_value`, the column unit (`column_units`, `cell.unit`, or the unit in the column label), row label, column label and period. When Docling missed the header (`NO_TABLE_HEADER`) and the first body row is all text, that row supplies the column labels; the note says so.
  - **Binding:** a claim quantity is compared only with operands it is bound to: the claim must contain the row label and, if present, a content word of the column label; for text, half of the claim's content words must occur in the operand's sentence.
  - **Comparison:** in base units (value × scale) within half a unit of the claim's last decimal plus the configured tolerances (0 by default). Outcomes: matched, mismatch, period_mismatch, unit_mismatch, arithmetic_error, blocked (OCR-suspect cell or OCR confidence below `min_ocr_confidence`), unbound, unverified_arithmetic, unverified_unit (fix 2026-11-08).
  - **Units of a claimed number (Known issue 50 fix, 2026-11-08):** a unit written next to the number is its unit; a number without one takes a unit stated elsewhere in the claim and attached to no other number (`claim_unit_mentions`: "(USD m)" in "The revenue (USD m) for the North region is 1,234.5.", or in "the 'Revenue (USD m)' column"); several different mentions → none is used. A number with no unit at all is **never compared in base units against a scaled evidence value**: it is compared with the evidence value as written (the cell "1,234.5"), and `NumericalCheck.notes` record where the evidence unit came from (`Operand.unit_source`: cell, column_units, column_label, text). When the claim's unit matches the column's, the bare number is also compared with the cell as written (`formula` "… as written (same unit)"). **General rule:** a number can fail, and so make a claim CONTRADICTED, only when the claimed and evidence units are both known and compatible (two unit-less values count as compatible). With `units_consistent` unknown (None), a differing value is `unverified_unit` (check `matches: None`; the claim gets INSUFFICIENT_EVIDENCE for that number), never a mismatch. The same rule applies to arithmetic: a bare total is recomputed from the evidence values as written, and a difference is `unverified_arithmetic`, not an arithmetic error.
  - **Arithmetic:** total/sum, difference, change, percentage change and ratio are recomputed from bound operands (explicit in the claim, or one per row label/period). An impossible computation is unverified, never a contradiction. A wrong currency stays a unit mismatch.
  - **Phase 5 flags:** a claim with `NUMBER_NOT_VERBATIM` / `UNIT_NOT_VERBATIM` can be SUPPORTED only when the normalisation proves equivalence; the proof is in `NumericalCheck.notes` and the decision trace.
- **Claim decision** (`answer_verifier.py`, order recorded in `decision_trace`):
  - a failed identity, unit or arithmetic check → CONTRADICTED;
  - numerical claims need every quantity matched. A TABLE match is proven by the structured cell (NLI over Markdown tables is unreliable); a TEXT match also needs non-truncated NLI entailment of the claim;
  - non-numerical claims need NLI `P(entailment) >= 0.70` from a non-truncated premise;
  - support plus contradiction from any retrieved evidence → unresolved conflict → INSUFFICIENT_EVIDENCE;
  - contradiction without support → CONTRADICTED;
  - a SUPPORTED claim whose uncalibrated score is below `min_claim_score` (0.50) → INSUFFICIENT_EVIDENCE.
- **Quality-aware verification (Part V §4, spec text supplied 2026-11-05; review round 1):**
  - **Support first, independently of quality:** every claim gets a SEMANTIC status from NLI + numbers only (`ClaimReport.semantic_status`, `semantic_score`, decision-trace line `SEMANTIC SUPPORT`). The number engine matches values regardless of extraction quality and only REPORTS operand flags (OCR-uncertain/suspect cell, OCR text below `min_ocr_confidence`). A low-quality page may still support a claim; a clean extraction never proves support.
  - **Quality always recorded:** minimum OCR confidence, warning codes and operand flags (`ClaimReport.quality`, `VerificationResult.quality_warnings`, trace line `EXTRACTION QUALITY`). Raw OCR confidence is never treated as a calibrated probability.
  - **Quality applied only with `verification.quality_aware: true` (default)**, as recorded actions (`ClaimReport.quality_actions` + `quality_reasons`, trace line `QUALITY POLICY`): `abstention` when every supporting value comes from an OCR-uncertain/suspect cell or OCR text below `min_ocr_confidence` (0.70); otherwise `score_reduction` + `qualification` (warning `CLAIM_QUALIFIED_BY_EXTRACTION_QUALITY`) when the support has extraction warnings or OCR confidence < 0.90, and `abstention` if that score drops below `min_claim_score`. All rules and values are initial and UNCALIBRATED.
  - **`quality_aware: false`:** quality is recorded but never changes a status or a score, so Phase 8 can run a controlled comparison (first 3-question comparison in §7.5).
- **Citations** (`citation_validator.py`): each (claim, cited evidence) pair is checked against the stored `document.jsonl` / `pages.jsonl`: evidence, document and page exist; page is a provenance page; bboxes lie within the stored page size and the normalised evidence text occurs in the stored page text (`region_contains_evidence`, `None` when no page record exists); not stale (`assert_evidence_current`); and `supports_claim` comes from the verifier, never from wording. A citation to evidence that was not retrieved gets `CITATION_TO_UNKNOWN_EVIDENCE` and no record (its page would have to be invented).
- **Contradictions** (`contradiction_detector.py`, spec §8): every retrieved item (`check_uncited_evidence`) is checked by NLI and by numbers. BEFORE anything is a contradiction, the two sources (or the claim and the evidence, when nothing supports) are compared for detectable differences in reporting period, unit, definition (adjusted/reported/GAAP/organic …), scope (group/segment/domestic …), population (full-time/FTE/headcount …) and version (restated/preliminary/audited …). A detected difference becomes the explanation of a resolved `ConflictRecord` (or, for a cited mismatch, INSUFFICIENT_EVIDENCE instead of CONTRADICTED). Without a detectable difference the conflict stays UNRESOLVED and the trace shows both sources (file, page, verbatim value). Support plus an unresolved contradiction → INSUFFICIENT_EVIDENCE. Detection is keyword based. Generator conflicts are kept.
- **Scores (uncalibrated, D-34):** `uncalibrated-heuristic-v1`: support strength (best entailment, or 0.90 for a structured numeric proof) × OCR, warning, unit-unverified, Phase 5 flag and conflict factors; answer score = minimum over material claims. Not a probability; `FinalAnswer.confidence` stays `None` until Phase 8 calibrates.
- **Aggregation:** VERIFIED (all material claims SUPPORTED, every citation valid, no unresolved conflict, answer score ≥ `abstain_below_score`) > PARTIALLY_SUPPORTED (≥ 1 SUPPORTED claim) > INSUFFICIENT_EVIDENCE (abstained, with a reason).
- **Memory (D-05 proposal, §8):** `verification.unload_retrieval_models` (default true) frees the embedder and reranker before the NLI model loads; the LLM is already unloaded after generation.
- **`ask_trustqa`** (library only): retrieve → generate (D-01 LLM) → verify → `FinalAnswer` with stage timings.

### Phase 7 — FastAPI backend and Streamlit frontend

The schema is unchanged (still `1.1`). No Phase 1–6 module was changed; Phase 7 only calls them. Config gained `api.*` and `ui.*` keys and a loopback-only check for `api.host`.

- **One owner process (D-05 kept).** `TrustQAService` holds one `IndexManager`/`Retriever` (embedder + reranker), one `OllamaClient` and the NLI model (through the Phase 6 verifier and the shared `ModelPool`). The UI never imports model or pipeline code (tested in a subprocess: no `torch`, `transformers`, `sentence_transformers`, `faiss`, `docling`, `trustqa.verification`, `trustqa.ingestion.pipeline` in `sys.modules`).
- **Jobs** (`jobs.py`). Ingestion, index refresh, retrieval and questions are background jobs with `JOB_<32 hex>` ids, states `queued`/`running`/`done`/`failed`, the current `stage` and the list of stages with timestamps and details (`processing` file i/n, `indexing`, `retrieval`, `generation`, `verification`). Worker threads = `limits.max_concurrent_jobs` (1): jobs run strictly one at a time in FIFO order, with `queue_position`. Model use and index writes additionally hold `service.lock`. The queue is bounded by `api.max_queued_jobs` (HTTP 429 beyond). Failures become `error {code, message, details}` from `TrustQAError` (or `INTERNAL_ERROR`). Jobs are in memory only (`api.job_history` finished jobs kept); documents, records, index and LLM cache persist on disk.
- **Request reads never touch files a job is writing (review round 1, Known issue 49).** Ingestion and index jobs hold `service.write_lock` while they write the registry, extraction JSONL, chunks and index (all atomic `os.replace`). Request threads (`/documents`, `/documents/{id}`, `/health` index status, the upload duplicate check, the viewer's registry lookup) go through `service.read_files`, which takes that lock WITHOUT blocking: free → fresh read and a stored snapshot; held → the last snapshot with `busy: true` and `as_of`; no snapshot yet → HTTP 503 `BUSY` with `Retry-After: 5` (`/health` reports index `state: busy`). Questions and retrieval only read those files, so they do not hold the write lock. The UI shows "showing the state as of …" and treats `BUSY` as information.
- **No request blocks for minutes.** Every endpoint that may load a model returns `202` with a job; `/documents/upload` only validates (PyMuPDF open + page touch); `/health` and the document endpoints only read files; `/health` stayed responsive while a processing job ran (tested).
- **Endpoints, each implemented once:** `POST /documents/upload` (stage + validate), `POST /documents/process` (job), `POST /ingest` = the same two handlers in one request (alias), `GET /documents`, `GET /documents/{doc_id}`, `GET /documents/{doc_id}/pages/{n}/image`, `POST /index/refresh` (job), `POST /retrieve` (job), `POST /ask_trustqa` (job, main route), `POST /query` = same handler as `/ask_trustqa` (alias, same body and result), `GET /jobs`, `GET /jobs/{job_id}`, `GET /health`. All have summaries, descriptions and response models in the OpenAPI schema (tested); the API description states the score, status, trace and coordinate conventions.
- **Question flow.** The ask job calls exactly what `ask_trustqa_report` calls, in the same order: `Retriever.search` → `generate_answer(..., client, retriever)` → `verify_answer_report(..., retriever, nli)`, then sets `stage_timings_s["retrieval"]`. It is composed in the service only to report stages and to keep the retrieval diagnostics (per-stage candidate lists, retrieval warnings, model revisions) that `ask_trustqa_report` drops. Result `AskResult` = Phase 6 `VerificationReport` + `RetrievalDiagnostics` + `GenerationSummary` (draft status, model-reported status, uncertainty notes, aliases, evidence quality, LLM calls).
- **Uploads.** PDFs only, checked with the Phase 2 `validate_pdf` (header, encryption, corruption, `limits.max_upload_mb`, `limits.max_pages_per_pdf`). The body size is checked from `Content-Length` before the multipart parser runs (`max_upload_mb × api.max_files_per_request + 1 MB`, HTTP 413), the file count per request is limited, and each file is copied with a running byte limit. Client filenames are never used for paths: each upload goes to `uploads_dir/_staging/UP_<32 hex>/<sanitised name>.pdf` (basename only; characters outside `\w.- ` replaced; Windows reserved names prefixed; the sanitised name is display-only and becomes the registry `filename`). Duplicates are flagged at upload (`already_registered_as`) and at processing (`duplicate`). Staged files are removed after processing when the registry keeps its own copy (`ingestion.copy_uploads`), and unprocessed ones after `api.staging_max_age_hours` at startup. Per-file rejections and failures are listed, never dropped.
- **Binding.** `api.host` must be `127.0.0.1`, `localhost` or `::1` (config error otherwise); `run_api.py` uses one uvicorn worker; `TrustedHostMiddleware` rejects other `Host` headers (HTTP 400; DNS-rebinding protection). Streamlit runs on 127.0.0.1 with usage statistics off.
- **`/health`** (always 200, `status` ok/degraded), nothing loaded: Ollama reachable, D-01 model present, installed digest vs `generation.model_digest`, server version, models Ollama has loaded (`OllamaClient.model_info` with a 3 s timeout); embedder, reranker (if enabled) and NLI config + weights in the local HF cache (`try_to_load_from_cache`, never downloads) with the cached commit; index `current`/`stale`/`empty` (or `error`) from `IndexManager.status()`; available RAM vs `generation.model_ram_gb`; Tesseract (cached 5 min); job counts; models loaded in this process.
- **Source viewer.** `render_page` renders the displayed page with PyMuPDF (`get_pixmap`, rotation applied) and draws only the boxes passed in: pixel = (point − page origin) × pixels per point (D-02 top-left points). Boxes outside the page (1 pt tolerance) are refused (422). Tested at 0/90/180/270°: the drawn box lands within 3 px of the word's displayed position. The UI sends only recorded provenance bboxes; with none on the page it shows the page without a box, the warning "Region unavailable …" and the extracted passage; with some missing it draws the recorded ones and says so.
- **Display honesty (UI and API).** Scores are printed as `0.812 (uncalibrated score)`, never as a percentage; the score note names `uncalibrated-heuristic-v1` and says calibrated confidence is not available (`FinalAnswer.confidence` stays empty). Raw OCR scores are labelled uncalibrated. NLI columns are labelled as the NLI model's softmax class probabilities used against uncalibrated thresholds. When a claim's semantic status differs from the final status, both are shown with the quality action(s) and reason(s); qualifications without a status change are shown too. The decision trace is labelled "rule outcomes recorded by the independent verifier … not model reasoning; no LLM chain-of-thought is requested or shown". Generator uncertainty notes are labelled as a field of the model's structured answer.
- **UI** (`ui/app.py`): sidebar health; **Documents** tab (multiple-PDF upload in one request, parser choice and force re-process, processing status polled every `ui.poll_interval_s` by an auto-refreshing fragment, per-file outcome table, rejected/duplicate messages, document manager with index state, refresh-index job, per-document page table, all extraction warnings, OCR-quality warnings, optional page preview); **Ask** tab (question, overall status with explanation and abstention reason, answer text as generated, uncalibrated answer score, claim-level verification with semantic vs quality-adjusted status, citation buttons → source viewer with citation validation, contradictions/conflicts with both sources, answer warnings, OCR quality of the evidence); **Evidence Explorer** (retrieved evidence with dense/BM25/RRF/rerank ranks and raw scores, provenance per piece incl. bbox/method/OCR score/warnings; per claim: cited/supporting/contradicting evidence, NLI per pair incl. truncation, numerical checks with operands (value, raw text, unit, evidence, page, table, row, col, period), formula, claimed vs computed, unit consistency, tolerance, outcome and proof notes, the `numbers:` trace lines, citation validation with failure reasons, recorded extraction quality, decision trace; numerical validation log; conflicts; per-stage retrieval lists, retrieval warnings, generation metadata, thresholds, NLI run details, stage timings).

### Phase 8 (stage A) — Evaluation framework (implemented 2026-11-12; awaiting review)

Stage A only: the framework was built and tested on SYNTHETIC data with fake models. **No real evaluation was run, no ground-truth label was created for the real evaluation, and no metric about TrustQA's quality has been measured.** No Phase 1–7 source file, config value or dependency changed. The schema is unchanged (still `1.1`). New code lives in `src/trustqa/evaluation/`, three new scripts, tests and docs.

**Part V §5 text not available (Known issue 53).** The annotation protocol and reporting requirements were implemented from the Phase 8 instructions. The guide says so and asks for a comparison with Part V §5.

- **Gold data (`gold.py`, `docs/annotation_guide.md`):**
  - **Format:** JSONL schema `trustqa-gold-1.0`, one `GoldQuestion` per line, Pydantic `extra="forbid"`.
  - **Fields:** `question_id`, `question`, `category` (`digital_factual`, `scanned`, `table_numerical`, `multi_document`, `insufficient_evidence`, `conflicting`, `other`; the first six match the demos), `answerable`, `gold_answer`, `answer_aliases`, `numeric_answer` (`value`, `unit`, `raw_text`, `abs_tolerance`, `rel_tolerance`), `evidence[]` (`filename`, 1-based displayed `page`, optional `bbox` in D-02 points, `quote`, `relevance` 1–3, `role` = answer, supporting or conflict), `expected_conflict`, `tags`, `annotator`, `notes`.
  - **Rules enforced:** see the annotation guide §4.
  - **Validator (`validate_gold`, `scripts/validate_gold.py`):**
    - schema errors carry line numbers; malformed JSON is an error, never dropped;
    - unique ids; duplicate question texts give a warning;
    - every evidence filename must exist in the documents folder; the validator hashes each PDF and maps filename → `doc_id` (`DOC_` + SHA-256[:16], D-03);
    - page within the page count; bbox within the displayed page;
    - quote in the PDF text layer (warning only, because scanned pages have no text layer);
    - warnings for an empty category and for a size other than 50.
  - **Templates:** `docs/annotation/questions.template.jsonl` (50 empty records that fail validation until filled in), `docs/annotation/references.template.jsonl`, `data/eval/dataset.example.yaml`.
  - **Second annotator (`agreement_report`):** Cohen's kappa for answerable, category and expected_conflict; mean Jaccard of evidence pages; EM and F1 between the two gold answers; numeric agreement. With one annotator the report states "only one annotator: not computable".
- **References (`references.py`):**
  - CER/WER `transcription` records (manually checked; `checked` must be `true`);
  - `table` grids;
  - `extraction_failure` labels;
  - post-run `claim_judgements` (`export_claims_for_judgement` writes claims with their cited evidence but **without** the system status, to avoid anchoring).
- **Gold separation:** the runner gets `RunQuestion(question_id, question, category, tags)` from `load_run_questions` only. Gold answers, evidence, aliases and notes are read only by `evaluate.py`. Run outputs and the manifest hold the gold file's path and SHA-256 only. A test plants canary strings in the gold aliases, notes and annotator, and proves that none reaches any LLM request, retrieval query or saved output.
- **Runner (`runner.py`, `scripts/run_eval.py run`):**
  - **Not the API:** it calls `Retriever.search` → `generate_answer` → `verify_answer_report`.
  - **Raw outputs:** one file per question per variant (`data/eval/runs/<run_id>/<variant>/questions/<qid>.json`), saved atomically after each stage. Each holds evidence, per-stage retrieval lists, the `GeneratedAnswer` (claims, LLM usage, digest), the `VerificationReport` (statuses, NLI, numerical checks, citations, conflicts, traces), timings, available RAM and errors with stage and traceback.
  - **Resume:** a finished question is skipped; an interrupted one continues from its last saved stage. Errors are kept unless `--retry-errors` is given.
  - **`--until retrieval|generation`:** stops after that stage.
  - **`manifest.json`:** git commit, branch and dirty files; Python, platform, package and Tesseract versions; dataset (gold path and SHA-256, PDF hashes); per variant the configuration hash and the configured model ids, revisions and digest; workspace fingerprints and index build ids; every invocation with its argv.
  - **Per-variant `config.json`:** frozen on first use. A changed configuration or a changed gold file for an existing run id is refused.
- **Workspaces (`workspace.py`):** documents are processed once per workspace, in `data/eval/workspaces/<name>-<fingerprint>/`, never the repo `data/`.
  - The fingerprint hashes the corpus SHA-256s, the ingestion/OCR/chunking/index settings and the transform.
  - Ingestion is resumable (`ingestion.jsonl`), and failed documents are recorded.
  - Each workspace writes `documents.json` (filename → `doc_id`, page types, timings, warnings), `index_report.json` and `workspace.json`.
  - **Workspaces:**
    - `docling`;
    - `pymupdf`;
    - `docling_flat_tables` (copy + `flatten_tables`);
    - `docling_degraded_ocr`: degraded copies of the documents in the manifest's `degrade_documents`, or else of every document with a SCANNED or MIXED page in `docling` (chosen from page types, never from gold); the other documents are copied;
    - `docling_consistent` (copy without `conflicting_documents`);
    - `docling_section_path` (copy, `index_section_path: true`).
- **Ablations (`ablations.py`):** 15 named variants of one pipeline. Each changes one factor relative to `trustqa_full`, which unit tests check by diffing the full configurations.

  | Ablation | Variant(s) |
  | --- | --- |
  | 1 | `basic_rag` |
  | 2 | `parsing_basic` |
  | 3 | `retrieval_dense`, `retrieval_bm25` |
  | 4 | `retrieval_no_rerank` |
  | 5 | `tables_flattened` |
  | 6 | `no_verification` vs `verify_nli_only` |
  | 7 | `verify_nli_only` vs `trustqa_full` |
  | 8 | `citations_unvalidated` |
  | 9 | `no_abstention` |
  | 10 | `ocr_degraded` |
  | 11 | `corpus_consistent` |
  | extras | `quality_aware_off` (Known issue 30), `index_section_path` (D-25) |

  Kinds:
  - `verify_replay`: re-verifies the base run's saved evidence and generated answer; no retrieval, no LLM call. Ablation 7 swaps in a numbers-off validator by injection, with no Phase 6 code change.
  - `derived`: a deterministic view of the base outputs, recomputed at scoring time, with no model at all.
  - **Re-ingestion:** only ablations 2, 5 and 10, plus the corpus change (11) and the index-text change (D-25).
- **Basic RAG (`baseline.py`, D-39 proposal):** same LLM client, model, digest, temperature, seed, `num_ctx` and `num_predict`; same final evidence count (`reranker_top_k` 5) and context budget; dense retrieval only. Plain prompt `baseline-rag-v1` (own cache namespace), JSON `{"answer"}`, with the abstain token `INSUFFICIENT_EVIDENCE`. No claims, no verification, no citations.
- **Transforms (`transforms.py`):**
  - `flatten_tables` replaces each `TableRecord` with paragraph `ElementRecord`s (one per page, row text linearised, provenance and warnings kept, info warning `FLATTENED_TABLE`). It puts the flattened text into the page's `text_representation` in place of the Markdown, so the citation region check stays comparable. It removes chunks so the gate re-chunks.
  - `degrade_pdf` produces an image-only copy: 110 dpi, grayscale, blur 0.8, Gaussian noise σ = 12, JPEG quality 35, seed 42.
- **Views (`views.py`):** one `QuestionView` per raw output whatever the variant, so every variant is scored by the same code.
  - **Delivered answer:** empty when the system abstained.
  - **Delivered citations:** TrustQA delivers only valid citations; the unvalidated and no-verification views deliver all generated citations.
- **Metrics (`metrics.py`, `calibration.py`):** plain Python and numpy, no package added.
  - **Retrieval** (page level, each gold page counted once): Recall/Precision/nDCG@{1,3,5}, MRR.
  - **Answers:** EM and token F1 (SQuAD normalisation; delivered and generated); numerical accuracy with an independent number reader (accounting negatives, scale words, number words, tolerances).
  - **Citations:**
    - claim support rate (system);
    - citation precision and recall;
    - document, page and region correctness (overlap ≥ 0.5 of the smaller box, plus mean IoU);
    - unsupported claim rate (system; human with judgements);
    - validator vs gold agreement.
  - **Verification:** claim-level classification report (per-class P/R/F1, macro-F1, confusion, kappa); contradiction detection P/R at question level (unresolved conflicts; also counting resolved ones).
  - **Abstention:** abstention accuracy, coverage, selective accuracy; ECE (10 equal-width bins) and Brier of the uncalibrated answer score, against correctness of the generated answer, over questions with claims.
  - **Optional calibration:** cross-validated isotonic (PAV) and Platt (Newton), 5-fold, stratified, seed 42, out-of-fold only. Labelled a pilot and never written to `FinalAnswer.confidence`; tests assert `confidence` and `calibration_method` stay `None`.
  - **Document processing:** CER/WER (Levenshtein, micro and per page) on a page's plain text (elements + linearised tables); table cell accuracy and shape match; extraction-failure detection P/R (flag = warning/error-severity warning on the page).
  - **Performance:** per-stage, total and uncached-generation latency; tokens; ingestion stage timings per workspace. Cost is not computable (local model).
  - **Statistics:** percentile bootstrap 95% interval (2,000 resamples, seed 42); paired bootstrap differences for every ablation.
  - **Not computable:** every metric that cannot be measured is reported as `computable: false` with the reason.
- **Evaluation (`evaluate.py`, `report.py`, `scripts/run_eval.py evaluate`):** writes `metrics.json`, `report.md` and `per_question.csv`.
  - **What the report states:** synthetic data (when it is); the gold hash at run time vs now; the number of annotators and their agreement; the commit and dirty flag; versions; observed model digests and revisions; failed questions and documents by name; the correctness rule. Correctness: unanswerable → incorrect if answered; numeric gold → numeric match; otherwise EM or F1 ≥ 0.5 (configurable).
  - **Corpus-aware gold:** gold pages and expected conflicts are restricted to the documents in the variant's workspace, so ablation 11's consistent corpus expects no conflict.
- **Runtime estimates (`estimate_variant`, `estimate_plan`, `scripts/run_eval.py plan`):** low–high ranges from measured stage costs (§7.2–§7.7), with the unmeasured ones labelled ASSUMPTION (OCR per page, PyMuPDF per page, index per page). The user's 1.5–2 min per question is the floor for a full question. `PROPOSED_SCHEDULE` lists stages S0–S8. `plan` loads no model.
- **Demos (`demos.py`, `scripts/run_demo.py`):** six demonstrations with configurable PDFs and question, each in its own work directory, through the same library calls as the API.
  - **Expectation check** (reported as met or NOT met): digital = VERIFIED; scanned = answered with a valid citation to OCR evidence; table = answered with a matched NumericalCheck; multi-document = valid citations from ≥ 2 documents; insufficient = INSUFFICIENT_EVIDENCE; conflicting = conflict records and not VERIFIED unless every conflict is resolved.
  - **Modes:** `--check` validates the inputs without loading a model; `--synthetic DIR` uses SYNTHETIC PDFs. All six need the user's real documents for the real demonstration.

**Review round 1 (2026-11-12): gold schema `trustqa-gold-1.1` (Part V §5 and spec §12.4 texts supplied by the user).** Backward compatible: `trustqa-gold-1.0` records stay valid, and a 1.0 record may not use 1.1-only fields.

- **Answer type:** `answer_type` ∈ answerable / unanswerable / false_premise / contradictory. The boolean `answerable` is derived; if both are given they must agree. `contradictory` requires a `conflict` with interpretation `unresolved`. All three non-answerable types are scored as "should abstain"; metrics are also broken down by answer type and by tag.
- **Evidence tables:** evidence items gain optional `table_id` (label as printed), `table_index` (0 = topmost on the page) and `cells[]` (row, col, text, row/col label). Cells require a table reference; cell text is checked against the text layer (warning).
- **Expected claims:** `expected_claims[]` (claim_id, text, label SUPPORTED / CONTRADICTED / INSUFFICIENT_EVIDENCE, page refs). Scoring aligns each system claim to at most one expected claim (`metrics.align_claims`: one-to-one greedy; token F1 ≥ 0.5; numbers must be identical when either claim has any), labelled an AUTOMATIC PROXY.
  - Gives claim-level classification and expected-claim recall.
  - Post-run claim judgements label only the claims left unmatched (fallback); the label sources are counted in the report.
- **Numbers:** `numeric_answer` gains `expected_result` (1.0 `value` still accepted; both must agree), `operands[]` (name, value, unit, raw_text, file, page, table_id/index, row, col, period) and `formula`. The formula evaluator is restricted (AST: + - * / unary, numbers, names, `abs`).
  - Validator: unknown names → error; result outside tolerance → warning; operand raw text not on the page → warning.
  - New metrics: `numerical_operand_recall` (gold operands among the operands of the system's MATCHED checks: same file, page and printed value) and `numerical_accuracy_grounded` (result correct AND all operands used).
- **Conflicts:** `conflict` = sources[≥2] (file, page, verbatim value, period, date, unit, definition) + interpretation (unresolved or different_period / unit / definition / scope / population / version, or other_resolved) + explanation; it implies `expected_conflict`.
  - New metrics: `conflict_interpretation_accuracy` (resolved vs unresolved), `..._fine` (the kind, read from the verifier's "different …" resolution text; keyword mapping, labelled) and `conflict_source_recall`.
  - Ablation 11: a contradictory question whose conflicting source is not in the corpus is excluded from that corpus's abstention metrics, with the reason reported.
- **Adjudication:** `disagreements` lists the differing scored fields per question. `validate_gold.py --write-adjudication-template` writes one empty decision per disagreement (primary / secondary / custom + record, adjudicator, rationale), with manifest key `adjudication`.
  - `apply_adjudication` errors on any undecided disagreement and on a change of the question text.
  - `scoring_gold` (used by `evaluate_run`) refuses to score until every disagreement is decided. Agreement before adjudication and the decisions are reported. A second annotator may cover a subset.
- **Spec §12.4:**
  - every `Ablation` states exactly what it changes (basic RAG: five components at once, listed in the report);
  - optional calibration uses document-grouped folds (connected components of questions sharing a gold document; `calibration.group_folds`);
  - every report states "ground truth: human annotation; no LLM-as-judge", labels the F1 ≥ 0.5 correctness rule as an AUTOMATIC PROXY, and states the pilot sample size and the no-generalisation limitation.
- **Files and tests:** template regenerated (50 empty 1.1 records); `docs/annotation/adjudication.template.jsonl` added; annotation guide rewritten for 1.1; README updated. Synthetic test gold moved to 1.1 (S06 is now `contradictory` with a structured conflict, S03 has operands + cells, expected claims everywhere).

- **Other changes:** `.gitignore` adds `data/eval/workspaces/*`, `data/eval/demos/*` and `data/eval/documents/*`. The user's PDFs are not versioned; the gold JSONL is.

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
create_chunks(document, pages, elements, tables, config=None, counter=None,
              child_counter=None) -> ChunkingResult       # spec §10, no I/O; raises TraceabilityError
                                                          # D-22: child_counter sizes children (max over tokenizers)
chunk_document(doc_id, config=None, counter=None, write=True,
               child_counter=None) -> ChunkingResult      # reads extracted JSONL, writes
                                                                                  # chunks.jsonl + chunks_manifest.json
chunk_all(config=None, counter=None) -> list[ChunkingResult | Exception]
load_chunks(doc_id, config=None) -> list[ChunkRecord]
ChunkingResult: doc_id, chunks, exclusions, tokenizer_id, tokenizer_exact, warnings, output_dir, manifest,
                child_tokenizer_id, child_tokenizer_exact, tokenizers;  .parents, .children

# trustqa.chunking.tokenization
get_token_counter(cfg: ChunkingConfig, cache_dir=None) -> TokenCounter   # memoised; raises ModelLoadError if the
                                                                          # tokenizer is unavailable and approx disabled
TokenCounter protocol: .tokenizer_id, .is_exact, .count(text) -> int ;  HFTokenCounter, ApproxTokenCounter,
    MaxTokenCounter(members)                                              # D-22
get_child_token_counter(cfg, cache_dir=None) -> TokenCounter ; child_tokenizer_id_for(cfg) -> str
ChunkingConfig.child_tokenizer_ids -> list[str]                           # tokenizer_id + child_budget_tokenizers

# trustqa.chunking.normalize / segmentation / chunker / traceability
normalize_text(text) -> str ; find_exclusions(elements, page_count, cfg) -> list[Exclusion]
sentence_spans(text) -> list[(start, end)] ; windows(text, counter, budget, overlap) -> list[Window]
order_items(elements, tables) -> list[ElementRecord | TableRecord]
table_slice(data: TableData, start, end, fallback_page) -> TableData
verify_chunks(chunks, document, pages, elements, tables, excluded_ids, child_budget) -> list[str]
```

Per-document outputs: `extracted_dir/<doc_id>/chunks.jsonl` and `chunks_manifest.json`.

Phase 4 public API:

```python
# trustqa.retrieval (spec §10)
build_index(config=None, doc_ids=None, rebuild=False) -> BuildReport
retrieve(query, config=None, query_id=None) -> list[EvidenceRecord]   # raises RetrievalError, IndexError_,
                                                                      # IndexConsistencyError (stale index)
# trustqa.retrieval.lifecycle
IndexManager(config=None, embedder=None, reranker=None, counter=None):
    refresh() / add_documents(doc_ids) / delete_documents(doc_ids) / rebuild_document(doc_id, rechunk=False)
    / rebuild(rechunk=False) -> BuildReport
    status() -> StalenessReport ; load_current() -> IndexBuild ; current_build_id() -> str | None
BuildReport: index_build_id, parent_build_id, changed, full_rebuild, added, replaced, removed, unchanged,
             rechunked{doc: reasons}, failed{doc: error}, over_length, counts, model_limits, timings_s
StalenessReport: index_build_id, settings_changed, stale_documents{doc: reasons}, not_indexed, .is_stale

# trustqa.retrieval.retriever
Retriever(config=None, embedder=None, reranker=None, manager=None):
    search(query, query_id=None) -> RetrievalResult   # .evidence .dense .bm25 .fused .reranked .warnings
                                                      # .timings_s .models
    retrieve(query, query_id=None) -> list[EvidenceRecord]
    assert_evidence_current(evidence) -> None         # raises StaleEvidenceError

# trustqa.retrieval.gate
chunk_status(cfg, doc_id) -> ChunkStatus ; ensure_chunks_current(cfg, doc_ids=None, counter=None, force=False)
    -> list[GateResult] ; verify_model_limits(cfg, embedder, reranker=None) -> dict   # raises ModelLoadError
exact_counters(cfg, counter=None, child_counter=None) -> (parent, child)            # raises ModelLoadError
check_budget_coverage(cfg) -> None                                                  # raises ConfigError (D-22)

# components
bm25_tokenize(text) -> list[str] ; index_text(chunk, with_section_path=False) -> str
rrf_fuse(rankings: {stage: [RankedHit]}, k, top_k) -> list[FusedHit] ; rank_scored(pairs, top_k)
DenseIndex(dim) ; BM25Index(k1, b) ; IndexBuild ; get_embedder(cfg) ; get_reranker(cfg)
Embedder / Reranker protocols (models.py): tests inject deterministic fakes
```

Phase 5 public API:

```python
# trustqa.generation (spec §10)
generate_answer(question, evidence, config=None, *, client=None, retriever=None) -> GeneratedAnswer
    # checks freshness with retriever.assert_evidence_current (a Retriever is created if none is given;
    # no models load); raises StaleEvidenceError, GenerationError, LLMOutputError, LLMTimeoutError,
    # LLMUnavailableError, ModelLoadError, ResourceLimitExceeded
AnswerGenerator(config=None, client=None, *, assert_current=None, parent_lookup=None)
    .generate(question, evidence, query_id=None, answer_id=None) -> GeneratedAnswer
GeneratedAnswer: answer_id, query_id, question, answer_text, status: DraftStatus, model_reported_status,
    status_mismatch, claims[ClaimRecord], conflicts[ConflictRecord], uncertainty_notes, evidence_ids,
    evidence_aliases{E<n>: evidence_id}, omitted_evidence_ids, evidence_quality{evidence_id: [ExtractionWarning]},
    warnings, index_build_id, generation: GenerationMetadata, timings_s;  .llm_calls
DraftStatus: ANSWERED | CONFLICTING_EVIDENCE | INSUFFICIENT_EVIDENCE      # derived in code, not verification

# trustqa.generation.llm_client
OllamaClient(config=None, *, http=None, cache=None, use_cache=None, sleep=time.sleep,
             ram_probe=available_ram_bytes, env=None)
    .complete(LLMRequest) -> LLMResponse ; .unload() -> bool ; .model_info() -> dict ; .describe() -> dict
LLMRequest(purpose, system, user, json_schema) ; LLMResponse (content, tokens, durations, cache_hit, warnings, raw, .usage())
ResponseCache(root).key(model_id, prompt_version, request) / .get / .put / .path
LLMClient protocol: complete(request) -> LLMResponse, unload() -> bool        # tests inject FakeLLM

# trustqa.generation.prompts
PROMPT_VERSION = "v2"; ANSWER_SYSTEM_PROMPT; DECOMPOSITION_SYSTEM_PROMPT; ANSWER_SCHEMA; DECOMPOSITION_SCHEMA
render_evidence(evidence, budget_tokens, parent_lookup=None, include_parent_context=False) -> EvidenceContext
build_answer_request(question, ctx) / build_decomposition_request(question, answer, ctx) -> LLMRequest
parse_output(resp, AnswerDraft | DecompositionDraft)          # raises LLMOutputError
quality_notes(ev) / quality_warnings(ev) ; answer_overhead_tokens(question)

# trustqa.generation.claim_decomposer
build_claims(draft_claims, answer_id, answer_text, ctx) -> (list[ClaimRecord], list[ExtractionWarning])
ClaimDecomposer(mode="inline"|"llm", client=None).decompose(question, answer_text, inline_claims, answer_id, ctx)
number_tokens(text) -> list[str] ; unit_tokens(text) -> list[str]
check_answer_text(answer_text, question, claims, ctx) -> list[ExtractionWarning]   # NUMBER_/UNIT_NOT_VERBATIM
verbatim_warnings(text, haystack, *, location, scope, claim_id=None, cited=()) -> list[ExtractionWarning]
```

Phase 6 public API:

```python
# trustqa.verification (spec §10)
verify_answer(generated, evidence, config=None, *, retriever=None, nli=None, pages=None) -> FinalAnswer
verify_answer_report(...same...) -> VerificationReport      # + uncalibrated scores, thresholds, NLI details
ask_trustqa(question, config=None, *, retriever=None, client=None, nli=None, pages=None) -> FinalAnswer
ask_trustqa_report(...same...) -> VerificationReport
AnswerVerifier(config=None, nli=None, *, pages=None, release_models=None).verify(generated, evidence, stale=None)
VerificationReport: final_answer, claims[ClaimReport(claim_id, status, score, score_factors, nli_cpu_seconds,
    truncated_pairs)], answer_score, score_method, thresholds, nli{model_id, revision, id2label, max_length,
    pairs, truncated_pairs, cpu_seconds, cpu_seconds_per_claim}, timings_s

# trustqa.verification.nli_verifier
get_nli_model(cfg) -> HFNLIModel ; label_map_from_config(id2label) -> {int: NLILabel}   # raises ModelLoadError
HFNLIModel: .labels .id2label .max_length .pair_length(premise, hypothesis) .predict(pairs) .revision .unload()
NLIVerifier(model).run(jobs: [NLIJob]) -> NLIRun ; NLIModel protocol (tests inject FakeNLI)

# trustqa.verification.numerical_validator
parse_unit(s) -> Unit | None ; units_compatible(a, b) -> bool | None ; words_to_number(s) ; periods_in(text)
extract_quantities(text, locale='en') -> [Quantity] ; evidence_operands(ev, min_ocr_conf) -> [Operand]
NumericalValidator(vcfg).operands(evidence) / .check_claim(claim, cited, operands) -> ClaimNumericResult

# trustqa.verification.citation_validator / contradiction_detector / confidence_calibrator
stored_pages(extracted_dir) -> PageSource ; CitationValidator(pages).validate(claim, evidence_by_id, support,
    stale) -> (citations, warnings)
ContradictionDetector(vcfg, numbers).detect(claim, evidence, nli, operands, supporting, answer_id, start)
HeuristicScorer().claim_score(ClaimFeatures) / .answer_score(scores) / .calibrated_confidence(score) -> None
```

All spec §10 functions are now implemented (`verify_answer` and `ask_trustqa` in Phase 6).

Phase 7 public API:

```python
# trustqa.api
create_app(service=None, *, config=None, jobs=None, allowed_hosts=LOOPBACK_HOSTS, ollama_http=None,
           ram_probe=None) -> FastAPI
TrustQAService(config=None, *, embedder=None, reranker=None, llm_client=None, nli=None, pipeline=None)
    .stage_upload(filename, stream) -> UploadedFile ; .staged(upload_id) -> StagedUpload ; .cleanup_staging()
    .ingest(ctx, upload_ids, force=False, parser=None) -> IngestResult ; .refresh_index(ctx) -> IndexResult
    .retrieve(ctx, query) -> RetrieveResult ; .ask(ctx, question) -> AskResult
    .list_documents() -> DocumentList ; .document_detail(doc_id) -> DocumentDetail
    .render_page(doc_id, page_num, bboxes, dpi=None) -> (png_bytes, meta)
JobManager(workers=1, max_queued=20, history=100).submit(kind, fn, params) -> JobStatus  # raises QueueFull
    .get(job_id) / .list(include_results=False) / .counts() / .shutdown()
health_report(service, jobs, *, ollama_http=None, ram_probe=available_ram_bytes) -> HealthResponse
safe_filename(name) -> str

# trustqa.ui
TrustQAClient(base_url, *, http=None, timeout_s=30): health, documents, document, upload, process, refresh_index,
    retrieve, ask, job, jobs, page_image            # raises APIError(status, code, message, details)
main(client=None)                                  # the Streamlit page
```

Phase 8 (stage A) public API:

```python
# trustqa.evaluation.gold
load_gold(path) -> (list[GoldQuestion], list[Issue]) ; validate_gold(gold, documents_dir, *, expected_size=50,
    check_quotes=True) -> ValidationReport ; scan_documents(dir) -> ({filename: DocumentInfo}, issues)
run_questions(golds) -> list[RunQuestion] ; agreement_report(primary, secondary|None) -> dict ; template_record(qid)
# trustqa.evaluation.references
load_references(path) ; load_judgements(path) ; export_claims_for_judgement(outputs, run_id, variant, path) -> int
# trustqa.evaluation.metrics / calibration
recall_at_k / precision_at_k / ndcg_at_k(ranked_units, gold_units, k) ; reciprocal_rank ; exact_match ; token_f1 ;
numeric_correct(answer, value, unit, abs_tol, rel_tol) ; classification_report ; binary_pr ; cohen_kappa ;
abstention_metrics ; bbox_overlap ; cer / wer ; table_structure ; latency_summary ; bootstrap_ci ; paired_difference
ece ; brier ; reliability_bins ; Isotonic ; Platt ; cross_validated_calibration(scores, labels, method, k, seed)
# trustqa.evaluation.ablations
VARIANTS ; WORKSPACES ; ABLATIONS ; required_variants(names) ; required_workspaces(names) ;
estimate_variant(name, n, pages=, scanned_pages=) ; estimate_plan(names, counts, pages=, scanned_pages=)
# trustqa.evaluation.runner / workspace / evaluate / demos
load_run_questions(gold) -> list[RunQuestion]
EvalRunner(run_dir, dataset, *, workspace_root, models=Models(), base_overrides=None, env=None)
    .run(variants, *, question_ids=None, categories=None, default_subsets=False, limit=None, until="verification",
         retry_errors=False) -> {variant: {questions, done, skipped, errors}}
WorkspaceBuilder(root, dataset, ...).build(name) -> Workspace ; load_manifest(path) -> DatasetManifest
evaluate_run(run_dir, dataset, *, variants=None, f1_threshold=0.5, calibrate=True, write=True) -> dict
run_demo(name, pdfs, question, workdir, *, models=None, ...) -> summary ; check_expectation(name, report, evidence)

# trustqa.evaluation (review round 1 additions)
gold: AnswerType ; GoldQuestion.conflict_filenames() / documents() / page_refs() ; eval_formula(formula, values)
      disagreements(primary, secondary) -> {qid: [fields]} ; AdjudicationDecision ; load_adjudication(path)
      adjudication_template(primary, secondary) ; apply_adjudication(primary, secondary, decisions) -> AdjudicationResult
      scoring_gold(dataset) -> (golds, {agreement, adjudication, annotators})      # raises while undecided
metrics: align_claims(system, expected, threshold=0.5) ; conflict_kind(resolution)
calibration: group_folds(groups, k, seed) ; cross_validated_calibration(..., groups=None)
evaluate: document_groups(golds) ; operand_recall(gold_operands, system_operands) ; not_applicable(g, corpus)
```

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
| faiss-cpu 1.15.1, rank-bm25 0.2.2, sentence-transformers 6.2.0 | as listed | **Laptop: installed, tested (Phase 4, 2026-11-04)**; transformers 5.22.1 and torch 2.15.0+cpu now exercised by the real embedder and reranker |
| psutil 7.2.2 | not declared | Installed transitively; used only by `scripts/measure_model_memory.py` (Phase 5 uses the standard library for its RAM check) |
| httpx 0.28.1 | 0.28.1, **runtime** (moved from the development section and the `[dev]` extra on 2026-11-04, approved; version unchanged, nothing installed; `pip check`: no broken requirements) | Installed, tested: `generation.llm_client` (mocked transport in tests; live calls 2026-11-04, §7.4) |
| google-genai 2.34.0 | — | Installed and pinned on 2026-11-04 for the Gemini attempt, then **reverted the same day** (D-01 reopened): pins removed, the package and the 9 packages it alone pulled in uninstalled, `pip check` clean |
| sentencepiece | see requirements.txt | Laptop: installed; used by the DeBERTa-v3 tokenizer (Phase 6) |
| fastapi 0.162.0 (starlette 1.10.0), uvicorn 0.54.0, streamlit 1.66.1 | as listed | **Laptop: exercised (Phase 7, 2026-11-06)**: API and UI tests; real servers started (§7.6). No package added or changed |
| python-multipart 0.0.33 | 0.0.33, **runtime** (declared 2026-11-06, approved: `requirements.txt` `python-multipart==0.0.33`, `pyproject.toml` `python-multipart>=0.0.9`; version unchanged, nothing installed; already in `requirements-lock.proposed.txt`; `pip check`: no broken requirements) | Installed (also required by streamlit); used by FastAPI `UploadFile`/`Form` in the API |

Install footprint: the Docling + torch install used about 6 GB of disk in the sandbox (PyPI torch on Linux includes CUDA libraries). On the target laptop (Windows, CPU-only torch `2.15.0+cpu`) the `.venv` is **1.76 GB**.

**System requirement:** Tesseract executable (sandbox: 5.3.4 with `eng` and `osd`; target laptop: **5.4.0.20240606** with `eng` and `osd`, see §6.2).

**Models:**

| Purpose | Model | Status |
| --- | --- | --- |
| Layout | `docling-project/docling-layout-heron` (from Docling's `LayoutOptions` default) | Not downloadable in the sandbox. **Laptop: downloaded (164 MB) and exercised** by the real conversion test and the demo run (2026-11-04) |
| Tables | Docling TableFormer, `ACCURATE` mode (`docling-project/docling-models`) | Not downloadable in the sandbox. **Laptop: downloaded (342 MB) and exercised** (2026-11-04) |
| Chunking tokenizer | `BAAI/bge-small-en-v1.5` tokenizer | Unavailable in the sandbox (labelled estimate `approx-wordpiece-v1` used there). **Laptop: downloaded (0.9 MB, tokenizer files only) and used**: every demo chunk manifest has `tokenizer_exact: true` (2026-11-04) |
| Embeddings | `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | **Laptop: downloaded (cache folder now 129 MB incl. the tokenizer) and used** (2026-11-04). dim 384, `max_seq_length` 512, tokenizer `model_max_length` 512, ST prompts empty |
| Reranker | `BAAI/bge-reranker-base`, revision `2cfc18c9415c912f9d8155881c133215df768a70` | **Laptop: downloaded (1.1 GB) and used** (2026-11-04). XLM-RoBERTa tokenizer, `model_max_length` 512, `max_seq_length` 512, `num_labels` 1, activation `Sigmoid` |
| NLI | `cross-encoder/nli-deberta-v3-large`, revision `bab4bc7178836f731dcfd18c06ca9def0a137712` | **Laptop: downloaded by the user (2026-11-05): `model.safetensors` 1,740,312,740 bytes + config/tokenizer; loaded offline and used.** Only the needed files are cached (no ONNX). First load 53.5 s (cold), later 4.1–4.7 s. Peak working set 3,230 MB (§7.5) |
| Generator | **`qwen3:4b-instruct-2507-q4_K_M` via Ollama 0.40.14**, digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0` (D-01) | Laptop: pulled 2026-11-04 (2.50 GB) into Ollama's own store; benchmarked (§7.4). Also pulled for the benchmark: `qwen2.5:7b-instruct-q4_K_M` (4.68 GB, digest `845dbda0…`). `llama3:latest` (pre-existing) untouched |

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
| sentence-transformers 6.2.0 | `SentenceTransformer(name, *, device, cache_folder, revision, local_files_only, …)`; `encode(..., prompt=, batch_size=, normalize_embeddings=, convert_to_numpy=, show_progress_bar=)`; `get_sentence_embedding_dimension` is **deprecated** (FutureWarning) → `get_embedding_dimension`; `CrossEncoder.max_length` is **deprecated** → `max_seq_length`; `CrossEncoder.predict(pairs, batch_size=, convert_to_numpy=)`; default `activation_fn` for 1 label is `Sigmoid` | New names used; scores recorded with their activation |
| bge-small-en-v1.5 (ST config) | `prompts = {"query": "", "document": ""}`; modules Transformer → Pooling → Normalize | Query instruction is configured explicitly (`models.embedding.query_prompt`) |
| faiss-cpu 1.15.1 | `IndexIDMap2` supports `add_with_ids`, `remove_ids`, `reconstruct`; `search` pads with id `-1` when k > ntotal; `serialize_index` / `deserialize_index` round-trip `IndexIDMap2` | `-1` dropped; Python writes the bytes (no FAISS path handling) |
| rank-bm25 0.2.2 | `BM25Okapi` idf = `log((N−n+0.5)/(n+0.5))`: **0** for a term in exactly half the corpus (e.g. 1 of 2 chunks), negative above (floored to ε·mean idf) — verified: scores `[0.0, 0.0]` for a matching term in a 2-document corpus | Positive Lucene idf (D-21) |
| Ollama 0.40.14 (docs at git tag `v0.40.14` + local probes) | `/api/chat` with `stream:false`, `format` = JSON schema, `options` {`temperature`, `seed`, `num_ctx` (documented default 2048), `num_predict`}; response has `prompt_eval_count` (total, including cached), `prompt_eval_cached_count`, `eval_count`, `load/prompt_eval/eval/total_duration` (ns), `done_reason`; **no truncate flag on chat/generate** (only `/api/embed`), **`/api/tokenize` returns 404**; `/api/tags` gives digests; `/api/ps` gives loaded size; `keep_alive: 0` unloads | Explicit `num_ctx`; pre-call budget check + post-call `PROMPT_POSSIBLY_TRUNCATED`; digest recorded and checked |
| huggingface_hub 1.33.0 | `snapshot_download(repo, local_files_only=True)` returns the cached snapshot dir named by commit hash; `try_to_load_from_cache` | Used to record revisions and to skip model tests when not cached |
| cross-encoder/nli-deberta-v3-large (config + tokenizer, laptop 2026-11-04) | `model_type deberta-v2`, `architectures [DebertaV2ForSequenceClassification]` (provided by transformers 5.22.1), `num_labels 3`, **`id2label {0: contradiction, 1: entailment, 2: neutral}`**, `max_position_embeddings 512`, `position_buckets 256`, 24 layers × 1024; tokenizer `DebertaV2Tokenizer`, `model_max_length 512`; sample claim+evidence pair 29 tokens | Labels read by name from the config; limit 512; compatible as far as checkable without the weights |
| transformers 5.22.1 / torch 2.15.0 (for NLI) | `AutoModelForSequenceClassification.from_pretrained(name, revision=, cache_dir=, local_files_only=)`; tokenizer `__call__(text, text_pair, truncation=, max_length=, padding=, return_tensors=)`; models return logits (softmax applied by TrustQA); `torch.jit.script` emits a FutureWarning on import | Used directly instead of sentence-transformers `CrossEncoder`, for explicit label, softmax and truncation control |
| huggingface_hub (partial snapshot, laptop 2026-11-05) | `snapshot_download(local_files_only=True)` reports the NLI snapshot as incomplete (9 files missing: ONNX variants etc., deliberately not downloaded) and the Phase 4 `resolve_revision` returned `None` | `HFNLIModel.revision` reads the commit from the cached `config.json` path (`try_to_load_from_cache`): `bab4bc71…` recorded in every `NLIResult` |

| fastapi 0.162.0 / starlette 1.10.0 (Phase 7) | `FastAPI(..., lifespan=, openapi_tags=)` (a new `telemetry` parameter exists, unused); `UploadFile` = starlette's (`filename`, `file`, `size`, `headers`); multipart parts are spooled to a temporary file **before** the handler runs; `fastapi.testclient` emits `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2` | Upload size checked from `Content-Length` in a middleware before parsing, plus a running byte limit; the test warning is suppressed in `tests/api_builders.py` only (Known issue 42) |
| streamlit 1.66.1 (Phase 7) | `st.fragment(run_every=)`, `st.tabs`, `st.container(border=)`, `st.code(wrap_lines=)`, `st.file_uploader(accept_multiple_files=, type=)`; `streamlit.testing.v1.AppTest.from_function(script, kwargs=)` passes objects in process; `FileUploader.set_value([(name, bytes, mime)])`; **AppTest refuses clicks on disabled widgets**, like a browser | The client is injected through `main(client=...)`; tests rerun after typing before clicking |
| pymupdf 2.1 (Phase 7) | `page.rect` is the displayed (rotated) page; `get_pixmap(matrix=Matrix(z, z))` renders the displayed page | Highlight pixels = (D-02 points − page origin) × pixmap/page size; verified at 0/90/180/270° |

### 6.2 Target laptop environment (verified 2026-11-04)

| Item | Value |
| --- | --- |
| OS | Windows 11 Home Single Language 10.0.26200, AMD64 |
| CPU / GPU | AMD Ryzen 7 7730U, 8 cores / 16 threads; AMD Radeon integrated graphics (no CUDA, so CPU-only) |
| RAM / disk | 14.8 GB usable RAM; about 87 GB free on C: |
| Python | 3.12.10, venv at `.venv` (3.11 lacks a wheel for the pinned `numpy==2.5.4`, which needs Python ≥ 3.12) |
| Packages | `pip install -r requirements.txt` + `pip install -e ".[dev]"`; all 21 pins installed exactly; `pip check`: no broken requirements. Indirect packages differing from the Linux lock: `pyarrow` 26.0.1 (lock 26.0.0), `soupsieve` 4.0 (lock 3.0.4); CUDA/`triton` packages absent, `colorama`/`pywin32` added |
| Tesseract | 5.4.0.20240606 (UB Mannheim build) at `C:\Program Files\Tesseract-OCR`, on the user PATH; languages `eng`, `osd` |
| Model cache | `C:\Users\depka\.cache\huggingface\hub` (`paths.model_cache_dir: null`, library default); about 506 MB added by the Phase 3 verification, about 1.23 GB more in Phase 4 (embedder 128 MB + reranker 1.1 GB) |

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

### 7.2 Phase 4 results (target laptop, 2026-11-04)

Environment as in §6.2: Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606, CPU only. Models: `BAAI/bge-small-en-v1.5` @ `5c38ec7c…`, `BAAI/bge-reranker-base` @ `2cfc18c9…` (downloaded this session, about 1.23 GB; the NLI model was not downloaded).

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `pytest -m "not integration"` | **367 passed, 2 skipped, 58 deselected** in 34.3 s (skips: the two real-Docling tests, offline) |
| `HF_HUB_OFFLINE=1` + `pytest tests/unit/retrieval` | 23 passed |
| `HF_HUB_OFFLINE=1` + `pytest tests/integration/test_retrieval_lifecycle.py` | 18 passed (fake models, real files, no network) |
| `HF_HUB_OFFLINE=1` + `pytest tests/integration/test_retrieval_models.py` | **5 passed** in 116.7 s (real embedder and reranker from the local cache; offline proves no download) |
| `pytest -p no:cacheprovider` (full suite, network allowed, no HF offline variable) | **425 passed, 2 failed, 0 skipped** in 220.6 s; 4 warnings (Docling deprecations) |

**The 2 failures are pre-existing, not caused by Phase 4.** `tests/integration/test_chunking_pipeline.py::test_manifest_records_config_tokenizer_and_inputs` and `::test_chunk_script` assert `tokenizer_exact is False`. That assumes the BGE tokenizer is *not* available, which was true in the sandbox. Since the 2026-11-04 laptop verification, the tokenizer is cached here, so chunking is exact and the assertion fails. Check: with the Phase 4 changes to tracked files stashed (`git stash`), `pytest tests/integration/test_chunking_pipeline.py` gives the same 2 failed, 10 passed. The last full run (380 passed) happened before the tokenizer was cached. The fix (make both tests independent of the tokenizer cache) changes Phase 3 tests, so it **awaits approval**.

New tests (46):

| File | Tests | Covers |
| --- | --- | --- |
| unit/retrieval/test_retrieval_components.py | 15 | **BM25 tokenizer** rules and determinism (`1,234.5`, `q3`, `1o5` whole, ligature, casefold, CJK, `x²`); index-text section prefix; **RRF maths** (exact `1/(k+rank)` sums, k, top_k, tie-breaks, stage-order independence, duplicate rejection); **BM25** determinism under 5 shuffled insertion orders (exact float equality), hand-computed Lucene-idf score, rank-bm25's zero idf vs TrustQA, non-matching chunks excluded, persistence and removal; **FAISS** cosine = dot product, no `-1` leakage, removal, persistence, ids never reused, id-map mismatch rejected, non-normalized, NaN, wrong-shape and duplicate vectors rejected |
| unit/retrieval/test_retrieval_store.py | 8 | **FAISS/BM25/snapshot chunk-id consistency** after add, remove and re-add; tampering detected; duplicate and mismatched entries rejected; save/load round trip; derive never mutates its source; builds immutable; **corrupted file detected by hash**; settings diff; model `model_max_length` 512 pass and 256/128 fail; approximate counter refused |
| integration/test_retrieval_lifecycle.py | 18 | Gate: approximate, missing, extraction-changed and config-changed chunks re-chunked; refusal without the real tokenizer. **Build** from approximate chunks (manifest contents). **No-op refresh** embeds nothing. **Add** embeds only the new document. **Delete** removes the document everywhere. **rebuild_document and full rebuild give the same results as incremental builds**. **Stale detection**: extraction changed, chunks changed (retrieval refused), document removed; refresh repairs. A settings or model-revision change marks the whole index stale. A failed document is reported in place. Pruning. **Evidence provenance, content, document and relationships equal the indexed and on-disk chunk**, plus deep copy, per-stage ranks and scores, final ranks, JSONL round trip. Determinism and reload. **StaleEvidenceError** (`CHUNK_CHANGED`, `OTHER_INDEX_BUILD`). Ablation switches. Errors and over-length warnings. Empty index. **Real PDFs → evidence**: text spans occur literally on the PDF page |
| integration/test_retrieval_models.py | 5 (`requires_models`) | Real models: the gate re-chunks approximate chunks with the BGE tokenizer; `model_max_length` 512 for both models; **embedder token count = chunk `token_count` + 2 for every child**; revisions are 40-hex commit hashes; stored vectors are unit length; table, text and multipage queries rank the right document first; rerank scores lie in (0, 1); 3-page-table row groups retrievable; reranker truncation surfaced (Known issue 15); deterministic; `max_loaded_models` respected |

Failures found and fixed during Phase 4:

1. **Code (tokenizer):** `1O5` split into `1` + `o5` because the number alternative matched first. Fixed so a number needs a separator and must not run into a letter.
2. **Test expectations (4):** `x²` and `½` are Unicode word characters, so `x²` stays one token; a byte-flip, not a zero tail, is needed to corrupt the FAISS file; the 28-row table fits one child with the tiny offline tokenizer, so `table_row_range` is correctly `None`; `table_heavy.pdf` also contains `PARA2`, so a query unique to `digital.pdf` was needed.
3. **Finding (not fixed, needs a decision):** reranker-tokenizer overflow of table row groups (Known issue 15).

**End-to-end script run.** All paths were redirected with `TRUSTQA__PATHS__*` to a scratch folder outside the repo.

- `scripts/process_pdf.py --demo DIR` (Docling): exit 0 in 69 s.
- `scripts/build_index.py build --json`: exit 0 in 169 s.
  - All 7 documents were gated (`CHUNKS_MISSING`, then re-chunked with the exact tokenizer) and added: 22 chunks, 11 children, `over_length` empty, both model limits 512.
  - Stage timings: gate 149.6 s, embed+index 0.65 s, save 0.09 s.
  - **Why the gate took 149.6 s is not explained.** The log shows the 7 re-chunks themselves took < 1 s. A profiled rerun of the gate (`force=True`, same data) took 14.9 s, mostly importing `transformers`/`torch`, and loading the tokenizer took 0.1 s both online and offline. The likely cause is a cold first import (disk cache or antivirus), but this is not confirmed.
- `build_index.py status --json`: exit 0, not stale.
- `build_index.py query "What was the revenue by region?"`: the `table_heavy` table child ranked #1 (dense 1, BM25 1, rerank 0.48; the next result scored 0.004).
- **Per-query latency** (3 queries, CPU, 11 children):

  | `max_loaded_models` | First query (cold load) | Warm queries | Warm breakdown |
  | --- | --- | --- | --- |
  | 1 | 37.1 s | 10.6 s / 10.7 s | dense 1.3 s (embedder reloaded each time) + rerank 9.3 s (reranker reloaded each time) |
  | 2 | 41.4 s | 3.4 s / 3.3 s | dense 0.05 s + rerank 3.2 s |

- **Observation:** "Which line items are in the expenditure schedule?" ranked the multipage document's *heading* child (`Expenditure Schedule`, separate from its table) first, above the table child. This is Phase 3 chunk structure (a trailing heading before a table), not a retrieval error; see Known issue 16.

**Memory (D-05).** Command: `scripts/measure_model_memory.py --json`. Each scenario runs in a fresh process; the peak is Windows `peak_wset`. Texts are 437 BGE tokens, close to the 448 child budget.

| Scenario | Peak working set | RSS at end | Load | Work |
| --- | --- | --- | --- | --- |
| baseline (import torch + sentence-transformers) | 442 MB | 442 MB | import 25.1 s (cold) | — |
| embedder | **934 MB** | 851 MB | 0.77 s | 64 texts: 10.3 s (~0.16 s/text); 1 query: 0.04 s |
| reranker | **2,189 MB** | 1,854 MB | 6.3 s | 20 pairs: 11.7 s |
| both resident (`max_loaded_models: 2`) | **2,350 MB** | 2,031 MB | 0.78 s + 8.5 s | as above |

An earlier run with 350-token texts gave peaks of 873 / 2,144 / 2,305 MB.

### 7.3 Phase 4 review decisions applied (target laptop, 2026-11-04)

Same environment as §7.2. Changes:

- **D-22 / D-07 amendment:** max-over-tokenizers child budget (Phase 3 chunking, gate, lifecycle).
- **D-05:** `max_loaded_models` set to 2.
- **D-21:** approved; reason recorded.
- **Phase 3 test fixes:** the two tests now force the estimate (Known issue 17).
- **Stray files:** removed with `git rm`.
- **`index_section_path` evaluation:** done; not enabled (D-25).

Final runs, all after the last code change:

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `pytest -m "not integration" -p no:cacheprovider` | **372 passed, 2 skipped, 59 deselected** in 32.5 s (skips: the two real-Docling tests, offline) |
| `HF_HUB_OFFLINE=1` + `pytest tests/integration/test_retrieval_models.py -p no:cacheprovider` | **5 passed** in 80.7 s (real embedder + reranker from the local cache) |
| `pytest -p no:cacheprovider` (full suite, network allowed) | **433 passed, 0 failed, 0 skipped** in 165.8 s; 4 warnings (Docling deprecations) |

Test changes: +6 tests (now 52 Phase 4 tests in total).

- **New `unit/chunking/test_child_budget.py` (4 tests):**
  - `MaxTokenCounter` maths;
  - children fit every tokenizer while parents use the primary (parent texts identical to the old rule, more children);
  - an injected counter alone governs both levels;
  - the config-driven child counter and its id.
- **`unit/retrieval/test_retrieval_store.py` (+1):** budget coverage (`ConfigError` when the reranker is not covered).
- **`integration/test_retrieval_lifecycle.py` (+1):** documents chunked under the pre-D-22 rule (and a legacy manifest without `child_tokenizer_id`) are re-chunked; afterwards no child exceeds either real local tokenizer's budget; the manifest lists both tokenizers; an uncovered reranker is refused.
- **Changed assertions:**
  - **`test_retrieval_models.py`:** instead of pinning the overflow, it now asserts that **no child exceeds 448 in either the BGE or the XLM-R count**, that child `token_count` equals the max of both, that `over_length` is empty and that no reranker input is truncated.
  - **Phase 3 `test_chunking_pipeline.py`:** the two tests force the estimate, and the expected chunker version is now `trustqa-chunker-2`.
  - **Two lifecycle tests:** compare against `index_text(...)` instead of raw chunk text.

**Demo set after D-22.** The 7 Docling-processed demo documents were chunked under the old rule.

- `build_index.py status` flagged all 7 as `TOKENIZER_CHANGED`, `CHUNKING_CONFIG_CHANGED` and `CHUNKER_VERSION_CHANGED`.
- `build_index.py build` re-chunked and replaced all 7 (gate 12.8 s, total 28.0 s): 22 chunks, 11 children, `over_length` empty.

**`retrieval.index_section_path` evaluation (item 5).** Two separate index directories were built over the same demo chunks, one `false` and one `true`, with otherwise identical settings. Top-3 results are given as chunk:type:rerank score.

| Query | `false` (default) | `true` |
| --- | --- | --- |
| Which line items are in the expenditure schedule? | **heading** 0.749, table 0.019, table 0.001 | **table 0.995**, heading 0.464, mixed 0.000 |
| Expenditure Schedule | heading 1.000, table 0.003, table 0.003 | heading 1.000, **table 0.992**, table 0.001 |
| What was the revenue by region? | table 0.480 (same top-5, same order) | table 0.378 |
| Who reviewed the methodology? | mixed 0.835 (same top-5, same order) | mixed 0.812 |
| How much did research spending rise? | mixed 0.487 (same top-5 set, order differs) | mixed 0.342 |
| What is the amount in EUR for Line 25? | table 0.063 (same top-5 set, order differs) | table 0.002 |

- **Top-1 by full chunk id:** unchanged for 5 of 6 queries; the expenditure question now ranks the table first.
- **Bare query:** for "Expenditure Schedule" alone, the heading child still ranks first.
- **Rerank scores:** generally lower with the prefix.
- **Suite with the flipped default:** with `index_section_path: true` set temporarily in `configs/default.yaml` (restored afterwards; diff verified), the full suite gave **431 passed, 2 failed**. The failures were `test_add_document_embeds_only_the_new_document` and `test_rebuild_document_and_full_rebuild_match_incremental`, both asserting that the embedded text equals the raw chunk text, which is false by design with the prefix. After changing them to compare against `index_text(c, setting)`, `test_retrieval_lifecycle.py` passes 19/19 under both settings. No other result changed.

Not enabled by default. D-25 (2026-11-04): default stays `false`; deferred to Phase 8 as an ablation on real PDFs and the benchmark.

### 7.4 Phase 5 results (target laptop, 2026-11-04)

Environment as in §6.2: Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606, CPU only, Ollama 0.40.14.

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest -m "not integration" -p no:cacheprovider` (first run) | 452 passed, 2 skipped, 63 deselected in 36.2 s |
| `.venv\Scripts\python.exe -m pytest -p no:cacheprovider` (first run) | 516 passed, 1 skipped, 0 failed in 173.1 s |
| `TRUSTQA_RUN_OLLAMA_TESTS=1` + `HF_HUB_OFFLINE=1` + `pytest tests/integration/test_generation_live.py -s` (approved) | **1 passed** in 61.9 s. One live call: 764 prompt / 238 output tokens, 0 cached; 55.8 s total (load 10.6, prompt 16.6, generation 28.5); `done_reason` stop; 1 attempt; digest `0edcdef3…`, Ollama 0.40.14. Claims kept `1,234.5` and `(65)` verbatim and cited the table only; model status `answered` = derived; an uncertainty note mentioned `MISSING_UNIT` and the bracketed value. **`LOW_AVAILABLE_RAM` raised** (3.56 GB available < 3.89 GB). `/api/ps` empty afterwards (model unloaded) |
| After the httpx move and the real examples: `HF_HUB_OFFLINE=1` + `pytest -m "not integration" -p no:cacheprovider` | **453 passed, 2 skipped, 63 deselected** in 35.5 s (skips: the two real-Docling tests, offline) |
| After the httpx move and the real examples: `pytest -p no:cacheprovider` (full suite, network allowed, `TRUSTQA_RUN_OLLAMA_TESTS` unset) | **517 passed, 1 skipped, 0 failed** in 163.1 s; 4 warnings (Docling deprecations). Skip: `test_generation_live.py` (opt-in) |
| After prompt v2 and the unit/answer-text checks: `HF_HUB_OFFLINE=1` + `pytest -m "not integration" -p no:cacheprovider` | **467 passed, 2 skipped, 63 deselected** in 45.9 s (skips: the two real-Docling tests, offline) |
| After prompt v2 and the unit/answer-text checks: `pytest -p no:cacheprovider` (full suite, network allowed, `TRUSTQA_RUN_OLLAMA_TESTS` unset) | **531 passed, 1 skipped, 0 failed** in 198.8 s; 4 warnings (Docling deprecations). Skip: `test_generation_live.py` (opt-in; it last ran with prompt v1) |

New tests (99; 433 + 99 = 532 = 531 passed + 1 skipped):

| File | Tests | Covers |
| --- | --- | --- |
| unit/generation/test_llm_client.py | 25 | D-01 defaults with no key; non-Ollama provider and `max_output_tokens ≥ num_ctx` rejected; exact request body (options, schema, roles, keep_alive); usage and durations; **cache replays the raw body with Ollama down**; cache key depends on model, prompt version, seed and request but not keep_alive; corrupt entry rewritten; cache off; **429/503 retried with backoff and Retry-After**; retries exhausted; connection errors; **timeout not retried**; 400/404 not retried; non-JSON and incomplete bodies; error object; missing model and **digest mismatch**; **oversized prompt refused before any call**; `OUTPUT_TRUNCATED` and `PROMPT_POSSIBLY_TRUNCATED`; optional Bearer token never stored or shown; **low-RAM warning logged, not raised**; unload |
| unit/generation/test_prompts.py | 18 | Prompt rules (untrusted evidence; evidence-only arithmetic wording; no "do not infer"; `(65)` and `forty two` examples; no invented IDs or pages); status last in the schema; rank order, attributes and quality; **info-severity table warnings reach the prompt** (regression); **v2: the quality attribute names the cell and stays escaped**; **injection cannot close or forge a block**; budget leaves items out whole; parent context optional and budgeted; strict alias resolution; overhead estimate; malformed, extra-field and truncated output rejected |
| unit/generation/test_claim_decomposer.py | 26 | Number tokens; **unit tokens** (8 cases); verbatim numbers pass; **`(65)` → `-65` flagged**; **`forty two` → `42` flagged**; **`USD m` → `USD million` flagged (`UNIT_NOT_VERBATIM`), `12%` → `12 percent` flagged**; **answer text checked against the claims' citations**; numbers must be in the *cited* evidence; invented citations dropped and uncited claims flagged; page references; flagged evidence noted; offsets; inline vs llm mode |
| unit/generation/test_answer_generator.py | 23 | Grounded answer with real evidence IDs and full metadata; quality recorded whatever the model says; **derived status and mismatch flag**; abstention; **empty answer with claims is malformed** (model still unloaded); malformed and truncated output; reformatted numbers flagged in claims and answer, not fixed; **answer text with "USD million" and "-65" flagged even when the claims are verbatim**; values restated from the question not flagged; **prompt_version mismatch refused**; conflicts as records or notes; no evidence means no call; budget; **stale evidence stops before the model**; input validation; unload switch; 2-call llm mode; JSON round trip; `generate_answer` uses the retriever's freshness check |
| unit/generation/test_examples.py | 3 | The committed real-output v2 examples validate against the current models (numbers verbatim, statuses, recorded `UNIT_NOT_VERBATIM` flags, OCR warning attributed to its cell, real call data) |
| integration/test_generation_pipeline.py | 3 | Real index (fake retrieval models) → retrieval → generation through the real client code against the mocked HTTP API; **second run replayed from the on-disk cache with Ollama down**; stale evidence refused; evidence injection stays data |
| integration/test_generation_live.py | 1 (`requires_ollama`) | Live call to the D-01 model; skipped unless `TRUSTQA_RUN_OLLAMA_TESTS=1` and the model with the configured digest is installed |

Changed test: `unit/test_config.py::test_llm_not_configured_by_default` → `test_llm_configured_by_d01_and_needs_no_key` (D-01 is now decided).

Failures found and fixed during Phase 5:

1. **Code (prompts):** info-severity table warnings (`NO_TABLE_HEADER`, `MISSING_UNIT`, `IRREGULAR_ROW_LENGTH`) were filtered out, so the real demo table reached the model with only `OCR_SUSPECT_NUMBER`. Found while generating the examples; fixed (all severities) and regression-tested.
2. **Test expectation:** the parent-context budget test used a budget smaller than the evidence block itself.
3. **Code (claim decomposer, prompt v2 round):** in "1,234.5 USD million" the scale word "million" was flagged twice, once as a number word (`NUMBER_NOT_VERBATIM`) and once as part of the unit. Found by the new unit tests. Fixed: number words inside a unit span next to a digit number are treated as units only.

**Structured-output examples, first real round (prompt v1, superseded):** 3 live calls to the D-01 model, one per question, on real retrieved demo evidence (top 5, real embedder and reranker, offline), cached in `data/llm_cache/<model>/v1/`. The earlier scripted examples and the hand-written `LLMOutputError` example were removed; malformed output stays covered by unit tests.

| Question | Prompt / output tokens (estimate) | Total s (load, prompt, generation) | JSON valid | Numbers verbatim | Quality warnings mentioned | Derived vs model status | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Revenue of North and South | 1,067 / 251 (2,126) | 65.6 (8.4, 23.8, 33.4) | yes | claims: `1,234.5 USD m`, `(65)` yes; **answer text: "USD million" for "USD m"** (unit rewritten, not flagged: the number check covers numbers in claims only) | yes: missing unit and missing header; **but one note wrongly says `(65)` is the OCR-suspect value** (the warning is for the `1O5` staff cell) | ANSWERED = `answered` | `LOW_AVAILABLE_RAM`; `CLAIM_USES_FLAGGED_EVIDENCE` ×2; no `NUMBER_NOT_VERBATIM`, no `STATUS_MISMATCH` |
| Stations in the field survey | 1,310 / 79 (2,238) | 47.1 (7.2, 29.4, 10.5) | yes | "forty two" kept as words in the answer and the claim | n/a (evidence has no warnings) | ANSWERED = `answered` | none |
| Net profit 2025 (unanswerable) | 1,100 / 93 (2,250) | 43.6 (7.2, 24.1, 12.2) | yes | n/a | n/a | INSUFFICIENT_EVIDENCE = `insufficient_evidence`; no claims; names what is missing | none |

Every call reloaded the model (7–8 s) because it is unloaded after each answer (D-05). `/api/ps` was empty afterwards. Each question costs 1 LLM call (inline claims).

**Structured-output examples, final (prompt v2, approved, 2026-11-04)** (`examples/generation/`): 3 live calls, same questions and evidence, cached in `data/llm_cache/<model>/v2/`. `/api/ps` was empty afterwards.

| Question | Prompt / output tokens (estimate) | Total s (load, prompt, generation) | JSON valid | Numbers verbatim | Quality warnings mentioned | Derived vs model status | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Revenue of North and South | 1,106 / 260 (2,168) | 71.4 (12.9, 24.9, 33.5) | yes | numbers yes (`1,234.5`, `(65)`); **units no: "USD million" for "USD m" in both claims and the answer** | yes, and now **correctly attributed**: "OCR_SUSPECT_NUMBER (page 1): cell (2,2) raw='1O5' … may be a typo for '105' but is not confirmed"; missing unit; the bracketed value | ANSWERED = `answered` | `UNIT_NOT_VERBATIM` ×3 (claim, claim, answer); `LOW_AVAILABLE_RAM`; `CLAIM_USES_FLAGGED_EVIDENCE` ×2; no `NUMBER_NOT_VERBATIM`, no `STATUS_MISMATCH` |
| Stations in the field survey | 1,334 / 79 (2,270) | 49.5 (8.7, 29.8, 10.9) | yes | "forty two" kept as words in the answer and the claim | n/a (evidence has no warnings) | ANSWERED = `answered` | none |
| Net profit 2025 (unanswerable) | 1,148 / 112 (2,322) | 47.3 (7.5, 25.8, 14.0) | yes | n/a | n/a | INSUFFICIENT_EVIDENCE = `insufficient_evidence`; no claims; names what is missing | none |

**D-01 model selection (2026-11-04).**

- **Gemini attempt.** `google-genai` 2.34.0 listed 60 models for the key. One minimal live call to `gemini-3.5-flash`, then the approved retries to `gemini-3.5-flash`, `gemini-3.7-flash` and `gemini-3.1-flash-lite`, all returned **HTTP 403 PERMISSION_DENIED**: "The Gemini API free tier is not available for this project". No `model_version` and no tokens came back. D-01 was reopened and Gemini reverted.
- **Ollama candidates.** Two Ollama models were benchmarked on the demo index with the real retrieval pipeline (embedder and reranker resident).
  - **Questions:** table/numeric "What was the revenue of the North and South regions?", text "How many stations did the field survey record?", unanswerable "What was the institute's net profit in 2025?". Top 5 evidence, draft prompt.
  - **Settings:** temperature 0, seed 42, `num_ctx` 8192, `num_predict` 2048. Each question was run twice per model, and each model was unloaded before the next.

| Model | Q | Run | Total s | Load s | Prompt s | Gen s | Prompt tok (cached) | Out tok | JSON valid | Cited only provided IDs | Numbers verbatim | Same as run 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3 4B | table | 1 | 48.6 | 12.5 | 15.1 | 18.8 | 782 (0) | 168 | yes | yes | yes: `1,234.5`, `(65)` USD m | |
| qwen3 4B | table | 2 | 19.3 | 0.0 | 0.1 | 19.1 | 782 (781) | 168 | yes | yes | yes | yes |
| qwen3 4B | text | 1 | 23.5 | 0.0 | 13.3 | 10.0 | 1036 (329) | 84 | yes | yes | answer "42"; claim kept "forty two" | |
| qwen3 4B | text | 2 | 10.4 | 0.0 | 0.1 | 10.3 | 1036 (1035) | 84 | yes | yes | same | yes |
| qwen3 4B | unanswerable | 1 | 13.1 | 0.0 | 9.0 | 3.9 | 813 (332) | 36 | yes | yes (no claims) | n/a | |
| qwen3 4B | unanswerable | 2 | 4.1 | 0.0 | 0.1 | 3.9 | 813 (812) | 36 | yes | yes | n/a | yes |
| qwen2.5 7B | table | 1 | 58.7 | 12.1 | 24.3 | 22.3 | 782 (0) | 127 | yes | yes | **no: `(65)` → `-65`** | |
| qwen2.5 7B | table | 2 | 38.6 | 0.0 | 0.2 | 38.4 | 782 (781) | 224 | yes | yes | no: `-65`; invented a "conflict" | **no** |
| qwen2.5 7B | text | 1 | 36.8 | 0.0 | 22.7 | 14.0 | 1036 (329) | 77 | yes | yes | yes (claim only; answer empty) | |
| qwen2.5 7B | text | 2 | 13.6 | 0.0 | 0.2 | 13.4 | 1036 (1035) | 77 | yes | yes | yes | yes |
| qwen2.5 7B | unanswerable | 1 | 22.4 | 0.0 | 16.1 | 6.3 | 813 (332) | 36 | yes | yes (no claims) | n/a | |
| qwen2.5 7B | unanswerable | 2 | 6.5 | 0.0 | 0.2 | 6.3 | 813 (812) | 36 | yes | yes | n/a | yes |

- **Grounding:** neither model used outside facts, and both abstained on the unanswerable question.
- **Status field:** both put `status: insufficient_evidence` on 5 of 6 answerable calls while answering, which led to D-26.
- **Empty answers:** the 7B model left `answer` empty in 4 of 6 calls.
- **Header-less table:** neither model mentioned it.
- **Throughput** (uncached prompts): 4B 52 prompt tokens/s and 8.9 output tokens/s; 7B 31 and 5.7.
- **Estimate check:** the characters/3 estimate gave 1,589–1,715 tokens for real prompts of 782–1,036.

**RAM (measured with the real retrieval pipeline resident):**

- **Before anything was loaded:** 12.76 of 15.92 GB system RAM was in use (other applications).
- **After retrieval:** 14.61 GB used; Python RSS 2.59 GB.
- **Ollama footprint (`/api/ps`, CPU, `num_ctx` 8192):** 4B 3.89 GB, 7B 5.47 GB.
- **Peak system use:** **15.92 GB (100%)** on the 4B model's first call, and 15.85 GB on the 7B model's. During the 7B run, Windows trimmed the Python working set to 1.07 GB (paging).

**Timeout:** worst case for the 4B model ≈ 6,000 prompt tokens / 52 per s (115 s) + 2,048 output tokens / 8.9 per s (230 s) + 13 s load ≈ 360 s, so `limits.llm_timeout_s` = **420** (approved).

### 7.5 Phase 6 results (target laptop, 2026-11-04)

Environment as in §6.2: Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606, CPU only. The real NLI weights are **not** on disk (below).

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest -m "not integration" -p no:cacheprovider` | **533 passed, 2 skipped, 69 deselected** in 50.7 s (skips: the two real-Docling tests, offline) |
| `.venv\Scripts\python.exe -m pytest -p no:cacheprovider` (full suite, network allowed, first run) | 595 passed, 4 skipped, 5 errors in 1,250.9 s (concurrent with a model download; the error details were cut by my `tail`; superseded by the next two rows) |
| `HF_HUB_OFFLINE=1` + `pytest tests/integration/test_retrieval_models.py` | first 4 passed, 1 failed (expected child tokenizer id without NLI; test updated, below), then **5 passed** in 86.7 s |
| `.venv\Scripts\python.exe -m pytest -p no:cacheprovider -rEs` (full suite, network allowed, final) | **599 passed, 4 skipped, 1 failed** in 243.4 s. Failed: `tests/unit/ingestion/test_docling_adapter.py::test_real_docling_table_header_never_silently_lost` with `ExtractionError: Docling conversion failed: RemoteProtocolError: Server disconnected without sending a response` (Docling contacting the Hugging Face Hub). Skips: live LLM test (opt-in) + 3 real-NLI tests (weights not cached) |
| `pytest tests/unit/ingestion/test_docling_adapter.py -k real_docling` (network) | 1 passed, 1 failed, same `RemoteProtocolError`. No ingestion code or test was changed in Phase 6 (`git diff` empty for `src/trustqa/ingestion`, `tests/unit/ingestion`) |

New tests (72; 532 + 72 = 604 = 599 + 4 + 1):

| File | Tests | Covers |
| --- | --- | --- |
| unit/verification/test_numerical_validator.py | 29 | Unit parsing (USD m = USD million, €m, billion euros, %, MWh, ambiguous bare m), unit compatibility, number words, quantities with accounting negatives, years as periods, OCR-suspect and ambiguous numbers never parsed, demo-table operands from the body-row labels, identity match with **unit-equivalence proof**, **accounting-negative proof**, wrong value, row/column binding, **sum correct and arithmetic error**, **reporting periods select the column**, **change and percentage change (correct, error, wrong currency)**, unverifiable arithmetic is not a contradiction, **different units** (currency mismatch fails, scales convert), text operands and low OCR blocked, OCR-suspect cell never corrected |
| unit/verification/test_nli_verifier.py | 8 | Labels by name in the real model's order; incompatible labels refused; **tiny local DeBERTa-v2** (random weights, no download) through the real `HFNLIModel` path: labels, limit = min(tokenizer, positions), softmax, batching (2, 2, 1), truncation flag; fake model mapping and one batched call |
| unit/verification/test_citation_validator.py | 8 | Every ground-truth field; identical wording is not enough; unknown evidence flagged, never invented; unregistered document and missing page; page text must contain the evidence; bbox outside the page; stale; no page source → region not claimed |
| unit/verification/test_confidence_calibrator.py | 3 | Formula and factors; unsupported = 0; answer = minimum; no calibrated confidence until Phase 8 |
| unit/verification/test_answer_verifier.py | 18 | **Verified** text + table answer (contract round trip, confidence None); **arithmetic error** → CONTRADICTED and abstention; **unsupported claim** abstains; **invalid citation** prevents VERIFIED; **contradictory documents** → unresolved cross-document conflict; **different reporting periods** → resolved conflict, VERIFIED; **different units**; **missing evidence** abstains; **low-score abstention**; **Phase 5 flags need a deterministic proof** (USD million, -65) and stay unresolved otherwise; OCR-suspect cell; **truncated pair never support**; **multi-premise** within and beyond the limit; stale citations; one NLI batch + CPU time; retrieval models released only when configured; **no LLM call**; generator conflicts kept |
| integration/test_verification_pipeline.py | 3 | `ask_trustqa` on real files: VERIFIED with citations checked against the stored `document.jsonl`/`pages.jsonl`, one LLM call in total; a contradicting corpus document → conflict and abstention; evidence from an old index build is stale at verification |
| integration/test_verification_models.py | 3 (`requires_models`) | Real NLI model: labels from its config, limit 512, revision; entailment/neutral/contradiction; the demo claims end to end. **Skipped: weights not cached** |

Changed tests (D-22 / Known issue 15): `unit/retrieval/test_retrieval_store.py::test_budget_must_cover_every_consuming_model` now expects three child tokenizers and refuses a budget without the NLI tokenizer; `integration/test_retrieval_models.py::test_gate_rechunked_with_the_real_tokenizer_and_checked_512` now expects `max(BGE, XLM-R, DeBERTa-v3)` and checks every child against the **real NLI tokenizer** too (passed: no child exceeds 448 in any of the three counts); `tests/retrieval_builders.retrieval_config` points the NLI model id at the local test tokenizer.

Failures found and fixed during Phase 6:

1. **Code (numbers):** a percentage-change claim (`rose 30%`) over EUR operands was rejected as a unit mismatch before the change was computed. Fixed; a non-percentage arithmetic claim in the wrong currency still fails (test added).
2. **Code (numbers):** the implicit-operand search skipped wrong-currency cells and then cleared the failed unit check. Fixed: a non-percentage unit mismatch stays failed.
3. **Code (decision):** a number matched in TEXT evidence supported a claim without NLI entailment, so a non-entailing or truncated premise could support ("three new laboratories"). Fixed: text matches also need non-truncated entailment; table matches are proven structurally.
4. **Code (numbers):** only the first matching operand was a support candidate, so a second cited document stating the value was ignored. Fixed.
5. **Test expectations:** the low-score test's claim contained "three", so the OCR number rule fired first; the D-22 tests expected two child tokenizers.

**NLI model download (approved): failed 3 times on this network.**

- **Size check first:** the Hub repository has 9.65 GB, mostly ONNX variants (4 × 643 MB, 1,742 MB, 1,840 MB) and a duplicate `pytorch_model.bin` (1,740 MB). Only `model.safetensors` (1,740.3 MB) and 11 MB of config/tokenizer files were requested (`allow_patterns`), pinned to revision `bab4bc71…`.
- **Attempt 1** (default Xet transfer): `RuntimeError: … CAS Client Error: Request middleware error: error sending request for url (https://us.aws.cdn.hf.co/xorbs/…)` after 28 min 8 s. The config and tokenizer files had completed.
- **Attempt 2** (`HF_HUB_DISABLE_XET=1`, plain HTTP): repeated `peer closed connection` / `The read operation timed out`, resuming each time; at most 73 MB of 1,740 MB arrived; failed after 26 min 34 s and the partial file was removed.
- **Direct check:** `curl -r 0-20000000` of the same URL: HTTP 302 then **exit 35 (SSL connect error)** to the CDN after 55 s.
- **Attempt 3** (default Xet): the same CAS error after 19 min 24 s.
- **Consequence:** the real model has not been loaded; its labels and limit are verified from its config and tokenizer only; NLI RAM and CPU time per claim are **not measured** (D-05 below); the 3 real-model tests skip.

**Review round 1 (2026-11-05).** The user downloaded the weights. Environment unchanged (§6.2).

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1`: load `get_nli_model` and score 3 sanity pairs | loaded; `id2label` read from the model config `{0: contradiction, 1: entailment, 2: neutral}`, normalised by name; limit 512; device cpu; first load 53.5 s. Entailment 0.9986 / contradiction 1.0000 / neutral 0.9989 on the expected pairs. Revision first `None` (partial snapshot, §6.1), fixed → `bab4bc71…` |
| `HF_HUB_OFFLINE=1` + `pytest tests/integration/test_verification_models.py` | **3 passed** in 33.8 s |
| `pytest tests/unit/ingestion/test_docling_adapter.py::test_real_docling_table_header_never_silently_lost` (network) | **1 passed** in 40.6 s (Known issue 31 resolved: earlier failures were the network) |
| `HF_HUB_OFFLINE=1` + `pytest -m "not integration" -p no:cacheprovider` | **544 passed, 2 skipped, 69 deselected** in 45.7 s |
| `pytest -p no:cacheprovider -rEs` (full suite, network allowed) | **614 passed, 1 skipped, 0 failed** in 188.6 s; 5 warnings (Docling deprecations, torch.jit). Skip: the opt-in live LLM test; the 3 real-NLI tests ran and passed |

New tests in round 1: `unit/verification/test_quality_and_conflicts.py` (11, incl. both `quality_aware` settings): support decided without quality; a low-quality page with real support is qualified, not dropped; a clean extraction does not prove support; table numbers with warnings stay supported and are qualified only when quality-aware; qualifier kinds; a definition difference explains a cross-document conflict; a scope difference in the cited evidence is not a contradiction; an unexplained conflict stays unresolved and shows both sources. Changed: `test_text_evidence_operands_and_low_ocr` (the number engine now flags, the verifier decides).

**NLI memory and CPU** (`scripts/measure_model_memory.py --scenario …`, each scenario in a fresh process, Windows peak working set; premises of 422 DeBERTa tokens = worst case near the 448 child budget; batch 8; system RAM before: 12.91 of 15.92 GB used by other applications):

| Scenario | Peak working set | RSS after load | Load | 20 pairs: wall / CPU | Per pair: wall / CPU |
| --- | --- | --- | --- | --- | --- |
| nli (NLI alone) | **3,230 MB** | 2,240 MB | 4.7 s (cold first load: 53.5 s) | 50.8 s / 400.1 s | 2.54 s / 20.0 s |
| all3 (embedder + reranker + NLI resident) | **4,420 MB** | 3,842 MB | 0.8 + 6.0 + 4.3 s | 51.6 s / 402.9 s | 2.58 s / 20.1 s |
| verification (retrieval used, released, then NLI) | **3,258 MB** (RSS 2,057 → 545 MB after release) | 2,324 MB | 0.7 + 6.0 + 4.1 s | 49.2 s / 388.9 s | 2.46 s / 19.4 s |

CPU seconds exceed wall time because torch uses the 8 cores.

**Real end-to-end on the 3 demo questions** (real retrieval + real NLI; generation only from the cached v2 responses, with an HTTP transport that refuses every call, so no LLM call was made):

| Question | `quality_aware: true` | `quality_aware: false` | NLI pairs, CPU per claim |
| --- | --- | --- | --- |
| Revenue of North and South (demo table) | VERIFIED; both claims semantic SUPPORTED → final SUPPORTED with `score_reduction` + `qualification` (score 0.948 → 0.772; warnings NO_TABLE_HEADER, MISSING_UNIT, IRREGULAR_ROW_LENGTH, OCR_SUSPECT_NUMBER) | VERIFIED; SUPPORTED, no action, score 0.948 | 10 pairs, 33.6 CPU-s (16.8 per claim), 4.3–6.7 s wall |
| Stations in the field survey | VERIFIED; SUPPORTED ("forty two" proven + entailment 0.994); no action: the evidence is `docling_ocr` without a confidence (D-11), so no OCR-confidence rule can apply | VERIFIED, same | 5 pairs, 43.8–56.2 CPU-s; wall 7.9 s, but **468 s in one run while system RAM was at 14.72/15.92 GB (paging, Known issue 22)** |
| Net profit 2025 (unanswerable) | INSUFFICIENT_EVIDENCE (generator: no claims) | same | 0 pairs |

Controlled comparison (3 questions only, Phase 8 does the real one): the statuses were identical with and without quality-aware handling; quality-aware handling only qualified and down-scored the two table claims. Retrieval took 34.8 s on the first question (cold load) and 8.3–10.8 s on later ones because the retrieval models are released before NLI and reloaded per question (D-05 trade-off).

### 7.6 Phase 7 results (target laptop, 2026-11-06)

Environment as in §6.2: Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606, CPU only, Ollama 0.40.14. FastAPI 0.162.0, starlette 1.10.0, uvicorn 0.54.0, streamlit 1.66.1, httpx 0.28.1, python-multipart 0.0.33 (all already installed; nothing installed or changed).

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest -m "not integration" -p no:cacheprovider` (final) | **581 passed, 3 skipped, 75 deselected** in 60.2 s; 1 warning (torch.jit). Skips: the two real-Docling tests (offline) and `test_api_live.py` (opt-in; its module-level skip is reported even under `not integration`) |
| `.venv\Scripts\python.exe -m pytest -p no:cacheprovider -rEs` (full suite, network allowed, first run) | 656 passed, 2 skipped, **1 failed** in 232.7 s: `test_health_reports_every_component_without_loading_models` asserted that no model is loaded in the process, but `MODEL_POOL` is process-global and earlier real-model tests had left the reranker and NLI loaded. The test now asserts that `/health` loads nothing new (before == after) |
| same, final | **657 passed, 2 skipped, 0 failed** in 216.1 s; 5 warnings (Docling deprecations, torch.jit). Skips: `test_generation_live.py` and `test_api_live.py` (both opt-in) |
| `scripts\run_api.py --port 8765` (real config, real data dirs) | started; `GET /health` in 3.1 s: Ollama reachable, 0.40.14, model present, **digest matches**, nothing loaded in Ollama; embedder `5c38ec7c…`, reranker `2cfc18c9…`, NLI `bab4bc71…` weights cached (`model.safetensors`); index `empty` (no index in `data/`); RAM **0.95 GB available < 3.89 GB** (the full suite was running at the same time) → `degraded`; Tesseract 5.4.0.20240606; `models_loaded_in_process: []`. `GET /documents`: 0 documents. `Host: evil.example.com` → 400. Listening on `127.0.0.1:8765` only (netstat) |
| `scripts\run_ui.py --port 8766` (`TRUSTQA__UI__API_BASE_URL=http://127.0.0.1:8765`) | started; `/_stcore/health` = `ok`, `/` = 200, listening on `127.0.0.1:8766` only. The page was not opened in a browser in this session (rendering is covered by AppTest) |
| `TRUSTQA_RUN_E2E_TESTS=1` real-model API test | **not run** (opt-in; loads all real models, minutes, ~4 GB RAM) |

Both servers were stopped afterwards. Starting the API created `data/uploads/_staging/` (git-ignored).

New tests (44; 615 + 44 = 659 = 657 passed + 2 skipped):

| File | Tests | Covers |
| --- | --- | --- |
| unit/api/test_api_jobs.py | 5 | stages and timestamps; failure → `failed` with code/message/details and the failing stage; `INTERNAL_ERROR`; **one job at a time, FIFO, queue positions**; bounded queue; history pruning and results only on request |
| unit/api/test_api_app.py | 25 | `safe_filename` (9 cases: traversal with `/` and `\`, Windows paths, reserved `CON`, unicode, empty); staged under a server id and never outside; **rejections: non-PDF, encrypted, > max_upload_mb, > max_pages_per_pdf** (nothing left behind); request too large (413 before parsing) and too many files (413); bad/unknown upload ids; `/ingest` with nothing accepted = 422; unknown document/job; **health: all components, digest match, weights reported missing for tokenizer-only dirs, index empty, nothing loaded, no LLM call**; Ollama model missing / other digest / down; cached weights and RAM; **highlight at 0/90/180/270° lands on the displayed word**; no box without a bbox, bad boxes, page and dpi refused; **OpenAPI: every endpoint with summary and description, aliases described, `/query` body = `/ask_trustqa` body, 202 for jobs**; loopback-only config and Host check |
| unit/ui/test_ui_app.py | 7 | AppTest against the mocked API (real Phase 6 report): health sidebar, document manager, extraction and OCR-quality warnings; **multiple PDFs in one upload request**, processing status with stage, per-file outcome; overall status, **"(uncalibrated score)" and no percentage**, calibrated confidence not available, **semantic → quality-adjusted status with action and reason**, qualification, **unresolved conflict with both sources**, OCR quality of the evidence; **citation navigation: recorded bbox sent; evidence without bbox → no box, "Region unavailable", passage shown**; Evidence Explorer (per-stage ranks, NLI per pair, operands incl. `1,234.5`, numerical log, citation checks, trace labelled as rule outcomes, proof notes); failed question shows stage and error; **UI imports no model code** (subprocess) |
| integration/test_api_pipeline.py | 5 | Two real PDFs → processing job (stages, PyMuPDF, staging cleaned) → index → documents indexed → detail (table `OCR_SUSPECT_NUMBER` naming `1O5`) → health `current` → duplicate upload flagged and unchanged in the index; `/retrieve` (per-stage lists) and `/ask_trustqa` → **VERIFIED, citations valid against stored pages, confidence None, 1 LLM call**; `/query` alias; ask without index = failed job (`INDEX_ERROR`, stage retrieval); **question waits (queue position 1) while processing runs; health responsive**; `/ingest` alias and `/index/refresh` |
| integration/test_ui_api_integration.py | 1 | AppTest UI driving the real API (TestClient transport): upload → processing → indexed → ask → VERIFIED → citation → real PyMuPDF page image |
| integration/test_api_live.py | 1 (opt-in) | Real ingestion, retrieval models, D-01 LLM and NLI through the API; skipped unless `TRUSTQA_RUN_E2E_TESTS=1` |

Failures found and fixed during Phase 7 (all in new code or new tests; no Phase 1–6 change):

1. **Test expectations:** a racy history test (job pruned before it was awaited); a job test returning a string instead of a typed result (`JobStatus` correctly refused it); `OCR_SUSPECT_NUMBER` is recorded at table level by Phase 2, not cell level; the string `"E"` passed to `FakeNLI` instead of `NLILabel.ENTAILMENT` (everything scored neutral → INSUFFICIENT_EVIDENCE); AppTest clicks on the Ask button before the rerun that enables it; the "running" message expected one poll late; the process-global `MODEL_POOL` (above).
2. **Code (UI):** elapsed job time could go negative with a skewed clock; clamped at 0.
3. **Code (service, found in review before any test):** with `ingestion.copy_uploads: false` the staged file is the registered source, so it is no longer deleted after processing; an unreadable index is now reported (`index_error`) instead of failing `GET /documents`.

**Review round 1 (2026-11-06).** Environment unchanged (§6.2).

Inspection: every Phase 7 file re-read; each new module imported alone in a fresh interpreter (no circular imports); placeholder scan (`TODO`/`FIXME`/`NotImplemented`/bare `pass`: only an exception-class body and two deliberate fallbacks); unused-import scan (stdlib AST): 3 in test helpers, removed; every field name the UI reads cross-checked against the API models and the Phase 6 records, and the mocked-API fixtures are now validated against `HealthResponse`, `DocumentList`, `DocumentDetail`, `AskResult`, `JobStatus` by a test.

Findings and fixes:

1. **Windows file-replace race (bug, high; found by the UI ↔ API integration test).** `[WinError 5] Access is denied` on `.registry.jsonl.*.tmp -> registry.jsonl`: the UI polled `GET /documents` while a processing job atomically replaced the registry; on Windows `os.replace` fails while another thread has the target open, so the ingestion of that file failed. The earlier full run passed by timing luck. The same race applied to extraction JSONL, `chunks.jsonl` and index files (detail, health). Fixed in Phase 7 only (no Phase 1–6 change): writer lock + non-blocking snapshot reads (§3 Phase 7). **Proof:** with the guard disabled (scratch monkeypatch), the new polling stress test failed 3/3 with `WinError 5`; with the guard it passed 5/5 (plus 5/5 for the UI integration test and the snapshot test).
2. **Ingest job all-or-nothing on staged uploads.** Two queued jobs sharing an upload: the second failed entirely. Now resolved per file (`failed` + `NOT_FOUND` for that file only).
3. **IPv6 Host header.** `TrustedHostMiddleware` received `[::1]` but only `::1` was allowed; bracketed forms are now accepted (tested with `127.0.0.1:8000`, `localhost`, `[::1]:8000`).
4. **Untested path covered:** an index build with no documents → ask job `done`, `INSUFFICIENT_EVIDENCE`, retrieval warning `INDEX_EMPTY`, no LLM call.
5. **Known issue 41:** `python-multipart` declared (approved).

| Command | Result |
| --- | --- |
| Phase 7 tests after the fixes (`tests/unit/api tests/unit/ui tests/integration/test_api_pipeline.py tests/integration/test_ui_api_integration.py`, `HF_HUB_OFFLINE=1`) | **48 passed** in 43.5 s |
| race tests repeated 5x (UI integration, polling stress, snapshot test) | 3 passed each time (5/5) |
| same stress test with the guard disabled (scratch file, not committed), 3x | **failed 3/3** (`WinError 5` in the log) |
| `.venv\Scripts\python.exe -m pip check` | No broken requirements found |
| `TRUSTQA_RUN_E2E_TESTS=1` + `pytest tests\integration\test_api_live.py -s` (approved; network allowed; default Docling parser; real embedder, reranker, D-01 LLM, NLI; temp data dirs) | **1 passed** in 256.0 s (266.8 s wall incl. start-up); 3 warnings (Docling deprecations) |
| `HF_HUB_OFFLINE=1` + `pytest -m "not integration" -p no:cacheprovider` (final) | **582 passed, 3 skipped, 79 deselected** in 65.3 s (skips: 2 real-Docling offline, the opt-in API live module) |
| `pytest -p no:cacheprovider -rEs` (full suite, final) | **662 passed, 2 skipped, 0 failed** in 215.9 s; 5 warnings (Docling deprecations, torch.jit). Skips: the two opt-in live tests |

Tests added in review round 1 (5; 659 + 5 = 664 = 662 passed + 2 skipped): `unit/ui/test_ui_app.py::test_mocked_api_fixtures_match_the_real_response_models`; in `integration/test_api_pipeline.py`: `test_one_missing_upload_does_not_fail_the_others`, `test_reads_during_an_ingestion_job_use_snapshots_never_the_files` (no pipeline file is opened by a request during the job, spied on `open`), `test_ui_like_polling_during_ingestion_never_breaks_it` (3 polling threads, 4 PDFs), `test_ask_against_an_index_without_documents`. Extended: `test_only_loopback_hosts` (bracketed IPv6 Host), `test_unknown_document_and_job` (`busy`/`as_of`).

The live test was strengthened, not loosened: it now also asserts that the D-01 model is no longer loaded in Ollama after the answer and that the document was processed, and it reports stage timings and RAM.

**Real-model run through the API (`table_heavy` demo PDF, question "What was the revenue of the North region?"):**

| Item | Value |
| --- | --- |
| RAM before | 1.31 GB available (health `degraded`); 2.27 GB a few minutes earlier |
| Ingestion job | Docling; warnings `ACCOUNTING_NEGATIVE, IRREGULAR_ROW_LENGTH, MISSING_UNIT, NO_TABLE_HEADER, OCR_SUSPECT_NUMBER`; stages processing 36.3 s, indexing 15.4 s (gate + real embedder/reranker) |
| Ask job stages | retrieval 9.3 s, generation 75.6 s (`llm_answer` 74.95 s, 1 LLM call, no cache), verification 10.5 s (NLI 6 pairs, 7.35 s wall / 19.75 CPU-s) |
| Answer | `PARTIALLY_SUPPORTED`: "The revenue of the North region was 1,234.5 USD m." Claim 1 SUPPORTED with `score_reduction` + `qualification` (0.813, uncalibrated); claims 2 and 3 **CONTRADICTED** (see Known issue 50); `confidence: null` |
| `LOW_AVAILABLE_RAM` | **raised** (generation warning) |
| Peak RAM | Python process peak working set **2,458 MB**; Ollama model loaded at most **3.62 GB** (`/api/ps`); minimum available system RAM **< 0.01 GB** (printed as 0.0 GB): RAM was exhausted and Windows paged |
| LLM unloaded afterwards | **yes**: `/api/ps` empty after the answer (asserted) |

**Acceptance:** Phase 7 approved by the user and committed as `782e64a` ("Phase 7: FastAPI backend, Streamlit UI, background jobs; D-35..D-37", 2026-11-07).

### 7.7 Phase 6 bug fix: bare numbers vs column-scaled table units (Known issue 50, 2026-11-08)

Approved by the user as a separate Phase 6 bug fix. Environment as in §6.2: Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606, CPU only. Changed: `src/trustqa/verification/numerical_validator.py` only (rule in §3 Phase 6, "Units of a claimed number"); new test file `tests/unit/verification/test_known_issue_50.py`. No other source file, config or dependency changed; schema unchanged (`NumericalCheck.matches: None` = "could not be evaluated" already existed).

**Root cause.** `_check_quantity` compared every claimed number in base units. A number without a unit next to it ("…is 1,234.5.") was 1,234.5 × 1, while the bound cell was 1,234.5 × 1e6 (`USD m` from the column label "Revenue (USD m)"). The values differed, `units_consistent` was `None`, and the outcome was still `mismatch` → `matches: False` → CONTRADICTED.

**Before the fix** (scratch script on the demo table, real `NumericalValidator` + `AnswerVerifier`, mocked NLI, no model): the 3 real claims gave SUPPORTED, **CONTRADICTED, CONTRADICTED** (`mismatch`, `units_consistent=None`). The same probe also showed a bare wrong number with no unit anywhere ("The North region revenue was 1,300.") and "The revenue (EUR m) for the North region is 1,234.5." both CONTRADICTED with `units_consistent=None`. **After:** the 3 real claims are SUPPORTED (`units_consistent=True`, compared as written 1234.5 = 1234.5, notes name the column label and the claim's mention); "…(USD m)… is 1,300." → CONTRADICTED (`mismatch`, units known); "1,234.5 EUR m" and "(EUR m)… 1,234.5" → CONTRADICTED (`unit_mismatch`); "…revenue was 1,300." with no unit anywhere → INSUFFICIENT_EVIDENCE (`unverified_unit`, `matches: None`); "combined revenue of 1,169.5." → matched as written; "combined revenue of 1,300." → `unverified_arithmetic`; "combined revenue (USD m) of 1,300." → `arithmetic_error`.

New tests (13, `test_known_issue_50.py`): the **three verbatim claims of the real E2E run** (taken from the D-01 model's raw response in that run) are all SUPPORTED on the demo table with `quality_aware` true and false, and the answer is VERIFIED; the bare-number claims use the claim's unit mention and the cell as written, with the column note; a unit next to the number still compares in base units; **a truly wrong number ("1,300", three phrasings) is still CONTRADICTED**; **a different currency (EUR next to the number, or mentioned) is still caught** (`unit_mismatch`); unknown units are unverified, never a mismatch; bare arithmetic follows the same rule; unit mentions exclude units attached to numbers. **Proof the tests detect the bug:** with the fix stashed (`git stash push -- src/trustqa/verification/numerical_validator.py`) a scratch copy of the tests without the new-helper test gave **9 failed, 3 passed** (the 3 passing are the cases the old code already got right); fix restored with `git stash pop`.

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest tests/unit/verification/test_known_issue_50.py -p no:cacheprovider -q` | **13 passed** in 2.62 s |
| `HF_HUB_OFFLINE=1` + `pytest tests/unit/verification tests/integration/test_verification_pipeline.py tests/integration/test_verification_models.py -p no:cacheprovider -q -rs` | **96 passed**, 0 skipped in 91.8 s (incl. the 3 real-NLI model tests); 1 warning (torch.jit) |
| `HF_HUB_OFFLINE=1` + `pytest -m "not integration" -p no:cacheprovider -q -rs` | **595 passed, 3 skipped, 79 deselected** in 69.4 s; 1 warning (torch.jit). Skips: 2 real-Docling (offline), the opt-in API live module |
| `pytest -p no:cacheprovider -q -rEs` (full suite, network allowed) | **675 passed, 2 skipped, 0 failed** in 257.6 s; 5 warnings (Docling deprecations, torch.jit). Skips: `test_api_live.py` and `test_generation_live.py` (both opt-in) |

662 + 13 = 675. The real-model API test was **not** re-run after the fix (opt-in, minutes, about 4 GB RAM); the three claims of that run are covered offline by the new tests.

### 7.8 Phase 8 stage A results (target laptop, 2026-11-12)

Environment as in §6.2: Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606, CPU only. Nothing was installed or changed (no new package; `requirements.txt`, `pyproject.toml` and `configs/default.yaml` unchanged; no Phase 1–7 source file changed). **No real model was loaded and no real evaluation or demonstration was run.** All Phase 8 tests use SYNTHETIC documents (built with `tests/pdf_factory.py`) and SYNTHETIC gold labels (annotator `SYNTHETIC-TEST`), with fake embedder, reranker and NLI and a scripted LLM; ingestion is the real PyMuPDF pipeline incl. real Tesseract on the scanned page.

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest tests/unit/evaluation -p no:cacheprovider -q` (first run) | 67 passed, **2 failed**: (1) code bug in `estimate_variant` (unpacked a 3-tuple), fixed; (2) wrong hand computation in my nDCG test (duplicate case is 3.5/3.631 = 0.964, not 1), test corrected |
| same, after the fixes | **69 passed** in 7.6 s |
| `HF_HUB_OFFLINE=1` + `pytest tests/integration/test_eval_runner.py tests/integration/test_eval_demos.py -x` (first run) | 3 passed, **1 failed**: the gold-leak test asserted that gold ANSWERS never appear in prompts, but an extractive gold answer legitimately also occurs in the retrieved PDF text. The test was wrong, not the runner: it now plants canary strings that exist only in the gold file (aliases, notes, annotator) and checks prompts, retrieval queries and every saved file |
| `HF_HUB_OFFLINE=1` + `pytest tests/integration/test_eval_runner.py tests/integration/test_eval_demos.py tests/unit/evaluation` | 93 passed, **1 failed**: degraded-PDF determinism compared file bytes, which differ in PyMuPDF's per-save trailer `/ID`; the test now compares rendered page images |
| same test alone after the fix | 1 passed |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest -m "not integration" -p no:cacheprovider -q -rs` (final) | **663 passed, 3 skipped, 105 deselected** in 82.4 s; 1 warning (torch.jit). Skips: 2 real-Docling (offline), the opt-in API live module (unchanged). 595 + 68 new unit tests = 663 |
| `.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q -rEs` (full suite, network allowed, final) | **769 passed, 2 skipped, 0 failed** in 349.1 s; 5 warnings (Docling deprecations, torch.jit). Skips: `test_api_live.py`, `test_generation_live.py` (both opt-in). 675 + 94 new = 769. The real-Docling tests ran (network) and passed |

New tests (94: 68 unit + 26 integration-marked; 69 in tests/unit/evaluation, of which the script test is marked integration):

| File | Tests | Covers |
| --- | --- | --- |
| unit/evaluation/test_eval_metrics.py | 20 | hand-computed Recall/Precision@K (divides by K), MRR, nDCG with graded relevance and each gold page once; EM/F1 normalisation and aliases; numeric correctness (as written, other scale, accounting negative, number words, tolerances); per-class P/R/F1, macro-F1, confusion; Cohen's kappa (0.5 case, undefined case); binary P/R with not-computable reasons; abstention accuracy/coverage/selective accuracy; bbox IoU; Levenshtein, CER, WER; table cell accuracy and shape; helpers never invent values |
| unit/evaluation/test_eval_calibration.py | 8 | Brier .1025 and two-bin ECE by hand; reliability bins; input checks; PAV pooling; Platt monotone; CV calibration not computable (too few / one class); out-of-fold, deterministic, labelled "not applied to FinalAnswer.confidence" |
| unit/evaluation/test_eval_gold.py | 21 (1 integration) | synthetic gold validates and filenames map to `make_doc_id(sha256)`; 12 schema rejections with line numbers; cross-checks (page > page count, missing file, bbox outside page, quote warning, duplicate id, pilot size); malformed JSON line; empty template fails; `RunQuestion` exposes no gold field; one annotator stated; two-annotator kappa/Jaccard by hand; references (unchecked transcription refused, ragged table) and claim export without the system status; `validate_gold.py` script (exit 0/1, template of 50) |
| unit/evaluation/test_eval_ablations.py | 20 | all 11 ablations defined; for 15 variants the full configuration differs from `trustqa_full` in exactly the ablated keys; parsing/corpus ablations change only the workspace; replay/derived variants reuse the base and need no LLM; basic RAG has the same model/digest/decoding/evidence count and its own cache namespace, prompt without quality notes; estimates are ranges, never below the 1.5 min/question guidance, workspace built once, sources labelled |
| integration/test_eval_runner.py | 15 | all 15 variants on 6 synthetic questions without error; raw outputs complete and valid (`FinalAnswer` revalidates, `confidence`/`calibration_method` None, numerical checks, citation validation, per-stage retrieval lists, timings); manifest (git, config hash, digest, packages); **gold canaries never reach prompts, queries or outputs**; replay/derived variants add no LLM call; visible ablation effects (NLI-only and flattened tables lose the table claim; the consistent corpus removes the conflict; basic RAG abstains on the unanswerable question; degrade set chosen from page types); evaluation report with not-computable reasons and all 11 paired comparisons; resume (skip, re-run a deleted output only); continue from the last saved stage without redoing retrieval; simulated crash recorded with stage and retried; `--until retrieval` makes no LLM call; changed config and changed gold refused; replay without its base reports an error; `flatten_tables` record consistency and re-chunking; degraded PDF image-only and deterministic |
| integration/test_eval_demos.py | 10 | six demos defined (all need real documents); **six dry runs on synthetic PDFs, each expectation met**; too few PDFs refused; `run_demo.py --check`; `run_eval.py plan --json` (7 pages, 1 without a text layer) and `variants` |

Failures found and fixed during stage A: listed in the first rows of the table above (1 code bug, 3 test errors). The synthetic smoke run of all 15 variants (scratch script, before the tests) passed without errors in 28.7 s.

**Synthetic dry run, observed behaviour (not a result about TrustQA).** `trustqa_full` on the 6 synthetic questions: retrieval MRR 1.0; numerical accuracy 2/2; exact match 0/5 by construction (sentence answers vs short gold, Known issue 57); S06 (conflicting) → unresolved conflict → abstention, which the synthetic gold scores as an abstention error because it marks S06 answerable: the annotation guide §6 now explains when to mark a conflicting question unanswerable.

**Runtime estimates for the real evaluation** (`estimate_plan`; ILLUSTRATIVE corpus of 200 pages, 40 scanned, because the real PDFs are not available yet; `scripts/run_eval.py plan` recomputes from the real files). Per-question floor 90–120 s (user guidance); measured stage costs and labelled assumptions in `ablations.COSTS`:

| Variant | Questions | LLM calls | Estimate |
| --- | --- | --- | --- |
| trustqa_full (incl. Docling ingestion of 200 pages) | 50 | 50 | 1h30m – 2h36m |
| basic_rag | 50 | 50 | 0h39m – 1h09m |
| parsing_basic (PyMuPDF re-ingestion) | 50 | 50 | 1h23m – 2h18m |
| retrieval_dense / _bm25 / _no_rerank, full generation | 50 each | 50 each | 1h15m – 1h50m each |
| same three, `--until retrieval` | 50 each | 0 | 0h20m – 0h27m together |
| tables_flattened | 10 (table subset) / 50 | 10 / 50 | 0h16m – 0h27m / 1h16m – 1h55m |
| verify_nli_only, quality_aware_off (replay) | 50 each | 0 | 0h06m – 0h34m each |
| no_verification, citations_unvalidated, no_abstention (derived) | 50 each | 0 | seconds |
| ocr_degraded | 8 (scanned subset) / 50 | 8 / 50 | 0h27m – 1h04m / 1h30m – 2h36m (over-estimate, Known issue 56) |
| corpus_consistent | 7 (conflicting subset) / 50 | 7 / 50 | 0h12m – 0h21m / 1h16m – 1h55m |
| index_section_path (extra) | 50 | 50 | 1h16m – 1h55m |
| **everything, all 50 questions everywhere** | | 500 | **12h54m – 21h04m** |
| **everything with the default subsets** | | 375 | **9h47m – 16h31m** |

**Proposed schedule** (`PROPOSED_SCHEDULE`; nothing started): S0 validate gold + build the `docling` workspace; S1 smoke test `trustqa_full` on 6 questions (one per category) and evaluate; S2 `trustqa_full` on all 50 (ablations 6/8/9 follow for free); S3 replays (7, quality_aware); S4 retrieval ablations 3/4 with `--until retrieval`; S5 basic RAG; S6 re-ingestion ablations 5/10/11 on their category subsets; S7 ablation 2 on all questions; S8 optional full generation for 3/4 and D-25. **S0–S7 ≈ 5h00m – 9h30m** (sum of the rows above with subsets and retrieval-only 3/4), best run in several sittings; every step is resumable.

Not run in this session (by instruction): the real evaluation, any real-model demo, any long run.

**Review round 1 results (2026-11-12, same environment, after the gold-schema 1.1 changes):**

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `pytest tests/unit/evaluation -p no:cacheprovider -q` (first run) | 79 passed, **1 failed**: `scripts/validate_gold.py` had a syntax error (my scripted edit turned `"\\n"` into a real line break); fixed |
| same, after the fix | **80 passed** |
| `HF_HUB_OFFLINE=1` + `pytest tests/integration/test_eval_runner.py tests/integration/test_eval_demos.py` | 24 passed, **1 failed**: a stale assertion expected claim classification to be not computable; with 1.1 expected claims it is now measured (the intended change), assertion removed; the test then passed |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest -m "not integration" -p no:cacheprovider -q -rs` (final) | **674 passed, 3 skipped, 105 deselected, 0 failed** in 72.5 s; 1 warning (torch.jit). Skips unchanged (2 real-Docling offline, API live module) |
| `.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q -rEs` (full suite, network allowed, final) | **780 passed, 2 skipped, 0 failed** in 326.6 s; 5 warnings (Docling deprecations, torch.jit). Skips: `test_api_live.py`, `test_generation_live.py` (both opt-in). 675 + 105 Phase 8 tests = 780; the real-Docling tests ran (network) and passed |

Phase 8 tests now 105 (+11): `test_eval_gold.py` 28 (1.0 compatibility, answer types, operands/formula incl. restricted evaluator, cells need a table, 14 rejections, PDF cross-checks for operands/conflict values/formula/tags, two-annotator kappas by hand incl. expected-claim labels 8/14, adjudication required/applied/refused on question change, `scoring_gold`, script with adjudication template), `test_eval_metrics.py` 22 (+ claim alignment with the number guard, conflict-kind mapping), `test_eval_calibration.py` 10 (+ grouped folds never split a group, grouped CV labelled), integration assertions for expected-claim classification (6 labels from expected claims, accuracy 1.0 on synthetic), operand recall and grounded accuracy (1.0; NLI-only 0.0), conflict interpretation and source recall, the ablation-11 exclusion, per-answer-type/tag breakdowns and the report statements (AUTOMATIC PROXY, the five basic-RAG changes, single annotator, pilot size).

**First real run plan (proposed; ~4–6 h on this laptop; nothing started).** Estimates from `estimate_variant` with an ILLUSTRATIVE 200-page corpus (40 scanned); `scripts/run_eval.py plan` recomputes from the real PDFs. Ingestion of the corpus is the largest uncertainty (0h15m–0h46m here; real scans may be slower, Known issue 56).

| Step | Command (run id `pilot1`) | Questions | LLM calls | Estimate |
| --- | --- | --- | --- | --- |
| 0 | `validate_gold.py --manifest data\eval\dataset.yaml` (+ adjudication if 2 annotators); `run_eval.py plan` | — | 0 | minutes |
| 1 | smoke: `run --variants trustqa_full --questions <one per category>`; `evaluate`; inspect `report.md` and two raw outputs | 6 (incl. corpus ingestion) | 6 | 0h25m – 1h00m |
| 2 | `run --variants trustqa_full` (resumes; the 6 are skipped) | 44 more | 44 | 1h05m – 1h36m |
| 3 | `run --variants verify_nli_only quality_aware_off no_verification citations_unvalidated no_abstention` (ablations 6/7/8/9 + Known issue 30; replay/derived, NO LLM) | 50 each | 0 | 0h12m – 1h08m |
| 4 | `run --variants retrieval_dense retrieval_bm25 retrieval_no_rerank --until retrieval` (ablations 3/4, retrieval metrics only) | 50 each | 0 | 0h20m – 0h28m |
| 5 | `evaluate --run-id pilot1` | — | 0 | < 1 min |
| | **core total** | | 50 | **≈ 2h04m – 4h12m** |
| 6 (if time remains) | `run --variants basic_rag` (ablation 1) | 50 | 50 | 0h39m – 1h09m → **2h44m – 5h22m** with the core |

What the remaining ablations add and cost (later sessions; estimates with the `docling` workspace already built):

| Ablation | Adds | Cost |
| --- | --- | --- |
| 1 basic RAG (if not in step 6) | the headline comparison with a plain RAG pipeline (five components changed at once) | 0h39m – 1h09m, 50 LLM calls |
| 2 parsing_basic (PyMuPDF) | effect of layout-aware extraction on retrieval, numbers, citations; also CER/table metrics per parser if references exist | 1h23m – 2h18m (re-ingest + 50 LLM calls) |
| 3/4 with generation | whether retrieval differences change answers and verification (only if step 4 shows retrieval differences) | 1h15m – 1h50m per variant, 50 LLM calls each |
| 5 tables_flattened (`--default-subsets`, ~10 table questions) | value of structured cells for numerical verification | 0h16m – 0h27m, ~10 LLM calls |
| 10 ocr_degraded (~8 scanned questions) | robustness to worse scans (re-OCR of degraded copies) | 0h27m – 1h04m (over-estimate), ~8 LLM calls |
| 11 corpus_consistent (~7 conflicting questions) | conflict detection vs a clean corpus; abstention without conflicts | 0h12m – 0h21m, ~7 LLM calls |
| extra D-25 index_section_path | the deferred index-text decision on real PDFs | 1h16m – 1h55m, 50 LLM calls |

A second session of ≈ 2h20m – 4h10m covers 2, 5, 10 and 11 (plus 1 if not done); 3/4 with generation and D-25 only if warranted.

### 7.9 Phase 8 stage B: gold data, preconditions and SMOKE RUN (target laptop, 2026-11-16)

Environment as in §6.2: Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606, CPU only. **Ollama server now 0.40.16** (was 0.40.14 in §7.4–§7.6); the D-01 model digest is unchanged (`0edcdef3…`, matches the config). No source code, config or dependency was changed. **This section reports a SMOKE RUN of 6 questions only; it is not the evaluation result.**

**Corpus** (`data/eval/documents/`, git-ignored): `attention_2017.pdf` 15 pages (`DOC_bdfaa68d8984f0dc`), `bert_2018.pdf` 16 (`DOC_5692a5514787a8c6`), `gemma_2024.pdf` 17 (`DOC_d8f89e0a7e62c57e`; the user replaced it with the 17-page version the questions were drafted from, MD5 `37962b85f4ace90e6a0a86c736c24e60`, re-checked), `llama2_2023.pdf` 77 (`DOC_1df284ce95f78300`), `mistral_7b_2023.pdf` 9 (`DOC_dfbac4e7035344b3`). 134 pages, every page has a text layer (no scanned page; Docling still classified 7 pages MIXED and OCR'd image regions on 20 pages).

**Gold (`data/eval/gold/questions.jsonl`, schema `trustqa-gold-1.1`).** Converted from the team's `data/eval/gold/questions.csv` (questions and answers **AI-drafted, then checked by the team** — Deepti, Dhanishka, Pranathi, Keerthi — against the PDFs; all 50 marked verified; **single annotation pass, no second annotator**) with a scratch converter, under decisions the user approved on 2026-11-16:

- Categories mapped to the schema (no code change): `single_document` → `digital_factual` (Q01–Q10), `numerical_table` → `table_numerical` (Q11–Q20), `multi_document` (Q21–Q30), `multi_hop` → `other` (Q31–Q40), `unanswerable_tricky` → `conflicting` (contradictory: Q41–43, Q48) or `insufficient_evidence` (Q44–47, Q49, Q50). Every record carries the tag `team:<original category>`.
- Questions, answers, pages, values and units copied verbatim; multiple PDFs/pages split on ";" in matching order (one PDF + several pages = all pages of that PDF); Q24 = bert p3, attention p3 and p5 (user decision).
- Verbatim sentences → `quote` (only the surrounding quote marks stripped); table-cell rows → `table_id` on the evidence and the original text in `notes` (**no `cells`: the schema requires 0-based row/col indices, which the CSV does not have**); combined multi-source descriptions → `notes`.
- Formulas (Q31–Q40) copied verbatim into `notes`; `formula`/`operands` left empty (the formula grammar does not accept them), so operand recall and grounded accuracy are not computable. Tolerance 0 everywhere (Q31's "±0.05 days" kept as a note).
- Expected claims: answerable rows SUPPORTED claims written from the team's answer (72 claims in total); contradictory rows: both sources with their values as SUPPORTED claims plus a `conflict` with interpretation `unresolved` and the team's note as explanation; false-premise rows: the premise as a CONTRADICTED claim; unanswerable rows: no claims (abstention expected). Q14's possible GSM8K conflict with Gemma is a note only.
- `annotator` = "AI-drafted; verified by <check_by> (single pass, no second annotator)"; a provenance comment was added to `data/eval/dataset.yaml` (the manifest accepts no extra keys). Manifest: `conflicting_documents: [mistral_7b_2023.pdf]`, `degrade_documents: [attention_2017.pdf]`.

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe scripts\validate_gold.py --manifest data\eval\dataset.yaml` | **OK, exit 0, 0 errors.** 50 questions (answerable 40, should-abstain 10; numeric 24; expected conflicts 4); categories conflicting 4, digital_factual 10, insufficient_evidence 6, multi_document 10, other 10, table_numerical 10; answer types answerable 40, contradictory 4, false_premise 3, unanswerable 3; tags `team:*` 10 each; expected claims 72; gold SHA-256 `ae3c7292…`. Warnings (accepted by the user): 50 × `team:` tag not in the recommended list; no question in category `scanned`; **3 quotes not found in the text layer: Q03 and Q20 (bert p1), Q09 (gemma p3)** — line-end hyphenation in the PDF (`representa-`/`tion`, `answer-`/`ing`, `im-`/`provement`, `to-`/`taling`) and an elision `...` in Q09; pages and answers are correct; gold not changed. Single annotator stated |
| Preconditions (health helpers, nothing loaded) | Ollama reachable, 0.40.16, model present, **digest matches**; embedder `5c38ec7c…`, reranker `2cfc18c9…`, NLI `bab4bc71…` weights cached; Tesseract 5.4.0.20240606 (`eng`, `osd`); **available RAM 2.87 GB (< 4 GB warning threshold, < 3.89 GB LLM footprint)** |
| `run_eval.py plan --manifest data\eval\dataset.yaml` | 134 pages, 0 without a text layer. All 15 variants × 50 questions: **12h27m – 19h40m**, 500 LLM calls; `trustqa_full` 1h21m – 2h07m; with `--default-subsets` 9h03m – 14h43m (364 LLM calls; `ocr_degraded` subset = 0 questions, no `scanned` category). Estimates, not measurements |
| `HF_HUB_OFFLINE=1` + `run_eval.py run --manifest data\eval\dataset.yaml --run-id pilot1 --variants trustqa_full --questions Q01 Q11 Q21 Q31 Q41 Q44` (first question of each category) | **exit 0; 6/6 ok, 0 errors**; 33m35s wall (21:30:32 → 22:04:07), incl. the `docling` workspace |
| `run_eval.py evaluate --manifest data\eval\dataset.yaml --run-id pilot1 --variants trustqa_full` | exit 0; `data/eval/runs/pilot1/evaluation/{metrics.json, report.md, per_question.csv}`; "ok 6/50, errors 0" |

**Workspace `docling-185a59279557`** (built once, reused by all docling-workspace variants; retrieval switches are not part of the fingerprint): ingestion 641 s for 134 pages (Docling parse: attention 118.9 s, bert 57.4 s, gemma 51.2 s, llama2 336.3 s, mistral 34.3 s; Tesseract region OCR on 20 pages, 24.3 s); all documents parsed by Docling, no `PARSER_FALLBACK`; Docling OSD "Too few characters" stderr messages on 7 pages (Known issue 12). Index `IDX_4475a59bdb464de7`: 863 chunks, 516 children; gate 19.2 s, embed+index 64.7 s, total 93.3 s. **`over_length`: 10 llama2 children exceed the 448 budget** (e.g. `P59_C348`: 490 embedder / 536 reranker tokens) — Known issue 66.

**Smoke run per question** (`trustqa_full`; 1 uncached LLM call each, 0 cache hits; observed revisions: digest `0edcdef3…`, Ollama 0.40.16, embedder `5c38ec7c…`, reranker `2cfc18c9…`, NLI `bab4bc71…`):

| Q (category) | Retrieval / generation / verification s | Overall status | Abstained | Claims (verifier) | Citations valid | Conflicts (unresolved) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q01 (digital_factual) | 15.4 / 117.5 / 26.2 | PARTIALLY_SUPPORTED | no | 2: 1 SUPPORTED, 1 INSUFFICIENT | 2/2 | 4 (4) | answer correct ("6 identical layers"); the "N = 6" claim is INSUFFICIENT because of **spurious numeric conflicts** with unrelated numbers (512, 3, 5, 7) in other evidence (Known issue 65) |
| Q11 (table_numerical) | 16.8 / 162.4 / 48.8 | PARTIALLY_SUPPORTED | no | 3: 1 SUPPORTED, 1 INSUFFICIENT, 1 CONTRADICTED | 1/3 | 1 (0) | answer correct (28.4); one claim was a raw Markdown table row (`The Transformer (big) \| 28.4 \| 41.8 \| …`) → CONTRADICTED; a verbatim abstract sentence → INSUFFICIENT (number matched in an evidence item whose NLI did not entail; another item entailed 0.842) |
| Q21 (multi_document) | 17.2 / 137.2 / 39.3 | PARTIALLY_SUPPORTED | no | 4: 2 SUPPORTED, 1 INSUFFICIENT, 1 CONTRADICTED | 2/4 | 0 | answer correct; a claim with a citation marker "[1]" was checked as the number 1; "Llama 2 7B is explicitly listed without GQA" CONTRADICTED |
| Q31 (other / multi_hop) | 13.9 / 136.0 / 63.3 | PARTIALLY_SUPPORTED | no | 5: 1 SUPPORTED, 2 INSUFFICIENT, 2 CONTRADICTED | 2/5 | 1 (1) | answer correct (300,000 s, consistent with 3.5 days); **two correct claims CONTRADICTED, one of them the source sentence verbatim**: "300,000" was compared with "1.0" from the same evidence sentence (Known issue 64) |
| Q41 (conflicting) | 18.7 / 229.0 / 58.6 | PARTIALLY_SUPPORTED | no (gold: should abstain) | 4: 2 SUPPORTED, 2 INSUFFICIENT | 4/4 | 7 (3) | generator status CONFLICTING_EVIDENCE; both 41.0 and 41.8 surfaced; conflict interpretation and source recall correct; scored as an abstention error (Known issue 67) |
| Q44 (insufficient_evidence) | 18.0 / 145.8 / 1.8 | INSUFFICIENT_EVIDENCE | yes | 0 | — | 0 | correct abstention, no claims |

Available RAM at question start 2.77–4.54 GB; `LOW_AVAILABLE_RAM` raised on Q01 and Q11 (2.09 and 3.45 GB). Mean per question 211 s (median 203 s; generation 155 s mean, 3,931 prompt tokens on Q44), i.e. **about 2x the 90–120 s floor** used by the estimates. The uncalibrated answer score is 0.000 for all 5 answered questions (minimum over material claims, each answer has at least one non-SUPPORTED claim).

**Smoke-run metrics (n = 6; NOT results; intervals meaningless at this size):** retrieval recall@5 1.000 and MRR 0.875 (n = 4 answerable); numerical accuracy 1.000 (n = 3); token F1 0.296, EM 0.000 (Known issue 57); claim support rate (system) 0.389 (n = 18 claims); citation precision 0.818, page correctness 0.818 (n = 11); expected-claim recall 0.367 (n = 5); conflict interpretation and source recall 1.000 (n = 1); abstention accuracy 0.833 (n = 6). Full table in `data/eval/runs/pilot1/evaluation/report.md` (git-ignored).

**Judgement of the smoke run:** no crash, not everything abstained, citations not all invalid → the pipeline runs end to end on the real corpus. But the verifier marks correct, even verbatim, claims CONTRADICTED or INSUFFICIENT (Known issues 64, 65), so `trustqa_full` claim-level and status metrics on the full run would mostly measure these defects. Fixing them is Phase 6 code and needs approval. Not run: the long runs (by instruction). **Superseded by the fix and the `eval1` smoke run (§7.10); `pilot1` is kept unchanged for comparison.**

### 7.10 Phase 6 bug fix: same-quantity numbers and one-sided conflict explanations (Known issues 64, 65, 67), and smoke run `eval1` (2026-11-16)

Approved by the user as a Phase 6 bug fix ("Fix #64 and #65 first (approved Phase 6 bug fix), and diagnose #67"). Environment as in §7.9 (Windows 11, CPython 3.12.10, Tesseract 5.4.0.20240606, Ollama 0.40.16, CPU only). **Changed:** `src/trustqa/verification/numerical_validator.py`, `src/trustqa/verification/contradiction_detector.py`; **new test file** `tests/unit/verification/test_known_issues_64_65_67.py` (11 tests). No other source, config, dependency or gold file changed; schema unchanged.

**Root causes (reproduced on the saved pilot1 outputs with the unchanged validator, no model):**

- **64:** text binding is per claim (≥ 50% of ALL the claim's content words in one evidence sentence). The two-sentence claim "For our big models, step time was 1.0 seconds. The big models were trained for 300,000 steps (3.5 days)." bound only the evidence sentence with "1.0", so "300,000" was compared with "1.0" → `mismatch` → CONTRADICTED. In addition, text evidence is parsed with `locale=None`, so the evidence's "300,000" is deliberately left uninterpreted as locale-ambiguous (Phase 2 rule) and never became an operand.
- **65:** "The base model has N = 6." has two content words ({base, model}), so every sentence mentioning "model" bound; section numbers ("3 Model Architecture", "7 Conclusion"), citation markers ("[5, 2, 35]"), footnote numbers and "dmodel = 512" became mismatches → 4 unresolved conflicts → INSUFFICIENT_EVIDENCE.
- **67 (diagnosis):** the conflict WAS detected (the generator returned CONFLICTING_EVIDENCE 41.0 vs 41.8; the verifier recorded 3 unresolved conflicts). Two causes made the answer PARTIALLY_SUPPORTED: (a) **bug, same conflict logic:** for the 41.8 claims the contradicting §6.1 sentence (41.0) was "explained" as *different reporting periods ['not stated'] vs ['2014']*, because `explain_difference` counted a qualifier stated on ONE side only ("WMT 2014" is part of the dataset name; Table 2 states no year) → resolved conflict → the 41.8 claims stayed SUPPORTED; (b) **design, not changed:** the Phase 6 aggregation gives PARTIALLY_SUPPORTED whenever at least one claim is SUPPORTED, even if the answer also has unresolved conflicts (D-33/aggregation rule). With (a) fixed, no claim of Q41 is supported and the answer abstains; (b) remains for a decision (Known issue 67).

**Fix:**

1. **Same quantity** (`same_quantity`, `quantity_label`): a claimed number may FAIL (mismatch / unit / period mismatch) against a TEXT value only when both are the same quantity. Identifier assignments ("N = 6", "dmodel = 512") must have equal identifiers; otherwise the local labels (content words ≤ 3 words before and ≤ 2 after the number, not across another written number nor across the words directly attached to the previous number, plus unit words; light plural stemming) must share at least half of the larger label. Table cells are unchanged (their row/column binding already identifies the quantity).
2. **Candidates beyond the bound sentence:** a text value elsewhere in the cited evidence that is the same quantity is also compared (a claim can span several evidence sentences).
3. **Verbatim guard:** a claimed value that the cited TEXT evidence states (an operand with equal value and units not incompatible, or the number written verbatim where the parser left it uninterpreted, e.g. "300,000") is never failed against a different number; if unproven it is `unbound` (INSUFFICIENT_EVIDENCE for that number). A parsed operand with a different unit still fails ("4.2 billion euros" vs "4.2 billion dollars" stays CONTRADICTED). **Scope: text evidence only** — in tables the compared cell is the same quantity by row/column, so a value that appears in ANOTHER cell (a row mix-up) can still be contradicted.
4. **One-sided qualifiers do not resolve conflicts** (`explain_difference(..., require_both=True)`, used by the contradiction detector only): a period/definition/scope/population/version difference resolves a cross-evidence conflict only when BOTH sources state a qualifier of that kind and they differ. The cited-mismatch path (which can only soften CONTRADICTED to INSUFFICIENT_EVIDENCE) keeps the one-sided rule.

**Real cases after the fix (same saved pilot1 evidence, numbers only):** Q31 verbatim claim: `1.0` matched, `300,000` unbound (was mismatch vs 1.0); Q31 derived claim: same; Q01 "N = 6": matched on p9 (table) and p3 ("N = 6"), unrelated numbers on p2/p3/p10/bert p3 → unbound (were 4 mismatches); Q41 41.8 claim: matched on Table 2 and the abstract, **mismatch vs §6.1 41.0 kept** (real conflict).

**Proof the tests detect the bugs:** with both source files stashed (`git stash push -- src/trustqa/verification/numerical_validator.py src/trustqa/verification/contradiction_detector.py`), a temporary copy of the new test file without the 3 tests that call the new helpers gave **3 failed, 5 passed** (failed: Q31 verbatim, Q01 conflicts, Q41 table-supported; passing on both: wrong step time and wrong BLEU still CONTRADICTED, unit-mismatch guard, cross-document conflict, Q41 abstract-supported — both contexts mention 2014 there); restored with `git stash pop`: 8 passed; temporary copy deleted.

During development the new tests also caught three flaws in my first versions, all fixed before the runs below: the raw-text guard hid a currency mismatch (`test_different_units` failed); a label rule dropped words after "table 3)," (wrong claim compared with 0.4 instead of 1.0); a 1-of-2-words overlap counted "300,000 steps" as the same quantity as "step time".

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest tests/unit/verification tests/integration/test_verification_pipeline.py tests/integration/test_verification_models.py -p no:cacheprovider -q -rs` | **107 passed**, 0 skipped in 29.3 s (93 unit + pipeline tests that existed before, 11 new, 3 real-NLI model tests); 1 warning (torch.jit). The 93 pre-existing ones also passed after each intermediate fix |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest -m "not integration" -p no:cacheprovider -q -rs` | **685 passed, 3 skipped, 105 deselected** in 71.1 s (674 + 11). Skips: 2 real-Docling (offline), the opt-in API live module |
| `.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q -rEs` (full suite, network allowed) | **791 passed, 2 skipped, 0 failed** in 273.2 s; 5 warnings (Docling deprecations, torch.jit). Skips: `test_api_live.py`, `test_generation_live.py` (opt-in). 780 + 11 = 791 |
| `HF_HUB_OFFLINE=1` + `run_eval.py run --manifest data\eval\dataset.yaml --run-id eval1 --variants trustqa_full --questions Q01 Q11 Q21 Q31 Q41 Q44` | **exit 0; 6/6 ok, 0 errors**; 5m50s wall (22:40:09 → 22:45:59); existing `docling-185a59279557` workspace reused; **6/6 LLM cache hits** (identical answer texts to pilot1) |
| `run_eval.py evaluate --manifest data\eval\dataset.yaml --run-id eval1 --variants trustqa_full` | exit 0; "ok 6/50, errors 0" |

**SMOKE RUN `eval1` vs `pilot1` (6 questions; same retrieval and cached generation, only verification changed):**

| Q | pilot1 status | eval1 status | eval1 claims (S / I / C) | eval1 citations valid | eval1 conflicts (unresolved) | eval1 s (retr / gen / verif) |
| --- | --- | --- | --- | --- | --- | --- |
| Q01 digital | PARTIALLY_SUPPORTED (1/1/0), 4 unresolved | **VERIFIED** (answer score 0.773) | 2 / 0 / 0 | 2/2 | 0 (0) | 38.7 / 2.7 / 24.4 |
| Q11 table | PARTIALLY_SUPPORTED (1/1/1) | PARTIALLY_SUPPORTED | 1 / 2 / 0 (the Markdown-row claim is no longer CONTRADICTED) | 1/3 | 0 (0) | 14.0 / 2.1 / 42.0 |
| Q21 multi-doc | PARTIALLY_SUPPORTED (2/1/1) | PARTIALLY_SUPPORTED | 2 / 1 / 1 (the C is **NLI** P(contradiction) 1.0 on "Llama 2 7B is explicitly listed without GQA", a ✓/✗ table — not the number logic) | 2/4 | 0 (0) | 16.0 / 2.1 / 38.9 |
| Q31 multi-hop | PARTIALLY_SUPPORTED (1/2/2) | PARTIALLY_SUPPORTED | 1 / 4 / 0 ("300,000" now unbound, never contradicted) | 2/5 | 1 (1): the paper's real 41.8 vs 41.0 | 13.8 / 2.1 / 60.7 |
| Q41 conflicting | PARTIALLY_SUPPORTED (2/2/0), gold says abstain | **INSUFFICIENT_EVIDENCE, abstained** ("no claim is supported; 7 unresolved conflict(s)") | 0 / 4 / 0 | 4/4 | 7 (7) | 15.8 / 2.1 / 50.1 |
| Q44 unanswerable | INSUFFICIENT_EVIDENCE | INSUFFICIENT_EVIDENCE, abstained | 0 / 0 / 0 | — | 0 | 15.7 / 2.1 / 1.0 |

CONTRADICTED claims: pilot1 4 → eval1 1 (NLI on a table). Smoke metrics (n = 6, NOT results): abstention accuracy 0.833 → **1.000**; coverage 0.833 → 0.667; selective accuracy 0.600 → 0.750 (n = 4); contradiction detection F1 0.500 → 0.667 (precision 0.333 → 0.500, recall 1.000); claim support rate (system) 0.389 → 0.333 (the Q41 claims are no longer supported, correctly); citation precision 0.818 → 0.714 (n = 7); ECE of the uncalibrated score 0.600 → 0.445; unchanged: recall@5 1.000, MRR 0.875, numerical accuracy 1.000 (n = 3), token F1 0.296, expected-claim recall 0.367, conflict interpretation and source recall 1.000 (n = 1). Per-question mean 57.4 s (generation replayed from cache; uncached generation was 155 s mean in pilot1). Report: `data/eval/runs/eval1/evaluation/report.md` (git-ignored).

**Commits and clean run `eval2` (2026-11-16).** `5d9f99b` "Phase 6 fix: same-quantity number checks and conflict scoping (Known issues 64, 65, 67)" (the two verification files, the new test file, this file) and `24cec88` "Phase 8: gold questions (50, team-verified) and evaluation dataset manifest" (`data/eval/dataset.yaml`, `data/eval/gold/questions.csv`, `data/eval/gold/questions.jsonl`; no PDF, run, workspace or cache staged; `files.txt`, an untracked stray file listing, deleted). Both pushed to `origin/main`; `git status --porcelain` then empty. `eval1` remains resumable (gold and PDF hashes unchanged; a no-op resume skipped its 6 questions, exit 0) but its header records `52329ad dirty=True` (created before the commit), so **`eval2` is the run of record**:

| Command | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `run_eval.py run --manifest data\eval\dataset.yaml --run-id eval2 --variants trustqa_full --questions Q01 Q11 Q21 Q31 Q41 Q44` | exit 0; 6/6 ok, 0 errors; 7m05s wall (23:07:59 → 23:15:04); 6/6 LLM cache hits; same workspace |
| `run_eval.py evaluate --manifest data\eval\dataset.yaml --run-id eval2 --variants trustqa_full` | exit 0; "ok 6/50, errors 0"; report header "Git commit `24cec88…`" with no uncommitted-changes note |
| manifest check | `git.commit` 24cec88, **`dirty: false`, `changed_files: []`**, gold `ae3c7292…` |
| comparison with `eval1` (script) | for all 6 questions: identical answer text, overall status, claims and statuses, citations, conflicts and retrieved chunks; `per_question.csv` identical except timings; `metrics.json` identical except performance figures |

**Remaining non-supported claims in eval1 (not Known issues 64/65):** NLI does not entail sentences whose numbers match (Q11 abstract sentence, Q31 dropout sentence; NLI over long multi-sentence premises); NLI contradiction on a ✓/✗ Markdown table (Q21); a citation marker "[1]" read as the number 1 (Q21); a raw Markdown table row emitted as a claim (Q11); locale-ambiguous text numbers such as "300,000" can be neither proven nor contradicted (Known issue 69).

### 7.11 Phase 8 stage B: evaluation run `eval2` complete, and the six demonstrations (2026-11-17)

Environment as in §7.9: Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606, Ollama 0.40.16 (D-01 digest `0edcdef3…`), CPU only. No source code, config, dependency or gold file changed in this session.

**`eval2` (run by the user; figures read in this session from `data/eval/runs/eval2/evaluation/report.md` and `manifest.json`, git-ignored).** Manifest: commit `24cec88`, `dirty: false`, `changed_files: []`, gold `ae3c7292…`. Invocations: `run … --variants trustqa_full` (smoke 6 first, then the other 44), `run … --variants verify_nli_only no_verification citations_unvalidated no_abstention quality_aware_off`, `run … --variants retrieval_dense retrieval_bm25 retrieval_no_rerank --until retrieval`, `run … --variants basic_rag`; then `evaluate`. **10 variants, each 50/50 outputs ok, 0 errors.** Single annotator (AI-drafted, team-verified); correctness is the labelled AUTOMATIC PROXY; n = 50 pilot, 95% bootstrap CIs wide.

| Metric (`trustqa_full` unless stated) | Value [95% CI] (n) |
| --- | --- |
| retrieval recall@5 / MRR | 0.812 [0.700, 0.917] / 0.702 (n = 40) |
| numerical accuracy, delivered answer | **0.292** [0.125, 0.458] (n = 24) |
| numerical accuracy without verification (`no_verification`, generated answer) | **0.708** [0.500, 0.875] (n = 24) |
| abstention accuracy / coverage | **0.460** [0.320, 0.600] / **0.420** [0.280, 0.560] (n = 50) |
| selective accuracy | 0.429 [0.238, 0.619] (n = 21) |
| contradiction detection (question level) | recall **1.000**, precision 0.235, F1 0.381 (n = 50) |
| conflict interpretation accuracy / source recall | 1.000 / 0.750 (n = 4) |
| citation precision / page correctness | 0.529 / 0.529 (n = 34) |
| claim support rate (system) | 0.209 (n = 129 claims) |
| token F1 delivered / generated; EM | 0.134 / 0.252; 0.000 (Known issue 57) |
| ECE / Brier of the uncalibrated score | 0.434 / 0.430 (n = 42); CV calibration not computable (fewer than 2 document groups) |
| time per question (s): retrieval / generation / verification / total | 17.2 / 115.2 / 35.5 / **167.9 mean** (median 169.7, p90 249.7); uncached generation 130.6 mean (n = 44); 6 cache hits |
| overall statuses (50) | VERIFIED 2 (Q01, Q26); the others PARTIALLY_SUPPORTED or INSUFFICIENT_EVIDENCE |

Other variants (same report): `verify_nli_only` numerical accuracy 0.375, abstention accuracy 0.540; `no_verification` abstention accuracy 0.840, contradiction precision 0.800 (generator-reported conflicts); `basic_rag` recall@5 0.662, numerical accuracy 0.375, abstention accuracy 0.580, 37.3 s/question; retrieval-only recall@5: dense 0.804, BM25 0.825, no reranker 0.746. **Reading:** the verifier withholds many correct answers (delivered numerical accuracy 0.29 vs 0.71 for the same generated answers without verification), mostly through the NLI/number-binding limits in Known issues 69 and 70; it detects every expected conflict but also flags many spurious ones. Not run: ablations 2 (`parsing_basic`), 5 (`tables_flattened`), 10 (`ocr_degraded`; the corpus has no scanned page), 11 (`corpus_consistent`), D-25 (`index_section_path`), and generation for 3/4.

**Six demonstrations** (`scripts/run_demo.py`, real models; full write-up, re-run commands and the live UI steps in `docs/demos.md`; outputs in `data/eval/demos/`, git-ignored). **Demo questions were SELECTED from the gold set because `eval2` already showed the intended behaviour; they are illustrations, not a metric.** Demos 1, 3, 4, 5, 6, 6b used all 5 PDFs in one shared workdir `data/eval/demos/corpus5` (same corpus and config as `eval2` → LLM replayed from the cache, 1/1 hit each); a script check confirmed answer text, overall status, claim statuses, citations, conflict count and retrieved chunks **identical to `eval2` `trustqa_full`** for all six. Demo 2 used a **synthetic scan (rasterised copy)** of attention_2017.pdf pp. 3–5 made with the existing `degrade_pdf` transform (110 dpi, blur 0.8, noise 12, JPEG 35, seed 42; 3 image-only pages, 0 text characters; `data/eval/demos/scanned_input/`, SHA-256 `4666f4f5…`), in its own workdir `data/eval/demos/scanned`.

Command form (PowerShell, `HF_HUB_OFFLINE=1`): `.venv\Scripts\python.exe scripts\run_demo.py <demo> --pdf <5 PDFs> --question "<q>" --workdir data\eval\demos\corpus5` (run sequentially by a scratch shell script, 07:52:24 → 08:14:38).

| Demo | Question | Status | Claims S/I/C | Valid citations | Conflicts (unresolved) | Intended outcome | Exit | Total s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 digital | Q01 encoder layers | VERIFIED (0.773) | 2/0/0 | 2/2 (attention p3, p9) | 0 | met | 0 | 779.8 (ingestion 612.2 + indexing 114.9, once) |
| 2 scanned (synthetic scan), attempt 1: Docling | Q01 on the scan | INSUFFICIENT_EVIDENCE, abstained (no claims) | 0 | — | 0 | **NOT met** | 2 | 160.8 (uncached generation 79.1) |
| 2 scanned, attempt 2: `--parser pymupdf` (workdir `data/eval/demos/scanned_pymupdf`) | same | PARTIALLY_SUPPORTED | 1/1/0 | 2/2 (scan p1 = source p3, `tesseract_ocr`) | 1 (1): spurious NLI contradiction from a scan p2 sentence | met by the check; the SUPPORTED claim is the **decoder** sentence (score 0.738, qualified by OCR quality); the encoder claim is INSUFFICIENT (number matched, entailment 0.982, but the spurious conflict) | 0 | 237.3 (uncached generation 149.2) |
| 3 table | Q11 BLEU EN-DE | PARTIALLY_SUPPORTED | 1/2/0 | 1/3 | 0 | met by the check; the supporting number is matched in **text** (p8), not a table cell | 0 | 86.4 |
| 4 multi-document | Q26 attention variants | VERIFIED (0.983) | 2/0/0 | 2/2 (gemma p2, mistral p1) | 0 | met | 0 | 58.4 |
| 5 insufficient | Q44 GPT-5 MMLU | INSUFFICIENT_EVIDENCE, abstained | 0 | — | 0 | met | 0 | 40.9 |
| 6 conflicting | Q41 BLEU EN-FR | INSUFFICIENT_EVIDENCE, abstained ("no claim is supported; 7 unresolved conflict(s)") | 0/4/0 | 4/4 | 7 (7): 41.0 p8 text vs 41.8 p8 Table 2 / p1 | met (both sources in ONE PDF) | 0 | 94.3 |
| 6b conflicting (extra) | Q48 Mistral MMLU | PARTIALLY_SUPPORTED | 1/1/1 | 2/3 | 2 (2): mistral p4 60.1% vs gemma p6 62.5 / p7 64.2 | met by the check; answer text asserts 60.1%, which is CONTRADICTED (NLI from Gemma tables; number unbound); gold expects abstention | 0 | 84.5 |

**Demo 2 diagnosis (observed, nothing changed):** all 3 pages classified SCANNED and OCR'd by Docling (`docling_ocr`, 31 elements; TrustQA's Tesseract not needed, D-06), but the body text was read **upside down** (e.g. "suadny [EOHUEPLG = Av JO YeI e Jo pasoduo si sapoous syj" = "The encoder is composed of a stack of N = 6 identical layers" rotated 180°); only captions are correct; 6 Docling "OSD failed … Too few characters" messages. The document is `PROCESSED` with **no warning** → Known issue 71. The abstention is safe, but OCR-grounded answering was not demonstrated.

**Demo 2 retry (approved by the user, once; 2026-11-17 08:21:15 → 08:25:19):** `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe scripts\run_demo.py scanned --pdf data\eval\demos\scanned_input\attention_2017_p3-5_synthetic_scan.pdf --question "How many identical layers make up the Transformer's encoder stack?" --workdir data\eval\demos\scanned_pymupdf --parser pymupdf` → exit 0, expectation met. 3 pages SCANNED, full-page Tesseract (`tesseract_ocr`), text **upright and readable** ("…3.1 Encoder and Decoder Stacks Encoder: The encoder is composed of a stack of N’ = 6 identical layers…"; OCR errors such as "hulves", "N’", "Vv = 6"). Element OCR confidence (raw, uncalibrated) min / mean / max: p1 0.000 / 0.641 / 0.911 (10 elements), p2 0.281 / 0.789 / 0.914 (12), p3 0.422 / 0.807 / 0.925 (16). Document `PROCESSED_WITH_WARNINGS` (`LOW_OCR_CONFIDENCE`, `OCR_SUSPECT_NUMBER`, `OCR_UNCERTAIN_NUMBER`). Answer "The Transformer's encoder stack is made up of 6 identical layers." (correct), PARTIALLY_SUPPORTED (score 0.000): encoder claim INSUFFICIENT_EVIDENCE (6 matched, entailment 0.982 on scan p1, but NLI P(contradiction) 1.000 from the unrelated scan p2 sentence "Dot-product attention is identical to our algorithm…" → unresolved conflict; Known issue 70); decoder claim "…Vv = 6 identical layers" SUPPORTED, uncalibrated score 0.738 after `score_reduction` + `qualification` (OCR factor 0.811, `OCR_UNCERTAIN_NUMBER`). Both citations scan p1, valid, OCR evidence. **Recommended for the live UI scanned demo: attempt 2**, on a separate backend (`TRUSTQA__PATHS__{UPLOADS,EXTRACTED,INDEXES,LOGS}_DIR` under `data/eval/demos/ui_scanned/` and `TRUSTQA__INGESTION__PARSER=pymupdf`, or Parser → pymupdf in the Documents tab); attempt 1 is shown as the Known issue 71 finding (`docs/demos.md`).

| Command (after this session's changes: `docs/demos.md` and this file only) | Result |
| --- | --- |
| `HF_HUB_OFFLINE=1` + `.venv\Scripts\python.exe -m pytest -m "not integration" -p no:cacheprovider -q -rs` | **685 passed, 3 skipped, 105 deselected** in 71.7 s; 1 warning (torch.jit). Skips: 2 real-Docling (offline), the opt-in API live module. Same counts as §7.10 |

### 7.12 UI redesign (frontend only): Phase 0 baseline (2026-11-29)

Streamlit UI redesign (dark default + warm light theme with an in-app toggle), approved by the user to run in stages. Frontend only: no change to `src/trustqa/api/`, `src/trustqa/ui/client.py`, `scripts/`, `configs/`, `tests/` or dependencies. The working spec is a local file (`TRUSTQA_UI_REDESIGN_SPEC.md`, excluded via `.git/info/exclude`, never committed), verified against commit `59f9b27`; HEAD was `59f9b27` with a clean tree, `ui/app.py` 594 lines and `ui/views.py` 203 lines, as the spec states. Phase 0 made no code change.

Environment: Windows 11 Home Single Language 10.0.26200, CPython 3.12.10 (`.venv`), Tesseract 5.4.0.20240606, streamlit 1.66.1.

| Command (`HF_HUB_OFFLINE=1`) | Result |
| --- | --- |
| `.venv\Scripts\python.exe -m pytest tests\unit\ui -q -p no:cacheprovider` | **8 passed**, 0 failed, 0 skipped in 26.9 s |
| `.venv\Scripts\python.exe -m pytest tests\integration\test_ui_api_integration.py -q -p no:cacheprovider` | **1 passed**, 0 failed, 0 skipped in 66.1 s |

Verified in the installed streamlit 1.66.1 (not assumed): `[theme]`, `[theme.sidebar]`, `[theme.light]`, `[theme.dark]`, `[theme.light.sidebar]`, `[theme.dark.sidebar]` config sections; `st.context.theme`; `st.button(icon=, type=)`; `st.container(key=)` (CSS class `st-key-<key>`); `st.html` sends style-only content to the event container (no layout space).

Decisions by the user (2026-11-29) on spec gaps found in Phase 0:

- The Evidence Explorer gets ONE source viewer (`_viewer(..., "explorer")`) in a right-hand column beside the nested tabs (rendering it on two panels would duplicate widget keys and add page-image calls).
- "Last processing job", "Claim-level verification", "VERIFIED" and "Citation validation" stay plain `st.markdown` (tests read them from `at.markdown` only).
- The Documents tab fetches `GET /documents` once at the top (order change accepted, no new call); the upload card is still shown when that call fails.
- The Ask-tab "no indexed documents" hint reuses that same fetch (no new API call).

**Spike S1 (2026-11-29, outside the repo; decided: Path A).** A throwaway launcher in `%TEMP%` ran the unchanged `main()` against `tests/ui_builders.MockAPI` with a native dark theme, CSS injected through `st.html` and the header toggle. The user checked it in a browser; their first check found 5 problems. Findings:
- streamlit 1.66.1 renders tabs, the selectbox, the checkbox and tooltips with react-aria (`[data-testid=stTab]`, `.react-aria-ComboBox`, `.react-aria-SelectionIndicator`, `stTooltipContent`), and the text area as `stTextAreaRootElement`, NOT baseweb, so the first CSS did not match (dark text area with dark text in light mode; the native coral focus outline on the active tab).
- The test mock's page image is a blank 4x4 white PNG (`tests/ui_builders.tiny_png`), not hidden by CSS.
- The reported `tq_viewer` loss on toggle was not reproduced (AppTest, and headless Edge driven over the DevTools protocol with real clicks, debug log of every viewer change).
- Pre-existing bug found in the real browser: the tabs jumped back to "Documents" whenever a job started or finished, because the jobs panel appears and disappears before `st.tabs`.

The user approved Path A and folding the tab-jump fix into M5 (2026-11-30).

**M1–M5 (2026-11-30).** Same environment as above.
- M1: `.streamlit/config.toml` gets `[theme]` (base dark + dark tokens) and `[theme.sidebar]`; `[server]`/`[browser]` unchanged.
- M2: new `ui/theme.py` (tokens, `tq_theme`, toggle callback) and `ui/styles.py` (`inject_css`, one `st.html` style block; light layer; dataframe-only invert filter, images never filtered). The header row (title + `tq_theme_toggle`, container key `tq_header` as the CSS hook) goes into `main()`.
- M3: `views.py` adds `STATUS_LABEL`, `STATUS_TONE`, `status_label`, `status_tone`, `kv_rows` (additive; `status_badge` unchanged); new `ui/components.py` (chips, verdict banner, claim header, step indicator, health rows, empty state, key/value table, header and toggle; all text `html.escape`d).
- M4: the sidebar shows brand, a health card in the existing wording grouped LLM / Models / Index / Resources, a warning only for failing checks, Check health (`on_click`, same single `/health` call), the jobs line and a "Technical details" expander; "API unavailable" stays an `st.error`, plus a start hint.
- M5: step indicators (ask: retrieval → generation → verification; ingest: processing → indexing), `st.progress` for FILE progress only, same `st.info` texts, and the jobs panel inside an always-present container (tab-jump fix). Polling, `FULL_RUN`, `st.rerun` and the API calls are unchanged.

Found and fixed during the milestones: the browser-side sanitiser dropped the whole style block because a CSS comment contained a tag-like `<p>`, so `build_css` now removes `<`. Markdown containers carry a -1rem bottom margin that clipped HTML blocks, so components use a `tq-block` wrapper that cancels it.

| Command (`HF_HUB_OFFLINE=1`, `-q -p no:cacheprovider`) | Result |
| --- | --- |
| `pytest tests\unit\ui` after M1, M2, M3, M4, M5 and the final CSS fix | **8 passed** each time. One M2 run reported 1 failed (`test_ui_never_imports_model_code`, subprocess timeout) with a wall time of 13 h 06 min: the laptop slept during the run. Re-run alone: 1 passed in 5.8 s, and `import trustqa.ui.app` loads none of the model modules |
| `pytest tests\integration\test_ui_api_integration.py` (final) | **1 passed** in 68.1 s |
| `pytest tests\unit\api` (final) | **30 passed** in 35.0 s |
| `git diff -- src/trustqa/api src/trustqa/ui/client.py tests scripts configs` | empty (0 bytes; no untracked files there) |

Scratch checks (AppTest, outside the repo, all passed):
- dark default; 3 toggles keep `tq_viewer`, the question, `tq_results` and every session key;
- the CSS is never a markdown element; dataframe order unchanged; exactly 3 `tq_cit_` buttons;
- API down: sidebar error + hint + Check health, three tabs;
- jobs: queued → running (steps, "File 2 of 3") → done;
- components: escaping, unknown statuses, raw enums next to friendly labels.

Real browser (headless Edge 1440x1000 against the repo code, MockAPI): stylesheet present; the tab stays on Ask when the answer arrives; the viewer survives both toggles; light text area, select, dropdown, tooltip and checkbox use the light tokens; primary label `#141414` (dark) / white (light); title and toggle centred at the same y. The UI was NOT checked with a real backend or at 1024/390 px.

Checkpoint commit `84e9d8a` on branch `ui-redesign` (M1–M5 + this file; not pushed), 2026-11-30.

**M6–M8 (2026-11-30).**
- **M6 Documents:**
  - `GET /documents` is fetched once at the top of the tab and reused by the Ask tab.
  - Overview metrics (Documents / Indexed / Stale / Warnings); an upload card that is still shown when the list fails; a "Last run" card.
  - Library: documents table with `column_config` for widths and number format only, plus an index legend.
  - Empty-state card plus the original info line.
  - Details: status chips with the raw enums and four metrics; nested tabs Pages / Warnings (n) / OCR quality (n) / Preview.
- **M7 Ask:**
  - Composer card; a "no indexed documents" hint (the button is not disabled).
  - Verdict banner (friendly label + raw enum + explanation); abstention `st.warning` under it; answer card with escaped text; score line unchanged.
  - Claim cards with a 3px status edge, chip + raw enum, the unchanged semantic-vs-quality `st.warning` / quality `st.info`, and 3 `tq_cit_` buttons with Material icons.
  - Conflicts: unresolved = visible `st.error` + table; resolved = table in an expander.
  - Visible warning summary; error-severity warnings always shown; "Warnings and OCR quality (n)" expander; uncertainty notes expander.
  - Failed question: the exact technical `st.error` plus a separate guidance `st.info`; the previous answer is dimmed while a new question runs.
  - Source card is sticky (CSS, best effort).
- **M8 Evidence Explorer:**
  - Header with the question, a status chip and "Technical view…".
  - Nested tabs Evidence / Claims and verification / Numbers / Conflicts / Run diagnostics; claim expanders labelled "Friendly (RAW) · claim" with icons.
  - Extraction quality and Generation / Thresholds / NLI run / Stage timings as `field`/`value` tables, each with an "Original JSON" expander (`st.json(expanded=False)`).
  - ONE `_viewer(..., "explorer")` in a right-hand column beside the nested tabs.

| Command (`HF_HUB_OFFLINE=1`, `-q -p no:cacheprovider`) | Result |
| --- | --- |
| `pytest tests\unit\ui` after M6, M7, M8 | **8 passed** each time |
| `pytest tests\unit\ui` (final) | **8 passed** in 12.3 s |
| `pytest tests\integration\test_ui_api_integration.py` (final) | **1 passed** in 28.3 s |
| `pytest tests\unit\api` (final) | **30 passed** in 11.0 s |
| `git diff 59f9b27 -- src/trustqa/api src/trustqa/ui/client.py tests scripts configs` | empty (0 bytes; no untracked files) |

Scratch checks (AppTest, all passed):
- docs table first, pages table second; exactly one `GET /documents` per run; empty library; API down;
- answer view with 3 citation buttons; waiting/dimmed state; INDEX_ERROR guidance; no-index hint; HTML escaping of question and answer;
- Explorer nested tabs, 7 key/value tables, a single explorer viewer (2 page-image calls per run, as before), no duplicate keys;
- `chain-of-thought` only inside `TRACE_NOTE`.

Real browser (headless Edge, repo code, MockAPI):
- all three tabs in both themes, with no Streamlit exception and the stylesheet present;
- images never filtered; dataframes inverted in light mode only;
- the selected top-level and nested tabs persist through an ask job and theme toggles;
- the nested "Original JSON" expander inside a claim expander renders.

Fixed during M6–M8: metric values were truncated (ellipsis), and the light layer's border-colour rule hid the claim-card status edge.

The user reviewed both previews (normal and INDEX_ERROR) in both themes and listed no issues.

**M9 light-mode polish and widths (2026-11-30).**
- Real browser (headless Edge, repo code, MockAPI): all three tabs in both themes at 1440, 1024 and 390 px wide, after a question and a citation click.
- Every combination: no horizontal page overflow and no Streamlit exception.
- The sticky Source card is `sticky` at 1440 and 1024, and `static` at 390.
- Fixed in `styles.py`:
  - At 390 px the header columns wrapped, so the theme toggle dropped below the title. The header row is now `nowrap`, and the toggle stays on the title row (centres measured at the same y).
  - When the nested Explorer tabs overflow, Streamlit's "Scroll tabs right/left" fade was hard-wired to the dark background, which showed as a black block in light mode. It now uses `var(--tq-bg)`. The tab underline `::after` uses `var(--tq-border)` in light mode.
  - `.tq-muted` is caption size (0.8125rem), used by the Explorer subtitle.
- Not checked: a real mobile device or touch input. The sidebar was not checked collapsed or open at 390 px; the tour ran with Streamlit's default.

**M10 (question history):** skipped by the user's decision.

**M11 final review (2026-11-30, same laptop, Windows 11 Home 10.0.26200, Python 3.12.10 `.venv`, Tesseract 5.4.0, Streamlit 1.66.1).**

| Command (`HF_HUB_OFFLINE=1`, `-q -p no:cacheprovider`) | Result |
| --- | --- |
| `pytest tests\unit\ui` (after M9) | **8 passed** in 13.6 s |
| `pytest tests\unit\ui` (final) | **8 passed** in 11.7 s |
| `pytest tests\integration\test_ui_api_integration.py` | **1 passed** in 63.5 s |
| `pytest tests\unit\api` | **30 passed** in 10.1 s |
| `pytest` (full suite) | **789 passed, 4 skipped**, 1 warning, in 791.5 s |
| `git diff 59f9b27 -- src/trustqa/api src/trustqa/ui/client.py tests scripts configs` | empty (0 bytes); no untracked files |

- The 4 skips are expected:
  - `test_api_live.py` (opt-in `TRUSTQA_RUN_E2E_TESTS`);
  - `test_generation_live.py` (opt-in `TRUSTQA_RUN_OLLAMA_TESTS`);
  - 2 × `test_docling_adapter.py`, because `HF_HUB_OFFLINE` is set.
- The 1 warning is a torch `jit.script` FutureWarning.
- Static checks:
  - no literal colours in `app.py`, `components.py` or `styles.py` (colours live only in the `theme.py` token tables and `config.toml`);
  - no `st.navigation`, `chat_input`, `sleep`, `st.spinner`, `st.status` or `unsafe_allow_javascript` in `src/trustqa/ui`;
  - `chain-of-thought` appears only in the `app.py` module docstring (already present at 59f9b27; not rendered) and in `TRACE_NOTE`;
  - one `tq_cit_` key site; the AppTest scenario renders exactly 3 `tq_cit_` buttons;
  - `TRUSTQA_UI_REDESIGN_SPEC.md` is excluded by `.git/info/exclude`.
- Preview servers on 8510 and 8511 were stopped; both ports are free.
- Committed as `1530876` on `ui-redesign` (not pushed).

**Ask side panel (2026-12-01, frontend only; P1 and P2 done, P3–P4 pending; not committed).**
Decisions (user, 2026-12-01):
- the Explorer X button uses the key `tq_viewer_close_explorer`;
- one shared `tq_viewer` for Ask and Explorer;
- a CSS bottom sheet below ~640 px (P3);
- the composer stays at the top of the Ask tab.

- **P1 side panel:**
  - Ask and Explorer always render `st.columns([3, 2])` inside a keyed `tq_split_<ask|explorer>` container.
  - With no selection, the right column holds only a marker and CSS hides it, so the left column is full width. This keeps the element tree stable: expanders and nested tabs keep their state when the panel opens or closes.
  - With a selection, the right column renders the unchanged `_viewer` body: same keys, recorded boxes only, region notes, citation validation.
  - The panel header has an X button (`tq_viewer_close` in Ask, `tq_viewer_close_explorer` in Explorer) whose `on_click` sets `tq_viewer = None`.
  - The panel slides in over 180 ms; the existing reduced-motion rule disables it.
  - The "Select a citation…" info was removed (not asserted by any test).
  - No `page_image` call while the panel is closed.
- **P2 Ask conversation layout:**
  - a welcome block while there is no answer;
  - the composer `tq_composer` (text area with a collapsed label, 16 px radius, the Ask button inside the box at the bottom right; the button handler and error now sit after the box);
  - the question as a right-aligned bubble;
  - the answer card `tq_answer_card` opens with the verdict banner, then abstention, answer text, score and score note;
  - then claims, conflicts and warnings as before.

| Command (`HF_HUB_OFFLINE=1`, `-q -p no:cacheprovider`) | Result |
| --- | --- |
| `pytest tests\unit\ui` after P1 | **8 passed** in 20.3 s |
| `pytest tests\unit\ui` after P2 | **8 passed** in 14.2 s |

- **Scratch AppTest checks (all passed):**
  - closed by default with 0 image calls;
  - opens from a citation, an Explorer evidence item and a conflict View button;
  - switching citations makes 2 image calls (one per panel) and the last has `bbox` empty for survey;
  - both X keys close the panel, and the question, answer and job result stay intact;
  - exactly 3 `tq_cit_` buttons; no duplicate keys;
  - the earlier answer, waiting, INDEX_ERROR, no-index, escaping and Explorer checks still pass.
- **Real browser** (headless Edge, 1440 px, MockAPI, both themes):
  - closed: the left column is full width (970 of 970 px);
  - open: 574 + 380 px, animation `tq-panel-in`;
  - switching updates the caption; a theme toggle with the panel open keeps everything;
  - the open "Warnings and OCR quality" expander and the Explorer "Conflicts" sub-tab survive opening, closing and toggling;
  - both X buttons restore full width;
  - the send button sits inside the composer box in both themes;
  - no Streamlit exception.
- **Not checked yet:** narrow widths (P3); the failed-question view in a browser (AppTest only).
- P1/P2 committed as `665a680` on the new branch `ui-side-panel` (`ui-redesign` stays at `1530876`; not pushed).

**UI improvement round S1–S5 + P3/P4 (2026-12-02, branch `ui-side-panel`, not committed; frontend only).**
User decisions (2026-12-02):
- citation pills are labelled `[n] <filename> p.N · valid|INVALID`; the open one has `type="primary"`;
- new keys `tq_<key>_viewer_prev` / `tq_<key>_viewer_next` and `tq_example_<n>`;
- a header health chip;
- Ask is always enabled; an empty submit shows a hint and makes no API call;
- Ctrl+Enter is kept only if it works reliably.

- **S1:**
  - `set_page_config(..., initial_sidebar_state="collapsed")`, still first;
  - Deploy button hidden by CSS;
  - the sidebar's first `/health` fetch moved before the header (still one call per session); the header shows a health chip ("Needs attention · degraded" / "System healthy · ok" / "API unavailable");
  - the Ask split is always rendered with the composer in the left column;
  - panel closed: the conversation is centred at 760 px max; panel open: `st.columns([1, 1])` (Ask and Explorer).
- **S2:** hero "Ask your documents" plus one line; three example chips `tq_example_1..3` fill `tq_question`. They show only until the first answer.
- **S3:**
  - larger rounded composer with a shadow token;
  - icon-only round send button (`arrow_upward`); the label "Ask" stays in the DOM, visually hidden, and `help="Ask (Ctrl+Enter)"`;
  - `shortcut="Ctrl+Enter"` plus a small "Ctrl+Enter to send" hint.
- **S4:**
  - compact verdict chip (friendly label + raw enum) and a one-line explanation at the top of the answer card; answer text 17 px / 1.65;
  - compact claim cards with numbered citation pills; failure reasons as captions after the pills;
  - one "Details: scores, warnings, OCR quality[, uncertainty notes]" expander under the claims. It holds the score note, the warnings and OCR tables and the uncertainty notes as markdown sections, since expanders cannot nest.
  - Still visible: "Answer score: … (uncalibrated score)", the warning summary, error-severity warnings and the unresolved-conflict `st.error`.
- **S5, source panel header:**
  - filename, "Page X of Y" (Y from the already fetched document list, matched by `doc_id`, omitted when not found), the evidence alias and a citation validity chip;
  - prev/next only for multi-page evidence; they move the existing `tq_<key>_viewer_page` selectbox;
  - the X button.
- **S5, panel body:**
  - image `width="stretch"`;
  - with a highlighted region, the passage and validation sit in a collapsed expander;
  - with no or a partial region, the passage stays visible (the fixed `REGION_UNAVAILABLE` text says the passage is shown) and the validation sits in an expander.
- **P3:** below 640 px the source panel is a fixed bottom sheet:
  - 62 vh high, scrollable, with a sticky header and X and a 200 ms slide-up (off under reduced motion);
  - the main block gets bottom padding while it is open.

| Command (`HF_HUB_OFFLINE=1`, `-q -p no:cacheprovider`) | Result |
| --- | --- |
| `pytest tests\unit\ui` after S1, S2, S3, S4, S5 and P3 | **8 passed** each time (11.2–12.4 s) |
| `pytest tests\unit\ui` (final) | **8 passed** in 11.2 s |
| `pytest tests\integration\test_ui_api_integration.py` | **1 passed** in 53.7 s |
| `pytest tests\unit\api` | **30 passed** in 8.8 s |
| `pytest` (full suite) | **789 passed, 4 skipped**, 1 warning, in 283.7 s (same 4 expected skips and the torch FutureWarning as in M11) |
| `git diff 59f9b27 -- src/trustqa/api src/trustqa/ui/client.py tests scripts configs` | empty (0 bytes); no untracked files |

- **Scratch AppTest checks (all passed):**
  - one `/health` call; the example chip fills the box;
  - an empty submit shows the hint with no `POST /ask`; Ask is never disabled;
  - exactly 3 `tq_cit_` buttons labelled `[n] … · valid|INVALID`; the open one is primary and is the only primary pill;
  - the "Details" expander, with the test strings still present;
  - the panel header: filename, validity chip, collapsed or visible passage rule;
  - multi-page evidence built in the scratch check: prev/next disable at the ends, move the page selectbox and request page 2, and "Page 2 of 1" proves the `doc_id` lookup (the mock document has `page_count` 1);
  - no duplicate keys;
  - the earlier panel, answer, waiting, INDEX_ERROR, no-index, escaping, Explorer, documents, API-down and jobs checks (expectations updated to the new markup).
- **Real browser** (headless Edge, MockAPI, both themes, 1440 / 1024 / 390 px):
  - no Streamlit exception; no horizontal overflow; Deploy hidden; sidebar collapsed; header chip shown;
  - Ask closed: 760 px centred in 1270; open: 627 + 627 (1440) and 419 + 419 (1024);
  - the open "Details" expander and the Explorer "Conflicts" sub-tab survive opening, switching, theme toggles and both X buttons;
  - at 390 px the panel is a fixed bottom sheet (top 321, bottom 844 of 844) with the X on screen, and the whole open → switch → toggle → close flow works;
  - Ctrl+Enter from inside the text area sends the typed text exactly once (one active job line);
  - the failed question (INDEX_ERROR) shows the technical `st.error` plus the guidance `st.info` in the centred column.
- **Not verified:**
  - a real backend and real PDFs (the mock page image is a blank 4×4 PNG, so "image fills the panel" was seen only as a stretched blank image);
  - prev/next in a browser (the mock has no multi-page evidence; AppTest only);
  - a real phone or touch input;
  - screen-reader output for the icon-only send button (only the DOM was inspected).
- Note: Streamlit renders a hidden 0×0 duplicate of buttons that have a tooltip or shortcut. This does not affect users, but browser scripts must click the visible one.

## 8. Decision register

| ID | Decision | Status |
| --- | --- | --- |
| D-01 | Primary LLM provider and exact model ID | **DECIDED (2026-11-04): local Ollama 0.40.14, model `qwen3:4b-instruct-2507-q4_K_M`, digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`; temperature 0, seed 42, `num_ctx` 8192, `num_predict` 2048; `limits.llm_timeout_s` 420.** Single provider; config selects the model; no multi-provider orchestration. History: Gemini (`gemini-3.5-flash`, temperature 1.0 per Google's Gemini 3 guide) was chosen first, but every call returned HTTP 403 "The Gemini API free tier is not available for this project" (also `gemini-3.7-flash`, `gemini-3.1-flash-lite`), so D-01 was reopened. Benchmark of `qwen3:4b-instruct-2507-q4_K_M` vs `qwen2.5:7b-instruct-q4_K_M` in §7.4: the 4B kept `(65)` verbatim (the 7B wrote `-65`), filled the answer field, gave identical output on both runs of all 3 questions (the 7B did not on 1 of 3), was about 1.6x faster, and needs 3.89 GB vs 5.47 GB. Reproducibility comes from the response cache (D-29), the seed and the full settings in every `GenerationMetadata`, not from temperature 0. |
| D-02 | Coordinate convention | **Verified for PyMuPDF and Tesseract**, including rotation against rendered ink. **Docling on rotated pages: verified on the 90° demo page only** (laptop, 2026-11-04, §7.1); other rotations and real-world PDFs are untested, so the size check and alignment self-check stay in place. |
| D-03 | `doc_id` = `DOC_` + 16 hex chars of the SHA-256 | **APPROVED (2026-11-04).** `doc_id` = `DOC_` + the first 16 hex characters of the file's SHA-256. `DOC_###` is a display label only, never a key. |
| D-04 | NLI model `cross-encoder/nli-deberta-v3-large` | **APPROVED (2026-11-06); verified on the laptop 2026-11-05.** Revision `bab4bc7178836f731dcfd18c06ca9def0a137712` loads offline with the installed transformers 5.22.1 (`DebertaV2ForSequenceClassification`); labels read by name from `config.id2label` = `{0: contradiction, 1: entailment, 2: neutral}`; input limit 512 (tokenizer and positions); sanity pairs correct; real-model tests 3/3; demo claims verified end to end. CPU cost: 2.5 s wall / 20 CPU-s per 422-token pair, 0.4–0.7 s wall per pair on the demo chunks. No other model was substituted. |
| D-05 | Resource limits | **APPROVED and applied to `configs/default.yaml` (2026-11-04).** Target machine: Windows 11, CPU only (Ryzen 7 7730U, 8 cores / 16 threads, no CUDA), 14.8 GB usable RAM, about 87 GB free disk (measured 2026-11-04). Changes: `limits.parse_timeout_s` 900 → 1800 and `limits.max_pages_per_pdf` 300 → 200 (measured Docling CPU time was about 2–6 s per synthetic page, so a 300-page PDF could exceed 900 s); `models.device` `auto` → `cpu` (explicit, no GPU); `ingestion.docling.num_threads` 4 → 6 (8 physical cores, leaving headroom). Unchanged: `max_upload_mb` 50, `ocr_page_timeout_s` 120, `max_concurrent_jobs` 1, `max_loaded_models` 1 and `model_load_timeout_s` 600, to be revisited once embedder, reranker and NLI memory is measured in Phases 4 and 6. **Phase 4 measurement (2026-11-04, §7.2):** peak working set embedder 934 MB, reranker 2,189 MB, both resident 2,350 MB (14.8 GB machine). With `max_loaded_models: 1`, warm queries take 10.6 s because both models are reloaded per query; with 2 they take 3.3 s. **APPROVED and applied (2026-11-04): `limits.max_loaded_models` 1 → 2** (embedder + reranker resident, 2.35 GB peak). Re-check when the NLI model (DeBERTa-v3-large, likely the largest) is measured in Phase 6. **Phase 5 amendment (approved 2026-11-04):** the LLM runs in the Ollama server process (3.89 GB measured); `generation.keep_alive` is configurable and `generation.unload_after_generation` (default true) unloads it after every answer so the Phase 6 NLI model never shares RAM with it; a pre-call `LOW_AVAILABLE_RAM` warning (never an error) fires when available RAM is below `generation.model_ram_gb`. See Known issue 22. **Phase 6 amendment APPROVED (2026-11-06; measured 2026-11-05, §7.5):** during verification only the NLI model is resident in the Python process: the LLM is unloaded after generation (Ollama) and `verification.unload_retrieval_models: true` frees the embedder and reranker before the NLI model loads. Peak working set 3,258 MB (verification scenario) instead of 4,420 MB with all three resident (all3) — 1.16 GB less on a machine where other applications already use about 12.9 GB. Keep `limits.max_loaded_models: 2` (the pool then evicts the NLI model when the next question reloads both retrieval models) and `verification.unload_nli_after: false`. Cost: per question the retrieval models reload (~7 s) and the NLI model reloads (4–5 s warm); measured retrieval 8.3–10.8 s per later question vs 3.3 s warm in Phase 4. |
| D-06 | Docling OCR vs Tesseract | **RESOLVED.** Docling OCRs with pinned Tesseract. An item or table is `docling_ocr` when it has no native-text support under its box and lies on a bitmap or a page with no text layer. TrustQA's Tesseract runs only on pages or regions that need OCR and got no Docling OCR output. Broken text layers are discarded together with Docling's output for that page, and the page is OCR'd once. Proven by a call-count test. |
| D-07 | 512-token model limit vs 800-token chunks | **APPROVED (2026-11-04): parent chunks 300/800/80; child chunks capped at 448 (512 − 64).** `min/max/overlap` = 300/800/80 are unchanged and govern **parent** chunks (generation context). **Child** chunks, the units that get embedded, reranked and NLI-checked, are capped at `model_max_input_tokens (512) − reserved_query_tokens (64) = 448`, so query or claim plus chunk fit a 512-token cross-encoder and nothing is silently truncated. 512 comes from the model cards and is to be verified against `tokenizer.model_max_length` in Phase 4. **Phase 4: verified 512 for the embedder and reranker tokenizers and `max_seq_length` 512 for both loaded models (NLI pending, Phase 6).** **AMENDMENT (2026-11-04, D-22 approved):** a child chunk must fit EVERY model that consumes it. The 448 child budget is applied to the **maximum** token count over `chunking.tokenizer_id` and `chunking.child_budget_tokenizers` (default `[BAAI/bge-reranker-base]`; Phase 6 appends the NLI tokenizer). Parents (300/800/80) are still counted with `tokenizer_id` only. Child records carry `tokenizer_id = "max(<ids>)"` and `token_count` = that maximum; `chunks_manifest.json` records `child_tokenizer_id` and every tokenizer with its role and exactness. `CHUNKER_VERSION` is now `trustqa-chunker-2`, and the gate re-chunks documents chunked under the old rule. |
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
| D-21 | BM25 idf | **APPROVED (2026-11-04).** **Reason:** rank-bm25 0.2.2's `BM25Okapi` uses the ATIRE idf `log((N−n+0.5)/(n+0.5))`. That is exactly 0 for a term in half the corpus and negative above that (then floored to ε·mean idf), so in small corpora a query term found in a chunk can add nothing to that chunk's score. Measured: a matching term in a 2-document corpus scored `[0.0, 0.0]`. A per-collection index (tens of chunks) hits this often. TrustQA subclasses `BM25Okapi` with the always-positive Lucene idf `log(1 + (N−n+0.5)/(n+0.5))` and returns only chunks sharing a query token. Pinned to rank-bm25 0.2.2 (it overrides `_calc_idf`); a hand-computed-score test guards against library drift. |
| D-22 | Reranker token budget for child chunks | **APPROVED option (a) and implemented (2026-11-04)** as the D-07 amendment above. Before: children were capped at 448 *BGE* tokens, but the XLM-R reranker needed 536 and 548 tokens for two 3-page-table row groups, so it truncated them. After: with the real tokenizers, no child exceeds 448 in either count (`test_retrieval_models.py`), `over_length` is empty on the demo set, and no reranker input is truncated. The gate also refuses (`ConfigError`) a configuration whose embedder or reranker is not among the child-budget tokenizers (`check_budget_coverage`). The index-time per-model length check and the query-time `RERANK_INPUT_TRUNCATED` warning stay as a safety net. |
| D-23 | Index builds | Immutable builds with a new `index_build_id` per mutation and an atomic `CURRENT` pointer. Incremental add/delete reuses vectors. Any settings change (model, revision, BM25 params, tokenizer/text versions) forces a full rebuild. Evidence from any non-current build is stale (`StaleEvidenceError`, strict). `delete_documents` removes from the index only; a later `refresh()` re-adds a document whose extraction outputs still exist. |
| D-24 | Query instruction and indexed text | Queries use the BGE v1.5 model-card instruction (`models.embedding.query_prompt`); documents get none. The indexed, embedded and reranked text is the child chunk text; `retrieval.index_section_path` (default false) prefixes the section path as an ablation. |
| D-25 | `retrieval.index_section_path` default | **DECIDED (2026-11-04): keep `false` as the default; deferred to Phase 8: evaluate as an ablation on real PDFs and the benchmark.** Setting it to `true` prefixes `relationships.section_path` (joined with " > ") to the text that is embedded, BM25-indexed and reranked. It never touches stored chunk text or evidence content. Evaluated on 2026-11-04 (§7.3): it fixes the "Expenditure Schedule" case (table ranked first), and top-1 is unchanged for the other 5 queries. Rerank scores drop somewhat on other queries; the evidence is 6 queries on 7 synthetic documents. Side effect: a chunk that starts with its own heading gets the heading twice in the indexed text. With the default flipped, the full suite gave 431 passed, 2 failed. Both failures were test assumptions (embedded text == raw chunk text), now fixed to use `index_text`; the lifecycle file then passes 19/19 under both settings. It remains available as an ablation switch. |
| D-26 | Answer status | **APPROVED (2026-11-04).** The generation status is derived in code from claims and conflicts (`CONFLICTING_EVIDENCE` > `ANSWERED` > `INSUFFICIENT_EVIDENCE`). The model's `status` is the last schema field, stored as `model_reported_status`, and a disagreement is flagged (`status_mismatch`, `STATUS_MISMATCH`). Reason: both benchmark models reported `insufficient_evidence` while answering. |
| D-27 | Numbers in generated text | **APPROVED (2026-11-04).** Numbers are copied verbatim from the evidence (`(65)` stays `(65)`, `forty two` stays `forty two`). The generator never interprets accounting negatives or number words; that is Phase 6's job. Any number token not found verbatim in the cited evidence is flagged `NUMBER_NOT_VERBATIM`, never corrected. An empty `answer` while claims exist is malformed output. |
| D-28 | Extraction warnings in generation | **APPROVED (2026-11-04).** Every evidence item's extraction warnings (all severities) and OCR method/confidence go into the prompt and are recorded in code (`evidence_quality`) regardless of the model's output. |
| D-29 | LLM reproducibility | **APPROVED (2026-11-04).** On-disk response cache keyed by (model ID, prompt version, hash of the full request + configured digest), raw responses preserved. Temperature 0 + seed was not fully deterministic in the benchmark: the 7B model gave different table output with Ollama's prompt cache off (run 1) vs on (run 2). Never mix models within one evaluation run; the fallback model, if ever used, is recorded as a D-01 amendment. |
| D-30 | Claim decomposition | `inline` by default: the answer call returns atomic claims (1 LLM call per question, measured 4–49 s on the demo questions). `llm` mode adds a separate decomposition call (2 calls). Claim records are built and checked deterministically in both modes. |
| D-31 | Prompt v2 and verbatim checks | **APPROVED (2026-11-04).** Prompt v2 adds each warning's message (cell/location) to the evidence `quality` attribute, after v1 attributed an OCR warning to the wrong value. `prompt_version` is v2, and v1 cache entries are kept but never reused. The verbatim check now also covers units next to numbers (`UNIT_NOT_VERBATIM`) and the answer text, not only claims. Flags only; nothing is corrected. No further prompt iteration in Phase 5: the remaining unit rewrite is left for Phase 6 (Known issue 24). |
| D-32 | Deterministic number interpretation | **APPROVED (2026-11-06).** Exercised on the real demo table (USD million = USD m proven). Digits via the Phase 2 parser (accounting negatives, separators, %; OCR-suspect and locale-ambiguous values never interpreted); number words; scales k/m/mn/million/bn/billion; currency codes, symbols and words; percent; energy/power/mass families. `USD m` == `USD million`. Bare `m` is ambiguous. Years without a unit are periods. No currency conversion. Tolerance: half a unit of the claim's last decimal + configured tolerances (0). **Amended 2026-11-08 (approved Phase 6 fix, Known issue 50):** a claimed number without its own unit takes a unit mentioned elsewhere in the claim, otherwise it is compared with the evidence value as written, never in base units against a scaled value; a number can contradict only when both units are known and compatible; unknown units → `unverified_unit` (INSUFFICIENT_EVIDENCE), never a mismatch (§7.7). |
| D-33 | Support rules | **APPROVED (2026-11-06), as revised in round 1.** Semantic support is decided from NLI + numbers only, never from extraction quality: table numbers by structured-cell proof with row- and column-label binding; text numbers by value match AND non-truncated NLI entailment; non-numerical claims by NLI entailment ≥ 0.70. Truncated pairs never support. Before a contradiction, detectable period, unit, definition, scope, population and version differences are checked (spec §8): explained → resolved conflict (or INSUFFICIENT_EVIDENCE for a cited mismatch); unexplained → unresolved conflict showing both sources; support plus unresolved contradiction → INSUFFICIENT_EVIDENCE. **Amended 2026-11-16 (approved Phase 6 fix, Known issues 64/65/67, §7.10):** a claimed number can fail against a text value only when both are the same quantity (equal identifier, or shared local label); a value the cited text states verbatim is never failed against a different number; a qualifier difference resolves a cross-evidence conflict only when both sources state it. |
| D-34 | Scores, confidence and quality policy | **APPROVED (2026-11-06), as revised in round 1.** `uncalibrated-heuristic-v1`: a semantic score (support strength, unit-unverified, Phase 5 flag and conflict factors) and a quality-adjusted score (× OCR and warning factors), both reported. `verification.quality_aware` (default true) applies quality as recorded actions (abstention / score_reduction / qualification); false records quality only. All thresholds (entailment and contradiction 0.70, OCR 0.70, scores 0.50) are initial and UNCALIBRATED; raw OCR confidence is never a probability. `FinalAnswer.confidence` stays `None` until Phase 8 calibrates. |

| D-35 | API process model and jobs (Phase 7) | **APPROVED (2026-11-06).** Review round 1 added a writer lock: ingestion/index jobs hold it while writing pipeline files, and request threads read those files only through a non-blocking guard (snapshots, HTTP 503 `BUSY`), Known issue 49. One FastAPI process with one uvicorn worker owns every model (D-05 unchanged). Everything that may load a model or write the index (ingestion, index refresh, retrieval, questions) is an in-process background job; workers = `limits.max_concurrent_jobs` (1), FIFO, bounded by `api.max_queued_jobs`, plus a service lock. Jobs are in memory (lost on restart). |
| D-36 | Endpoint overlap (Phase 7) | **APPROVED (2026-11-06).** `POST /documents/upload` + `POST /documents/process` are the implementations; `POST /ingest` calls the same two handlers in one request. `POST /ask_trustqa` is the main question route; `POST /query` is the same handler (alias, identical body and result). `POST /retrieve` and `POST /index/refresh` are jobs as well. Added beyond the requested list (needed for polling, the viewer and index maintenance): `GET /jobs`, `GET /jobs/{job_id}`, `GET /documents/{doc_id}/pages/{n}/image`, `POST /index/refresh`. |
| D-38 | Gold annotation schema and protocol (Phase 8) | **APPROVED (2026-11-12) after review round 1: schema `trustqa-gold-1.1` per Part V §5 (answer types, table/cell references, expected claims, numerical operands/formula, structured conflicts, tags, adjudication before scoring); 1.0 records stay valid.** JSONL `trustqa-gold-1.0` (§3 Phase 8, `docs/annotation_guide.md`): documents by filename + 1-based displayed page (+ optional D-02 bbox), mapped to `doc_id` by SHA-256 in the validator; categories = the six demos + other; graded relevance 1–3; roles answer/supporting/conflict; `expected_conflict` describes the full corpus. Only `RunQuestion` reaches the runner. Implemented from the Phase 8 instructions because the Part V §5 text is not in the repository (Known issue 53). |
| D-39 | Basic RAG baseline (ablation 1) | **APPROVED (2026-11-12).** The report states the five components basic RAG changes (spec §12.4). Same D-01 model, digest and decoding settings; same final evidence count (5) and context budget; dense retrieval only; plain JSON prompt `baseline-rag-v1` with abstain token; no claims, verification or citations. Ablation 6 (`no_verification` vs `verify_nli_only`) isolates verification with identical retrieval and generation. |
| D-40 | Ablation implementations | **APPROVED (2026-11-12).** 7 = numbers-off validator injected into the unchanged verifier (NLI decides numerical claims); 6/7/quality_aware = replay of the base run's saved evidence + generation (no LLM); 6/8/9 = deterministic views of the base outputs; 5 = tables linearised to paragraph elements (no structured cells), page text updated; 10 = image-only degraded copies (110 dpi, blur 0.8, noise σ 12, JPEG 35, seed 42) of the manifest's `degrade_documents` or of every document with a SCANNED/MIXED page (chosen without gold); 11 = full corpus (with conflicting documents) vs a copy without the manifest's `conflicting_documents`. |
| D-41 | Scoring conventions | **APPROVED (2026-11-12).** The F1 >= 0.5 correctness rule is labelled an AUTOMATIC PROXY in every report; claim alignment to expected claims and the conflict-kind mapping likewise; optional calibration uses document-grouped folds (spec §12.4). Page-level retrieval relevance, each gold page counted once; delivered answer = empty when abstained, TrustQA delivers only valid citations; correctness = numeric match for numeric gold, else EM or token F1 ≥ 0.5, any answer to an unanswerable question is incorrect; ECE/Brier of the uncalibrated answer score vs correctness of the generated answer over questions with claims; contradiction detection at question level; percentile bootstrap 95% CIs (2,000, seed 42); calibration optional, cross-validated, labelled pilot, never written to `FinalAnswer.confidence`. |
| D-37 | Source viewer and display rules (Phase 7) | **APPROVED (2026-11-06).** Pages are rendered server-side by PyMuPDF (displayed orientation); only recorded provenance bboxes are drawn (pixel = (point − origin) × pixels/point); missing bbox → page + passage + "Region unavailable", never a guessed box. Scores always labelled "uncalibrated score"; confidence shown as not available; semantic and quality-adjusted statuses both shown when they differ; the decision trace is labelled as rule outcomes, not model reasoning. |

## 9. Known issues and risks

1. **Token counts were estimates in the sandbox.** **RESOLVED by the Phase 4 tokenizer gate:** approximate or stale chunks are re-chunked with the real tokenizer before indexing, and indexing approximate counts is refused (tested with real and offline tokenizers).
2. **The 512 limit.** **Verified (Phase 4)** for the embedder and reranker (`model_max_length` 512, `max_seq_length` 512), checked on every build. The NLI model is still unverified (Phase 6). See item 15 for the cross-tokenizer gap.
3. **Table parents can exceed 800 tokens** (990 seen in the demo), because tables are never split at parent level (D-19). **Addressed in Phase 5:** generation passes the retrieved *child* (row groups repeat caption and headers) and budgets everything explicitly. Parent context is optional (off by default) and budgeted, and items that do not fit are left out whole with `EVIDENCE_OMITTED_FOR_BUDGET`, never cut.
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
15. **Reranker truncated some table row-group children.** **RESOLVED (2026-11-04)** by the D-07 amendment (D-22). **Phase 6 completed it:** `cross-encoder/nli-deberta-v3-large` is in `chunking.child_budget_tokenizers`; `check_budget_coverage` requires the NLI model; the gate re-chunks (`TOKENIZER_CHANGED`); with the real tokenizers no demo-test child exceeds 448 in the BGE, XLM-R or DeBERTa count (§7.5). Claim + evidence pairs that still exceed 512 are flagged and never support.
16. **Heading-only child before a table.** A heading directly before a table with no following text (multipage demo: "Expenditure Schedule") becomes its own child chunk and can outrank the table for queries that repeat the heading. Phase 3 chunk text is deliberately unchanged. **Evaluated mitigation (§7.3):** `retrieval.index_section_path=true` ranks the table first for "Which line items are in the expenditure schedule?". For the bare query "Expenditure Schedule" the heading child stays first and the table comes a close second. D-25: default stays `false`; deferred to Phase 8 as an ablation on real PDFs and the benchmark.
17. **Two Phase 3 tests depended on the tokenizer cache.** **RESOLVED (2026-11-04):** `test_manifest_records_config_tokenizer_and_inputs` now injects `ApproxTokenCounter`, and `test_chunk_script` points `TRUSTQA__CHUNKING__TOKENIZER_ID` at a non-existent path with `TRUSTQA__CHUNKING__CHILD_BUDGET_TOKENIZERS=[]`. Both force the labelled estimate and are deterministic on any machine. Their expected chunker version is now `trustqa-chunker-2` (D-22).
18. **Unexplained 150 s first tokenizer-gate run.** In the first end-to-end build (2026-11-04, §7.2) the gate stage took 149.6 s for 7 small documents. The log shows the re-chunking itself took < 1 s. Later runs on the same machine and data took 14.9 s (profiled, mostly importing `transformers`/`torch`) and 12.8 s (the post-D-22 re-chunk of all 7 documents). Loading the tokenizer takes 0.1 s online and offline. The likely cause is a cold first import (disk cache or antivirus scanning the torch DLLs), but it is **not confirmed**. Watch first-run timings on a fresh boot.
19. **`limits.model_load_timeout_s` (600) is not enforced.** Embedder, reranker and tokenizer loads run in-process with no timeout; a hung download or load would block. Measured loads: embedder 0.8 s, reranker 6–8.5 s from the local cache. Enforcing it would need a worker thread or process.
20. **Other Phase 4 limits:**
    - There is no cross-process index lock; run one writer at a time (`max_concurrent_jobs: 1`).
    - `check_stale_on_query` hashes each indexed `chunks.jsonl` per query, which is cheap at the current scale; revisit for large corpora.
    - `child_budget_tokenizers` entries are loaded at their default revision; only `tokenizer_id` has a configurable revision.
21. **Stray tracked files.** **RESOLVED (2026-11-04):** `tatus` (a captured colour `git diff` of `test_docling_adapter.py`, phase-3 copy vs repository) and `tqa_phase1 trustqa_phase2 trustqa_phase3` (the `less` pager help screen, 327 lines) were removed with `git rm` (staged, not committed).
22. **System RAM is nearly exhausted during generation.** Confirmed again in the live runs: `LOW_AVAILABLE_RAM` fired on 3 of the 7 live calls (e.g. 3.56 GB available vs 3.89 GB needed). In the D-01 benchmark (2026-11-04), 12.76 of 15.92 GB was already in use by other applications before TrustQA loaded anything. Peak system use reached **15.92 GB (100%)** with the embedder, reranker and the 4B LLM loaded, and Windows paged the Python process. **Advice: close other applications (browsers, IDE extensions) during evaluation runs.** Mitigations in place: the LLM is unloaded after each answer (D-05 amendment) and `LOW_AVAILABLE_RAM` is logged.
23. **Temperature 0 + seed is not fully deterministic.** The 7B candidate produced different output for an identical request with Ollama's prompt cache off vs on. The 4B model matched 3 of 3, but that is a small sample. Reproducible re-runs rely on the response cache (D-29).
24. **Live prompt behaviour (v1 → v2): one defect remains; Phase 6 now catches it.**
    - **Correct:** JSON valid 7/7; numbers verbatim in claims 7/7 (`1,234.5`, `(65)`, "forty two"); model status equals derived status 7/7; abstention on the unanswerable question; no invented citations.
    - **Fixed by v2:** the OCR warning is now attributed to the right cell ("cell (2,2) raw='1O5'"). With v1 the model blamed `(65)`.
    - **Remaining, not fixed (no further iteration, D-31): the model expands the unit "USD m" to "USD million".** With v1 this happened only in the answer text; with v2 it happened in both claims and the answer. It is now detected deterministically: `UNIT_NOT_VERBATIM` ×3 in the v2 table example, never corrected. **Phase 6 must treat a `UNIT_NOT_VERBATIM` claim as unverified on its unit** ("m" vs "million" is the same scale here, but the generator never decides that), and must not mark such a claim SUPPORTED on the strength of the number alone. **Phase 6 (2026-11-04):** the verifier treats the flag as an input: "USD million" vs "USD m" is SUPPORTED only through the deterministic unit-equivalence proof recorded in `NumericalCheck.notes` (test `test_phase5_flags_need_a_deterministic_proof`); an unprovable flagged claim stays INSUFFICIENT_EVIDENCE.
25. **`httpx` listed under development dependencies.** **RESOLVED (2026-11-04, approved):** moved to the runtime section of requirements.txt (`httpx==0.28.1`) and to `[project] dependencies` in pyproject.toml (`httpx>=0.27`), versions unchanged, nothing installed; `pip check`: no broken requirements.
26. **The LLM timeout is per HTTP call.** `limits.llm_timeout_s` (420) bounds each call; with `llm_max_retries` 2, connection-level retries can add backoff time on top. Timeouts themselves are not retried. Model load is included in the call (first-call load measured 12.5 s).
27. **Gemini key still in `.env`.** `.env` still holds the Gemini key under `TRUSTQA_LLM_API_KEY` from the first D-01 attempt. It is unused: `generation.api_key_env` defaults to `null`, so nothing is sent. The user will remove it; `.env` is not read or edited by the assistant.
28. **Number-word detection is heuristic.** `NUMBER_NOT_VERBATIM` uses a fixed English list of number words and a digit pattern. Words like "one" in "one of the regions" can be flagged when the evidence phrases it differently. These are warnings only; Phase 6 does the numeric judgement.
29. **Real NLI model not downloaded.** **RESOLVED (2026-11-05):** the user downloaded `model.safetensors`; the model loads offline, the real-model tests pass (3/3) and memory/CPU are measured (§7.5).
30. **Part V §4 interpretation.** **RESOLVED (2026-11-05):** the user supplied the Part V §4 text and the spec §8 conflict requirements. Implemented in review round 1: support decided independently of quality; quality recorded always and applied only under `verification.quality_aware` as recorded actions; the OCR rules are labelled initial and uncalibrated; definition/scope/population/version differences explain conflicts. Remaining for Phase 8: the controlled comparison with and without quality-aware handling.
31. **Real-Docling test failed while the Hugging Face Hub was unreachable.** **RESOLVED (2026-11-05):** re-run passed (1 passed, 40.6 s); the 2026-11-04 failures were `RemoteProtocolError` from the Hub. Docling still contacts the Hub when online, so a network outage can fail this test again.
32. **Binding heuristics.** Table binding needs the row label in the claim (and a column-label word when there is one); text binding needs half of the claim's content words in the operand's sentence. Paraphrased entity names ("the northern region" for "North") do not bind, leaving such claims unverified rather than wrong. Arithmetic recognition is cue-word based (total, rose by, %, times).
33. **Thresholds and scores are uncalibrated.** Entailment/contradiction 0.70, OCR 0.70 and the 0.50 score thresholds are initial values; the score formula is a documented heuristic. Phase 8 calibrates them.
34. **Region check depends on stored page text.** `region_contains_evidence` compares normalised evidence text with `PageRecord.text_representation`; synthetic test pages without page text give `None` (not checked).
35. **Answer text is shown as generated.** Claims are verified individually; Phase 5 flags on the answer text itself are passed through (`ANSWER_TEXT_FLAGGED`, info), and the answer text is not rewritten.
36. **Docling OCR has no confidence (D-11), so the OCR-confidence rule cannot fire for it.** On the demo, the survey sentence is `docling_ocr` with `ocr_confidence: None`; only Tesseract OCR carries a confidence. Quality-aware handling then relies on warning codes alone for Docling OCR.
37. **Quality warnings are evidence-level, not cell-level.** A table's `OCR_SUSPECT_NUMBER` (for the `1O5` cell) appears in the quality record of every claim citing that table, including claims about other cells, and lowers their quality-adjusted score. Cell-level flags are used only for the numeric operands themselves.
38. **Retrieval and NLI reload per question under the D-05 proposal.** Releasing the retrieval models before NLI costs ~7 s per question for reloading them and 4–5 s for reloading NLI (§7.5). It is configurable (`verification.unload_retrieval_models`).
39. **Paging dominates when RAM is short.** One NLI step took 468 s wall for 56 CPU-s while system RAM was at 14.72 of 15.92 GB (§7.5). Same advice as Known issue 22: close other applications during evaluation.
40. **Conflict explanations are keyword based.** Definitions, scope, populations and versions are detected only when written with listed keywords; paraphrased differences leave a conflict unresolved (the safe side).

41. **`python-multipart` was used but not declared.** **RESOLVED (2026-11-06, approved):** declared as a runtime dependency (`==0.0.33` / `>=0.0.9`), version unchanged, nothing installed, `pip check` clean.
42. **Starlette TestClient deprecation.** `fastapi.testclient` warns that using `httpx` is deprecated in favour of `httpx2`. Only tests use it; the warning is suppressed in `tests/api_builders.py`. A future Starlette may require `httpx2` for the tests (not installed; would be a dependency change).
43. **Jobs are in memory.** A backend restart loses queued/running jobs and job history (the UI reports `JOB_LOST` for a polled job that disappeared). A job running when the process stops leaves a document in `PROCESSING` status in the registry (Phase 2 behaviour); re-processing with `force` repairs it.
44. **No cancellation and no per-job timeout.** A running job cannot be cancelled from the API; the existing stage timeouts (Docling `parse_timeout_s`, OCR per page, LLM per call) still apply, and `model_load_timeout_s` is still not enforced (Known issue 19).
45. **Uploads are spooled before the handler.** Starlette writes multipart parts to a temporary file before the endpoint runs; the `Content-Length` check bounds this per request, but a chunked request without `Content-Length` is only stopped by the per-file running limit after spooling.
46. **The real-model API end-to-end test had not been run.** **RESOLVED (2026-11-06):** run once (approved), 1 passed; results in §7.6. It remains opt-in.
47. **Browser rendering not checked by hand.** The UI is tested with Streamlit's AppTest (element tree), and the real Streamlit server started and served `/`; the page was not looked at in a browser in this session.
48. **Health is strict.** `status: degraded` whenever available RAM is below the LLM footprint, which is the usual state on the target laptop with other applications open (Known issue 22); it is informative, not blocking.

49. **Windows file-replace race between request reads and job writes.** **RESOLVED (2026-11-06, review round 1):** see §7.6. Remaining limits: during an ingestion/index job the document views show the snapshot taken before it (`busy`, `as_of`); a document never viewed before returns 503 `BUSY` until the job finishes. Processes OTHER than the backend (e.g. `scripts/build_index.py` run by hand while the API runs) are not covered by the in-process lock: do not run the CLI scripts against the same data directory while the backend is running.
50. **Phase 6 false contradiction for a bare number from a scaled column. RESOLVED (2026-11-08, approved Phase 6 fix, §7.7):** a bare number is compared with the cell as written (or in the unit the claim mentions elsewhere); a number can contradict only when both units are known and compatible; unknown units give `unverified_unit` / INSUFFICIENT_EVIDENCE. The three real claims are SUPPORTED in regression tests; wrong values and other currencies are still caught. Original report (bug, found by the real-model API run): A claim that states the value without a unit next to it ("The revenue (USD m) for the North region is 1,234.5.") is compared as claimed 1234.5 (no unit) against the cell's scaled value 1,234,500,000 (`USD m`), with `units_consistent: None`, and gets `matches: False` → `mismatch` → **CONTRADICTED**, although the value is correct. "…was 1,234.5 USD m." (unit next to the number) is matched correctly. Reproduced offline with `NumericalValidator` on the demo table (no model). The safe behaviour would be to compare the unscaled cell value when the claim's number has no unit, or to leave the unit unverified (INSUFFICIENT_EVIDENCE), never a contradiction. This is Phase 6 code (D-32/D-33, approved and committed): **not changed; a fix needs approval.** It makes real answers look contradicted (2 of the 3 claims in the real run).
51. **Redundant claims from the LLM.** In the real run the model returned three paraphrases of the same fact as three material claims; with Known issue 50 two of them were contradicted, which made the answer PARTIALLY_SUPPORTED (with the 2026-11-08 fix all three are SUPPORTED offline). Prompt and claim deduplication are Phase 5 matters; recorded for Phase 8 evaluation.
52. **RAM on the target laptop.** The real run exhausted system RAM (min available < 0.01 GB, `LOW_AVAILABLE_RAM` raised, paging) with 1.31 GB free at the start; it still passed. Same advice as Known issue 22.
53. **Part V §5 text not in the repository.** **RESOLVED (2026-11-12):** the user supplied Part V §5 and spec §12.4; every gap was closed in review round 1 (gold schema 1.1, adjudication, §12.4 reporting and document-grouped folds); D-38 approved.
54. **Workspace fingerprints ignore code changes.** A workspace is reused when the corpus and the ingestion/chunking/index settings are unchanged, even if pipeline code changed; the run manifest records the git commit. Use a new `--workspace-root` after changing pipeline code.
55. **Replayed verification has no freshness check.** `verify_replay` variants re-verify saved evidence without a retriever; freshness was checked when the base variant ran. The citation validator still checks the stored pages of the base workspace.
56. **Runtime estimates are partly assumptions.** OCR per scanned page (10–30 s), PyMuPDF per page and index per page are not measured on real documents; the degraded-OCR estimate counts a full re-ingestion (an over-estimate: only the degraded documents are re-processed). `plan` labels each source.
57. **Exact match is strict for sentence answers.** The generator writes full sentences, so EM against a short gold answer is near 0 by construction (seen on the synthetic data); token F1 and numerical accuracy are the informative answer metrics; aliases help.
58. **Docling OCR time cannot be separated** from `docling_parse`; only TrustQA's own Tesseract stage is reported as `ocr`.
59. **Tests never exercise Docling in workspaces.** The synthetic evaluation tests force the PyMuPDF parser (`PyMuPDFOnly`) to avoid model downloads; the Docling path inside a workspace has not been run.
60. **Demos and the evaluation have not been run with real models.** **RESOLVED (2026-11-17):** `eval2` complete with real models (§7.11); all six demos run on the real documents (`docs/demos.md`); Demo 2 did not show the intended behaviour (Known issue 71).
61. **Claim labels from expected claims depend on an automatic alignment.** Token F1 >= 0.5 with identical numbers; paraphrases below the threshold stay unmatched (then judgements or unlabelled), and two near-identical expected claims are matched one-to-one by score. Labelled as a proxy; the label sources are counted in every report.
62. **Contradictory questions outside their corpus.** In ablation 11's consistent corpus a `contradictory` question loses its conflicting source; it is excluded from that corpus's abstention metrics (reported), because the gold describes the full corpus only.
63. **Conflict-kind mapping is keyword based**, from the verifier's resolution text ("different reporting periods/units/definitions/…"); the coarse resolved-vs-unresolved accuracy does not depend on it.
64. **False contradiction from number mis-binding in text evidence. RESOLVED (2026-11-16, approved Phase 6 fix, §7.10):** a number fails only against the same quantity; values the cited text states verbatim are never failed; Q31 regression-tested. Original report (bug, Phase 6, found by smoke run `pilot1`): Q31: the claim "300,000 steps at 1.0 seconds per step equals 300,000 seconds." and the verbatim source sentence "For our big models, step time was 1.0 seconds. The big models were trained for 300,000 steps (3.5 days)." were both CONTRADICTED: the identity check compared the claimed "300,000" with the operand "1.0" from the same evidence sentence (attention p7), although that evidence chunk contains "300,000" (`NumericalCheck`: claimed 300000, computed 1.0, `units_consistent: True`, `matches: False`). The text-binding rule binds a sentence's operand by content-word overlap, not by value, so every number in a multi-number sentence can be checked against the wrong operand. Same family as Known issue 50: a number should fail only against the value it is actually about.
65. **Spurious numeric conflicts from unrelated numbers. RESOLVED for numbers (2026-11-16, approved Phase 6 fix, §7.10):** conflicts need the same quantity (identifier or local label); Q01 regression-tested (no conflict, VERIFIED in `eval1`). The "[1]" citation-marker and Markdown-row-claim items below are NOT changed (claim-side, Phase 5). Original report (Phase 6, found by `pilot1`): Q01: the correct claim "The base model has N = 6." was supported (attention p9, entailment 0.949, number matched) but became INSUFFICIENT_EVIDENCE because the contradiction detector reported 4 UNRESOLVED conflicts with '512' (attention p3), '3' (bert p3), '5' (attention p2) and '7' (attention p10) — numbers in other retrieved evidence that are not about N. Scientific papers contain many small numbers, so this will affect most answers. Related: a citation marker "[1]" in a claim was checked as the number 1 (Q21), and a claim that is a raw Markdown table row (Q11) was verified as text.
66. **Real-corpus children over the 448 budget.** The `pilot1` index reports 10 llama2 children in `over_length` (up to 490 embedder / 536 reranker tokens), so some reranker/NLI inputs are truncated (recorded, flagged; truncated NLI pairs never support). D-22 kept the synthetic and demo sets clean; real long table/text units still exceed it. Not investigated further.
67. **Contradictory questions are answered, not abstained. PARTLY RESOLVED (2026-11-16, §7.10).** Diagnosis: the conflict was detected; (a) BUG, fixed: a qualifier stated on one side only ("WMT 2014") "explained" the 41.8 vs 41.0 conflict as different periods, so the 41.8 claims stayed SUPPORTED — explanations that resolve a conflict now need the qualifier on both sides; Q41 now abstains in `eval1` (INSUFFICIENT_EVIDENCE, 7 unresolved conflicts). (b) DECIDED 2026-11-16 (user): **keep the aggregation rule** — PARTIALLY_SUPPORTED with unresolved conflicts is the spec's "qualified partial answer"; an answer abstains only when no claim is supported (Q41 already abstains). Original report: Q41: the generator reported CONFLICTING_EVIDENCE and the verifier found 3 unresolved conflicts, but two claims were SUPPORTED, so the overall status is PARTIALLY_SUPPORTED (by the Phase 6 aggregation rule: abstain only when no claim is supported). The gold (`contradictory`) expects abstention, so it scores as an abstention error. A design question for the evaluation, not a crash.
68. **Per-question time is about 2x the planning floor.** Smoke run: 211 s mean (generation 155 s mean, prompts up to 3,931 tokens; RAM 2.1–4.5 GB available), vs the 90–120 s floor in `ablations.COSTS`. `plan` under-estimates the real runs.
69. **Locale-ambiguous numbers in text can be neither proven nor contradicted.** OPEN; kept as a known issue for the report (user decision 2026-11-16). Text evidence is parsed without a locale (Phase 2 / D-32: "300,000" could be 300.000), so such values never become operands. Since the Known issue 64 fix a claimed value written verbatim in the cited text is `unbound` (INSUFFICIENT_EVIDENCE for that number), never a mismatch; a wrong value next to such a number is also only unbound. Affects English papers with thousands separators (Q31). A per-document locale would be a Phase 2/6 change.
70. **NLI limits seen on the real corpus (`eval1`).** Sentences whose numbers match exactly are often not entailed by NLI over long multi-sentence chunks (Q11 abstract, Q31 dropout), and NLI gives P(contradiction) 1.0 for a correct reading of a ✓/✗ Markdown table (Q21). Claims also include citation markers ("[1]" read as the number 1) and raw Markdown table rows (Q11). Not changed; kept as a known issue for the report (user decision 2026-11-16).
71. **Silent upside-down OCR on a degraded scan (found by Demo 2, 2026-11-17).** OPEN. On the synthetic scan of attention pp. 3–5 (`degrade_pdf`: 110 dpi, blur, noise, JPEG 35), Docling's Tesseract OCR returned the body text rotated by 180° (garbage such as "pasoduo si sapoous syj"), only captions correct, with "OSD failed … Too few characters" on stderr (Known issue 12). The document was `PROCESSED` with **no warning**: Docling OCR has no confidence (D-11, Known issue 36) and the garbage-token signal is applied to native text layers, not OCR output. The system abstained (safe), but the failure is invisible in the UI except by reading the page text. Likely cause wrong orientation detection on the degraded image (**not confirmed**). A garbage check on OCR output would be a Phase 2 change (needs approval). The same risk applies to ablation 10 (`ocr_degraded`, same transform). **Same scan through TrustQA's Tesseract path (`--parser pymupdf`, §7.11):** text upright and readable, per-element OCR confidences (p1 mean 0.641, min 0.000) and warnings `LOW_OCR_CONFIDENCE` / `OCR_SUSPECT_NUMBER` / `OCR_UNCERTAIN_NUMBER` recorded, answer correct and PARTIALLY_SUPPORTED with valid OCR citations. So the failure is specific to the Docling OCR path on this degraded image.

## 10. Exact next steps (after Phase 6)

Applied on 2026-11-04 (§7.3): D-22 (D-07 amendment), D-05 (`max_loaded_models: 2`), D-21 (approved, reason recorded), the Phase 3 test fixes and the stray-file removal (staged with `git rm`). Committed after approval on 2026-11-04.

1. **Done:** Phase 4 approved and committed (2026-11-04).
2. **D-25 (decided):** `index_section_path` stays `false`. Phase 8 evaluates it as an ablation on real PDFs and the benchmark.
3. **Phase 5: complete and committed (2026-11-04).** Live test passed (prompt v1). `httpx` is a runtime dependency (Known issue 25 resolved). The examples are real v2 output. Prompt v2 and the unit/answer-text checks (D-31) are applied. Known issue 24 leaves one defect for Phase 6: unit expansion "USD m" → "USD million", flagged as `UNIT_NOT_VERBATIM`.
4. **Phase 6: APPROVED (2026-11-06) and committed.** D-04, D-05 (only the NLI model resident during verification; `max_loaded_models: 2`; `unload_nli_after: false`), D-32, D-33 and D-34 approved. Carried to Phase 8: the controlled comparison with and without `verification.quality_aware`, and calibration of all thresholds and scores. Optional: re-run the live LLM test with prompt v2 (it last ran with v1).
5. **Phase 7** (FastAPI + Streamlit): **APPROVED and committed (`782e64a`, 2026-11-07).** D-35..D-37 approved; Known issue 41 resolved; real-model API test passed once. **Known issue 50 fixed 2026-11-08** as a separate Phase 6 fix (§7.7; commit "Phase 6 fix: bare numbers vs column-scaled table units (Known issue 50)"). Still open: look at the UI in a browser with real documents (Known issue 47); optionally re-run the opt-in real-model API test to see the fix on live output.
6. **Phase 8** (evaluation and final integration): **stage A approved and committed 2026-11-12** (§3 Phase 8, §7.8) after review round 1; D-38..D-41 approved; Known issue 53 resolved.
7a. **Phase 8 stage B status (2026-11-17):** `eval2` complete (10 variants × 50 ok, §7.11); six demos run and documented (`docs/demos.md`; 5/6 intended outcome first time; scanned NOT met with Docling (Known issue 71), met with the `--parser pymupdf` retry, which the live UI should use); committed as "Phase 8: six demonstrations on the real corpus; eval2 results summary". **Next (each needs the user's decision):** the remaining ablations 2, 5, 10, 11 and D-25; optional claim judgements; the final report.
7. **Phase 8 stage B status (2026-11-16):** steps (1)–(3) done; smoke run `pilot1` (§7.9); approved Phase 6 fix for Known issues 64/65/67(a) applied and tested; smoke re-run `eval1` (§7.10; generation replayed from the cache 6/6, verified). **Next:** the user runs the long runs with `--run-id eval2` (the run of record: clean commit `24cec88`; its 6 smoke questions are skipped). Known issue 67(b) decided: aggregation rule kept; 69 and 70 stay known issues for the report. The fix is committed as "Phase 6 fix: same-quantity number checks and conflict scoping (Known issues 64, 65, 67)" (the two verification files, the new test file and this file; `data/` and `files.txt` not staged). Original plan:
8. **Phase 8 stage B (after approval, needs the user's data):** (1) user places PDFs in `data/eval/documents/`, fills `data/eval/gold/questions.jsonl` (template in `docs/annotation/`), creates `data/eval/dataset.yaml`; optional second annotator and references; (2) `scripts/validate_gold.py --manifest data/eval/dataset.yaml` until OK; (3) `scripts/run_eval.py plan` on the real documents (estimates per variant); (4) the first-run plan in §7.8 (≈ 4–6 h: smoke run, trustqa_full on all 50, the zero-LLM ablations 6/7/8/9 + quality_aware, retrieval-only 3/4, optionally basic RAG), remaining ablations in a later session; (5) `evaluate`, then optional claim judgements; (6) the six demos on real documents. Close other applications during runs (Known issues 22, 39, 52).
