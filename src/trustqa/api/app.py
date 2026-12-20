"""TrustQA FastAPI backend (Phase 7).

Run with ``scripts/run_api.py`` (binds to ``api.host`` = 127.0.0.1). Interactive docs: ``/docs``;
schema: ``/openapi.json``.

Endpoint map (each responsibility is implemented once):

* ``POST /documents/upload``  stage + validate PDFs (synchronous, fast; nothing is registered yet)
* ``POST /documents/process`` background job: ingest staged uploads, then index them
* ``POST /ingest``            convenience ALIAS = upload + process in one request (same handlers)
* ``GET  /documents``, ``GET /documents/{doc_id}``, ``GET /documents/{doc_id}/pages/{n}/image``
* ``POST /index/refresh``     background job: bring the index in line with all processed documents
* ``POST /retrieve``          background job: hybrid retrieval only
* ``POST /ask_trustqa``       background job: retrieve -> generate -> verify (main question route)
* ``POST /query``             ALIAS of ``/ask_trustqa`` (same handler, same request and result)
* ``GET  /jobs``, ``GET /jobs/{job_id}``  status polling: queued / running / done / failed + stage
* ``GET  /health``

Everything that loads a model or writes the index is a job, so no HTTP request blocks for minutes.
"""

from __future__ import annotations

import re
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Path, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from trustqa.api.health import health_report
from trustqa.api.jobs import JobManager, QueueFull
from trustqa.api.owners import OWNER_HEADER, owner_key
from trustqa.api.models import (
    DOC_ID_PATTERN,
    JOB_ID_PATTERN,
    AskRequest,
    DocumentDetail,
    DocumentList,
    HealthResponse,
    IngestResponse,
    JobKind,
    JobStatus,
    ProcessRequest,
    RejectedFile,
    RetrieveRequest,
    UploadResponse,
)
from trustqa.api.service import BadRequest, Busy, NotFound, TrustQAService
from trustqa.config import LOOPBACK_HOSTS, TrustQAConfig
from trustqa.exceptions import PDFValidationError, ResourceLimitExceeded, TrustQAError
from trustqa.logging_utils import get_logger

log = get_logger("api.app")

API_VERSION = "phase7"
DESCRIPTION = """
TrustQA: multi-document question answering over PDFs with independent, source-level verification.

**Jobs.** Ingestion, indexing, retrieval and questions run as background jobs (one at a time on the
target laptop, `limits.max_concurrent_jobs`). Submitting returns `202` with a job; poll
`GET /jobs/{job_id}` until `state` is `done` or `failed`. `stage` names the current pipeline stage.

**Scores.** Every score is an *uncalibrated* heuristic score, never a probability or a confidence
percentage. `FinalAnswer.confidence` is always empty until Phase 8 calibrates.

**Statuses.** A claim has a *semantic* status (NLI + numbers only) and a final *quality-adjusted*
status (`VerificationReport.claims[].semantic_status` vs `.status`); the quality action and reason
are recorded.

**Traces.** `decision_trace` lists rule outcomes recorded by the verifier. No LLM chain-of-thought is
requested or returned.

**Coordinates.** Bounding boxes are PDF points, origin top-left of the displayed page (D-02).
"""

TAGS = [
    {"name": "documents", "description": "Upload, process and inspect PDFs"},
    {"name": "questions", "description": "Retrieval and verified question answering (background jobs)"},
    {"name": "jobs", "description": "Background job status polling"},
    {"name": "system", "description": "Health and index maintenance"},
]

ERRORS = {404: {"description": "Not found"}, 422: {"description": "Invalid request"},
          429: {"description": "Job queue full (api.max_queued_jobs)"}}
_BBOX = re.compile(r"^\s*-?[0-9.]+\s*,\s*-?[0-9.]+\s*,\s*-?[0-9.]+\s*,\s*-?[0-9.]+\s*$")
UPLOAD_PATHS = ("/documents/upload", "/ingest")


def _status_for(e: TrustQAError) -> int:
    if isinstance(e, NotFound):
        return 404
    if isinstance(e, ResourceLimitExceeded):
        return 413
    if isinstance(e, Busy):
        return 503
    if isinstance(e, (BadRequest, PDFValidationError)):
        return 422
    return 500


# visitor token; only read when api.private_uploads is on (see trustqa.api.owners)
OwnerHeader = Annotated[Optional[str], Header(alias=OWNER_HEADER, description="visitor token (api.private_uploads)")]


def create_app(service: Optional[TrustQAService] = None, *, config: Optional[TrustQAConfig] = None,
               jobs: Optional[JobManager] = None, allowed_hosts: tuple[str, ...] = LOOPBACK_HOSTS,
               ollama_http=None, ram_probe=None) -> FastAPI:
    """Build the app around ONE service (the single owner of all models, D-05)."""
    service = service or TrustQAService(config)
    cfg = service.cfg
    jobs = jobs or JobManager(workers=cfg.limits.max_concurrent_jobs, max_queued=cfg.api.max_queued_jobs,
                              history=cfg.api.job_history)
    max_request = cfg.limits.max_upload_bytes * cfg.api.max_files_per_request + 1024 * 1024
    private = cfg.api.private_uploads

    def who(token: Optional[str]) -> Optional[str]:
        return owner_key(token) if private else None

    def job_visible(st: JobStatus, owner: Optional[str]) -> bool:
        return not private or st.params.get("owner") in (None, owner)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.cleanup_staging()
        stop = threading.Event()
        if private:      # expired private uploads are removed every 15 minutes
            def purge_loop() -> None:
                while True:
                    try:
                        service.purge_expired_uploads()
                    except Exception:  # noqa: BLE001 - never kills the loop; retried next round
                        log.exception("purging expired private uploads failed")
                    if stop.wait(900):
                        return
            threading.Thread(target=purge_loop, name="trustqa-purge", daemon=True).start()
        yield
        stop.set()
        jobs.shutdown(wait=False)

    app = FastAPI(title="TrustQA API", version=API_VERSION, description=DESCRIPTION, openapi_tags=TAGS,
                  lifespan=lifespan)
    app.state.service = service
    app.state.jobs = jobs
    # an IPv6 Host header arrives bracketed ("[::1]"); accept both spellings of each allowed host
    hosts = list(dict.fromkeys([*allowed_hosts, *(f"[{h}]" for h in allowed_hosts if ":" in h)]))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.middleware("http")
    async def limit_upload_size(request: Request, call_next):
        # reject oversize bodies before the multipart parser spools them to disk
        if request.url.path in UPLOAD_PATHS:
            length = request.headers.get("content-length")
            if length and length.isdigit() and int(length) > max_request:
                return JSONResponse(status_code=413, content={"detail": {
                    "code": "RESOURCE_LIMIT_EXCEEDED",
                    "message": f"request body {int(length)} bytes exceeds {max_request} bytes "
                               f"({cfg.api.max_files_per_request} files x {cfg.limits.max_upload_mb} MB)"}})
        return await call_next(request)

    @app.exception_handler(TrustQAError)
    async def trustqa_error(request: Request, e: TrustQAError):
        headers = {"Retry-After": "5"} if isinstance(e, Busy) else None
        return JSONResponse(status_code=_status_for(e), content={"detail": e.to_dict()}, headers=headers)

    def submit(kind: JobKind, fn, params: dict) -> JobStatus:
        try:
            return jobs.submit(kind, fn, params)
        except QueueFull as e:
            raise HTTPException(status_code=429, detail={"code": "QUEUE_FULL", "message": str(e)}) from e

    # ------------------------------------------------------------------ system
    @app.get("/health", response_model=HealthResponse, tags=["system"], summary="Backend health",
             description="Ollama reachable with the D-01 model and digest; embedder, reranker and NLI weights in "
                         "the local cache (nothing is loaded); index current / stale / empty; available RAM; "
                         "Tesseract; job counts. Always HTTP 200: `status` is `ok` or `degraded`.")
    def health() -> HealthResponse:
        kwargs = {"ollama_http": ollama_http}
        if ram_probe is not None:
            kwargs["ram_probe"] = ram_probe
        return health_report(service, jobs, **kwargs)

    @app.post("/index/refresh", response_model=JobStatus, status_code=202, tags=["system"], responses=ERRORS,
              summary="Refresh the index (job)",
              description="Adds, replaces and removes documents so the index matches every processed document "
                          "(re-chunking stale documents with the real tokenizers first).")
    def refresh_index() -> JobStatus:
        return submit(JobKind.INDEX, service.refresh_index, {})

    # ------------------------------------------------------------------ documents
    def _upload(files: list[UploadFile]) -> UploadResponse:
        if len(files) > cfg.api.max_files_per_request:
            raise HTTPException(status_code=413, detail={
                "code": "RESOURCE_LIMIT_EXCEEDED",
                "message": f"{len(files)} files; at most {cfg.api.max_files_per_request} per request"})
        out = UploadResponse()
        for f in files:
            try:
                out.accepted.append(service.stage_upload(f.filename, f.file))
            except (PDFValidationError, ResourceLimitExceeded) as e:
                out.rejected.append(RejectedFile(filename=f.filename, code=e.code, message=e.message))
            finally:
                f.file.close()
        return out

    def _process(req: ProcessRequest, owner: Optional[str] = None) -> JobStatus:
        staged = [service.staged(u) for u in req.upload_ids]          # 404/422 now, not inside the job
        params = {"files": [s.filename for s in staged], "upload_ids": req.upload_ids, "force": req.force,
                  "parser": req.parser}
        if owner:
            params["owner"] = owner
        return submit(JobKind.INGEST,
                      lambda ctx: service.ingest(ctx, req.upload_ids, req.force, req.parser, owner=owner), params)

    @app.post("/documents/upload", response_model=UploadResponse, tags=["documents"], responses=ERRORS,
              summary="Upload PDFs (staging + validation)",
              description="Multipart field `files` (repeatable). Accepts only PDFs: every file is checked with the "
                          "Phase 2 validator (PDF header, encryption, corruption, `limits.max_upload_mb`, "
                          "`limits.max_pages_per_pdf`). Client filenames are sanitised for display and never used "
                          "as paths. Accepted files are staged under a server-generated `upload_id`; nothing is "
                          "registered until `POST /documents/process`. Rejected files are listed with a reason.")
    def upload_documents(files: Annotated[list[UploadFile], File(description="PDF files")]) -> UploadResponse:
        return _upload(files)

    @app.post("/documents/process", response_model=JobStatus, status_code=202, tags=["documents"], responses=ERRORS,
              summary="Process staged uploads (job)",
              description="Ingests each staged upload (Phase 2: validation, registration, classification, Docling or "
                          "PyMuPDF, OCR, tables, quality) and then indexes the documents (Phase 3 chunking via the "
                          "tokenizer gate, Phase 4 index). Per-file failures are reported in the job result.")
    def process_documents(req: ProcessRequest, x_owner: OwnerHeader = None) -> JobStatus:
        return _process(req, who(x_owner))

    @app.post("/ingest", response_model=IngestResponse, status_code=202, tags=["documents"],
              responses={**ERRORS, 422: {"description": "No file was accepted", "model": IngestResponse}},
              summary="Upload and process in one request (alias)",
              description="Convenience alias: exactly `POST /documents/upload` followed by `POST /documents/process` "
                          "for the accepted files (same handlers, no separate implementation).")
    def ingest(files: Annotated[list[UploadFile], File(description="PDF files")],
               force: Annotated[bool, Form()] = False,
               parser: Annotated[Optional[str], Form(pattern="^(docling|pymupdf)$")] = None,
               x_owner: OwnerHeader = None):
        up = _upload(files)
        if not up.accepted:
            return JSONResponse(status_code=422, content=IngestResponse(upload=up).model_dump(mode="json"))
        job = _process(ProcessRequest(upload_ids=[a.upload_id for a in up.accepted], force=force,
                                      parser=parser), who(x_owner))  # type: ignore[arg-type]
        return IngestResponse(upload=up, job=job)

    @app.get("/documents", response_model=DocumentList, tags=["documents"], summary="List documents",
             description="Every registered document with its processing status, document-level warning count and "
                         "index state (indexed / stale / not_indexed).")
    def list_documents(x_owner: OwnerHeader = None) -> DocumentList:
        return service.list_documents(who(x_owner))

    @app.get("/documents/{doc_id}", response_model=DocumentDetail, tags=["documents"], responses=ERRORS,
             summary="Document details and extraction warnings",
             description="Document record, per-page summary (type, rotation, extraction methods, OCR engine and raw "
                         "uncalibrated OCR score), and every extraction warning at document, page, element, table and "
                         "cell level (`is_ocr_quality` marks OCR-quality warnings), plus chunk and index state.")
    def document_detail(doc_id: Annotated[str, Path(pattern=DOC_ID_PATTERN)], x_owner: OwnerHeader = None
                        ) -> DocumentDetail:
        service.check_visible(doc_id, who(x_owner))
        return service.document_detail(doc_id)

    @app.delete("/documents/{doc_id}", tags=["documents"], responses=ERRORS,
                summary="Delete your own upload (api.private_uploads)",
                description="Removes the visitor's private upload from their library. The PDF, its extraction outputs "
                            "and its index entries are deleted once no other visitor has uploaded the same file. "
                            "Public documents and other visitors' uploads are reported as not found.")
    def delete_document(doc_id: Annotated[str, Path(pattern=DOC_ID_PATTERN)], x_owner: OwnerHeader = None) -> dict:
        removed = service.delete_upload(doc_id, who(x_owner))
        return {"doc_id": doc_id, "removed_from_disk": removed}

    @app.get("/documents/{doc_id}/pages/{page_num}/image", tags=["documents"], responses={
        **ERRORS, 200: {"content": {"image/png": {}}, "description": "PNG of the displayed page"}},
        response_class=Response, summary="Render a page (source viewer)",
        description="PNG of the page as displayed (rotation applied), rendered with PyMuPDF. Each `bbox` "
                    "(`x0,y0,x1,y1`, PDF points, top-left origin, D-02) is scaled to pixels and drawn. Only the "
                    "boxes passed are drawn; a missing bbox is never guessed. Headers `X-TrustQA-*` give the scale.")
    def page_image(doc_id: Annotated[str, Path(pattern=DOC_ID_PATTERN)],
                   page_num: Annotated[int, Path(ge=1)],
                   bbox: Annotated[list[str], Query(description="x0,y0,x1,y1 in PDF points (repeatable)")] = [],
                   dpi: Annotated[Optional[int], Query(ge=36, le=300)] = None,
                   quote: Annotated[Optional[str], Query(max_length=2000, description="text to highlight on the "
                                                         "page (the citation's quoted_span)")] = None,
                   x_owner: OwnerHeader = None) -> Response:
        service.check_visible(doc_id, who(x_owner))
        boxes = []
        for b in bbox[:50]:
            if not _BBOX.match(b):
                raise HTTPException(status_code=422, detail={"code": "BAD_REQUEST", "message": f"bad bbox {b!r}"})
            boxes.append(tuple(float(x) for x in b.split(",")))
        png, meta = service.render_page(doc_id, page_num, boxes, dpi, quote)  # type: ignore[arg-type]
        headers = {f"X-TrustQA-{k.replace('_', '-')}": str(v) for k, v in meta.items()}
        return Response(content=png, media_type="image/png", headers=headers)

    # ------------------------------------------------------------------ questions
    @app.post("/retrieve", response_model=JobStatus, status_code=202, tags=["questions"], responses=ERRORS,
              summary="Hybrid retrieval only (job)",
              description="Dense + BM25 -> RRF -> reranker. The result has the evidence records (per-stage ranks and "
                          "raw scores in `scores`) and the per-stage candidate lists.")
    def retrieve(req: RetrieveRequest, x_owner: OwnerHeader = None) -> JobStatus:
        owner = who(x_owner)
        params = {"query": req.query, **({"owner": owner} if owner else {})}
        return submit(JobKind.RETRIEVE, lambda ctx: service.retrieve(ctx, req.query, owner=owner), params)

    ask_description = ("Retrieve -> generate (D-01 local LLM, one call) -> verify independently (NLI, numbers, "
                       "citations, conflicts; no LLM). Stages: retrieval, generation, verification. The result holds "
                       "the Phase 6 `VerificationReport` (FinalAnswer + uncalibrated scores), retrieval diagnostics "
                       "and the generation summary.")

    def _ask(req: AskRequest, owner: Optional[str] = None) -> JobStatus:
        params = {"question": req.question, **({"owner": owner} if owner else {})}
        return submit(JobKind.ASK, lambda ctx: service.ask(ctx, req.question, owner=owner), params)

    @app.post("/ask_trustqa", response_model=JobStatus, status_code=202, tags=["questions"], responses=ERRORS,
              summary="Ask a question (job)", description=ask_description)
    def ask_trustqa(req: AskRequest, x_owner: OwnerHeader = None) -> JobStatus:
        return _ask(req, who(x_owner))

    @app.post("/query", response_model=JobStatus, status_code=202, tags=["questions"], responses=ERRORS,
              summary="Ask a question (alias of /ask_trustqa)",
              description="Alias of `POST /ask_trustqa`: same handler, same request body and job result.")
    def query(req: AskRequest, x_owner: OwnerHeader = None) -> JobStatus:
        return _ask(req, who(x_owner))

    # ------------------------------------------------------------------ jobs
    @app.get("/jobs", response_model=list[JobStatus], tags=["jobs"], summary="List jobs (newest first)",
             description="Results are omitted unless `include_results=true`.")
    def list_jobs(include_results: bool = False, x_owner: OwnerHeader = None) -> list[JobStatus]:
        owner = who(x_owner)
        return [j for j in jobs.list(include_results) if job_visible(j, owner)]

    @app.get("/jobs/{job_id}", response_model=JobStatus, tags=["jobs"], responses=ERRORS, summary="Job status",
             description="`state`: queued | running | done | failed; `stage`: current stage; `result` when done; "
                         "`error` (code, message, details) when failed.")
    def get_job(job_id: Annotated[str, Path(pattern=JOB_ID_PATTERN)], x_owner: OwnerHeader = None) -> JobStatus:
        st = jobs.get(job_id)
        if st is not None and not job_visible(st, who(x_owner)):
            st = None
        if st is None:
            raise HTTPException(status_code=404, detail={"code": "NOT_FOUND", "message": f"job {job_id} not found "
                                                         "(unknown, pruned from history, or the backend restarted)"})
        return st

    return app
