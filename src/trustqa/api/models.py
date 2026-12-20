"""Request and response models of the Phase 7 API (documented in the OpenAPI schema).

Contract records (``EvidenceRecord``, ``FinalAnswer``, ``ExtractionWarning`` ...) and the Phase 6
``VerificationReport`` are reused unchanged; the models here only wrap them.

Display honesty: every score in these responses is an UNCALIBRATED heuristic score, never a
probability. ``FinalAnswer.confidence`` stays empty until Phase 8 calibrates. ``decision_trace``
holds rule outcomes recorded by the verifier, not model reasoning; no LLM chain-of-thought is
requested or returned anywhere.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from trustqa.schemas.schema import (
    DocumentRecord,
    DocumentStatus,
    EvidenceRecord,
    ExtractionWarning,
)
from trustqa.verification.answer_verifier import VerificationReport

UPLOAD_ID_PATTERN = r"^UP_[0-9a-f]{32}$"
JOB_ID_PATTERN = r"^JOB_[0-9a-f]{32}$"
DOC_ID_PATTERN = r"^DOC_[0-9a-f]{16}$"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- jobs
class JobKind(str, Enum):
    INGEST = "ingest"
    INDEX = "index"
    RETRIEVE = "retrieve"
    ASK = "ask"


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class StageEvent(_Model):
    stage: str = Field(description="pipeline stage name, e.g. processing, indexing, retrieval, generation, "
                                   "verification")
    started_at: datetime
    detail: dict[str, Any] = Field(default_factory=dict)


class JobError(_Model):
    code: str = Field(description="stable error code (TrustQAError.code) or INTERNAL_ERROR")
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- uploads / ingestion
class UploadedFile(_Model):
    upload_id: str = Field(pattern=UPLOAD_ID_PATTERN, description="server-generated id of the staged upload")
    filename: str = Field(description="sanitised client filename; display only, never used as a path")
    size_bytes: int
    page_count: int
    sha256: str
    already_registered_as: Optional[str] = Field(
        default=None, description="doc_id of an identical file already registered (duplicate by SHA-256)")
    duplicate_check_complete: bool = Field(
        default=True, description="false: checked against a registry snapshot taken before a running ingestion "
                                  "job; processing detects duplicates again in any case")
    warnings: list[ExtractionWarning] = Field(default_factory=list, description="validation warnings")


class RejectedFile(_Model):
    filename: Optional[str] = None
    code: str
    message: str


class UploadResponse(_Model):
    accepted: list[UploadedFile] = Field(default_factory=list)
    rejected: list[RejectedFile] = Field(default_factory=list)


class ProcessRequest(_Model):
    upload_ids: list[Annotated[str, Field(pattern=UPLOAD_ID_PATTERN)]] = Field(min_length=1, max_length=100)
    force: bool = Field(default=False, description="re-process documents that were already processed")
    parser: Optional[Literal["docling", "pymupdf"]] = Field(
        default=None, description="null = ingestion.parser from the configuration")


class IngestItem(_Model):
    upload_id: str
    filename: str
    outcome: Literal["processed", "duplicate", "failed"]
    doc_id: Optional[str] = None
    status: Optional[DocumentStatus] = None
    page_count: Optional[int] = None
    parser_used: Optional[str] = None
    warning_codes: list[str] = Field(default_factory=list)
    timings_s: dict[str, float] = Field(default_factory=dict)
    error: Optional[JobError] = None


class IndexSummary(_Model):
    index_build_id: Optional[str] = None
    parent_build_id: Optional[str] = None
    changed: bool = False
    full_rebuild: bool = False
    added: list[str] = Field(default_factory=list)
    replaced: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)
    rechunked: dict[str, list[str]] = Field(default_factory=dict)
    failed: dict[str, str] = Field(default_factory=dict)
    counts: dict[str, Any] = Field(default_factory=dict)
    timings_s: dict[str, float] = Field(default_factory=dict)


class IngestResult(_Model):
    kind: Literal["ingest"] = "ingest"
    items: list[IngestItem]
    index: Optional[IndexSummary] = Field(default=None, description="null when no document could be processed")


class IndexResult(_Model):
    kind: Literal["index"] = "index"
    index: IndexSummary


# --------------------------------------------------------------------------- retrieval / answers
class StageHit(_Model):
    chunk_id: str
    rank: int
    score: float = Field(description="raw stage score (cosine, BM25 or reranker activation); not a probability")


class FusedHit(_Model):
    chunk_id: str
    rrf_rank: int
    rrf_score: float
    ranks: dict[str, int] = Field(default_factory=dict)
    scores: dict[str, float] = Field(default_factory=dict)


class RetrievalDiagnostics(_Model):
    query_id: str
    index_build_id: str
    dense: list[StageHit] = Field(default_factory=list)
    bm25: list[StageHit] = Field(default_factory=list)
    fused: list[FusedHit] = Field(default_factory=list)
    reranked: list[StageHit] = Field(default_factory=list)
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    timings_s: dict[str, float] = Field(default_factory=dict)
    models: dict[str, Any] = Field(default_factory=dict)


class RetrieveRequest(_Model):
    query: str = Field(min_length=1, max_length=2000)


class RetrieveResult(_Model):
    kind: Literal["retrieve"] = "retrieve"
    query: str
    evidence: list[EvidenceRecord]
    diagnostics: RetrievalDiagnostics


class AskRequest(_Model):
    question: str = Field(min_length=1, max_length=2000)


class GenerationSummary(_Model):
    """Phase 5 output that is not part of FinalAnswer. ``uncertainty_notes`` are part of the
    model's structured answer (a schema field), not hidden reasoning."""

    draft_status: str
    model_reported_status: Optional[str] = None
    status_mismatch: bool = False
    uncertainty_notes: list[str] = Field(default_factory=list)
    evidence_aliases: dict[str, str] = Field(default_factory=dict)
    omitted_evidence_ids: list[str] = Field(default_factory=list)
    evidence_quality: dict[str, list[ExtractionWarning]] = Field(default_factory=dict)
    llm_calls: int = 0


class AskResult(_Model):
    kind: Literal["ask"] = "ask"
    report: VerificationReport = Field(description="FinalAnswer + uncalibrated scores, thresholds and NLI details")
    retrieval: RetrievalDiagnostics
    generation: GenerationSummary


JobResult = Annotated[Union[IngestResult, IndexResult, RetrieveResult, AskResult], Field(discriminator="kind")]


class JobStatus(_Model):
    job_id: str = Field(pattern=JOB_ID_PATTERN)
    kind: JobKind
    state: JobState
    stage: Optional[str] = Field(default=None, description="current (or last) stage")
    stages: list[StageEvent] = Field(default_factory=list)
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    queue_position: Optional[int] = Field(default=None, description="1 = next to run; null unless queued")
    params: dict[str, Any] = Field(default_factory=dict)
    result: Optional[JobResult] = None
    error: Optional[JobError] = None


class IngestResponse(_Model):
    upload: UploadResponse
    job: Optional[JobStatus] = Field(default=None, description="null when no file was accepted")


# --------------------------------------------------------------------------- documents
class IndexState(str, Enum):
    INDEXED = "indexed"
    STALE = "stale"
    NOT_INDEXED = "not_indexed"


class DocumentSummary(_Model):
    doc_id: str
    display_label: Optional[str] = None
    filename: str
    status: DocumentStatus
    page_count: Optional[int] = None
    file_size_bytes: int
    ingested_at: datetime
    document_warning_count: int
    index_state: IndexState
    stale_reasons: list[str] = Field(default_factory=list)
    private: bool = Field(default=False, description="a private upload of the requesting visitor "
                                                     "(api.private_uploads); they can delete it")


class DocumentList(_Model):
    documents: list[DocumentSummary]
    index_build_id: Optional[str] = None
    index_error: Optional[str] = Field(default=None, description="set when the index could not be read")
    as_of: Optional[datetime] = Field(default=None, description="when the files were read")
    busy: bool = Field(default=False, description="true: an ingestion or index job is writing the files; this is "
                                                  "the last snapshot taken before it (see as_of)")


class WarningItem(_Model):
    level: Literal["document", "page", "element", "table", "cell"]
    ref_id: str
    page_num: Optional[int] = None
    code: str
    severity: str
    message: str
    is_ocr_quality: bool = Field(description="OCR-related warning (low confidence, suspect numbers, OCR failures)")


class PageSummary(_Model):
    page_num: int
    width_pt: float
    height_pt: float
    rotation: int
    page_type: str
    extraction_methods: list[str]
    ocr_applied_by: Optional[str] = None
    ocr_mean_confidence: Optional[float] = Field(
        default=None, description="raw OCR engine score rescaled to [0, 1]; NOT calibrated")
    element_count: int
    table_count: int
    warning_codes: list[str]


class DocumentDetail(_Model):
    document: DocumentRecord
    pages: list[PageSummary]
    element_count: int
    table_count: int
    warnings: list[WarningItem]
    chunk_status: list[str] = Field(default_factory=list, description="tokenizer-gate reasons; empty = current")
    index_state: IndexState
    stale_reasons: list[str] = Field(default_factory=list)
    as_of: Optional[datetime] = None
    busy: bool = Field(default=False, description="true: snapshot taken before a running ingestion or index job")


# --------------------------------------------------------------------------- health
class ComponentStatus(_Model):
    ok: bool
    detail: dict[str, Any] = Field(default_factory=dict)
    message: Optional[str] = None


class HealthResponse(_Model):
    status: Literal["ok", "degraded"]
    ollama: ComponentStatus
    models: dict[str, ComponentStatus] = Field(description="embedder, reranker, nli: weights in the local cache")
    index: ComponentStatus = Field(description="detail.state is current | stale | empty | error, or busy when an "
                                               "ingestion/index job is writing and no earlier snapshot exists; "
                                               "detail.busy/as_of mark a snapshot")
    ram: ComponentStatus
    tesseract: ComponentStatus
    jobs: dict[str, int]
    models_loaded_in_process: list[str] = Field(default_factory=list)
    checked_at: datetime
