"""TrustQA V1 shared data contract (canonical location: ``src/trustqa/schemas/schema.py``).

Every module (ingestion, chunking, retrieval, generation, verification, API, UI,
evaluation) MUST exchange data through the models defined here. No module may
invent its own JSON format.

Versioning
----------
``SCHEMA_VERSION`` is stamped on every top-level record. Any change to a field
name, type, or meaning requires a version bump and an entry in PROJECT_STATE.md.
Records carrying an unknown version are rejected rather than guessed at.
History: 1.0 (Phase 1); 1.1 (Phase 3) adds optional ``Relationships.table_row_range``.
Readers accept every version in ``SUPPORTED_SCHEMA_VERSIONS``.

Coordinate convention (applies to every ``bbox`` in this contract)
-----------------------------------------------------------------
* Order: ``[x0, y0, x1, y1]`` with ``x0 <= x1`` and ``y0 <= y1``.
* Units: PDF points (1 pt = 1/72 inch). Never pixels.
* Origin: TOP-LEFT corner of the page as displayed (i.e. after the page's
  ``/Rotate`` value has been applied); x grows rightwards, y grows downwards.
  This matches the default PyMuPDF page coordinate space used for rendering,
  so the UI can draw highlights without further transformation.
* Engines that use other conventions MUST be converted before records are
  built: Docling bottom-left boxes are flipped (``y' = page_height - y``);
  Tesseract pixel boxes are scaled by ``72 / render_dpi``. These converters are
  implemented and tested in Phase 2 (including rotated pages).
* ``PageRecord`` stores ``width_pt``, ``height_pt`` and ``rotation`` so every
  box can be checked against its page (see ``schemas/consistency.py``).
* ``bbox = None`` means "not available". A box is never fabricated.

Page numbering is 1-based everywhere.

Missing data: ``None`` means not applicable / not available. In particular,
``ocr_confidence`` must be ``None`` for non-OCR extraction methods, and OCR
confidence is a raw engine score rescaled to [0, 1] — it is NOT a calibrated
probability.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)

SCHEMA_VERSION: Literal["1.1"] = "1.1"
SchemaVersion = Literal["1.0", "1.1"]
# 1.1 (Phase 3, additive): Relationships.table_row_range. 1.0 records remain readable.
SUPPORTED_SCHEMA_VERSIONS: tuple[str, ...] = ("1.0", "1.1")

# ---------------------------------------------------------------------------
# Identifier patterns (see trustqa/ids.py for the canonical generators)
# ---------------------------------------------------------------------------
_TOKEN = r"[A-Za-z0-9]+"
DOC_ID_PATTERN = rf"^DOC_{_TOKEN}$"
PAGE_ID_PATTERN = rf"^DOC_{_TOKEN}_P[1-9][0-9]*$"
ELEMENT_ID_PATTERN = rf"^DOC_{_TOKEN}_P[1-9][0-9]*_E[0-9]+$"
TABLE_ID_PATTERN = rf"^DOC_{_TOKEN}_P[1-9][0-9]*_T[0-9]+$"
CHUNK_ID_PATTERN = rf"^DOC_{_TOKEN}_P[1-9][0-9]*_C[0-9]+$"
QUERY_ID_PATTERN = rf"^Q_{_TOKEN}$"
EVIDENCE_ID_PATTERN = rf"^EV_{_TOKEN}_{_TOKEN}$"
ANSWER_ID_PATTERN = rf"^ANS_{_TOKEN}$"
CLAIM_ID_PATTERN = rf"^ANS_{_TOKEN}_CL[0-9]+$"
CITATION_ID_PATTERN = rf"^ANS_{_TOKEN}_CL[0-9]+_CIT[0-9]+$"
CONFLICT_ID_PATTERN = rf"^ANS_{_TOKEN}_CF[0-9]+$"
INDEX_BUILD_ID_PATTERN = rf"^IDX_{_TOKEN}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
WARNING_CODE_PATTERN = r"^[A-Z][A-Z0-9_]*$"

DocId = Annotated[StrictStr, Field(pattern=DOC_ID_PATTERN)]
PageId = Annotated[StrictStr, Field(pattern=PAGE_ID_PATTERN)]
ElementId = Annotated[StrictStr, Field(pattern=ELEMENT_ID_PATTERN)]
TableId = Annotated[StrictStr, Field(pattern=TABLE_ID_PATTERN)]
ChunkId = Annotated[StrictStr, Field(pattern=CHUNK_ID_PATTERN)]
QueryId = Annotated[StrictStr, Field(pattern=QUERY_ID_PATTERN)]
EvidenceId = Annotated[StrictStr, Field(pattern=EVIDENCE_ID_PATTERN)]
AnswerId = Annotated[StrictStr, Field(pattern=ANSWER_ID_PATTERN)]
ClaimId = Annotated[StrictStr, Field(pattern=CLAIM_ID_PATTERN)]
CitationId = Annotated[StrictStr, Field(pattern=CITATION_ID_PATTERN)]
ConflictId = Annotated[StrictStr, Field(pattern=CONFLICT_ID_PATTERN)]
IndexBuildId = Annotated[StrictStr, Field(pattern=INDEX_BUILD_ID_PATTERN)]
Sha256Hex = Annotated[StrictStr, Field(pattern=SHA256_PATTERN)]

PageNum = Annotated[StrictInt, Field(ge=1, description="1-based page number")]
NonNegInt = Annotated[StrictInt, Field(ge=0)]
PosInt = Annotated[StrictInt, Field(ge=1)]


def _check_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("value must be finite (no NaN/inf)")
    return value


FiniteFloat = Annotated[Union[StrictInt, StrictFloat], AfterValidator(lambda v: _check_finite(float(v)))]


def _in_unit_interval(v: float) -> float:
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"value must be within [0, 1] (got {v})")
    return v


def _non_negative(v: float) -> float:
    if v < 0:
        raise ValueError(f"value must be >= 0 (got {v})")
    return v


def _positive(v: float) -> float:
    if v <= 0:
        raise ValueError(f"value must be > 0 (got {v})")
    return v


# Strict numeric aliases: reject bools and numeric strings, reject NaN/inf.
UnitInterval = Annotated[FiniteFloat, AfterValidator(_in_unit_interval)]
NonNegFloat = Annotated[FiniteFloat, AfterValidator(_non_negative)]
PosFloat = Annotated[FiniteFloat, AfterValidator(_positive)]


def _check_bbox(value: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = value
    for v in value:
        _check_finite(v)
    if x0 > x1 or y0 > y1:
        raise ValueError(
            f"bbox must be [x0, y0, x1, y1] with x0 <= x1 and y0 <= y1 (got {list(value)})"
        )
    if min(value) < 0:
        raise ValueError(
            "bbox coordinates must be >= 0 (top-left origin, PDF points); "
            f"got {list(value)}"
        )
    return (float(x0), float(y0), float(x1), float(y1))


BBox = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat],
    AfterValidator(_check_bbox),
    Field(description="[x0, y0, x1, y1] in PDF points, top-left origin of the displayed page"),
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class PageType(str, Enum):
    DIGITAL = "DIGITAL"
    SCANNED = "SCANNED"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"  # signals inconclusive; safe fallback, never a silent default


class ExtractionMethod(str, Enum):
    """Engine/path that produced an extracted item. OCR methods are marked."""

    PYMUPDF_NATIVE = "pymupdf_native"   # PDF text layer read by PyMuPDF
    DOCLING = "docling"                 # Docling layout parse of the text layer
    DOCLING_OCR = "docling_ocr"         # Docling with its own OCR step on this region/page
    TESSERACT_OCR = "tesseract_ocr"     # TrustQA Tesseract fallback
    DERIVED = "derived"                 # computed from other records (e.g. merged multipage table)

    @property
    def is_ocr(self) -> bool:
        return self in (ExtractionMethod.DOCLING_OCR, ExtractionMethod.TESSERACT_OCR)


class ContentType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    FIGURE = "figure"
    FORMULA = "formula"
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    TEXT = "text"        # generic text when the layout role is unknown
    MIXED = "mixed"      # chunk combining several content types


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class DocumentStatus(str, Enum):
    REGISTERED = "REGISTERED"
    PROCESSING = "PROCESSING"
    PROCESSED = "PROCESSED"
    PROCESSED_WITH_WARNINGS = "PROCESSED_WITH_WARNINGS"
    FAILED = "FAILED"
    DUPLICATE = "DUPLICATE"
    REMOVED = "REMOVED"


class ChunkLevel(str, Enum):
    PARENT = "parent"
    CHILD = "child"


class ClaimStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class AnswerStatus(str, Enum):
    VERIFIED = "VERIFIED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class NLILabel(str, Enum):
    """Normalised NLI labels. The mapping from model output indices is read from
    ``model.config.id2label`` at runtime (Phase 6) — never hard-coded."""

    ENTAILMENT = "entailment"
    NEUTRAL = "neutral"
    CONTRADICTION = "contradiction"


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------
class ContractModel(BaseModel):
    """Base for every nested model: unknown fields are errors, assignments re-validate."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        use_enum_values=False,
        ser_json_inf_nan="strings",
    )


class RecordBase(ContractModel):
    """Base for top-level records persisted as JSONL lines."""

    schema_version: SchemaVersion = SCHEMA_VERSION

    @property
    def record_id(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------
class ExtractionWarning(ContractModel):
    """A recorded problem. Warnings are data, never silently dropped or repaired."""

    code: Annotated[StrictStr, Field(pattern=WARNING_CODE_PATTERN)]
    message: StrictStr
    severity: Severity = Severity.WARNING
    component: Optional[StrictStr] = Field(
        default=None, description="Module/engine that raised it, e.g. 'tesseract'."
    )
    page_num: Optional[PageNum] = None
    details: dict[str, Any] = Field(default_factory=dict)


class DocumentMeta(ContractModel):
    """Document identity embedded in every source-derived record."""

    doc_id: DocId
    filename: Annotated[StrictStr, Field(min_length=1)]
    file_hash: Sha256Hex = Field(description="Lower-case hex SHA-256 of the raw file bytes")


class Provenance(ContractModel):
    """Where one extracted region came from and how it was produced."""

    page_num: PageNum
    bbox: Optional[BBox] = None
    extraction_method: ExtractionMethod
    ocr_confidence: Optional[UnitInterval] = Field(
        default=None,
        description="Raw OCR engine confidence rescaled to [0,1]; NOT calibrated. "
        "Must be None for non-OCR methods.",
    )
    engine_version: Optional[StrictStr] = None
    extraction_warnings: list[ExtractionWarning] = Field(default_factory=list)
    source_element_id: Optional[ElementId] = None
    char_start: Optional[NonNegInt] = Field(
        default=None, description="Offset of this span within the owning record's text"
    )
    char_end: Optional[NonNegInt] = None

    @model_validator(mode="after")
    def _check(self) -> "Provenance":
        if self.ocr_confidence is not None and not self.extraction_method.is_ocr:
            raise ValueError(
                f"ocr_confidence given for non-OCR extraction_method "
                f"'{self.extraction_method.value}'; OCR confidence must not be invented"
            )
        if (self.char_start is None) != (self.char_end is None):
            raise ValueError("char_start and char_end must be given together")
        if self.char_start is not None and self.char_end is not None and self.char_start > self.char_end:
            raise ValueError("char_start must be <= char_end")
        for w in self.extraction_warnings:
            if w.page_num is not None and w.page_num != self.page_num:
                raise ValueError("warning page_num does not match provenance page_num")
        return self


class TableCell(ContractModel):
    """One cell, with its original extracted text preserved verbatim.

    ``row``/``col`` are 0-based indices into the FULL grid: header rows first
    (``TableData.header_rows``), then body rows (``TableData.rows``)."""

    row: NonNegInt
    col: NonNegInt
    row_span: PosInt = 1
    col_span: PosInt = 1
    raw_text: StrictStr = Field(description="Exactly as extracted; never repaired")
    is_header: StrictBool = False
    parsed_value: Optional[FiniteFloat] = Field(
        default=None, description="Deterministic numeric parse of raw_text, if unambiguous"
    )
    unit: Optional[StrictStr] = Field(default=None, description="Only if explicitly present in the source")
    page_num: Optional[PageNum] = None
    bbox: Optional[BBox] = None
    warnings: list[ExtractionWarning] = Field(default_factory=list)


class TableData(ContractModel):
    """Structured table content. ``rows`` hold raw strings so uncertain digits and
    locale formats are preserved; numeric interpretation lives in ``cells``."""

    table_id: TableId
    n_rows: NonNegInt
    n_cols: NonNegInt
    header_rows: list[list[Optional[StrictStr]]] = Field(
        default_factory=list, description="Original (possibly multi-level) header rows"
    )
    headers: list[StrictStr] = Field(
        default_factory=list, description="Flattened leaf column headers, one per column"
    )
    rows: list[list[Optional[StrictStr]]] = Field(
        default_factory=list, description="Body rows as raw extracted text; None = empty cell"
    )
    cells: list[TableCell] = Field(default_factory=list)
    column_units: list[Optional[StrictStr]] = Field(default_factory=list)
    caption: Optional[StrictStr] = None
    footnotes: list[StrictStr] = Field(default_factory=list)
    page_nums: list[PageNum] = Field(default_factory=list, min_length=1)
    is_multipage: StrictBool = False
    continuation_of: Optional[TableId] = None

    @model_validator(mode="after")
    def _check(self) -> "TableData":
        if len(self.rows) != self.n_rows:
            raise ValueError(f"n_rows={self.n_rows} but {len(self.rows)} rows given")
        for i, r in enumerate(self.rows):
            if len(r) > self.n_cols:
                raise ValueError(f"row {i} has {len(r)} cells > n_cols={self.n_cols}")
        if self.headers and len(self.headers) != self.n_cols:
            raise ValueError("headers must have exactly n_cols entries when provided")
        if self.column_units and len(self.column_units) != self.n_cols:
            raise ValueError("column_units must have exactly n_cols entries when provided")
        for c in self.cells:
            if c.col + c.col_span > self.n_cols:
                raise ValueError(f"cell ({c.row},{c.col}) spans beyond n_cols={self.n_cols}")
            total_rows = self.n_rows + len(self.header_rows)
            if c.row + c.row_span > total_rows:
                raise ValueError(f"cell ({c.row},{c.col}) spans beyond the table's rows")
        if self.page_nums != sorted(set(self.page_nums)):
            raise ValueError("page_nums must be unique and ascending")
        if self.is_multipage != (len(self.page_nums) > 1):
            raise ValueError("is_multipage must be true exactly when page_nums has > 1 page")
        return self


class Content(ContractModel):
    type: ContentType
    text_representation: StrictStr = Field(
        description="Normalised text (Markdown for tables) used for indexing and display"
    )
    structured_data: Optional[TableData] = None
    language: Optional[StrictStr] = None

    @model_validator(mode="after")
    def _check(self) -> "Content":
        if self.type == ContentType.TABLE and self.structured_data is None:
            raise ValueError("table content requires structured_data")
        if self.type != ContentType.TABLE and self.structured_data is not None:
            raise ValueError("structured_data is only allowed for table content")
        return self


class Relationships(ContractModel):
    parent_section: Optional[StrictStr] = None
    section_path: list[StrictStr] = Field(default_factory=list)
    parent_chunk_id: Optional[ChunkId] = None
    child_chunk_ids: list[ChunkId] = Field(default_factory=list)
    related_chunks: list[ChunkId] = Field(default_factory=list)
    source_element_ids: list[ElementId] = Field(default_factory=list)
    table_ids: list[TableId] = Field(default_factory=list)
    evidence_ids: list[EvidenceId] = Field(default_factory=list)
    table_row_range: Optional[tuple[NonNegInt, NonNegInt]] = Field(
        default=None,
        description="(start, end) half-open BODY-row indices into the source TableRecord's "
        "TableData.rows covered by this chunk (schema 1.1). None = whole table or not a table.",
    )

    @model_validator(mode="after")
    def _check(self) -> "Relationships":
        if self.table_row_range is not None:
            start, end = self.table_row_range
            if start >= end:
                raise ValueError("table_row_range must be (start, end) with start < end")
            if len(self.table_ids) != 1:
                raise ValueError("table_row_range requires exactly one table_id")
        return self


def _require_doc_prefix(doc_id: str, ident: str, what: str) -> None:
    if not ident.startswith(doc_id + "_"):
        raise ValueError(f"{what} '{ident}' does not belong to doc_id '{doc_id}'")


def _check_provenance_list_doc(doc_id: str, provenance: list[Provenance]) -> None:
    for p in provenance:
        if p.source_element_id is not None:
            _require_doc_prefix(doc_id, p.source_element_id, "source_element_id")


# ---------------------------------------------------------------------------
# Source-derived records
# ---------------------------------------------------------------------------
class DocumentRecord(RecordBase):
    """Registry entry for one uploaded PDF."""

    record_type: Literal["document"] = "document"
    document: DocumentMeta
    display_label: Optional[StrictStr] = Field(
        default=None, description="Human-friendly alias such as 'DOC_001'; never used as a key"
    )
    file_size_bytes: PosInt
    page_count: Optional[NonNegInt] = Field(default=None, description="None if unreadable")
    mime_type: Literal["application/pdf"] = "application/pdf"
    status: DocumentStatus = DocumentStatus.REGISTERED
    is_encrypted: StrictBool = False
    ingested_at: AwareDatetime = Field(default_factory=utc_now)
    source_path: Optional[StrictStr] = None
    pdf_metadata: dict[str, StrictStr] = Field(
        default_factory=dict, description="Raw PDF metadata; untrusted data"
    )
    duplicate_of: Optional[DocId] = None
    warnings: list[ExtractionWarning] = Field(default_factory=list)

    @property
    def record_id(self) -> str:
        return self.document.doc_id

    @model_validator(mode="after")
    def _check(self) -> "DocumentRecord":
        if self.status == DocumentStatus.DUPLICATE and self.duplicate_of is None:
            raise ValueError("DUPLICATE status requires duplicate_of")
        if self.duplicate_of == self.document.doc_id:
            raise ValueError("a document cannot be a duplicate of itself")
        return self


class PageSignals(ContractModel):
    """Raw measurements used for page classification. None = not measured."""

    native_char_count: Optional[NonNegInt] = None
    native_word_count: Optional[NonNegInt] = None
    printable_char_ratio: Optional[UnitInterval] = None
    replacement_char_ratio: Optional[UnitInterval] = None
    garbage_token_ratio: Optional[UnitInterval] = None
    image_coverage_ratio: Optional[UnitInterval] = None
    text_area_ratio: Optional[UnitInterval] = None
    has_invisible_text_layer: Optional[StrictBool] = None
    ocr_mean_confidence: Optional[UnitInterval] = None
    extra: dict[str, Any] = Field(default_factory=dict)


class PageRecord(RecordBase):
    record_type: Literal["page"] = "page"
    page_id: PageId
    document: DocumentMeta
    page_num: PageNum
    width_pt: PosFloat
    height_pt: PosFloat
    rotation: Literal[0, 90, 180, 270] = 0
    page_type: PageType
    classification_signals: PageSignals = Field(default_factory=PageSignals)
    classification_reasons: list[StrictStr] = Field(default_factory=list)
    extraction_methods: list[ExtractionMethod] = Field(default_factory=list)
    ocr_applied_by: Optional[ExtractionMethod] = Field(
        default=None, description="Which engine OCR'd this page (guards against double OCR)"
    )
    text_representation: Optional[StrictStr] = None
    element_ids: list[ElementId] = Field(default_factory=list)
    table_ids: list[TableId] = Field(default_factory=list)
    warnings: list[ExtractionWarning] = Field(default_factory=list)

    @property
    def record_id(self) -> str:
        return self.page_id

    @model_validator(mode="after")
    def _check(self) -> "PageRecord":
        expected = f"{self.document.doc_id}_P{self.page_num}"
        if self.page_id != expected:
            raise ValueError(f"page_id must be '{expected}' (got '{self.page_id}')")
        if self.ocr_applied_by is not None and not self.ocr_applied_by.is_ocr:
            raise ValueError("ocr_applied_by must be an OCR extraction method")
        for ident in [*self.element_ids, *self.table_ids]:
            _require_doc_prefix(self.document.doc_id, ident, "child id")
        return self


class ElementRecord(RecordBase):
    """One layout element (heading, paragraph, list item, ...) in reading order."""

    record_type: Literal["element"] = "element"
    element_id: ElementId
    document: DocumentMeta
    provenance: Provenance
    content: Content
    relationships: Relationships = Field(default_factory=Relationships)
    reading_order: NonNegInt
    heading_level: Optional[PosInt] = None

    @property
    def record_id(self) -> str:
        return self.element_id

    @model_validator(mode="after")
    def _check(self) -> "ElementRecord":
        expected_prefix = f"{self.document.doc_id}_P{self.provenance.page_num}_E"
        if not self.element_id.startswith(expected_prefix):
            raise ValueError(f"element_id must start with '{expected_prefix}'")
        if self.content.type == ContentType.TABLE:
            raise ValueError("tables are stored as TableRecord, not ElementRecord")
        if self.heading_level is not None and self.content.type != ContentType.HEADING:
            raise ValueError("heading_level only allowed for heading content")
        _check_provenance_list_doc(self.document.doc_id, [self.provenance])
        return self


class TableRecord(RecordBase):
    record_type: Literal["table"] = "table"
    table_id: TableId
    document: DocumentMeta
    provenance: list[Provenance] = Field(min_length=1, description="One entry per page region")
    content: Content
    relationships: Relationships = Field(default_factory=Relationships)

    @property
    def record_id(self) -> str:
        return self.table_id

    @model_validator(mode="after")
    def _check(self) -> "TableRecord":
        _require_doc_prefix(self.document.doc_id, self.table_id, "table_id")
        if self.content.type != ContentType.TABLE or self.content.structured_data is None:
            raise ValueError("TableRecord requires table content with structured_data")
        if self.content.structured_data.table_id != self.table_id:
            raise ValueError("structured_data.table_id must equal table_id")
        prov_pages = sorted({p.page_num for p in self.provenance})
        if prov_pages != self.content.structured_data.page_nums:
            raise ValueError("provenance pages must match structured_data.page_nums")
        _check_provenance_list_doc(self.document.doc_id, self.provenance)
        return self


class ChunkRecord(RecordBase):
    """Unit of indexing. ``provenance`` lists every source region the chunk spans,
    so multi-page / multi-engine chunks never lose page or method information."""

    record_type: Literal["chunk"] = "chunk"
    chunk_id: ChunkId
    document: DocumentMeta
    chunk_level: ChunkLevel
    provenance: list[Provenance] = Field(min_length=1)
    content: Content
    relationships: Relationships = Field(default_factory=Relationships)
    token_count: NonNegInt
    tokenizer_id: StrictStr = Field(description="Tokenizer used to compute token_count")

    @property
    def record_id(self) -> str:
        return self.chunk_id

    @property
    def page_nums(self) -> list[int]:
        return sorted({p.page_num for p in self.provenance})

    @model_validator(mode="after")
    def _check(self) -> "ChunkRecord":
        doc_id = self.document.doc_id
        _require_doc_prefix(doc_id, self.chunk_id, "chunk_id")
        first_page = self.page_nums[0]
        if not self.chunk_id.startswith(f"{doc_id}_P{first_page}_C"):
            raise ValueError(f"chunk_id must encode its first page P{first_page}")
        rel = self.relationships
        for ident in [*rel.child_chunk_ids, *rel.related_chunks, *rel.source_element_ids, *rel.table_ids]:
            _require_doc_prefix(doc_id, ident, "related id")
        if rel.parent_chunk_id is not None:
            _require_doc_prefix(doc_id, rel.parent_chunk_id, "parent_chunk_id")
            if rel.parent_chunk_id == self.chunk_id:
                raise ValueError("a chunk cannot be its own parent")
        if self.chunk_level == ChunkLevel.PARENT and rel.parent_chunk_id is not None:
            raise ValueError("parent chunks must not have parent_chunk_id")
        if self.chunk_level == ChunkLevel.CHILD and rel.child_chunk_ids:
            raise ValueError("child chunks must not have child_chunk_ids")
        if self.content.type == ContentType.TABLE and not rel.table_ids:
            raise ValueError("table chunks must reference their table_ids")
        if rel.table_row_range is not None and self.schema_version == "1.0":
            raise ValueError("table_row_range requires schema_version 1.1")
        _check_provenance_list_doc(doc_id, self.provenance)
        return self


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
class RetrievalScores(ContractModel):
    """Per-stage ranks (1-based) and raw scores. None = item not returned by that stage."""

    dense_rank: Optional[PosInt] = None
    dense_score: Optional[FiniteFloat] = None
    bm25_rank: Optional[PosInt] = None
    bm25_score: Optional[FiniteFloat] = None
    rrf_rank: Optional[PosInt] = None
    rrf_score: Optional[FiniteFloat] = None
    rerank_rank: Optional[PosInt] = None
    rerank_score: Optional[FiniteFloat] = None
    final_rank: PosInt

    @model_validator(mode="after")
    def _check(self) -> "RetrievalScores":
        for stage in ("dense", "bm25", "rrf", "rerank"):
            if (getattr(self, f"{stage}_rank") is None) != (getattr(self, f"{stage}_score") is None):
                raise ValueError(f"{stage}_rank and {stage}_score must be given together")
        if self.dense_rank is None and self.bm25_rank is None:
            raise ValueError("evidence must come from at least one retriever (dense or bm25)")
        return self


class EvidenceRecord(RecordBase):
    """A retrieved chunk for one query, with full provenance copied from the chunk."""

    record_type: Literal["evidence"] = "evidence"
    evidence_id: EvidenceId
    query_id: QueryId
    chunk_id: ChunkId
    document: DocumentMeta
    provenance: list[Provenance] = Field(min_length=1)
    content: Content
    relationships: Relationships = Field(default_factory=Relationships)
    scores: RetrievalScores
    index_build_id: IndexBuildId = Field(description="Index build that produced this result")
    retrieved_at: AwareDatetime = Field(default_factory=utc_now)

    @property
    def record_id(self) -> str:
        return self.evidence_id

    @property
    def page_nums(self) -> list[int]:
        return sorted({p.page_num for p in self.provenance})

    @property
    def has_warnings(self) -> bool:
        return any(p.extraction_warnings for p in self.provenance)

    @model_validator(mode="after")
    def _check(self) -> "EvidenceRecord":
        _require_doc_prefix(self.document.doc_id, self.chunk_id, "chunk_id")
        q_token = self.query_id[len("Q_"):]
        if not self.evidence_id.startswith(f"EV_{q_token}_"):
            raise ValueError("evidence_id must be scoped to its query_id")
        return self


# ---------------------------------------------------------------------------
# Generation and verification
# ---------------------------------------------------------------------------
class ClaimRecord(RecordBase):
    """Atomic factual claim decomposed from a draft answer (Phase 5).
    Status is NOT stored here; it lives in VerificationResult (Phase 6)."""

    record_type: Literal["claim"] = "claim"
    claim_id: ClaimId
    answer_id: AnswerId
    claim_index: NonNegInt
    text: Annotated[StrictStr, Field(min_length=1)]
    cited_evidence_ids: list[EvidenceId] = Field(default_factory=list)
    is_numerical: StrictBool = False
    is_material: StrictBool = True
    answer_char_start: Optional[NonNegInt] = None
    answer_char_end: Optional[NonNegInt] = None

    @property
    def record_id(self) -> str:
        return self.claim_id

    @model_validator(mode="after")
    def _check(self) -> "ClaimRecord":
        if self.claim_id != f"{self.answer_id}_CL{self.claim_index}":
            raise ValueError("claim_id must be '<answer_id>_CL<claim_index>'")
        if len(set(self.cited_evidence_ids)) != len(self.cited_evidence_ids):
            raise ValueError("cited_evidence_ids must be unique")
        return self


class CitationValidation(ContractModel):
    """Ground-truth check of a citation against stored evidence (Phase 6).
    None = check not performed / not applicable (e.g. no bbox to compare)."""

    evidence_exists: StrictBool
    document_exists: StrictBool
    page_exists: StrictBool
    page_matches_evidence: StrictBool
    region_contains_evidence: Optional[StrictBool] = None
    supports_claim: Optional[StrictBool] = None
    is_stale: StrictBool = False
    is_valid: StrictBool
    failure_reasons: list[StrictStr] = Field(default_factory=list)
    checked_at: AwareDatetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _check(self) -> "CitationValidation":
        hard = [self.evidence_exists, self.document_exists, self.page_exists, self.page_matches_evidence]
        derived_valid = (
            all(hard)
            and not self.is_stale
            and self.region_contains_evidence is not False
            and self.supports_claim is True
        )
        if self.is_valid != derived_valid:
            raise ValueError(
                "is_valid must equal: all existence/page checks pass, not stale, region not "
                "contradicting, and supports_claim is True"
            )
        if not self.is_valid and not self.failure_reasons:
            raise ValueError("invalid citations must list failure_reasons")
        return self


class CitationRecord(RecordBase):
    record_type: Literal["citation"] = "citation"
    citation_id: CitationId
    claim_id: ClaimId
    evidence_id: EvidenceId
    doc_id: DocId
    page_num: PageNum
    bbox: Optional[BBox] = None
    quoted_span: Optional[StrictStr] = None
    validation: Optional[CitationValidation] = Field(
        default=None, description="None until Phase 6 validation runs"
    )

    @property
    def record_id(self) -> str:
        return self.citation_id

    @model_validator(mode="after")
    def _check(self) -> "CitationRecord":
        if not self.citation_id.startswith(self.claim_id + "_CIT"):
            raise ValueError("citation_id must be '<claim_id>_CIT<n>'")
        return self


class NLIResult(ContractModel):
    evidence_ids: list[EvidenceId] = Field(min_length=1, description=">1 = multi-premise")
    premise_strategy: Literal["single", "concatenated", "aggregated", "window"] = "single"
    label: NLILabel
    scores: dict[NLILabel, UnitInterval]
    model_id: StrictStr
    model_revision: Optional[StrictStr] = None
    premise_truncated: StrictBool = False

    @model_validator(mode="after")
    def _check(self) -> "NLIResult":
        if set(self.scores) != set(NLILabel):
            raise ValueError("scores must contain exactly entailment, neutral and contradiction")
        if abs(sum(self.scores.values()) - 1.0) > 1e-3:
            raise ValueError("NLI scores must sum to 1 (softmax output)")
        if self.premise_strategy in ("single", "window") and len(self.evidence_ids) != 1:
            raise ValueError("single-premise NLI must reference exactly one evidence id")
        return self


class NumericOperand(ContractModel):
    value: FiniteFloat
    raw_text: StrictStr = Field(description="Source text the value was parsed from, verbatim")
    unit: Optional[StrictStr] = None
    evidence_id: EvidenceId
    page_num: PageNum
    table_id: Optional[TableId] = None
    row: Optional[NonNegInt] = None
    col: Optional[NonNegInt] = None
    period: Optional[StrictStr] = Field(default=None, description="Reporting period, if stated")


class NumericalCheck(ContractModel):
    """Deterministic, reproducible calculation trace (Phase 6)."""

    operands: list[NumericOperand] = Field(min_length=1)
    formula: Annotated[StrictStr, Field(min_length=1)]
    computed_value: Optional[FiniteFloat] = None
    computed_unit: Optional[StrictStr] = None
    claimed_value: Optional[FiniteFloat] = None
    claimed_unit: Optional[StrictStr] = None
    abs_tolerance: NonNegFloat = 0.0
    rel_tolerance: NonNegFloat = 0.0
    units_consistent: Optional[StrictBool] = None
    matches: Optional[StrictBool] = Field(default=None, description="None = could not be evaluated")
    notes: list[StrictStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "NumericalCheck":
        if self.matches is not None and (self.computed_value is None or self.claimed_value is None):
            raise ValueError("matches requires both computed_value and claimed_value")
        return self


class ConflictRecord(ContractModel):
    conflict_id: ConflictId
    evidence_ids: list[EvidenceId] = Field(min_length=2)
    attribute: StrictStr = Field(description="What the sources disagree about")
    values: list[StrictStr] = Field(min_length=2, description="Verbatim conflicting values")
    periods: list[Optional[StrictStr]] = Field(default_factory=list)
    units: list[Optional[StrictStr]] = Field(default_factory=list)
    is_resolved: StrictBool = False
    resolution: Optional[StrictStr] = Field(
        default=None, description="e.g. 'different reporting periods' — only if evidenced"
    )

    @model_validator(mode="after")
    def _check(self) -> "ConflictRecord":
        if self.is_resolved and not self.resolution:
            raise ValueError("resolved conflicts must state the resolution")
        if len(set(self.evidence_ids)) < 2:
            raise ValueError("a conflict needs at least two distinct evidence records")
        return self


class VerificationResult(RecordBase):
    """Independent verification outcome for one claim."""

    record_type: Literal["verification"] = "verification"
    claim_id: ClaimId
    status: ClaimStatus
    supporting_evidence_ids: list[EvidenceId] = Field(default_factory=list)
    contradicting_evidence_ids: list[EvidenceId] = Field(default_factory=list)
    nli_results: list[NLIResult] = Field(default_factory=list)
    numerical_checks: list[NumericalCheck] = Field(default_factory=list)
    citation_ids: list[CitationId] = Field(default_factory=list)
    quality_warnings: list[ExtractionWarning] = Field(default_factory=list)
    decision_trace: list[StrictStr] = Field(
        default_factory=list,
        description="Rule outcomes recorded by the verifier (observable artifacts, not model reasoning)",
    )

    @property
    def record_id(self) -> str:
        return f"VER_{self.claim_id}"

    @model_validator(mode="after")
    def _check(self) -> "VerificationResult":
        if self.status == ClaimStatus.SUPPORTED and not self.supporting_evidence_ids:
            raise ValueError("SUPPORTED requires supporting_evidence_ids")
        if self.status == ClaimStatus.CONTRADICTED and not self.contradicting_evidence_ids:
            raise ValueError("CONTRADICTED requires contradicting_evidence_ids")
        if self.status == ClaimStatus.SUPPORTED and any(c.matches is False for c in self.numerical_checks):
            raise ValueError("a claim with a failed numerical check cannot be SUPPORTED")
        for cid in self.citation_ids:
            if not cid.startswith(self.claim_id + "_CIT"):
                raise ValueError(f"citation {cid} does not belong to claim {self.claim_id}")
        return self


class GenerationMetadata(ContractModel):
    provider: StrictStr
    model_id: StrictStr
    prompt_version: StrictStr
    temperature: NonNegFloat
    max_output_tokens: PosInt
    api_version: Optional[StrictStr] = None
    extra_params: dict[str, Any] = Field(default_factory=dict)
    input_tokens: Optional[NonNegInt] = None
    output_tokens: Optional[NonNegInt] = None
    generated_at: AwareDatetime = Field(default_factory=utc_now)


class FinalAnswer(RecordBase):
    """End-to-end response returned by ``ask_trustqa``."""

    record_type: Literal["final_answer"] = "final_answer"
    answer_id: AnswerId
    query_id: QueryId
    question: Annotated[StrictStr, Field(min_length=1)]
    answer_text: StrictStr
    overall_status: AnswerStatus
    abstained: StrictBool
    abstention_reason: Optional[StrictStr] = None
    claims: list[ClaimRecord] = Field(default_factory=list)
    verifications: list[VerificationResult] = Field(default_factory=list)
    citations: list[CitationRecord] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    generation: Optional[GenerationMetadata] = None
    confidence: Optional[UnitInterval] = Field(
        default=None, description="Calibrated only if calibration_method is set"
    )
    calibration_method: Optional[StrictStr] = None
    index_build_id: Optional[IndexBuildId] = None
    stage_timings_s: dict[StrictStr, NonNegFloat] = Field(default_factory=dict)
    created_at: AwareDatetime = Field(default_factory=utc_now)

    @property
    def record_id(self) -> str:
        return self.answer_id

    @model_validator(mode="after")
    def _check(self) -> "FinalAnswer":
        ev_ids = [e.evidence_id for e in self.evidence]
        if len(set(ev_ids)) != len(ev_ids):
            raise ValueError("duplicate evidence_id in evidence")
        ev_set = set(ev_ids)
        claim_ids = {c.claim_id for c in self.claims}
        if len(claim_ids) != len(self.claims):
            raise ValueError("duplicate claim_id in claims")
        cit_ids = {c.citation_id for c in self.citations}
        if len(cit_ids) != len(self.citations):
            raise ValueError("duplicate citation_id in citations")

        for e in self.evidence:
            if e.query_id != self.query_id:
                raise ValueError(f"evidence {e.evidence_id} belongs to another query")
            if self.index_build_id and e.index_build_id != self.index_build_id:
                raise ValueError(f"evidence {e.evidence_id} comes from a different index build")
        for c in self.claims:
            if c.answer_id != self.answer_id:
                raise ValueError(f"claim {c.claim_id} belongs to another answer")
            missing = set(c.cited_evidence_ids) - ev_set
            if missing:
                raise ValueError(f"claim {c.claim_id} cites unknown evidence {sorted(missing)}")
        for cit in self.citations:
            if cit.claim_id not in claim_ids:
                raise ValueError(f"citation {cit.citation_id} references unknown claim")
            # A citation to evidence that does not exist is allowed ONLY if the
            # validation recorded the failure; it must never pass silently.
            if cit.evidence_id not in ev_set and (cit.validation is None or cit.validation.evidence_exists):
                raise ValueError(f"citation {cit.citation_id} references unknown evidence unflagged")
        ver_by_claim = {}
        for v in self.verifications:
            if v.claim_id not in claim_ids:
                raise ValueError(f"verification for unknown claim {v.claim_id}")
            if v.claim_id in ver_by_claim:
                raise ValueError(f"duplicate verification for claim {v.claim_id}")
            ver_by_claim[v.claim_id] = v
            for eid in [*v.supporting_evidence_ids, *v.contradicting_evidence_ids]:
                if eid not in ev_set:
                    raise ValueError(f"verification references unknown evidence {eid}")
            for cid in v.citation_ids:
                if cid not in cit_ids:
                    raise ValueError(f"verification references unknown citation {cid}")
        for conf in self.conflicts:
            if not set(conf.evidence_ids) <= ev_set:
                raise ValueError(f"conflict {conf.conflict_id} references unknown evidence")
            if not conf.conflict_id.startswith(self.answer_id + "_CF"):
                raise ValueError(f"conflict {conf.conflict_id} belongs to another answer")

        # Status invariants (aggregation logic itself is implemented in Phase 6).
        if self.abstained != (self.overall_status == AnswerStatus.INSUFFICIENT_EVIDENCE):
            raise ValueError("abstained must be true exactly when overall_status is INSUFFICIENT_EVIDENCE")
        if self.abstained and not self.abstention_reason:
            raise ValueError("abstention requires abstention_reason")
        if self.confidence is not None and self.calibration_method is None:
            # Uncalibrated scores must not masquerade as probabilities.
            raise ValueError("confidence requires calibration_method (uncalibrated scores are not allowed here)")
        if self.overall_status == AnswerStatus.VERIFIED:
            material = [c for c in self.claims if c.is_material]
            if not material:
                raise ValueError("VERIFIED requires at least one material claim")
            for c in material:
                v = ver_by_claim.get(c.claim_id)
                if v is None or v.status != ClaimStatus.SUPPORTED:
                    raise ValueError(f"VERIFIED requires material claim {c.claim_id} to be SUPPORTED")
            if not self.citations:
                raise ValueError("VERIFIED requires citations")
            for cit in self.citations:
                if cit.validation is None or not cit.validation.is_valid:
                    raise ValueError("VERIFIED requires every citation to pass validation")
            unresolved = [c for c in self.conflicts if not c.is_resolved]
            if unresolved:
                raise ValueError("VERIFIED is not allowed with unresolved conflicts")
        if self.overall_status == AnswerStatus.PARTIALLY_SUPPORTED:
            if not any(v.status == ClaimStatus.SUPPORTED for v in self.verifications):
                raise ValueError("PARTIALLY_SUPPORTED requires at least one SUPPORTED claim")
        return self


# ---------------------------------------------------------------------------
# Discriminated union for heterogeneous JSONL files
# ---------------------------------------------------------------------------
AnyRecord = Annotated[
    Union[
        DocumentRecord,
        PageRecord,
        ElementRecord,
        TableRecord,
        ChunkRecord,
        EvidenceRecord,
        ClaimRecord,
        CitationRecord,
        VerificationResult,
        FinalAnswer,
    ],
    Field(discriminator="record_type"),
]
ANY_RECORD_ADAPTER: TypeAdapter[Any] = TypeAdapter(AnyRecord)

RECORD_TYPES: dict[str, type[RecordBase]] = {
    "document": DocumentRecord,
    "page": PageRecord,
    "element": ElementRecord,
    "table": TableRecord,
    "chunk": ChunkRecord,
    "evidence": EvidenceRecord,
    "claim": ClaimRecord,
    "citation": CitationRecord,
    "verification": VerificationResult,
    "final_answer": FinalAnswer,
}

