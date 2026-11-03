"""Engine-neutral intermediate representations used inside the ingestion package.

Docling, PyMuPDF and Tesseract adapters all emit these drafts; only
``ingestion.pipeline`` turns them into contract records (``schemas.schema``),
which is where IDs, reading order and section paths are assigned. This keeps
one record-building path regardless of which engine produced the content.

All geometry here is already in the contract convention: PDF points, top-left
origin of the displayed (rotated) page, ``(x0, y0, x1, y1)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from trustqa.schemas.schema import ContentType, ExtractionMethod, ExtractionWarning, PageType

BBoxT = tuple[float, float, float, float]


@dataclass
class Word:
    text: str
    bbox: BBoxT
    confidence: Optional[float] = None  # 0..100 Tesseract scale; None for native text


@dataclass
class DraftElement:
    page_num: int
    content_type: ContentType
    text: str
    bbox: Optional[BBoxT]
    method: ExtractionMethod
    engine_version: Optional[str] = None
    ocr_confidence: Optional[float] = None  # [0,1], OCR methods only
    heading_level: Optional[int] = None
    warnings: list[ExtractionWarning] = field(default_factory=list)


@dataclass
class RawCell:
    row: int
    col: int
    text: str
    page_num: int
    row_span: int = 1
    col_span: int = 1
    is_header: bool = False
    bbox: Optional[BBoxT] = None


@dataclass
class RawTable:
    """A table as reported by one engine on one page (or merged across pages)."""

    page_num: int  # first page
    n_rows: int
    n_cols: int
    cells: list[RawCell]
    method: ExtractionMethod
    engine_version: Optional[str] = None
    bbox_by_page: dict[int, Optional[BBoxT]] = field(default_factory=dict)
    n_header_rows: Optional[int] = None  # None -> derive from RawCell.is_header
    caption: Optional[str] = None
    footnotes: list[str] = field(default_factory=list)
    ocr_confidence: Optional[float] = None
    warnings: list[ExtractionWarning] = field(default_factory=list)

    @property
    def page_nums(self) -> list[int]:
        pages = {c.page_num for c in self.cells} | set(self.bbox_by_page) | {self.page_num}
        return sorted(pages)


@dataclass
class PageNative:
    """What PyMuPDF reports for one page (coordinates already displayed/top-left)."""

    page_num: int
    width_pt: float
    height_pt: float
    rotation: int
    text: str
    words: list[Word]
    image_bboxes: list[BBoxT]
    invisible_char_count: int
    visible_char_count: int
    ink_ratio: Optional[float]  # fraction of non-white pixels in a low-res render


@dataclass
class ClassificationResult:
    page_type: PageType
    needs_ocr: bool
    ocr_scope: str  # "none" | "full_page" | "regions"
    ocr_regions: list[BBoxT]
    discard_text_layer: bool
    reasons: list[str]
    warnings: list[ExtractionWarning] = field(default_factory=list)
