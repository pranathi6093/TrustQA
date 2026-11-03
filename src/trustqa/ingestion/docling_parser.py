"""Docling layout-aware parsing (spec §4.3), written against the INSTALLED API
(docling 2.145.0 / docling-core 2.105.0, introspected 2026-11-03; PROJECT_STATE §7).

Verified API facts this module relies on:
* ``DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=...)})``;
  construction is lazy, models load on first ``convert``.
* ``PdfPipelineOptions``: ``do_ocr``, ``ocr_options``, ``do_table_structure``,
  ``document_timeout``, ``accelerator_options``, ``artifacts_path``.
* Default ``ocr_options`` is ``OcrAutoOptions`` (engine auto-selected; rapidocr is
  installed as a dependency). TrustQA ALWAYS pins ``TesseractCliOcrOptions`` /
  ``TesseractOcrOptions`` so the frozen OCR engine cannot be silently swapped.
* ``ConversionResult``: ``status`` (success/partial_success/failure...), ``errors``,
  ``confidence.pages[page_no].ocr_score`` (NaN when no OCR score was produced).
* docling-core: ``iterate_items(included_content_layers=...)`` (page header/footer are
  in the FURNITURE layer), ``ProvenanceItem(page_no, bbox, charspan)``,
  ``BoundingBox(l,t,r,b,coord_origin).to_top_left_origin(page_height)``,
  ``TableItem.data.table_cells`` with ``start/end_row/col_offset_idx``,
  ``row_span``, ``col_span``, ``column_header``.

Double-OCR avoidance (D-06): an item is attributed ``docling_ocr`` when the PDF has
no native text supporting it under its box (tokens compared against PyMuPDF words).
The pipeline then runs Tesseract only for pages/regions with no Docling OCR output.
Docling's per-page ``ocr_score`` is recorded as a supporting signal only.

Rotated pages: Docling's coordinate space on rotated pages could not be verified
without models. The adapter accepts boxes when Docling's page size matches the
displayed size, rotates them when it matches the unrotated size, and on pages
with a usable text layer checks that boxes actually land on matching native text;
otherwise boxes are withheld with COORDINATE_SYSTEM_MISMATCH.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from trustqa.config import IngestionConfig, LimitsConfig, ModelsConfig, OCRConfig
from trustqa.exceptions import ExtractionError
from trustqa.ingestion import warnings as W
from trustqa.ingestion.coordinates import (
    bottomleft_to_topleft,
    normalize_bbox,
    overlap_fraction,
    rotate_unrotated_bbox,
)
from trustqa.ingestion.types import BBoxT, DraftElement, PageNative, RawCell, RawTable
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import ContentType, ExtractionMethod, ExtractionWarning, Severity

log = get_logger("ingestion.docling")
_TOKEN = re.compile(r"\w+", re.UNICODE)
SIZE_TOLERANCE_PT = 2.0
MIN_NATIVE_SUPPORT = 0.5
MIN_PAGE_ALIGNMENT = 0.5


def docling_version() -> str:
    from importlib.metadata import version

    return f"docling {version('docling')}"


@dataclass
class DoclingParse:
    document: Any  # docling_core DoclingDocument
    status: str
    errors: list[str]
    ocr_scores: dict[int, Optional[float]]
    version: str


@dataclass
class MappedDocling:
    elements: dict[int, list[DraftElement]] = field(default_factory=dict)
    tables: dict[int, list[RawTable]] = field(default_factory=dict)
    warnings: dict[int, list[ExtractionWarning]] = field(default_factory=dict)
    ocr_pages: set[int] = field(default_factory=set)       # pages with docling_ocr content
    ocr_boxes: dict[int, list[BBoxT]] = field(default_factory=dict)


def build_pipeline_options(ing: IngestionConfig, ocr: OCRConfig, limits: LimitsConfig, models: ModelsConfig):
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TesseractCliOcrOptions,
        TesseractOcrOptions,
    )

    langs = [l for l in ocr.languages.split("+") if l]
    if ing.docling.ocr_engine == "tesseract_cli":
        ocr_opts = TesseractCliOcrOptions(lang=langs, tesseract_cmd=ocr.tesseract_cmd or "tesseract", psm=ocr.psm)
    else:
        ocr_opts = TesseractOcrOptions(lang=langs, psm=ocr.psm)
    device = models.device if models.device in ("auto", "cpu", "cuda", "mps") else "auto"
    kwargs: dict[str, Any] = dict(
        do_ocr=ing.docling.do_ocr,
        ocr_options=ocr_opts,
        do_table_structure=ing.docling.do_table_structure,
        document_timeout=float(limits.parse_timeout_s),
        accelerator_options=AcceleratorOptions(num_threads=ing.docling.num_threads, device=device),
        generate_page_images=False,
        generate_picture_images=False,
    )
    if ing.docling.artifacts_path is not None:
        kwargs["artifacts_path"] = str(ing.docling.artifacts_path)
    return PdfPipelineOptions(**kwargs)


class DoclingParser:
    """Lazily constructs one converter (models load on first convert) and reuses it."""

    def __init__(self, ing: IngestionConfig, ocr: OCRConfig, limits: LimitsConfig, models: ModelsConfig) -> None:
        self.ing, self.ocr, self.limits, self.models = ing, ocr, limits, models
        self._converter = None

    @property
    def converter(self):
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.document_converter import DocumentConverter, PdfFormatOption

            opts = build_pipeline_options(self.ing, self.ocr, self.limits, self.models)
            self._converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        return self._converter

    def convert(self, path: Path) -> DoclingParse:
        try:
            res = self.converter.convert(path, raises_on_error=False)
        except Exception as e:  # model download / runtime failures
            raise ExtractionError(f"Docling conversion failed: {type(e).__name__}: {e}",
                                  details={"exception": type(e).__name__}) from e
        status = getattr(res.status, "value", str(res.status))
        errors = [str(getattr(e, "error_message", e)) for e in (res.errors or [])]
        if status not in ("success", "partial_success") or res.document is None:
            raise ExtractionError(f"Docling conversion status '{status}': {errors[:3]}",
                                  details={"status": status, "errors": errors})
        scores: dict[int, Optional[float]] = {}
        conf = getattr(res, "confidence", None)
        for p, sc in (getattr(conf, "pages", None) or {}).items():
            v = getattr(sc, "ocr_score", None)
            scores[int(p)] = float(v) if v is not None and math.isfinite(float(v)) else None
        return DoclingParse(res.document, status, errors, scores, docling_version())


# ---------------------------------------------------------------------------
# Mapping DoclingDocument -> drafts
# ---------------------------------------------------------------------------
_LABEL_MAP = {
    "title": ContentType.HEADING, "section_header": ContentType.HEADING, "paragraph": ContentType.PARAGRAPH,
    "text": ContentType.PARAGRAPH, "list_item": ContentType.LIST_ITEM, "caption": ContentType.CAPTION,
    "footnote": ContentType.FOOTNOTE, "formula": ContentType.FORMULA, "page_header": ContentType.PAGE_HEADER,
    "page_footer": ContentType.PAGE_FOOTER, "handwritten_text": ContentType.PARAGRAPH,
}
_SKIP_LABELS = {"picture", "chart", "table", "document_index", "empty_value"}


def _tokens(s: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(s or "")]


class _PageGeometry:
    """Maps Docling boxes for one page into displayed top-left points."""

    def __init__(self, dl_size: Optional[tuple[float, float]], native: PageNative) -> None:
        self.native = native
        self.mode = "unknown"
        w, h = native.width_pt, native.height_pt
        if dl_size is None:
            return
        dw, dh = dl_size
        same = abs(dw - w) <= SIZE_TOLERANCE_PT and abs(dh - h) <= SIZE_TOLERANCE_PT
        swapped = abs(dw - h) <= SIZE_TOLERANCE_PT and abs(dh - w) <= SIZE_TOLERANCE_PT
        if native.rotation in (90, 270) and swapped and not same:
            self.mode = "unrotated"
            self.unrot = (dw, dh)
        elif same and native.rotation != 180:
            self.mode = "displayed"
        self.dl_height = dh

    def convert(self, bbox_obj) -> Optional[BBoxT]:
        if self.mode == "unknown" or bbox_obj is None:
            return None
        origin = getattr(bbox_obj.coord_origin, "value", str(bbox_obj.coord_origin))
        if origin == "BOTTOMLEFT":
            b = bottomleft_to_topleft(bbox_obj.l, bbox_obj.t, bbox_obj.r, bbox_obj.b, self.dl_height)
        else:
            b = (min(bbox_obj.l, bbox_obj.r), min(bbox_obj.t, bbox_obj.b), max(bbox_obj.l, bbox_obj.r),
                 max(bbox_obj.t, bbox_obj.b))
        if self.mode == "unrotated":
            b = rotate_unrotated_bbox(b, self.native.rotation, *self.unrot)
        return b


def _native_support(text: str, bbox: Optional[BBoxT], native: PageNative) -> Optional[float]:
    toks = _tokens(text)
    if not toks or bbox is None:
        return None
    pad = (bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2)
    under = set()
    for w in native.words:
        if overlap_fraction(w.bbox, pad) >= 0.5:
            under.update(_tokens(w.text))
    return sum(1 for t in toks if t in under) / len(toks)


def map_docling_document(
    dl_doc,
    natives: dict[int, PageNative],
    version: str,
    ocr_enabled: bool,
    usable_text_pages: set[int],
) -> MappedDocling:
    """Convert a DoclingDocument into engine-neutral drafts, per page, in Docling reading order."""
    from docling_core.types.doc import ContentLayer, TableItem

    out = MappedDocling()
    geo: dict[int, _PageGeometry] = {}
    for p, nat in natives.items():
        page_item = dl_doc.pages.get(p) if getattr(dl_doc, "pages", None) else None
        size = (float(page_item.size.width), float(page_item.size.height)) if page_item and page_item.size else None
        geo[p] = _PageGeometry(size, nat)
        if geo[p].mode == "unknown":
            out.warnings.setdefault(p, []).append(W.make_warning(
                W.COORDINATE_SYSTEM_MISMATCH,
                f"Docling page size {size} does not map unambiguously onto the displayed page "
                f"({nat.width_pt:.1f}x{nat.height_pt:.1f} pt, rotation {nat.rotation}); boxes withheld",
                component="docling", page_num=p))

    skip_refs: set[str] = set()
    for item, _lvl in dl_doc.iterate_items(included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}):
        if isinstance(item, TableItem):
            for ref in [*(item.captions or []), *(item.footnotes or [])]:
                skip_refs.add(ref.cref)

    support_stats: dict[int, list[float]] = {}
    for item, _lvl in dl_doc.iterate_items(included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}):
        label = getattr(item.label, "value", str(item.label))
        if isinstance(item, TableItem):
            for t in _map_table(item, dl_doc, geo, version):
                if ocr_enabled:
                    for tp, tb in t.bbox_by_page.items():
                        cell_text = " ".join(c.text for c in t.cells)
                        sup = _native_support(cell_text, tb, natives[tp]) if tb else None
                        if (sup is None or sup < MIN_NATIVE_SUPPORT) and _ocr_plausible(tb, natives[tp]):
                            t.method = ExtractionMethod.DOCLING_OCR
                            out.ocr_pages.add(tp)
                            if tb:
                                out.ocr_boxes.setdefault(tp, []).append(tb)
                out.tables.setdefault(t.page_num, []).append(t)
            continue
        if label in _SKIP_LABELS or item.self_ref in skip_refs:
            continue
        text = getattr(item, "text", None)
        if not text or not text.strip():
            continue
        ctype = _LABEL_MAP.get(label, ContentType.TEXT)
        level = None
        if ctype is ContentType.HEADING:
            level = 1 if label == "title" else 1 + int(getattr(item, "level", 1) or 1)
        provs = list(item.prov or [])
        if not provs:
            continue
        for prov in provs:
            p = int(prov.page_no)
            if p not in natives:
                continue
            part = text
            if len(provs) > 1 and prov.charspan and len(prov.charspan) == 2:
                part = text[prov.charspan[0]:prov.charspan[1]] or text
            raw_box = geo[p].convert(prov.bbox)
            box, bw = normalize_bbox(raw_box, natives[p].width_pt, natives[p].height_pt, page_num=p,
                                     component="docling")
            warns = [bw] if bw else []
            support = _native_support(part, box, natives[p])
            method = ExtractionMethod.DOCLING
            if support is not None and p in usable_text_pages:
                support_stats.setdefault(p, []).append(support)
            if ocr_enabled and (support is None or support < MIN_NATIVE_SUPPORT) and _ocr_plausible(box, natives[p]):
                method = ExtractionMethod.DOCLING_OCR
                out.ocr_pages.add(p)
                if box:
                    out.ocr_boxes.setdefault(p, []).append(box)
            out.elements.setdefault(p, []).append(DraftElement(
                page_num=p, content_type=ctype, text=part.strip(), bbox=box, method=method,
                engine_version=version, heading_level=level, warnings=warns,
            ))

    # Empirical alignment check on pages with a usable native layer.
    for p, sup in support_stats.items():
        aligned = sum(1 for s in sup if s >= MIN_NATIVE_SUPPORT) / len(sup)
        if sup and aligned < MIN_PAGE_ALIGNMENT:
            out.warnings.setdefault(p, []).append(W.make_warning(
                W.COORDINATE_SYSTEM_MISMATCH,
                f"only {aligned:.0%} of Docling items align with native text under their boxes; "
                "boxes withheld for this page", component="docling", page_num=p, aligned_fraction=aligned))
            for el in out.elements.get(p, []):
                el.bbox = None
                if el.method is ExtractionMethod.DOCLING_OCR:
                    el.method = ExtractionMethod.DOCLING  # attribution relied on the boxes
            out.ocr_pages.discard(p)
            out.ocr_boxes.pop(p, None)
    return out


def _ocr_plausible(box: Optional[BBoxT], native: PageNative) -> bool:
    """OCR attribution needs a bitmap under the item, or a page with no text layer."""
    if not native.words:
        return True
    if box is None:
        return False
    return any(overlap_fraction(box, img) >= 0.5 for img in native.image_bboxes)


def _map_table(item, dl_doc, geo: dict[int, _PageGeometry], version: str) -> list[RawTable]:
    provs = list(item.prov or [])
    if not provs:
        return []
    pages = [int(p.page_no) for p in provs if int(p.page_no) in geo]
    if not pages:
        return []
    first = pages[0]
    data = item.data
    cells: list[RawCell] = []
    for c in data.table_cells:
        bbox = None
        if c.bbox is not None and len(pages) == 1:
            nat = geo[first].native
            bbox, _ = normalize_bbox(geo[first].convert(c.bbox), nat.width_pt, nat.height_pt)
        cells.append(RawCell(
            row=int(c.start_row_offset_idx), col=int(c.start_col_offset_idx), text=c.text or "", page_num=first,
            row_span=max(1, int(c.end_row_offset_idx - c.start_row_offset_idx)),
            col_span=max(1, int(c.end_col_offset_idx - c.start_col_offset_idx)),
            is_header=bool(c.column_header), bbox=bbox,
        ))
    bbox_by_page: dict[int, Optional[BBoxT]] = {}
    warns: list[ExtractionWarning] = []
    for prov in provs:
        p = int(prov.page_no)
        if p not in geo:
            continue
        nat = geo[p].native
        b, bw = normalize_bbox(geo[p].convert(prov.bbox), nat.width_pt, nat.height_pt, page_num=p,
                               component="docling")
        bbox_by_page[p] = b
        if bw:
            warns.append(bw)
    caption = item.caption_text(dl_doc) or None
    footnotes = []
    for ref in item.footnotes or []:
        try:
            t = getattr(ref.resolve(dl_doc), "text", None)
            if t:
                footnotes.append(t)
        except Exception:
            continue
    return [RawTable(
        page_num=first, n_rows=int(data.num_rows), n_cols=int(data.num_cols), cells=cells,
        method=ExtractionMethod.DOCLING, engine_version=version, bbox_by_page=bbox_by_page,
        caption=caption, footnotes=footnotes, warnings=warns,
    )]
