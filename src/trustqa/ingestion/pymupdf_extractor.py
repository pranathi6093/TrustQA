"""PyMuPDF extraction (spec §4.3: native text, page dimensions, metadata, coordinates).

Two roles:
1. ``read_page_native`` — signals for every page regardless of parser (text layer,
   words with boxes, image regions, invisible-text layer, rendered ink).
2. Basic-extraction baseline (``extract_blocks`` / ``extract_tables``): used for the
   "basic text extraction vs layout-aware parsing" ablation (spec §13) and as the
   explicit, warned fallback when Docling fails. It is NOT a competing layout parser:
   headings come from a documented font-size heuristic and tables from PyMuPDF's
   ruling-line detector, which cannot report merged-cell spans.

Verified API notes (PyMuPDF 2.1): ``Table.extract()`` corrupted cell text in tests
("1,234.5" -> "12345\\n, ."), so cell text is re-extracted from words inside each
cell rectangle. All coordinates are converted with ``page.rotation_matrix``.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Optional

from trustqa.ingestion import warnings as W
from trustqa.ingestion.coordinates import overlap_fraction, unrotated_to_displayed
from trustqa.ingestion.types import BBoxT, DraftElement, PageNative, RawCell, RawTable, Word
from trustqa.schemas.schema import ContentType, ExtractionMethod, Severity

INVISIBLE_RENDER_MODE = 3
HEADING_SIZE_RATIO = 1.15   # span size >= body * ratio -> heading candidate
HEADING_MAX_WORDS = 20


def pymupdf_version() -> str:
    import pymupdf

    return f"pymupdf {pymupdf.__version__}"


def _disp(page, bbox) -> BBoxT:
    return unrotated_to_displayed(tuple(bbox), page.rotation_matrix)


def read_page_native(page, page_num: int, ink_dpi: int = 36) -> PageNative:
    import numpy as np
    import pymupdf

    words = [Word(w[4], _disp(page, w[:4])) for w in page.get_text("words")]
    images = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & page.mediabox  # clip off-page parts
        if not r.is_empty:
            images.append(_disp(page, r))
    visible = invisible = 0
    for span in page.get_texttrace():
        n = sum(1 for c in span["chars"] if not chr(c[0]).isspace())
        if span.get("type") == INVISIBLE_RENDER_MODE:
            invisible += n
        else:
            visible += n
    ink: Optional[float] = None
    try:
        pix = page.get_pixmap(dpi=ink_dpi, colorspace=pymupdf.csGRAY, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8)
        ink = float((arr < 200).mean()) if arr.size else 0.0
    except Exception:  # rendering problems are reported via ink=None, not hidden
        ink = None
    rect = page.rect
    return PageNative(
        page_num=page_num, width_pt=float(rect.width), height_pt=float(rect.height),
        rotation=int(page.rotation) % 360, text=page.get_text("text"), words=words,
        image_bboxes=images, invisible_char_count=invisible, visible_char_count=visible, ink_ratio=ink,
    )


# ---------------------------------------------------------------------------
# Baseline blocks
# ---------------------------------------------------------------------------
@dataclass
class _Block:
    page_num: int
    text: str
    bbox: BBoxT
    max_size: float
    bold: bool
    n_words: int
    n_lines: int
    char_sizes: list[tuple[float, int]]


def _page_blocks(page, page_num: int, exclude: list[BBoxT]) -> list[_Block]:
    out: list[_Block] = []
    d = page.get_text("dict", sort=True)
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        lines, sizes, bold = [], [], False
        for line in b.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            lines.append("".join(s["text"] for s in line["spans"]).strip())
            for s in spans:
                sizes.append((round(float(s["size"]), 1), len(s["text"].strip())))
                bold = bold or bool(s.get("flags", 0) & 16)
        text = " ".join(" ".join(lines).split())
        if not text:
            continue
        bbox = _disp(page, b["bbox"])
        if any(overlap_fraction(bbox, t) >= 0.5 for t in exclude):
            continue  # table text is represented by the TableRecord, not duplicated as prose
        out.append(_Block(page_num, text, bbox, max(s for s, _ in sizes), bold, len(text.split()),
                          len(lines), sizes))
    return out


def extract_blocks(doc, page_nums: list[int], table_bboxes: dict[int, list[BBoxT]]) -> dict[int, list[DraftElement]]:
    """Baseline layout: text blocks in PyMuPDF reading order; headings by font size.

    Heading rule (documented heuristic): body size = character-weighted median span
    size over the processed pages; a block is a heading if its largest span is
    >= 1.15x body size, it has <= 20 words and <= 3 lines. Levels rank distinct
    heading sizes (largest = 1)."""
    blocks = {p: _page_blocks(doc[p - 1], p, table_bboxes.get(p, [])) for p in page_nums}
    weighted = [s for bl in blocks.values() for b in bl for s, n in b.char_sizes for _ in range(max(1, n))]
    body = statistics.median(weighted) if weighted else 0.0
    head_sizes = sorted({b.max_size for bl in blocks.values() for b in bl
                         if body and b.max_size >= body * HEADING_SIZE_RATIO}, reverse=True)
    level_of = {s: i + 1 for i, s in enumerate(head_sizes)}
    version = pymupdf_version()
    out: dict[int, list[DraftElement]] = {}
    for p, bl in blocks.items():
        items = []
        for b in bl:
            is_heading = b.max_size in level_of and b.n_words <= HEADING_MAX_WORDS and b.n_lines <= 3
            items.append(DraftElement(
                page_num=p,
                content_type=ContentType.HEADING if is_heading else ContentType.PARAGRAPH,
                text=b.text, bbox=b.bbox, method=ExtractionMethod.PYMUPDF_NATIVE, engine_version=version,
                heading_level=level_of[b.max_size] if is_heading else None,
            ))
        out[p] = items
    return out


# ---------------------------------------------------------------------------
# Baseline tables
# ---------------------------------------------------------------------------
def _cell_text(words_unrot: list[tuple], rect) -> str:
    import pymupdf

    r = pymupdf.Rect(rect)
    inside = []
    for w in words_unrot:
        wr = pymupdf.Rect(w[:4])
        a = wr.get_area()
        if a > 0 and (wr & r).get_area() >= 0.5 * a:
            inside.append(w)
    inside.sort(key=lambda w: (w[5], w[6], w[7]))  # block, line, word order from MuPDF
    return " ".join(w[4] for w in inside)


def extract_tables(page, page_num: int) -> list[RawTable]:
    words = page.get_text("words")
    version = pymupdf_version()
    tables: list[RawTable] = []
    for tb in page.find_tables(strategy="lines").tables:
        cells: list[RawCell] = []
        header_external = bool(tb.header.external)
        row_offset = 1 if header_external else 0
        if header_external:
            for c, name in enumerate(tb.header.names):
                cells.append(RawCell(0, c, name or "", page_num, is_header=True, bbox=None))
        for r, row in enumerate(tb.rows):
            for c, rect in enumerate(row.cells):
                if rect is None:
                    continue  # position covered by another cell; spans are not reported by PyMuPDF
                is_header = (r == 0 and not header_external and any(tb.header.names))
                cells.append(RawCell(r + row_offset, c, _cell_text(words, rect), page_num,
                                     is_header=is_header, bbox=_disp(page, rect)))
        n_rows = tb.row_count + row_offset
        raw = RawTable(
            page_num=page_num, n_rows=n_rows, n_cols=tb.col_count, cells=cells,
            method=ExtractionMethod.PYMUPDF_NATIVE, engine_version=version,
            bbox_by_page={page_num: _disp(page, tb.bbox)},
        )
        _flag_possible_merges(raw)
        tables.append(raw)
    return tables


def _flag_possible_merges(raw: RawTable) -> None:
    """PyMuPDF reports every grid slot as its own cell. An empty slot right of (or
    below) a filled header cell often means a merged header. We flag it; we never
    invent a span."""
    grid = {(c.row, c.col): c for c in raw.cells}
    header_rows = sorted({c.row for c in raw.cells if c.is_header})
    if not header_rows:
        # leading rows with an empty stub cell above a non-empty one are a common
        # two-level header pattern; flag only.
        header_rows = [0]
    suspects = []
    for r in header_rows:
        for c in range(1, raw.n_cols):
            left, cur = grid.get((r, c - 1)), grid.get((r, c))
            if left and cur and left.text.strip() and not cur.text.strip():
                suspects.append((r, c))
    if suspects:
        raw.warnings.append(W.make_warning(
            W.POSSIBLE_MERGED_CELL,
            f"empty header slots next to filled headers at {suspects}; PyMuPDF cannot report spans, "
            "so no span was inferred",
            Severity.INFO, component="pymupdf", page_num=raw.page_num, positions=suspects,
        ))
