"""Engine-neutral table normalization (spec §4.4).

Input: ``RawTable`` from Docling (TableFormer, real spans) or PyMuPDF (grid only).
Output: ``NormalizedTable`` = contract ``TableData`` + Markdown + warnings.

Principles:
* raw cell text is preserved verbatim in ``rows`` / ``cells[].raw_text``;
* merged cells keep their anchor text at the anchor position; covered grid slots
  are ``None`` (not copies), and the span is recorded on the cell;
* flattened leaf headers join each header level that covers the column with
  " / " (a spanning header applies to every column it spans by definition);
* units are taken only from text that is present (header parentheses/brackets or
  the cell itself); a caption unit is reported but not pushed into columns;
* numbers are parsed deterministically (``numbers.parse_number``); uncertain
  values stay ``None`` with a warning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from trustqa.config import TablesConfig
from trustqa.ingestion import warnings as W
from trustqa.ingestion.numbers import NumberParse, parse_number, resolve_column_locale
from trustqa.ingestion.types import RawCell, RawTable
from trustqa.schemas.schema import ExtractionWarning, Severity, TableCell, TableData

_UNIT_TOKENS = (
    r"%|percent|usd|eur|gbp|inr|jpy|cny|chf|\$|€|£|¥|₹|"
    r"thousands?|millions?|billions?|crores?|lakhs?|mn|bn|m|k|"
    r"kg|g|t|tonnes?|mt|km|m2|m²|kwh|mwh|gwh|units?|hours?|hrs?|days?|years?|"
    r"(?:usd|eur|gbp|inr|\$|€|£|₹)\s*(?:thousands?|millions?|billions?|crores?|lakhs?|mn|bn|m|k)"
)
_UNIT_IN_BRACKETS = re.compile(r"[\(\[]\s*(?:in\s+)?(" + _UNIT_TOKENS + r")\s*[\)\]]", re.IGNORECASE)
_CAPTION_UNIT = re.compile(r"\b(?:in|all figures in|amounts in)\s+(" + _UNIT_TOKENS + r")\b", re.IGNORECASE)


@dataclass
class NormalizedTable:
    data: TableData
    markdown: str
    warnings_by_page: dict[int, list[ExtractionWarning]] = field(default_factory=dict)

    def add(self, page: int, w: ExtractionWarning) -> None:
        self.warnings_by_page.setdefault(page, []).append(w)


def _md_escape(s: Optional[str]) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def render_markdown(headers: list[str], rows: list[list[Optional[str]]], caption: Optional[str] = None) -> str:
    n = max([len(headers), *[len(r) for r in rows]] or [0])
    if n == 0:
        return ""
    head = headers if headers else [""] * n
    lines = []
    if caption:
        lines.append(f"Table: {_md_escape(caption)}")
    lines.append("| " + " | ".join(_md_escape(h) for h in head) + " |")
    lines.append("|" + "---|" * n)
    for r in rows:
        cells = [_md_escape(c) for c in r] + [""] * (n - len(r))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _header_row_count(raw: RawTable, anchors: dict[tuple[int, int], RawCell]) -> int:
    if raw.n_header_rows is not None:
        return raw.n_header_rows
    count = 0
    for r in range(raw.n_rows):
        row_cells = [c for c in anchors.values() if c.row == r]
        if row_cells and all(c.is_header for c in row_cells):
            count += 1
        else:
            break
    return count


def normalize_table(raw: RawTable, table_id: str, cfg: TablesConfig) -> NormalizedTable:
    first_page = raw.page_num
    warn: list[tuple[int, ExtractionWarning]] = [(w.page_num or first_page, w) for w in raw.warnings]

    def add(code, msg, sev=Severity.WARNING, page=first_page, **d):
        warn.append((page, W.make_warning(code, msg, sev, component="tables", page_num=page, **d)))

    n_rows, n_cols = raw.n_rows, raw.n_cols
    grid: list[list[Optional[RawCell]]] = [[None] * n_cols for _ in range(n_rows)]
    anchors: dict[tuple[int, int], RawCell] = {}
    dropped = []
    for c in sorted(raw.cells, key=lambda c: (c.row, c.col)):
        if c.row < 0 or c.col < 0 or c.row >= n_rows or c.col >= n_cols:
            dropped.append(c.text)
            continue
        rs = max(1, min(c.row_span, n_rows - c.row))
        cs = max(1, min(c.col_span, n_cols - c.col))
        if (rs, cs) != (c.row_span, c.col_span):
            add(W.MALFORMED_TABLE, f"cell ({c.row},{c.col}) span clipped to table bounds", page=c.page_num)
        if any(grid[r][k] is not None for r in range(c.row, c.row + rs) for k in range(c.col, c.col + cs)):
            dropped.append(c.text)
            continue
        c = RawCell(c.row, c.col, c.text, c.page_num, rs, cs, c.is_header, c.bbox)
        for r in range(c.row, c.row + rs):
            for k in range(c.col, c.col + cs):
                grid[r][k] = c
        anchors[(c.row, c.col)] = c
    if dropped:
        add(W.MALFORMED_TABLE, f"{len(dropped)} out-of-bounds/overlapping cell(s) could not be placed",
            dropped_text=dropped[:20])
    if n_rows == 0 or n_cols == 0 or not any((c.text or "").strip() for c in anchors.values()):
        add(W.MALFORMED_TABLE, "table has no rows, columns or text")
    holes = [(r, k) for r in range(n_rows) for k in range(n_cols) if grid[r][k] is None]
    if holes and n_rows and n_cols:
        add(W.IRREGULAR_ROW_LENGTH, f"{len(holes)} grid position(s) have no cell", Severity.INFO,
            positions=holes[:50])
    if any(c.row_span > 1 or c.col_span > 1 for c in anchors.values()):
        add(W.MERGED_CELLS, "table contains merged (spanning) cells; spans preserved", Severity.INFO,
            spans=[(c.row, c.col, c.row_span, c.col_span) for c in anchors.values()
                   if c.row_span > 1 or c.col_span > 1])

    n_hdr = _header_row_count(raw, anchors)
    if n_hdr == 0:
        add(W.NO_TABLE_HEADER, "no header row identified", Severity.INFO)
    if n_hdr > 1:
        add(W.MULTILEVEL_HEADER, f"{n_hdr} header rows flattened with ' / '", Severity.INFO)

    def text_at(r, k, anchor_only=True) -> Optional[str]:
        c = grid[r][k]
        if c is None or (anchor_only and (c.row, c.col) != (r, k)):
            return None
        return c.text

    header_rows = [[text_at(r, k) for k in range(n_cols)] for r in range(n_hdr)]
    body_rows = [[text_at(r, k) for k in range(n_cols)] for r in range(n_hdr, n_rows)]

    headers: list[str] = []
    for k in range(n_cols):
        parts: list[str] = []
        for r in range(n_hdr):
            c = grid[r][k]
            t = (c.text or "").strip() if c else ""
            if t and (not parts or parts[-1] != t):
                parts.append(t)
        headers.append(" / ".join(parts))
    if n_hdr and any(not h for h in headers):
        add(W.EMPTY_COLUMN_HEADER, f"columns without header text: {[k for k, h in enumerate(headers) if not h]}",
            Severity.INFO)

    # units: only explicit text
    column_units: list[Optional[str]] = []
    for h in headers:
        m = _UNIT_IN_BRACKETS.search(h)
        column_units.append(m.group(1) if m else None)
    if raw.caption:
        cm = _CAPTION_UNIT.search(raw.caption) or _UNIT_IN_BRACKETS.search(raw.caption)
        if cm:
            add(W.TABLE_LEVEL_UNIT_IN_CAPTION,
                f"caption states unit '{cm.group(1)}'; not applied to columns automatically", Severity.INFO,
                unit=cm.group(1))

    # numeric interpretation, column by column
    parses: dict[tuple[int, int], NumberParse] = {}
    for k in range(n_cols):
        col = [(r, text_at(r, k)) for r in range(n_hdr, n_rows)]
        first = {r: parse_number(t, None if cfg.number_locale == "auto" else cfg.number_locale) for r, t in col}
        loc = resolve_column_locale(list(first.values())) if cfg.number_locale == "auto" else None
        for r, t in col:
            p = first[r]
            if p.kind == "ambiguous" and loc:
                p = parse_number(t, loc)
            parses[(r, k)] = p
        non_empty = [p for p in first.values() if p.kind not in ("empty", "placeholder")]
        numeric = [p for p in non_empty if p.kind in ("number", "ambiguous", "suspect")]
        if non_empty and len(numeric) / len(non_empty) >= cfg.numeric_column_min_fraction:
            if column_units[k] is None and not any(parses[(r, k)].unit for r, _ in col):
                add(W.MISSING_UNIT, f"numeric column {k} ('{headers[k] if headers else ''}') has no explicit unit",
                    Severity.INFO, column=k)

    cells: list[TableCell] = []
    for (r, k), c in sorted(anchors.items()):
        cw: list[ExtractionWarning] = []
        p = parses.get((r, k))
        if p is not None:
            for code in p.codes:
                sev = Severity.WARNING if code in (W.OCR_SUSPECT_NUMBER, W.AMBIGUOUS_NUMBER_FORMAT) else Severity.INFO
                cw.append(W.make_warning(code, f"cell ({r},{k}) raw={c.text!r}", sev, component="tables",
                                         page_num=c.page_num, candidates=p.candidates or None))
        cells.append(TableCell(
            row=r, col=k, row_span=c.row_span, col_span=c.col_span, raw_text=c.text or "",
            is_header=r < n_hdr, parsed_value=p.value if p and p.kind == "number" else None,
            unit=p.unit if p else None, page_num=c.page_num, bbox=c.bbox, warnings=cw,
        ))
        for w in cw:
            if w.code in (W.OCR_SUSPECT_NUMBER, W.AMBIGUOUS_NUMBER_FORMAT):
                warn.append((c.page_num, w))

    data = TableData(
        table_id=table_id, n_rows=n_rows - n_hdr, n_cols=n_cols, header_rows=header_rows, headers=headers,
        rows=body_rows, cells=cells, column_units=column_units, caption=raw.caption, footnotes=raw.footnotes,
        page_nums=raw.page_nums, is_multipage=len(raw.page_nums) > 1,
    )
    out = NormalizedTable(data, render_markdown(headers, body_rows, raw.caption))
    for page, w in warn:
        out.add(page if page in raw.page_nums else first_page, w)
    return out


# ---------------------------------------------------------------------------
# Multipage merging
# ---------------------------------------------------------------------------
def _header_texts(raw: RawTable) -> list[tuple[str, ...]]:
    n_hdr = raw.n_header_rows if raw.n_header_rows is not None else len({c.row for c in raw.cells if c.is_header})
    rows = []
    for r in range(n_hdr):
        rows.append(tuple((c.text or "").strip() for c in sorted((c for c in raw.cells if c.row == r),
                                                                  key=lambda c: c.col)))
    return rows


def _is_continuation(prev: RawTable, nxt: RawTable, page_heights: dict[int, float], frac: float) -> tuple[bool, str]:
    if prev.n_cols != nxt.n_cols or nxt.page_num != prev.page_nums[-1] + 1:
        return False, ""
    ph, nh = _header_texts(prev), _header_texts(nxt)
    if ph and nh and ph == nh:
        return True, "repeated header"
    pb = prev.bbox_by_page.get(prev.page_nums[-1])
    nb = nxt.bbox_by_page.get(nxt.page_num)
    if pb is None or nb is None:
        return False, ""
    h_prev, h_next = page_heights.get(prev.page_nums[-1]), page_heights.get(nxt.page_num)
    if not h_prev or not h_next:
        return False, ""
    at_bottom = pb[3] >= h_prev * (1 - frac)
    at_top = nb[1] <= h_next * frac
    if at_bottom and at_top and not nh:
        return True, "table runs off the page bottom and continues headerless at the next page top"
    return False, ""


def merge_multipage(tables: list[RawTable], page_heights: dict[int, float], cfg: TablesConfig) -> list[RawTable]:
    """Merge a table continuing on the next page into one RawTable (conservative:
    same column count AND either an identical repeated header, or bottom-of-page ->
    top-of-next-page placement with no header on the continuation)."""
    if not cfg.merge_multipage:
        return tables
    ordered = sorted(tables, key=lambda t: (t.page_num, (t.bbox_by_page.get(t.page_num) or (0, 0, 0, 0))[1]))
    out: list[RawTable] = []
    for t in ordered:
        prev = out[-1] if out else None  # bottom-most table so far (ordered by page, then y)
        first_on_page = next(x for x in ordered if x.page_num == t.page_num) is t
        if prev is not None and first_on_page:
            ok, why = _is_continuation(prev, t, page_heights, cfg.continuation_edge_fraction)
            if ok:
                out[-1] = _append(prev, t, why)
                continue
        out.append(t)
    return out


def _append(prev: RawTable, nxt: RawTable, why: str) -> RawTable:
    n_hdr_prev = prev.n_header_rows if prev.n_header_rows is not None else len({c.row for c in prev.cells if c.is_header})
    nh = _header_texts(nxt)
    skip = len(nh) if nh and nh == _header_texts(prev) else 0
    offset = prev.n_rows - skip
    cells = list(prev.cells)
    for c in nxt.cells:
        if c.row < skip:
            continue
        cells.append(RawCell(c.row + offset, c.col, c.text, c.page_num, c.row_span, c.col_span, False, c.bbox))
    merged = RawTable(
        page_num=prev.page_num, n_rows=prev.n_rows + nxt.n_rows - skip, n_cols=prev.n_cols, cells=cells,
        method=prev.method, engine_version=prev.engine_version,
        bbox_by_page={**prev.bbox_by_page, **nxt.bbox_by_page}, n_header_rows=n_hdr_prev,
        caption=prev.caption or nxt.caption, footnotes=[*prev.footnotes, *nxt.footnotes],
        ocr_confidence=prev.ocr_confidence, warnings=[*prev.warnings, *nxt.warnings],
    )
    merged.warnings.append(W.make_warning(
        W.MULTIPAGE_TABLE_MERGED, f"continued on page {nxt.page_num} ({why})", Severity.INFO,
        component="tables", page_num=nxt.page_num, pages=merged.page_nums,
    ))
    if skip:
        merged.warnings.append(W.make_warning(
            W.REPEATED_HEADER_REMOVED, f"repeated header row(s) on page {nxt.page_num} not duplicated as data",
            Severity.INFO, component="tables", page_num=nxt.page_num, rows=skip,
        ))
    return merged
