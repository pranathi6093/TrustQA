"""Table normalization: merged cells, multi-level headers, units, OCR-corrupted
numbers, malformed grids, multipage tables."""

from __future__ import annotations

import pytest

from trustqa.config import TablesConfig
from trustqa.ids import make_table_id
from trustqa.ingestion.tables import merge_multipage, normalize_table, render_markdown
from trustqa.ingestion.types import RawCell, RawTable
from trustqa.schemas.schema import ExtractionMethod, TableData

CFG = TablesConfig()
TID = make_table_id("DOC_abc", 1, 0)


def raw(rows, header_rows=1, page=1, spans=(), caption=None, bbox=(72, 100, 540, 200)):
    """rows: list of lists of text (None = no cell, covered by a span)."""
    cells = []
    span_map = {(r, c): (rs, cs) for r, c, rs, cs in spans}
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            if t is None:
                continue
            rs, cs = span_map.get((r, c), (1, 1))
            cells.append(RawCell(r, c, t, page, rs, cs, is_header=r < header_rows))
    return RawTable(page_num=page, n_rows=len(rows), n_cols=max(len(r) for r in rows), cells=cells,
                    method=ExtractionMethod.DOCLING, bbox_by_page={page: bbox}, caption=caption)


def codes(norm):
    return {w.code for ws in norm.warnings_by_page.values() for w in ws}


def test_merged_cells_keep_anchor_and_span():
    t = raw([["Region", "Revenue", None], ["North", "50", "65"]], spans=[(0, 1, 1, 2)])
    n = normalize_table(t, TID, CFG)
    d = n.data
    assert d.header_rows == [["Region", "Revenue", None]]       # covered slot is None, not a copy
    assert d.headers == ["Region", "Revenue", "Revenue"]          # span applies to both columns
    anchor = next(c for c in d.cells if (c.row, c.col) == (0, 1))
    assert (anchor.row_span, anchor.col_span) == (1, 2)
    assert "MERGED_CELLS" in codes(n)
    TableData.model_validate(d.model_dump())                      # contract-valid


def test_multilevel_header_flattened():
    rows = [["Region", "Revenue (USD m)", None], [None, "2024", "2025"], ["North", "50", "65"]]
    t = raw(rows, header_rows=2, spans=[(0, 0, 2, 1), (0, 1, 1, 2)])
    n = normalize_table(t, TID, CFG)
    assert n.data.headers == ["Region", "Revenue (USD m) / 2024", "Revenue (USD m) / 2025"]
    assert len(n.data.header_rows) == 2 and n.data.n_rows == 1
    assert n.data.column_units == [None, "USD m", "USD m"]
    assert "MULTILEVEL_HEADER" in codes(n) and "MISSING_UNIT" not in codes(n)
    assert n.markdown.splitlines()[0] == "| Region | Revenue (USD m) / 2024 | Revenue (USD m) / 2025 |"


def test_missing_unit_flagged_not_inferred():
    n = normalize_table(raw([["Item", "Amount"], ["A", "10"], ["B", "20"]]), TID, CFG)
    assert n.data.column_units == [None, None]
    assert "MISSING_UNIT" in codes(n)


def test_caption_unit_reported_but_not_applied():
    t = raw([["Item", "Amount"], ["A", "10"]], caption="All figures in USD millions")
    n = normalize_table(t, TID, CFG)
    assert n.data.column_units == [None, None]
    assert {"TABLE_LEVEL_UNIT_IN_CAPTION", "MISSING_UNIT"} <= codes(n)


def test_cell_level_unit_counts_as_explicit():
    n = normalize_table(raw([["Item", "Share"], ["A", "12%"], ["B", "30%"]]), TID, CFG)
    assert "MISSING_UNIT" not in codes(n)
    assert [c.unit for c in n.data.cells if c.row > 0 and c.col == 1] == ["%", "%"]


def test_ocr_corrupted_number_preserved_with_warning():
    n = normalize_table(raw([["Item", "Count (units)"], ["A", "1O5"], ["B", "120"]]), TID, CFG)
    cell = next(c for c in n.data.cells if c.raw_text == "1O5")
    assert cell.parsed_value is None and [w.code for w in cell.warnings] == ["OCR_SUSPECT_NUMBER"]
    assert n.data.rows[0][1] == "1O5"                              # raw kept verbatim
    assert "OCR_SUSPECT_NUMBER" in codes(n)


def test_column_locale_resolves_ambiguous_cells():
    n = normalize_table(raw([["Item", "Value (USD)"], ["A", "1,234.5"], ["B", "1,234"]]), TID, CFG)
    vals = {c.raw_text: c.parsed_value for c in n.data.cells}
    assert vals["1,234"] == 1234.0 and vals["1,234.5"] == 1234.5


def test_unresolvable_ambiguity_stays_unparsed():
    n = normalize_table(raw([["Item", "Value (EUR)"], ["A", "1.234"], ["B", "2.500"]]), TID, CFG)
    assert all(c.parsed_value is None for c in n.data.cells if c.row > 0 and c.col == 1)
    assert "AMBIGUOUS_NUMBER_FORMAT" in codes(n)


def test_negative_blank_and_placeholder_cells():
    n = normalize_table(raw([["Item", "Delta (USD)"], ["A", "(65)"], ["B", ""], ["C", "-"]]), TID, CFG)
    vals = {c.raw_text: c.parsed_value for c in n.data.cells if c.row > 0 and c.col == 1}
    assert vals == {"(65)": -65.0, "": None, "-": None}


def test_irregular_and_out_of_bounds_cells_are_reported():
    t = raw([["A", "B", "C"], ["1", "2"]])
    t.cells.append(RawCell(5, 5, "orphan", 1))
    n = normalize_table(t, TID, CFG)
    assert {"IRREGULAR_ROW_LENGTH", "MALFORMED_TABLE"} <= codes(n)
    w = next(w for ws in n.warnings_by_page.values() for w in ws if w.code == "MALFORMED_TABLE")
    assert "orphan" in w.details["dropped_text"]


def test_empty_table_is_malformed_not_dropped():
    n = normalize_table(raw([["", ""], ["", ""]]), TID, CFG)
    assert "MALFORMED_TABLE" in codes(n)


def test_no_header():
    n = normalize_table(raw([["A", "1"], ["B", "2"]], header_rows=0), TID, CFG)
    assert n.data.headers == ["", ""] and n.data.n_rows == 2 and "NO_TABLE_HEADER" in codes(n)


def test_markdown_escapes_pipes():
    md = render_markdown(["a|b", "c"], [["x|y", None]])
    assert "a\\|b" in md and "x\\|y" in md


# ------------------------------------------------------------------- multipage
def _page_table(page, rows, header=True, top=600.0, bottom=760.0):
    t = raw(rows, header_rows=1 if header else 0, page=page, bbox=(72, top, 540, bottom))
    return t


HEIGHTS = {1: 792.0, 2: 792.0, 3: 792.0}


def test_multipage_merge_with_repeated_header():
    a = _page_table(1, [["Item", "Amount (EUR)"], ["L1", "101"], ["L2", "102"]])
    b = _page_table(2, [["Item", "Amount (EUR)"], ["L3", "103"]], top=40, bottom=120)
    merged = merge_multipage([a, b], HEIGHTS, CFG)
    assert len(merged) == 1
    n = normalize_table(merged[0], TID, CFG)
    assert n.data.page_nums == [1, 2] and n.data.is_multipage
    assert [r[0] for r in n.data.rows] == ["L1", "L2", "L3"]       # header not duplicated as data
    assert {"MULTIPAGE_TABLE_MERGED", "REPEATED_HEADER_REMOVED"} <= codes(n)
    assert {c.page_num for c in n.data.cells if c.raw_text == "L3"} == {2}


def test_multipage_merge_headerless_continuation_by_position():
    a = _page_table(1, [["Item", "Amount"], ["L1", "101"]], top=650, bottom=780)
    b = _page_table(2, [["L2", "102"]], header=False, top=36, bottom=80)
    merged = merge_multipage([a, b], HEIGHTS, CFG)
    assert len(merged) == 1 and merged[0].n_rows == 3


@pytest.mark.parametrize("b_kwargs", [
    dict(rows=[["L2", "102", "x"]], header=False, top=36, bottom=80),   # different column count
    dict(rows=[["L2", "102"]], header=False, top=400, bottom=480),      # not at top of next page
    dict(rows=[["Other", "Header"], ["x", "1"]], header=True, top=36, bottom=80),  # different header
])
def test_multipage_not_merged_without_evidence(b_kwargs):
    a = _page_table(1, [["Item", "Amount"], ["L1", "101"]], top=650, bottom=780)
    b = _page_table(2, **b_kwargs)
    assert len(merge_multipage([a, b], HEIGHTS, CFG)) == 2


def test_multipage_merge_can_be_disabled():
    a = _page_table(1, [["Item", "Amount"], ["L1", "101"]])
    b = _page_table(2, [["Item", "Amount"], ["L3", "103"]], top=40, bottom=120)
    assert len(merge_multipage([a, b], HEIGHTS, TablesConfig(merge_multipage=False))) == 2


def test_three_page_chain():
    a = _page_table(1, [["Item", "Amount"], ["L1", "1"]])
    b = _page_table(2, [["Item", "Amount"], ["L2", "2"]], top=40, bottom=780)
    c = _page_table(3, [["Item", "Amount"], ["L3", "3"]], top=40, bottom=120)
    merged = merge_multipage([a, b, c], HEIGHTS, CFG)
    assert len(merged) == 1 and merged[0].page_nums == [1, 2, 3]
