"""Chunking behaviour on controlled synthetic extraction records."""

from __future__ import annotations

import re

import pytest

import chunk_builders as CB
from trustqa.chunking.chunker import SEP
from trustqa.chunking.pipeline import create_chunks
from trustqa.chunking.tokenization import ApproxTokenCounter
from trustqa.chunking.traceability import TraceabilityError, verify_chunks
from trustqa.config import load_config
from trustqa.schemas.schema import ChunkLevel, ContentType, ExtractionMethod, Severity

CFG = load_config(env={})
CC = CFG.chunking
COUNTER = ApproxTokenCounter(CC.tokenizer_id)


def chunk(builder, cfg=CFG):
    return create_chunks(*builder.build(), cfg, COUNTER)


def parents(r):
    return r.parents


def kids(r, parent):
    ids = parent.relationships.child_chunk_ids
    return [c for c in r.chunks if c.chunk_id in ids]


# ------------------------------------------------------------------ long paragraphs
def test_long_paragraph_split_into_bounded_parents_and_children():
    b = CB.DocBuilder()
    b.heading("Methods")
    long_text = CB.words(120)                                   # ~2700 estimated tokens
    b.element(long_text)
    r = chunk(b)
    assert COUNTER.count(long_text) > 3 * CC.max_chunk_tokens
    ps = parents(r)
    assert len(ps) >= 4
    assert all(p.token_count <= CC.max_chunk_tokens for p in ps)
    assert all(c.token_count <= CC.child_max_tokens for c in r.children)
    # consecutive windows of the same paragraph overlap by <= overlap_tokens
    texts = [p.content.text_representation for p in ps]
    for a, b_ in zip(texts[1:], texts[2:]):
        first_sentence = re.split(r"(?<=\.) ", b_)[0]
        assert first_sentence in a                               # overlap present
    for p in ps:                                                 # heading carried into first parent only
        assert p.relationships.section_path == ["Methods"]
    assert ps[0].content.text_representation.startswith("Methods" + SEP)


def test_paragraphs_are_never_cut_when_they_fit():
    b = CB.DocBuilder()
    for i in range(12):
        b.element(CB.words(4, f"p{i}-"))                         # ~90 tokens each
    r = chunk(b)
    for c in r.chunks:
        for p in c.provenance:                                   # every span is a whole element
            src = next(e for e in b.elements if e.element_id == p.source_element_id)
            assert c.content.text_representation[p.char_start:p.char_end] == src.content.text_representation


# ------------------------------------------------------------------ short sections / headings
def test_short_sections_are_not_merged_across_boundaries():
    b = CB.DocBuilder()
    b.heading("Scope")
    b.element("TrustQA covers annual reports.")
    b.heading("Limits")
    b.element("Scanned tables need Docling.")
    r = chunk(b)
    ps = parents(r)
    assert [p.relationships.section_path for p in ps] == [["Scope"], ["Limits"]]
    assert all(p.token_count < CC.min_chunk_tokens for p in ps)   # below target, boundaries win
    assert ps[0].content.text_representation == "Scope\n\nTrustQA covers annual reports."


def test_heading_only_section_carried_into_descendant():
    b = CB.DocBuilder()
    b.heading("2 Results", level=1)
    b.heading("2.1 Revenue", level=2)
    b.element("Revenue rose.")
    r = chunk(b)
    (p,) = parents(r)
    assert p.content.text_representation == "2 Results\n\n2.1 Revenue\n\nRevenue rose."
    assert p.relationships.section_path == ["2 Results", "2.1 Revenue"]


def test_heading_followed_by_table_is_not_a_lone_chunk():
    b = CB.DocBuilder()
    b.heading("Regional Results")
    b.table([["Region", "Revenue (USD m)"]], [["North", "50"]])
    b.element("The committee reviewed the figures.")
    r = chunk(b)
    texts = [p.content.text_representation for p in parents(r)]
    assert "Regional Results" not in texts
    assert texts[-1] == "Regional Results\n\nThe committee reviewed the figures."
    tab = next(p for p in parents(r) if p.content.type is ContentType.TABLE)
    assert tab.relationships.section_path == ["Regional Results"]


def test_trailing_heading_without_text_stays_its_own_chunk():
    b = CB.DocBuilder()
    b.element("Intro text.")
    b.heading("Appendix")
    r = chunk(b)
    assert [p.content.text_representation for p in parents(r)] == ["Intro text.", "Appendix"]


def test_missing_headings():
    b = CB.DocBuilder(n_pages=2)
    for p in (1, 2):
        for i in range(6):
            b.element(CB.words(5, f"x{p}{i}"), page=p)
    r = chunk(b)
    assert r.chunks
    assert all(c.relationships.section_path == [] and c.relationships.parent_section is None for c in r.chunks)
    assert all(p.token_count <= CC.max_chunk_tokens for p in parents(r))
    assert {pg for c in r.chunks for pg in c.page_nums} == {1, 2}
    multi = [p for p in parents(r) if len(p.page_nums) > 1]
    assert multi and all(len({pr.page_num for pr in m.provenance}) == 2 for m in multi)   # cross-page text chunk


# ------------------------------------------------------------------ tables
def _big_table(b, n=200, caption="Expenditure (all figures in EUR thousands)", spans=()):
    body = [[f"Line item {i:03d}", f"{1000 + i:,}", f"Region {i % 7}", "1O5" if i == 77 else str(i)]
            for i in range(n)]
    return b.table([["Item", "Amount (EUR)", "Region", "Count"]], body, caption=caption, spans=spans)


def test_large_table_split_into_row_groups_with_context():
    b = CB.DocBuilder()
    b.heading("Schedule")
    t = _big_table(b)
    r = chunk(b)
    tp = next(p for p in parents(r) if p.content.type is ContentType.TABLE)
    assert tp.content.structured_data == t.content.structured_data          # parent = whole table, unsplit
    assert tp.relationships.table_row_range is None
    children = kids(r, tp)
    assert len(children) > 3
    ranges = [c.relationships.table_row_range for c in children]
    assert ranges[0][0] == 0 and ranges[-1][1] == 200
    assert all(a[1] == b_[0] for a, b_ in zip(ranges, ranges[1:]))        # contiguous, no gaps/overlaps
    for c in children:
        d = c.content.structured_data
        s, e = c.relationships.table_row_range
        assert c.token_count <= CC.child_max_tokens
        assert d.headers == ["Item", "Amount (EUR)", "Region", "Count"]      # header + unit in every child
        assert d.column_units == [None, "EUR", None, None]
        assert d.caption.startswith("Expenditure")                          # caption (table-level unit) kept
        assert d.rows == t.content.structured_data.rows[s:e]                # row context exact
        assert c.content.text_representation.startswith(f"[{t.table_id} rows {s + 1}-{e} of 200]")
        assert "| Item | Amount (EUR) | Region | Count |" in c.content.text_representation
        assert c.relationships.table_ids == [t.table_id] and c.relationships.section_path == ["Schedule"]
    suspect = next(c for c in children if c.relationships.table_row_range[0] <= 77 < c.relationships.table_row_range[1])
    cell = next(x for x in suspect.content.structured_data.cells if x.raw_text == "1O5")
    assert cell.parsed_value is None and cell.warnings[0].code == "OCR_SUSPECT_NUMBER"


def test_vertical_row_span_is_never_split():
    b = CB.DocBuilder()
    t = _big_table(b, spans=[(41, 2, 6, 1)])        # body rows 40..45 share one "Region" cell (grid row 41)
    r = chunk(b)
    for c in r.children:
        rr = c.relationships.table_row_range
        if rr:
            assert not (40 < rr[0] < 46), rr        # no boundary inside the span


def test_table_that_fits_has_single_identical_child():
    b = CB.DocBuilder()
    b.table([["Region", "Revenue (USD m)"]], [["North", "50"], ["South", "(65)"]])
    r = chunk(b)
    tp = parents(r)[0]
    (c,) = kids(r, tp)
    assert c.content == tp.content and c.relationships.table_row_range is None


def test_oversized_single_row_is_flagged_not_cut():
    b = CB.DocBuilder()
    b.table([["Item", "Description"]], [["A", CB.words(30)], ["B", "short"]])
    r = chunk(b)
    over = [c for c in r.children if c.token_count > CC.child_max_tokens]
    assert over and all(c.relationships.table_row_range is not None for c in over)
    assert all(any(w.code == "CHUNK_EXCEEDS_MODEL_INPUT" for p in c.provenance for w in p.extraction_warnings)
               for c in over)


def test_multipage_table_provenance():
    b = CB.DocBuilder(n_pages=3)
    body = [[f"Line {i}", str(100 + i)] for i in range(150)]
    pages = [1] * 40 + [2] * 60 + [3] * 50
    t = b.table([["Item", "Amount (EUR)"]], body, pages_rows=pages)
    r = chunk(b)
    tp = next(p for p in parents(r) if p.content.type is ContentType.TABLE)
    assert [p.page_num for p in tp.provenance] == [1, 2, 3] and tp.chunk_id.endswith("_C0")
    for c in kids(r, tp):
        s, e = c.relationships.table_row_range
        expected = sorted(set(pages[s:e]))
        assert c.page_nums == expected and c.content.structured_data.page_nums == expected
        assert c.chunk_id.startswith(f"{CB.DOC_ID}_P{expected[0]}_C")


# ------------------------------------------------------------------ empty extraction
def test_empty_extraction_produces_no_chunks_with_warning():
    r = chunk(CB.DocBuilder())
    assert r.chunks == [] and [w.code for w in r.warnings][0] == "NO_CHUNKABLE_CONTENT"


def test_only_furniture_produces_no_chunks():
    b = CB.DocBuilder()
    b.element("Running header", ctype=ContentType.PAGE_HEADER)
    r = chunk(b)
    assert r.chunks == [] and r.exclusions[0].reason == "furniture"


# ------------------------------------------------------------------ quality propagation / provenance
def test_quality_warnings_propagate_unchanged():
    b = CB.DocBuilder(doc_warnings=[CB.warning("PARSER_FALLBACK", None)])
    b.page_warnings[1] = [CB.warning("LOW_OCR_CONFIDENCE", 1), CB.warning("BLANK_PAGE", 1, Severity.INFO)]
    e = b.element("Scanned text 1O5.", method=ExtractionMethod.TESSERACT_OCR, ocr_conf=0.41,
                  warnings=[CB.warning("OCR_SUSPECT_NUMBER", 1)])
    r = chunk(b)
    for c in r.chunks:
        (p,) = c.provenance
        codes = [w.code for w in p.extraction_warnings]
        assert codes == ["OCR_SUSPECT_NUMBER", "LOW_OCR_CONFIDENCE", "PARSER_FALLBACK"]   # info not propagated
        assert p.extraction_method is ExtractionMethod.TESSERACT_OCR and p.ocr_confidence == 0.41
        assert p.source_element_id == e.element_id and p.bbox == e.provenance.bbox


def test_every_chunk_is_fully_attributed():
    b = CB.DocBuilder(n_pages=2)
    b.heading("Report")
    b.element(CB.words(20))
    b.table([["A", "B (%)"]], [["x", "1"]], page=2)
    r = chunk(b)
    for c in r.chunks:
        assert c.document.doc_id == CB.DOC_ID and c.document.file_hash == CB.FILE_HASH
        assert c.page_nums and all(p.page_num >= 1 for p in c.provenance)
        assert c.relationships.section_path == ["Report"]
        assert c.relationships.source_element_ids or c.relationships.table_ids
        assert c.tokenizer_id == COUNTER.tokenizer_id and c.token_count == COUNTER.count(c.content.text_representation)


# ------------------------------------------------------------------ IDs and relationships
def test_ids_are_stable_ordered_and_linked():
    def make():
        b = CB.DocBuilder(n_pages=2)
        b.heading("A")
        b.element(CB.words(60))
        b.table([["k", "v"]], [["a", "1"]], page=2)
        return b
    r1, r2 = chunk(make()), chunk(make())
    assert [c.model_dump() for c in r1.chunks] == [c.model_dump() for c in r2.chunks]   # deterministic
    ords = [int(c.chunk_id.rsplit("_C", 1)[1]) for c in r1.chunks]
    assert ords == list(range(len(ords)))
    for p in r1.parents:
        for cid in p.relationships.child_chunk_ids:
            child = next(c for c in r1.chunks if c.chunk_id == cid)
            assert child.relationships.parent_chunk_id == p.chunk_id and child.chunk_level is ChunkLevel.CHILD
    kids_ = r1.children
    for i, c in enumerate(kids_):
        expect = [k.chunk_id for k in (kids_[i - 1] if i else None, kids_[i + 1] if i + 1 < len(kids_) else None) if k]
        assert c.relationships.related_chunks == expect


# ------------------------------------------------------------------ verifier catches tampering
def _verify(r, b, chunks):
    doc, pages, els, tabs = b.build()
    return verify_chunks(chunks, doc, pages, els, tabs, set(), CC.child_max_tokens)


def test_verifier_detects_altered_text():
    b = CB.DocBuilder()
    b.element("Revenue was 65 in 2025.")
    r = chunk(b)
    bad = r.chunks[0].model_copy(update={"content": r.chunks[0].content.model_copy(
        update={"text_representation": "Revenue was 56 in 2025."})})
    assert any("not verbatim" in p for p in _verify(r, b, [bad, *r.chunks[1:]]))


def test_verifier_detects_dropped_content_and_broken_links():
    b = CB.DocBuilder()
    b.element("First.")
    b.heading("H")
    b.element("Second.")
    r = chunk(b)
    probs = _verify(r, b, r.chunks[2:])
    assert any("not covered" in p for p in probs)


def test_verifier_detects_altered_table_rows():
    b = CB.DocBuilder()
    _big_table(b)
    r = chunk(b)
    c = next(x for x in r.children if x.relationships.table_row_range)
    d = c.content.structured_data
    rows = [list(row) for row in d.rows]
    rows[0][1] = "9,999"
    bad_d = d.model_copy(update={"rows": rows})
    bad = c.model_copy(update={"content": c.content.model_copy(update={"structured_data": bad_d})})
    probs = _verify(r, b, [bad if x is c else x for x in r.chunks])
    assert any("rows differ" in p for p in probs)


def test_create_chunks_raises_on_untraceable_output(monkeypatch):
    import trustqa.chunking.pipeline as P

    monkeypatch.setattr(P, "verify_chunks", lambda *a, **k: ["synthetic problem"])
    b = CB.DocBuilder()
    b.element("x")
    with pytest.raises(TraceabilityError):
        chunk(b)
