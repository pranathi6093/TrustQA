"""Docling adapter against the INSTALLED docling / docling-core APIs.

Model-free: documents are built with docling-core. The real model conversion test
runs only where Tesseract is installed and the Hugging Face Hub is reachable and not
disabled via HF_HUB_OFFLINE (skipped in the sandbox)."""

from __future__ import annotations

import os

import pytest

import docling_builders as DB
from conftest import make_test_config, requires_tesseract
from trustqa.config import load_config
from trustqa.environment import check_hf_reachable
from trustqa.ingestion.docling_parser import build_pipeline_options, map_docling_document
from trustqa.ingestion.types import PageNative, Word
from trustqa.schemas.schema import ContentType, ExtractionMethod

VERSION = "docling test"
HF_OFFLINE = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def native(words=(), images=(), w=612.0, h=792.0, rotation=0, page=1):
    words = [Word(t, b) for t, b in words]
    return PageNative(page, w, h, rotation, " ".join(x.text for x in words), words, list(images), 0,
                      sum(len(x.text) for x in words), 0.05)


BASIC_WORDS = [
    ("Annual", (72, 52, 140, 76)), ("Report", (145, 52, 200, 76)), ("2025", (205, 52, 248, 76)),
    ("Institute", (400, 21, 460, 31)), ("Confidential", (462, 21, 538, 31)),
    ("Financial", (72, 94, 150, 108)), ("Performance", (152, 94, 290, 108)),
    ("TrustQA", (72, 121, 120, 134)), ("verifies", (122, 121, 170, 134)), ("every", (172, 121, 200, 134)),
    ("answer", (202, 121, 240, 134)), ("against", (242, 121, 280, 134)), ("its", (282, 121, 300, 134)),
    ("sources.", (302, 121, 350, 134)),
    ("Research", (90, 141, 150, 151)), ("spending", (152, 141, 210, 151)), ("rose", (212, 141, 240, 151)),
    ("sharply", (242, 141, 290, 151)),
]


def test_pipeline_options_pin_tesseract_and_timeout():
    from docling.datamodel.pipeline_options import OcrAutoOptions, TesseractCliOcrOptions, TesseractOcrOptions

    cfg = load_config(env={})
    opts = build_pipeline_options(cfg.ingestion, cfg.ocr, cfg.limits, cfg.models)
    assert isinstance(opts.ocr_options, TesseractCliOcrOptions) and not isinstance(opts.ocr_options, OcrAutoOptions)
    assert opts.ocr_options.lang == ["eng"] and opts.do_ocr and opts.do_table_structure
    assert opts.document_timeout == float(cfg.limits.parse_timeout_s)
    cfg2 = load_config(env={}, overrides={"ingestion": {"docling": {"ocr_engine": "tesseract", "do_ocr": False}},
                                          "ocr": {"languages": "eng+deu"}})
    opts2 = build_pipeline_options(cfg2.ingestion, cfg2.ocr, cfg2.limits, cfg2.models)
    assert isinstance(opts2.ocr_options, TesseractOcrOptions) and opts2.ocr_options.lang == ["eng", "deu"]
    assert opts2.do_ocr is False


def test_maps_layout_roles_coordinates_and_furniture():
    d = DB.add_basic_content(DB.report_document())
    m = map_docling_document(d, {1: native(BASIC_WORDS)}, VERSION, ocr_enabled=True, usable_text_pages={1})
    els = m.elements[1]
    assert [(e.content_type, e.heading_level) for e in els] == [
        (ContentType.HEADING, 1), (ContentType.PAGE_HEADER, None), (ContentType.HEADING, 2),
        (ContentType.PARAGRAPH, None), (ContentType.LIST_ITEM, None)]
    assert els[0].bbox == pytest.approx((72, 50, 250, 78))          # bottom-left -> top-left points
    assert all(e.method is ExtractionMethod.DOCLING for e in els)    # supported by native text
    assert m.ocr_pages == set() and 1 not in m.warnings


def test_table_spans_headers_and_caption_not_duplicated():
    d = DB.report_document()
    DB.add_spanning_table(d)
    m = map_docling_document(d, {1: native([("Region", (80, 305, 120, 315))])}, VERSION, False, {1})
    assert not any(e.content_type is ContentType.CAPTION for e in m.elements.get(1, []))
    (t,) = m.tables[1]
    assert (t.n_rows, t.n_cols) == (3, 3) and t.caption == "Table 1: Revenue (all figures in USD millions)"
    spans = {(c.row, c.col): (c.row_span, c.col_span, c.is_header) for c in t.cells}
    assert spans[(0, 0)] == (2, 1, True) and spans[(0, 1)] == (1, 2, True) and spans[(2, 2)] == (1, 1, False)
    assert t.bbox_by_page[1] == pytest.approx((72, 300, 400, 390))


def test_scanned_page_items_attributed_to_docling_ocr():
    d = DB.add_basic_content(DB.report_document())
    DB.add_spanning_table(d)
    m = map_docling_document(d, {1: native([], images=[(0, 0, 612, 792)])}, VERSION, ocr_enabled=True,
                             usable_text_pages=set())
    assert all(e.method is ExtractionMethod.DOCLING_OCR for e in m.elements[1])
    assert m.tables[1][0].method is ExtractionMethod.DOCLING_OCR
    assert m.ocr_pages == {1} and m.ocr_boxes[1]


def test_ocr_attribution_requires_ocr_enabled():
    d = DB.add_basic_content(DB.report_document())
    m = map_docling_document(d, {1: native([], images=[(0, 0, 612, 792)])}, VERSION, ocr_enabled=False,
                             usable_text_pages=set())
    assert all(e.method is ExtractionMethod.DOCLING for e in m.elements[1]) and not m.ocr_pages


def test_misaligned_boxes_are_withheld():
    shifted = [(t, (b[0], b[1] + 400, b[2], b[3] + 400)) for t, b in BASIC_WORDS]
    d = DB.add_basic_content(DB.report_document())
    m = map_docling_document(d, {1: native(shifted)}, VERSION, ocr_enabled=True, usable_text_pages={1})
    assert [w.code for w in m.warnings[1]] == ["COORDINATE_SYSTEM_MISMATCH"]
    assert all(e.bbox is None for e in m.elements[1])
    assert all(e.method is ExtractionMethod.DOCLING for e in m.elements[1])


def test_rotated_page_reported_unrotated_is_rotated_into_display_space():
    from trustqa.ingestion.coordinates import rotate_unrotated_bbox

    d = DB.report_document(width=612, height=792)          # Docling reports the unrotated size
    d.add_text(__import__("docling_core.types.doc", fromlist=["DocItemLabel"]).DocItemLabel.TEXT, "Rotated",
               prov=DB.prov(1, DB.bl(72, 50, 200, 70)))
    nat = native([], w=792, h=612, rotation=90)             # displayed page is landscape
    m = map_docling_document(d, {1: nat}, VERSION, ocr_enabled=False, usable_text_pages=set())
    assert m.elements[1][0].bbox == pytest.approx(rotate_unrotated_bbox((72, 50, 200, 70), 90, 612, 792))


def test_unmappable_page_size_withholds_boxes():
    d = DB.add_basic_content(DB.report_document(width=500, height=500))
    m = map_docling_document(d, {1: native(BASIC_WORDS)}, VERSION, ocr_enabled=True, usable_text_pages={1})
    assert "COORDINATE_SYSTEM_MISMATCH" in [w.code for w in m.warnings[1]]
    assert all(e.bbox is None for e in m.elements[1])


REAL_DOCLING_MARKS = [
    pytest.mark.requires_models,
    pytest.mark.slow,
    requires_tesseract,  # Docling OCR is pinned to Tesseract (D-06) and checks for it at start-up
    pytest.mark.skipif(HF_OFFLINE, reason="HF_HUB_OFFLINE is set: Docling layout/table models cannot be fetched"),
    # not HF_OFFLINE first: offline runs make no network request
    pytest.mark.skipif(not HF_OFFLINE and not check_hf_reachable(),
                       reason="Docling layout/table models need the Hugging Face Hub"),
]


def real_docling(fn):
    """Apply the shared skip conditions for tests that run the real Docling models."""
    for mark in reversed(REAL_DOCLING_MARKS):
        fn = mark(fn)
    return fn


@real_docling
def test_real_docling_conversion(tmp_path):
    import pdf_factory as PF
    from trustqa.ingestion.docling_parser import DoclingParser

    cfg = load_config(env={})
    parser = DoclingParser(cfg.ingestion, cfg.ocr, cfg.limits, cfg.models)
    parse = parser.convert(PF.table_heavy(tmp_path / "t.pdf"))
    assert parse.status in ("success", "partial_success")
    assert parse.document.tables, "TableFormer should find the drawn table"


@real_docling
def test_real_docling_table_header_never_silently_lost(tmp_path):
    """PROJECT_STATE §9 item 11: real TableFormer may flag no header cells on table_heavy.
    Either the header row and its unit are recovered, or both losses are reported as warnings."""
    import pdf_factory as PF
    from trustqa.ingestion.pipeline import IngestionPipeline

    # no fallback: a PyMuPDF fallback would recover the header and mask Docling's behaviour
    cfg = make_test_config(tmp_path / "data", parser="docling", fallback_to_pymupdf=False)
    r = IngestionPipeline(cfg).process_pdf(PF.table_heavy(tmp_path / "t.pdf"))
    assert r.parser_used == "docling"
    assert len(r.tables) == 1, "TableFormer should find the drawn table"
    data = r.tables[0].content.structured_data
    codes = {w.code for p in r.tables[0].provenance for w in p.extraction_warnings}
    recovered = data.headers == ["Region", "Revenue (USD m)", "Staff"] and "USD m" in data.column_units
    assert recovered or {"NO_TABLE_HEADER", "MISSING_UNIT"} <= codes, (data.headers, data.column_units, codes)
