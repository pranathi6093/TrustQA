"""PyMuPDF native reading and the basic-extraction baseline."""

from __future__ import annotations

import pymupdf

import pdf_factory as PF
from trustqa.ingestion.pymupdf_extractor import extract_blocks, extract_tables, read_page_native
from trustqa.schemas.schema import ContentType, ExtractionMethod


def test_native_digital_page(tmp_path):
    doc = pymupdf.open(PF.digital(tmp_path / "d.pdf"))
    n = read_page_native(doc[0], 1)
    assert (n.width_pt, n.height_pt, n.rotation) == (612.0, 792.0, 0)
    assert "TrustQA verifies" in n.text and n.words and not n.image_bboxes
    assert n.visible_char_count > 0 and n.invisible_char_count == 0 and n.ink_ratio > 0


def test_native_scanned_page_has_image_and_no_text(tmp_path):
    n = read_page_native(pymupdf.open(PF.scanned(tmp_path / "s.pdf"))[0], 1)
    assert n.text.strip() == "" and len(n.image_bboxes) == 1
    assert n.image_bboxes[0] == (0.0, 0.0, 612.0, 792.0)


def test_invisible_layer_detected(tmp_path):
    n = read_page_native(pymupdf.open(PF.embedded_ocr_scan(tmp_path / "e.pdf"))[0], 1)
    assert n.invisible_char_count > 100 and n.visible_char_count == 0


def test_rotated_page_dimensions_and_word_boxes_are_displayed(tmp_path):
    n = read_page_native(pymupdf.open(PF.rotated(tmp_path / "r.pdf", 90))[0], 1)
    assert (n.width_pt, n.height_pt, n.rotation) == (792.0, 612.0, 90)
    assert all(0 <= w.bbox[0] <= w.bbox[2] <= 792 and 0 <= w.bbox[1] <= w.bbox[3] <= 612 for w in n.words)


def test_baseline_headings_and_paragraphs(tmp_path):
    doc = pymupdf.open(PF.digital(tmp_path / "d.pdf"))
    blocks = extract_blocks(doc, [1, 2], {})
    first = blocks[1][0]
    assert first.content_type is ContentType.HEADING and first.text == "Annual Report 2025" and first.heading_level == 1
    assert blocks[2][0].content_type is ContentType.HEADING and blocks[2][0].heading_level == 2
    assert all(b.method is ExtractionMethod.PYMUPDF_NATIVE for bl in blocks.values() for b in bl)
    assert any(b.content_type is ContentType.PARAGRAPH for b in blocks[1])


def test_table_cell_text_is_exact(tmp_path):
    """Regression for the PyMuPDF 2.1 Table.extract() corruption ("1,234.5" -> "12345\\n, .")."""
    page = pymupdf.open(PF.table_heavy(tmp_path / "t.pdf"))[0]
    tables = extract_tables(page, 1)
    assert len(tables) == 1
    t = tables[0]
    texts = {(c.row, c.col): c.text for c in t.cells}
    assert texts[(0, 1)] == "Revenue (USD m)"
    assert texts[(1, 1)] == "1,234.5" and texts[(2, 1)] == "(65)" and texts[(2, 2)] == "1O5"
    assert all(c.is_header for c in t.cells if c.row == 0)


def test_table_blocks_not_duplicated_as_prose(tmp_path):
    doc = pymupdf.open(PF.table_heavy(tmp_path / "t.pdf"))
    t = extract_tables(doc[0], 1)
    blocks = extract_blocks(doc, [1], {1: [b for x in t for b in x.bbox_by_page.values()]})
    assert not any("1,234.5" in b.text for b in blocks[1])
