"""End-to-end ingestion over every document category, persisted and re-validated.

Uses the PyMuPDF baseline for speed. The Docling path is exercised end-to-end with
a stub parser that returns real docling-core documents (no models), which also
proves the no-double-OCR rule (D-06)."""

from __future__ import annotations

import pytest

import docling_builders as DB
import pdf_factory as PF
from conftest import make_test_config, requires_tesseract
from trustqa.exceptions import EncryptedPDFError, ExtractionError
from trustqa.ingestion.docling_parser import DoclingParse
from trustqa.ingestion.ocr import TesseractOCR
from trustqa.ingestion.pipeline import IngestionPipeline, process_pdf
from trustqa.io.jsonl import read_jsonl
from trustqa.schemas import schema as S
from trustqa.schemas.consistency import check_records_against_pages

pytestmark = pytest.mark.integration


class SpyOCR(TesseractOCR):
    def __init__(self, cfg):
        super().__init__(cfg.ocr, cfg.limits.ocr_page_timeout_s)
        self.calls: list[tuple[int, object]] = []

    def ocr_page(self, page, page_num, regions=None):
        self.calls.append((page_num, regions))
        return super().ocr_page(page, page_num, regions)


class StubDocling:
    def __init__(self, doc=None, fail: bool = False):
        self.doc, self.fail = doc, fail

    def convert(self, path):
        if self.fail:
            raise ExtractionError("Docling conversion failed: simulated model download error")
        return DoclingParse(self.doc, "success", [], {}, "docling stub")


def assert_contract(result):
    """Every record valid, persisted, re-readable and provenance-consistent."""
    for rec in result.records():
        type(rec).model_validate_json(rec.model_dump_json())
    for name in ("document", "pages", "elements", "tables"):
        assert (result.output_dir / f"{name}.jsonl").exists()
    reread = [r for n in ("pages", "elements", "tables") for r in read_jsonl(result.output_dir / f"{n}.jsonl").records]
    assert reread == [*result.pages, *result.elements, *result.tables]
    assert check_records_against_pages([*result.elements, *result.tables], result.pages, [result.document]) == []
    assert [p.page_num for p in result.pages] == list(range(1, len(result.pages) + 1))
    orders = [e.reading_order for e in result.elements]
    assert orders == sorted(orders) and len(set(orders)) == len(orders)


def run(tmp_path, maker, name="doc.pdf", **kw):
    cfg = make_test_config(tmp_path / "data")
    pipe = IngestionPipeline(cfg, **kw)
    return pipe, pipe.process_pdf(maker(tmp_path / name))


def test_digital_pdf(tmp_path):
    _, r = run(tmp_path, PF.digital)
    assert_contract(r)
    assert [p.page_type for p in r.pages] == [S.PageType.DIGITAL] * 2 and r.document.status is S.DocumentStatus.PROCESSED
    heads = [e for e in r.elements if e.content.type is S.ContentType.HEADING]
    assert [h.content.text_representation for h in heads] == ["Annual Report 2025", "Financial Performance"]
    para = next(e for e in r.elements if e.provenance.page_num == 2 and e.content.type is S.ContentType.PARAGRAPH)
    assert para.relationships.section_path == ["Annual Report 2025", "Financial Performance"]
    assert all(e.provenance.extraction_method is S.ExtractionMethod.PYMUPDF_NATIVE for e in r.elements)
    assert all(e.provenance.ocr_confidence is None for e in r.elements)        # never invented
    assert r.pages[0].element_ids == [e.element_id for e in r.elements if e.provenance.page_num == 1]


@requires_tesseract
def test_scanned_pdf(tmp_path):
    _, r = run(tmp_path, PF.scanned)
    assert_contract(r)
    page = r.pages[0]
    assert page.page_type is S.PageType.SCANNED and page.ocr_applied_by is S.ExtractionMethod.TESSERACT_OCR
    assert 0 < page.classification_signals.ocr_mean_confidence <= 1
    assert all(e.provenance.extraction_method is S.ExtractionMethod.TESSERACT_OCR for e in r.elements)
    assert all(e.provenance.ocr_confidence is not None and e.provenance.bbox for e in r.elements)
    assert "TrustQA verifies every answer" in page.text_representation


@requires_tesseract
def test_mixed_pdf(tmp_path):
    _, r = run(tmp_path, PF.mixed)
    assert_contract(r)
    page = r.pages[0]
    assert page.page_type is S.PageType.MIXED
    assert set(page.extraction_methods) == {S.ExtractionMethod.PYMUPDF_NATIVE, S.ExtractionMethod.TESSERACT_OCR}
    ocr_el = next(e for e in r.elements if e.provenance.extraction_method is S.ExtractionMethod.TESSERACT_OCR)
    assert "field survey" in ocr_el.content.text_representation and ocr_el.provenance.bbox[1] >= 400
    assert r.elements[-1] is ocr_el                                             # inserted in reading order


def test_table_heavy_pdf(tmp_path):
    _, r = run(tmp_path, PF.table_heavy)
    assert_contract(r)
    (t,) = r.tables
    d = t.content.structured_data
    assert d.headers == ["Region", "Revenue (USD m)", "Staff"] and d.column_units == [None, "USD m", None]
    assert d.rows[1] == ["South", "(65)", "1O5"]
    cells = {c.raw_text: c for c in d.cells}
    assert cells["1,234.5"].parsed_value == 1234.5 and cells["(65)"].parsed_value == -65.0
    assert cells["1O5"].parsed_value is None and cells["1O5"].warnings[0].code == "OCR_SUSPECT_NUMBER"
    assert cells["12%"].unit == "%"
    assert t.content.text_representation.startswith("| Region | Revenue (USD m) | Staff |")
    assert t.relationships.section_path == ["Regional Results"]
    assert r.pages[0].table_ids == [t.table_id]
    assert r.document.status is S.DocumentStatus.PROCESSED_WITH_WARNINGS        # OCR-suspect number


def test_multipage_table_pdf(tmp_path):
    _, r = run(tmp_path, PF.multipage_table)
    assert_contract(r)
    (t,) = r.tables
    assert [p.page_num for p in t.provenance] == [1, 2] and t.content.structured_data.is_multipage
    assert t.content.structured_data.n_rows == 28
    assert [p.table_ids for p in r.pages] == [[t.table_id], [t.table_id]]
    codes = {w.code for p in t.provenance for w in p.extraction_warnings}
    assert {"MULTIPAGE_TABLE_MERGED", "REPEATED_HEADER_REMOVED"} <= codes


@requires_tesseract
def test_garbage_text_layer_replaced_by_ocr(tmp_path):
    _, r = run(tmp_path, PF.garbage_layer_scan)
    assert_contract(r)
    page = r.pages[0]
    assert "GARBAGE_TEXT_LAYER" in [w.code for w in page.warnings]
    assert "@#$%" not in (page.text_representation or "") and "TrustQA" in page.text_representation


def test_embedded_ocr_layer_used_with_warning(tmp_path):
    _, r = run(tmp_path, PF.embedded_ocr_scan)
    assert_contract(r)
    assert r.pages[0].page_type is S.PageType.SCANNED and r.pages[0].ocr_applied_by is None
    assert "EMBEDDED_OCR_LAYER" in [w.code for w in r.pages[0].warnings]


def test_rotated_pdf_boxes_in_display_space(tmp_path):
    _, r = run(tmp_path, PF.rotated)
    assert_contract(r)
    pg = r.pages[0]
    assert (pg.width_pt, pg.height_pt, pg.rotation) == (792.0, 612.0, 90)
    assert all(e.provenance.bbox[2] <= 792 and e.provenance.bbox[3] <= 612 for e in r.elements)


def test_blank_document_is_flagged(tmp_path):
    _, r = run(tmp_path, PF.blank)
    assert_contract(r)
    assert r.elements == [] and r.document.status is S.DocumentStatus.PROCESSED_WITH_WARNINGS
    assert "BLANK_DOCUMENT" in {w.code for w in r.document.warnings}


def test_duplicate_upload_returns_stored_records(tmp_path):
    pipe, first = run(tmp_path, PF.digital)
    import shutil
    copy = tmp_path / "copy.pdf"
    shutil.copy(tmp_path / "doc.pdf", copy)
    again = pipe.process_pdf(copy)
    assert again.is_duplicate and again.document.document.doc_id == first.document.document.doc_id
    assert again.elements == first.elements and len(pipe.registry) == 1
    forced = pipe.process_pdf(copy, force=True)
    assert not forced.is_duplicate and forced.elements == first.elements      # deterministic re-run


def test_encrypted_pdf_rejected_before_registration(tmp_path):
    cfg = make_test_config(tmp_path / "data")
    pipe = IngestionPipeline(cfg)
    with pytest.raises(EncryptedPDFError):
        pipe.process_pdf(PF.encrypted(tmp_path / "e.pdf"))
    assert len(pipe.registry) == 0


def test_process_many_reports_each_failure(tmp_path):
    cfg = make_test_config(tmp_path / "data")
    out = IngestionPipeline(cfg).process_many([PF.digital(tmp_path / "a.pdf"), PF.corrupted(tmp_path / "b.pdf")])
    assert out[0].document.status is S.DocumentStatus.PROCESSED and isinstance(out[1], Exception)


def test_functional_contract_process_pdf(tmp_path):
    r = process_pdf(PF.digital(tmp_path / "d.pdf"), make_test_config(tmp_path / "data"))
    assert_contract(r)


# ------------------------------------------------------------ Docling path (stubbed)
def _digital_docling_doc():
    d = DB.report_document(pages=2)
    d.add_text(DB.DocItemLabel.TITLE, "Annual Report 2025", prov=DB.prov(1, DB.bl(72, 50, 250, 78)))
    d.add_text(DB.DocItemLabel.TEXT, PF.PARA1, prov=DB.prov(1, DB.bl(72, 92, 531, 123)))
    d.add_text(DB.DocItemLabel.TEXT, PF.PARA2, prov=DB.prov(1, DB.bl(72, 141, 527, 172)))
    return d  # nothing for page 2 on purpose


def test_docling_path_end_to_end_with_page_fallback(tmp_path):
    cfg = make_test_config(tmp_path / "data", parser="docling")
    pipe = IngestionPipeline(cfg, docling=StubDocling(_digital_docling_doc()))
    r = pipe.process_pdf(PF.digital(tmp_path / "d.pdf"))
    assert_contract(r)
    assert r.parser_used == "docling"
    p1 = [e for e in r.elements if e.provenance.page_num == 1]
    assert [e.provenance.extraction_method for e in p1] == [S.ExtractionMethod.DOCLING] * 3
    assert p1[0].heading_level == 1 and p1[0].provenance.bbox == pytest.approx((72, 50, 250, 78))
    # page 2 had native text but no Docling output -> explicit per-page fallback
    assert "DOCLING_PAGE_EMPTY" in [w.code for w in r.pages[1].warnings]
    assert {e.provenance.extraction_method for e in r.elements if e.provenance.page_num == 2} == {
        S.ExtractionMethod.PYMUPDF_NATIVE}


@requires_tesseract
def test_no_double_ocr_when_docling_already_ocrd(tmp_path):
    d = DB.report_document()
    d.add_text(DB.DocItemLabel.TEXT, "Scanned Memorandum", prov=DB.prov(1, DB.bl(72, 55, 280, 75)))
    d.add_text(DB.DocItemLabel.TEXT, PF.PARA1, prov=DB.prov(1, DB.bl(72, 95, 531, 124)))
    cfg = make_test_config(tmp_path / "data", parser="docling")
    spy = SpyOCR(cfg)
    r = IngestionPipeline(cfg, docling=StubDocling(d), ocr=spy).process_pdf(PF.scanned(tmp_path / "s.pdf"))
    assert_contract(r)
    assert spy.calls == []                                                      # Tesseract never ran
    assert r.pages[0].ocr_applied_by is S.ExtractionMethod.DOCLING_OCR
    assert all(e.provenance.extraction_method is S.ExtractionMethod.DOCLING_OCR for e in r.elements)
    assert all(e.provenance.ocr_confidence is None for e in r.elements)        # Docling gives none; not invented


@requires_tesseract
def test_tesseract_fallback_when_docling_produced_no_ocr(tmp_path):
    cfg = make_test_config(tmp_path / "data", parser="docling")
    spy = SpyOCR(cfg)
    r = IngestionPipeline(cfg, docling=StubDocling(DB.report_document()), ocr=spy).process_pdf(
        PF.scanned(tmp_path / "s.pdf"))
    assert_contract(r)
    assert spy.calls == [(1, None)] and r.pages[0].ocr_applied_by is S.ExtractionMethod.TESSERACT_OCR
    assert "DOCLING_OCR_EMPTY" in [w.code for w in r.pages[0].warnings]


@requires_tesseract
def test_mixed_page_tesseract_only_on_uncovered_region(tmp_path):
    d = DB.report_document()
    d.add_text(DB.DocItemLabel.TITLE, "Mixed Content Page", prov=DB.prov(1, DB.bl(72, 53, 235, 77)))
    d.add_text(DB.DocItemLabel.TEXT, PF.PARA1, prov=DB.prov(1, DB.bl(72, 90, 531, 121)))
    cfg = make_test_config(tmp_path / "data", parser="docling")
    spy = SpyOCR(cfg)
    r = IngestionPipeline(cfg, docling=StubDocling(d), ocr=spy).process_pdf(PF.mixed(tmp_path / "m.pdf"))
    assert_contract(r)
    assert len(spy.calls) == 1 and spy.calls[0][1] == [pytest.approx((72, 400, 540, 600), abs=1.0)]  # image keeps aspect ratio
    methods = [e.provenance.extraction_method for e in r.elements]
    assert methods == [S.ExtractionMethod.DOCLING, S.ExtractionMethod.DOCLING, S.ExtractionMethod.TESSERACT_OCR]


def test_docling_failure_falls_back_explicitly(tmp_path):
    cfg = make_test_config(tmp_path / "data", parser="docling")
    r = IngestionPipeline(cfg, docling=StubDocling(fail=True)).process_pdf(PF.digital(tmp_path / "d.pdf"))
    assert_contract(r)
    assert r.parser_used == "pymupdf" and r.document.status is S.DocumentStatus.PROCESSED_WITH_WARNINGS
    (w,) = [w for w in r.document.warnings if w.code == "PARSER_FALLBACK"]
    assert "simulated model download error" in w.message


def test_docling_failure_without_fallback_marks_document_failed(tmp_path):
    cfg = make_test_config(tmp_path / "data", parser="docling", fallback_to_pymupdf=False)
    pipe = IngestionPipeline(cfg, docling=StubDocling(fail=True))
    with pytest.raises(ExtractionError):
        pipe.process_pdf(PF.digital(tmp_path / "d.pdf"))
    (doc,) = pipe.registry.all()
    assert doc.status is S.DocumentStatus.FAILED and doc.warnings[-1].severity is S.Severity.ERROR
