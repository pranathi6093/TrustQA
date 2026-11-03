"""Tesseract OCR fallback (real engine where installed)."""

from __future__ import annotations

import pymupdf
import pytest

import pdf_factory as PF
from conftest import requires_tesseract
from trustqa.config import OCRConfig
from trustqa.ingestion.ocr import TesseractOCR
from trustqa.schemas.schema import ExtractionMethod

pytestmark = pytest.mark.requires_tesseract


@requires_tesseract
def test_full_page_ocr_text_confidence_and_coordinates(tmp_path):
    page = pymupdf.open(PF.scanned(tmp_path / "s.pdf"))[0]
    res = TesseractOCR(OCRConfig(), 120).ocr_page(page, 1)
    text = " ".join(e.text for e in res.elements)
    assert "TrustQA verifies every answer" in text and not res.failed
    assert all(e.method is ExtractionMethod.TESSERACT_OCR for e in res.elements)
    assert 0 < res.mean_confidence <= 1 and all(0 <= e.ocr_confidence <= 1 for e in res.elements)
    # heading drawn at (72, 72) baseline, 20pt -> box must be near the top-left in POINTS
    head = res.elements[0]
    assert head.text == "Scanned Memorandum"
    x0, y0, x1, y1 = head.bbox
    assert 65 <= x0 <= 80 and 45 <= y0 <= 75 and y1 <= 80


@requires_tesseract
def test_region_ocr_only_reads_region(tmp_path):
    page = pymupdf.open(PF.mixed(tmp_path / "m.pdf"))[0]
    res = TesseractOCR(OCRConfig(), 120).ocr_page(page, 1, regions=[(72, 400, 540, 600)])
    text = " ".join(e.text for e in res.elements)
    assert "field survey" in text and "TrustQA verifies" not in text
    assert all(400 <= e.bbox[1] and e.bbox[3] <= 600 for e in res.elements)


@requires_tesseract
def test_degraded_scan_is_flagged_not_fixed(tmp_path):
    """Very low resolution produces low-confidence OCR; it must be flagged."""
    page = pymupdf.open(PF.scanned(tmp_path / "s.pdf", dpi=40))[0]
    res = TesseractOCR(OCRConfig(low_page_confidence=0.95), 120).ocr_page(page, 1)
    assert res.mean_confidence is not None and res.mean_confidence < 0.95
    assert "LOW_OCR_CONFIDENCE" in [w.code for w in res.warnings]


def test_missing_tesseract_is_an_explicit_ocr_failure(tmp_path):
    page = pymupdf.open(PF.scanned(tmp_path / "s.pdf"))[0]
    res = TesseractOCR(OCRConfig(tesseract_cmd="/nonexistent/tesseract"), 120).ocr_page(page, 1)
    assert res.failed and res.elements == [] and res.warnings[0].code == "OCR_FAILED"


@requires_tesseract
def test_timeout_is_reported(tmp_path, monkeypatch):
    import pytesseract

    def boom(*a, **k):
        raise RuntimeError("Tesseract process timeout")

    monkeypatch.setattr(pytesseract, "image_to_data", boom)
    page = pymupdf.open(PF.scanned(tmp_path / "s.pdf"))[0]
    res = TesseractOCR(OCRConfig(), 1).ocr_page(page, 1)
    assert res.failed and res.warnings[0].code == "OCR_TIMEOUT"


@requires_tesseract
def test_uncertain_and_suspect_numbers_flagged(tmp_path, monkeypatch):
    import pytesseract

    fake = {"text": ["Total", "1O5", "42"], "conf": [95, 90, 30], "left": [10, 60, 110], "top": [10, 10, 10],
            "width": [40, 40, 20], "height": [12, 12, 12], "block_num": [1, 1, 1], "par_num": [1, 1, 1],
            "line_num": [1, 1, 1]}
    monkeypatch.setattr(pytesseract, "image_to_data", lambda *a, **k: fake)
    page = pymupdf.open(PF.scanned(tmp_path / "s.pdf"))[0]
    res = TesseractOCR(OCRConfig(min_word_confidence=60), 60).ocr_page(page, 1)
    el = res.elements[0]
    assert el.text == "Total 1O5 42"                       # never corrected
    codes = {w.code: w for w in el.warnings}
    assert codes["OCR_SUSPECT_NUMBER"].details["tokens"] == ["1O5"]
    assert codes["OCR_UNCERTAIN_NUMBER"].details["tokens"] == [{"text": "42", "conf": 30.0}]
