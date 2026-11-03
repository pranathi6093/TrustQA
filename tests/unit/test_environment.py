"""Environment diagnostics report reality, including a missing Tesseract."""

from __future__ import annotations

import shutil

import pytest

from trustqa.environment import check_tesseract, collect_report, package_status, require_tesseract
from trustqa.exceptions import DependencyError


def test_missing_tesseract_gives_actionable_error(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    status = check_tesseract()
    assert not status.found and "pytesseract is only a wrapper" in status.error
    with pytest.raises(DependencyError):
        require_tesseract()


def test_nonexistent_tesseract_path():
    status = check_tesseract("/nonexistent/tesseract")
    assert not status.found and status.error


@pytest.mark.requires_tesseract
@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract executable not installed")
def test_real_tesseract_detected():
    status = require_tesseract(languages="eng")
    assert status.found and "eng" in status.languages


def test_package_status():
    assert package_status("pydantic").installed
    assert not package_status("definitely-not-a-real-package-xyz").installed


def test_report_lists_all_required_packages():
    names = {p.name for p in collect_report().packages}
    for required in ("docling", "pymupdf", "pytesseract", "faiss-cpu", "rank-bm25", "sentence-transformers",
                     "transformers", "torch", "pydantic", "fastapi", "uvicorn", "streamlit", "pytest", "httpx"):
        assert required in names
