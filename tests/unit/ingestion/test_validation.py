"""PDF validation: corrupted, empty, password-protected, limits."""

from __future__ import annotations

import pytest

import pdf_factory as PF
from trustqa.config import load_config
from trustqa.exceptions import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFValidationError,
    ResourceLimitExceeded,
)
from trustqa.ids import sha256_file
from trustqa.ingestion.validation import open_pdf, validate_pdf


@pytest.fixture
def limits():
    return load_config(env={}).limits


def test_valid_pdf(tmp_path, limits):
    p = PF.digital(tmp_path / "d.pdf")
    insp = validate_pdf(p, limits)
    assert insp.page_count == 2 and not insp.is_encrypted and insp.warnings == []
    assert insp.file_hash == sha256_file(p) and len(insp.file_hash) == 64


def test_empty_file(tmp_path, limits):
    with pytest.raises(EmptyPDFError):
        validate_pdf(PF.empty_file(tmp_path / "e.pdf"), limits)


def test_zero_page_pdf(tmp_path, limits):
    with pytest.raises(EmptyPDFError, match="no pages"):
        validate_pdf(PF.zero_pages(tmp_path / "z.pdf"), limits)


def test_not_a_pdf(tmp_path, limits):
    with pytest.raises(PDFValidationError, match="not a PDF"):
        validate_pdf(PF.not_a_pdf(tmp_path / "x.pdf"), limits)


def test_missing_file(tmp_path, limits):
    with pytest.raises(PDFValidationError, match="not found"):
        validate_pdf(tmp_path / "nope.pdf", limits)


def test_corrupted_pdf(tmp_path, limits):
    with pytest.raises((CorruptedPDFError, EmptyPDFError)):
        validate_pdf(PF.corrupted(tmp_path / "c.pdf"), limits)


def test_truncated_pdf_is_rejected_or_flagged(tmp_path, limits):
    """MuPDF may repair a truncated file. Either outcome is acceptable, but a repair
    must never pass silently."""
    src = PF.digital(tmp_path / "src.pdf")
    t = PF.truncated(tmp_path / "t.pdf", src)
    try:
        insp = validate_pdf(t, limits)
    except (CorruptedPDFError, EmptyPDFError):
        return
    assert insp.is_repaired and any(w.code == "PDF_REPAIRED" for w in insp.warnings)


def test_password_protected(tmp_path, limits):
    with pytest.raises(EncryptedPDFError, match="password"):
        validate_pdf(PF.encrypted(tmp_path / "enc.pdf"), limits)


def test_owner_password_only_is_readable_but_flagged(tmp_path, limits):
    insp = validate_pdf(PF.owner_only_encrypted(tmp_path / "own.pdf"), limits)
    assert insp.is_encrypted and [w.code for w in insp.warnings] == ["PDF_OWNER_PASSWORD"]


def test_size_limit_is_explicit(tmp_path):
    cfg = load_config(env={}, overrides={"limits": {"max_upload_mb": 1}})
    p = tmp_path / "big.pdf"
    p.write_bytes(b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024))
    with pytest.raises(ResourceLimitExceeded, match="limit is 1 MB") as ei:
        validate_pdf(p, cfg.limits)
    assert ei.value.details["limit_mb"] == 1


def test_page_limit_is_explicit_never_truncates(tmp_path):
    cfg = load_config(env={}, overrides={"limits": {"max_pages_per_pdf": 1}})
    with pytest.raises(ResourceLimitExceeded, match="never dropped silently"):
        validate_pdf(PF.digital(tmp_path / "d.pdf"), cfg.limits)


def test_open_pdf_refuses_encrypted(tmp_path):
    with pytest.raises(EncryptedPDFError):
        with open_pdf(PF.encrypted(tmp_path / "e.pdf")):
            pass
