"""Document registration: stable content-derived IDs, duplicates, persistence."""

from __future__ import annotations

import shutil

import pdf_factory as PF
from trustqa.config import load_config
from trustqa.ids import make_doc_id
from trustqa.ingestion.registry import DocumentRegistry
from trustqa.ingestion.validation import validate_pdf
from trustqa.schemas.schema import DocumentStatus


def _reg(tmp_path):
    return DocumentRegistry(tmp_path / "reg.jsonl", tmp_path / "uploads")


def test_register_assigns_hash_derived_id_and_copies_upload(tmp_path):
    limits = load_config(env={}).limits
    insp = validate_pdf(PF.digital(tmp_path / "report.pdf"), limits)
    res = _reg(tmp_path).register(insp)
    assert res.is_new
    rec = res.record
    assert rec.document.doc_id == make_doc_id(insp.file_hash)
    assert rec.document.filename == "report.pdf" and rec.display_label == "DOC_001"
    assert rec.status is DocumentStatus.REGISTERED and rec.page_count == 2
    assert (tmp_path / "uploads" / f"{rec.document.doc_id}.pdf").exists()


def test_duplicate_detected_by_hash_even_with_new_filename(tmp_path):
    limits = load_config(env={}).limits
    a = PF.digital(tmp_path / "a.pdf")
    b = tmp_path / "renamed_copy.pdf"
    shutil.copy(a, b)
    reg = _reg(tmp_path)
    first = reg.register(validate_pdf(a, limits))
    second = reg.register(validate_pdf(b, limits))
    assert not second.is_new and second.record.document.doc_id == first.record.document.doc_id
    assert second.uploaded_filename == "renamed_copy.pdf" and len(reg) == 1


def test_same_id_across_registries(tmp_path):
    """Stable IDs: the same bytes produce the same doc_id in a fresh registry."""
    limits = load_config(env={}).limits
    p = PF.digital(tmp_path / "a.pdf")
    id1 = _reg(tmp_path / "r1").register(validate_pdf(p, limits)).record.document.doc_id
    id2 = _reg(tmp_path / "r2").register(validate_pdf(p, limits)).record.document.doc_id
    assert id1 == id2


def test_persistence_and_status_update(tmp_path):
    limits = load_config(env={}).limits
    reg = _reg(tmp_path)
    rec = reg.register(validate_pdf(PF.digital(tmp_path / "a.pdf"), limits)).record
    reg.update(rec.document.doc_id, DocumentStatus.PROCESSED)
    reloaded = _reg(tmp_path)
    assert reloaded.get(rec.document.doc_id).status is DocumentStatus.PROCESSED
    assert reloaded.find_by_hash(rec.document.file_hash) is not None
