"""Valid records: construction, JSON round-trip, defaults, and spec alignment."""

from __future__ import annotations

import json

import pytest

import factories as F
from trustqa.schemas import schema as S


@pytest.mark.parametrize("model", list(F.BUILDERS), ids=lambda m: m.__name__)
def test_valid_record_validates_and_round_trips(model):
    rec = F.build(model)
    assert rec.schema_version == S.SCHEMA_VERSION
    dumped = rec.model_dump_json()
    again = model.model_validate_json(dumped)
    assert again == rec
    # discriminated union resolves to the same type
    assert type(S.ANY_RECORD_ADAPTER.validate_json(dumped)) is model


def test_record_type_registry_is_complete():
    assert set(S.RECORD_TYPES.values()) == set(F.BUILDERS)


def test_spec_illustrative_record_fields_preserved():
    """Spec §5.3 example: same top-level keys and provenance fields survive serialisation."""
    chunk = F.build(S.ChunkRecord)
    data = json.loads(chunk.model_dump_json())
    for key in ("schema_version", "chunk_id", "document", "provenance", "content", "relationships"):
        assert key in data
    assert data["document"] == {"doc_id": F.DOC_ID, "filename": "annual_report_2025.pdf", "file_hash": F.FILE_HASH}
    prov = data["provenance"][0]
    assert prov["page_num"] == 12
    assert prov["bbox"] == [120.0, 250.0, 480.0, 390.0]          # [x0, y0, x1, y1]
    assert prov["extraction_method"] == "docling"
    assert prov["ocr_confidence"] is None
    assert data["content"]["structured_data"]["table_id"] == F.TABLE_ID
    assert data["content"]["structured_data"]["headers"] == ["Department", "2024", "2025"]
    assert data["relationships"]["evidence_ids"] == [F.EVIDENCE_ID]


def test_table_raw_values_are_preserved_verbatim():
    t = F.table_record()
    t["content"]["structured_data"]["rows"] = [["Research", "1.234,5", "(65)"]]
    rec = S.TableRecord.model_validate(t)
    assert rec.content.structured_data.rows[0] == ["Research", "1.234,5", "(65)"]


def test_ocr_confidence_allowed_for_ocr_methods():
    p = S.Provenance.model_validate(F.provenance(extraction_method="tesseract_ocr", ocr_confidence=0.71))
    assert p.ocr_confidence == 0.71
    assert p.extraction_method.is_ocr


def test_bbox_is_optional_and_never_invented():
    p = S.Provenance.model_validate(F.provenance(bbox=None))
    assert p.bbox is None


def test_multipage_table():
    t = F.table_record()
    t["provenance"] = [F.provenance(page_num=12), F.provenance(page_num=13, bbox=[72, 72, 540, 300])]
    t["content"]["structured_data"].update(page_nums=[12, 13], is_multipage=True)
    rec = S.TableRecord.model_validate(t)
    assert rec.content.structured_data.is_multipage


def test_multi_page_chunk_reports_page_nums():
    c = F.chunk_record()
    c["provenance"].append(F.provenance(page_num=13, bbox=None))
    assert S.ChunkRecord.model_validate(c).page_nums == [12, 13]


def test_page_unknown_type_allowed():
    p = F.page_record()
    p["page_type"] = "UNKNOWN"
    assert S.PageRecord.model_validate(p).page_type is S.PageType.UNKNOWN


def test_abstention_answer():
    a = F.final_answer("INSUFFICIENT_EVIDENCE")
    a.update(claims=[], verifications=[], citations=[], answer_text="The documents do not contain this information.")
    rec = S.FinalAnswer.model_validate(a)
    assert rec.abstained and rec.overall_status is S.AnswerStatus.INSUFFICIENT_EVIDENCE


def test_partially_supported_with_failed_citation():
    a = F.final_answer("PARTIALLY_SUPPORTED")
    a["citations"] = [F.citation_record(valid=False)]
    rec = S.FinalAnswer.model_validate(a)
    assert rec.citations[0].validation.is_valid is False


def test_timestamps_are_timezone_aware():
    assert F.build(S.DocumentRecord).ingested_at.tzinfo is not None
