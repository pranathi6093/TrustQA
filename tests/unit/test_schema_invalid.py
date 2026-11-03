"""Invalid records must be rejected with a clear error."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

import factories as F
from trustqa.schemas import schema as S

DELETE = object()


def mutate(data: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    data = copy.deepcopy(data)
    node: Any = data
    keys = path.split(".")
    for k in keys[:-1]:
        node = node[int(k)] if isinstance(node, list) else node[k]
    last = keys[-1]
    if isinstance(node, list):
        node[int(last)] = value
    elif value is DELETE:
        del node[last]
    else:
        node[last] = value
    return data


def assert_invalid(model, data, fragment: str):
    with pytest.raises(ValidationError) as ei:
        model.model_validate(data)
    assert fragment.lower() in str(ei.value).lower(), str(ei.value)


# ---------------------------------------------------------------- missing fields
@pytest.mark.parametrize(
    "model,builder,path",
    [
        (S.DocumentRecord, F.document_record, "document.file_hash"),
        (S.DocumentRecord, F.document_record, "file_size_bytes"),
        (S.PageRecord, F.page_record, "page_num"),
        (S.PageRecord, F.page_record, "page_type"),
        (S.ElementRecord, F.element_record, "provenance"),
        (S.ElementRecord, F.element_record, "provenance.extraction_method"),
        (S.ChunkRecord, F.chunk_record, "document.doc_id"),
        (S.ChunkRecord, F.chunk_record, "tokenizer_id"),
        (S.EvidenceRecord, F.evidence_record, "index_build_id"),
        (S.EvidenceRecord, F.evidence_record, "scores.final_rank"),
        (S.ClaimRecord, F.claim_record, "text"),
        (S.CitationRecord, F.citation_record, "evidence_id"),
        (S.VerificationResult, F.verification_result, "status"),
        (S.FinalAnswer, F.final_answer, "overall_status"),
    ],
)
def test_missing_required_field(model, builder, path):
    assert_invalid(model, mutate(builder(), path, DELETE), "missing")


def test_table_without_structured_data_rejected():
    bad = mutate(F.table_record(), "content.structured_data", DELETE)
    assert_invalid(S.TableRecord, bad, "table content requires structured_data")


def test_unknown_field_rejected():
    assert_invalid(S.ChunkRecord, mutate(F.chunk_record(), "page", 3), "extra")


def test_unsupported_schema_version_rejected():
    assert_invalid(S.ChunkRecord, mutate(F.chunk_record(), "schema_version", "0.9"), "schema_version")


# ---------------------------------------------------------------- invalid types
@pytest.mark.parametrize(
    "path,value",
    [
        ("provenance.0.page_num", "12"),         # numeric string not coerced
        ("provenance.0.page_num", True),         # bool is not an int here
        ("provenance.0.page_num", 12.0),
        ("provenance.0.bbox", [1, 2, 3]),        # wrong arity
        ("provenance.0.bbox", ["a", 2, 3, 4]),
        ("provenance.0.bbox", [1, 2, float("nan"), 4]),
        ("provenance.0.extraction_method", "magic_ocr"),
        ("token_count", -1),
        ("chunk_level", "grandchild"),
        ("content.type", "spreadsheet"),
    ],
)
def test_invalid_types(path, value):
    with pytest.raises(ValidationError):
        S.ChunkRecord.model_validate(mutate(F.chunk_record(), path, value))


def test_bad_hash_rejected():
    assert_invalid(S.DocumentRecord, mutate(F.document_record(), "document.file_hash", "ABC"), "pattern")


def test_bad_doc_id_rejected():
    assert_invalid(S.DocumentRecord, mutate(F.document_record(), "document.doc_id", "doc-1"), "pattern")


# ---------------------------------------------------------------- invalid provenance
@pytest.mark.parametrize(
    "overrides,fragment",
    [
        ({"page_num": 0}, "greater than or equal to 1"),          # 1-based pages
        ({"bbox": [480, 250, 120, 390]}, "x0 <= x1"),              # wrong order
        ({"bbox": [120, 390, 480, 250]}, "y0 <= y1"),
        ({"bbox": [-5, 250, 480, 390]}, ">= 0"),
        ({"ocr_confidence": 0.9}, "must not be invented"),          # native text + OCR confidence
        ({"extraction_method": "tesseract_ocr", "ocr_confidence": 1.5}, "[0, 1]"),
        ({"char_start": 5}, "together"),
        ({"char_start": 9, "char_end": 3}, "<="),
    ],
)
def test_invalid_provenance(overrides, fragment):
    assert_invalid(S.Provenance, F.provenance(**overrides), fragment)


def test_warning_page_mismatch():
    w = {"code": "LOW_OCR_QUALITY", "message": "x", "page_num": 3}
    assert_invalid(S.Provenance, F.provenance(extraction_warnings=[w]), "page_num")


def test_warning_code_format():
    w = {"code": "low quality", "message": "x"}
    assert_invalid(S.Provenance, F.provenance(extraction_warnings=[w]), "pattern")


def test_page_id_must_match_page_num():
    assert_invalid(S.PageRecord, mutate(F.page_record(), "page_num", 13), "page_id must be")


def test_page_child_ids_must_belong_to_document():
    bad = mutate(F.page_record(), "element_ids", ["DOC_bbbbbbbbbbbbbbbb_P12_E0"])
    assert_invalid(S.PageRecord, bad, "does not belong")


def test_element_id_must_encode_page():
    assert_invalid(S.ElementRecord, mutate(F.element_record(), "provenance.page_num", 11), "must start with")


def test_element_cannot_be_table():
    t = F.table_record()["content"]
    assert_invalid(S.ElementRecord, mutate(F.element_record(), "content", t), "TableRecord")


def test_chunk_id_must_encode_first_page():
    c = F.chunk_record()
    c["provenance"] = [F.provenance(page_num=11)]
    assert_invalid(S.ChunkRecord, c, "first page")


def test_chunk_cross_document_relationship_rejected():
    bad = mutate(F.chunk_record(), "relationships.related_chunks", ["DOC_bbbbbbbbbbbbbbbb_P1_C0"])
    assert_invalid(S.ChunkRecord, bad, "does not belong")


def test_table_chunk_requires_table_ids():
    assert_invalid(S.ChunkRecord, mutate(F.chunk_record(), "relationships.table_ids", []), "table_ids")


def test_child_chunk_cannot_have_children():
    bad = mutate(F.chunk_record(), "relationships.child_chunk_ids", [F.CHUNK_ID.replace("_C3", "_C4")])
    assert_invalid(S.ChunkRecord, bad, "child chunks")


def test_empty_provenance_list_rejected():
    assert_invalid(S.ChunkRecord, mutate(F.chunk_record(), "provenance", []), "at least 1")


# ---------------------------------------------------------------- tables
def test_table_row_count_mismatch():
    assert_invalid(S.TableRecord, mutate(F.table_record(), "content.structured_data.n_rows", 2), "n_rows")


def test_table_cell_out_of_bounds():
    bad = mutate(F.table_record(), "content.structured_data.cells.3.col", 5)
    assert_invalid(S.TableRecord, bad, "n_cols")


def test_table_id_mismatch():
    bad = mutate(F.table_record(), "content.structured_data.table_id", F.TABLE_ID.replace("_T0", "_T1"))
    assert_invalid(S.TableRecord, bad, "must equal table_id")


def test_table_provenance_pages_must_match():
    bad = mutate(F.table_record(), "content.structured_data.page_nums", [12, 13])
    bad = mutate(bad, "content.structured_data.is_multipage", True)
    assert_invalid(S.TableRecord, bad, "provenance pages")


def test_non_table_with_structured_data_rejected():
    bad = mutate(F.chunk_record(), "content.type", "paragraph")
    assert_invalid(S.ChunkRecord, bad, "only allowed for table")


# ---------------------------------------------------------------- retrieval / generation / verification
def test_evidence_must_have_a_retriever():
    s = {"rerank_rank": 1, "rerank_score": 0.9, "final_rank": 1}
    assert_invalid(S.EvidenceRecord, mutate(F.evidence_record(), "scores", s), "at least one retriever")


def test_evidence_rank_score_pairs():
    assert_invalid(S.EvidenceRecord, mutate(F.evidence_record(), "scores.dense_score", None), "together")


def test_evidence_id_scoped_to_query():
    assert_invalid(S.EvidenceRecord, mutate(F.evidence_record(), "query_id", "Q_other"), "scoped")


def test_claim_id_format():
    assert_invalid(S.ClaimRecord, mutate(F.claim_record(), "claim_index", 1), "claim_id must be")


def test_citation_is_valid_must_match_checks():
    v = F.citation_validation()
    v["supports_claim"] = False
    assert_invalid(S.CitationRecord, mutate(F.citation_record(), "validation", v), "is_valid must equal")


def test_invalid_citation_needs_reasons():
    v = F.citation_validation(valid=False)
    v["failure_reasons"] = []
    assert_invalid(S.CitationRecord, mutate(F.citation_record(), "validation", v), "failure_reasons")


def test_supported_requires_evidence():
    assert_invalid(S.VerificationResult, mutate(F.verification_result(), "supporting_evidence_ids", []), "SUPPORTED requires")


def test_supported_cannot_have_failed_numeric_check():
    bad = mutate(F.verification_result(), "numerical_checks.0.matches", False)
    assert_invalid(S.VerificationResult, bad, "numerical check")


def test_nli_scores_must_be_complete_distribution():
    bad = mutate(F.verification_result(), "nli_results.0.scores", {"entailment": 0.9, "neutral": 0.1})
    assert_invalid(S.VerificationResult, bad, "exactly")


def test_contradicted_requires_contradicting_evidence():
    v = F.verification_result("CONTRADICTED")
    v["contradicting_evidence_ids"] = []
    assert_invalid(S.VerificationResult, v, "CONTRADICTED requires")


def test_verified_requires_valid_citations():
    a = F.final_answer("VERIFIED")
    a["citations"] = [F.citation_record(valid=False)]
    assert_invalid(S.FinalAnswer, a, "pass validation")


def test_verified_requires_supported_material_claims():
    a = F.final_answer("VERIFIED")
    v = F.verification_result("INSUFFICIENT_EVIDENCE")
    a["verifications"] = [v]
    assert_invalid(S.FinalAnswer, a, "SUPPORTED")


def test_verified_rejects_unresolved_conflict():
    a = F.final_answer("VERIFIED")
    other = F.EVIDENCE_ID[:-1] + ("0" if F.EVIDENCE_ID[-1] != "0" else "1")
    ev2 = mutate(F.evidence_record(), "evidence_id", other)
    a["evidence"].append(ev2)
    a["conflicts"] = [{"conflict_id": f"{F.ANSWER_ID}_CF0", "evidence_ids": [F.EVIDENCE_ID, other],
                       "attribute": "research spending 2025", "values": ["65", "70"]}]
    assert_invalid(S.FinalAnswer, a, "unresolved conflicts")


def test_abstained_flag_must_match_status():
    a = F.final_answer("VERIFIED")
    a["abstained"] = True
    assert_invalid(S.FinalAnswer, a, "abstained")


def test_claim_citing_unknown_evidence_rejected():
    a = F.final_answer("VERIFIED")
    a["claims"][0]["cited_evidence_ids"] = ["EV_q1_ffffffffffff"]
    assert_invalid(S.FinalAnswer, a, "unknown evidence")


def test_unflagged_citation_to_missing_evidence_rejected():
    a = F.final_answer("PARTIALLY_SUPPORTED")
    a["citations"][0]["evidence_id"] = "EV_q1_ffffffffffff"
    assert_invalid(S.FinalAnswer, a, "unflagged")


def test_uncalibrated_confidence_rejected():
    a = F.final_answer("VERIFIED")
    a["confidence"] = 0.8
    assert_invalid(S.FinalAnswer, a, "calibration_method")


def test_evidence_from_other_index_build_rejected():
    a = F.final_answer("VERIFIED")
    a["index_build_id"] = "IDX_other"
    assert_invalid(S.FinalAnswer, a, "different index build")


def test_assignment_is_validated():
    rec = F.build(S.ElementRecord)
    with pytest.raises(ValidationError):
        rec.reading_order = -1
