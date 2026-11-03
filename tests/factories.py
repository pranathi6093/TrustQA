"""Factories for a single, internally consistent set of contract records.

Builders return plain dicts (so tests can delete/corrupt fields) plus helpers
that turn them into validated models.
"""

from __future__ import annotations

import copy
from typing import Any

from trustqa import ids
from trustqa.schemas import schema as S

FILE_HASH = "a" * 64
DOC_ID = ids.make_doc_id(FILE_HASH)          # DOC_aaaaaaaaaaaaaaaa
QUERY_ID = ids.make_query_id("q1")
ANSWER_ID = ids.make_answer_id("a1")
INDEX_ID = ids.make_index_build_id("b1")
PAGE = 12
TABLE_ID = ids.make_table_id(DOC_ID, PAGE, 0)
ELEMENT_ID = ids.make_element_id(DOC_ID, PAGE, 3)
CHUNK_ID = ids.make_chunk_id(DOC_ID, PAGE, 3)
EVIDENCE_ID = ids.make_evidence_id(QUERY_ID, CHUNK_ID)
CLAIM_ID = ids.make_claim_id(ANSWER_ID, 0)
CITATION_ID = ids.make_citation_id(CLAIM_ID, 0)


def document_meta() -> dict[str, Any]:
    return {"doc_id": DOC_ID, "filename": "annual_report_2025.pdf", "file_hash": FILE_HASH}


def provenance(**kw: Any) -> dict[str, Any]:
    p = {"page_num": PAGE, "bbox": [120, 250, 480, 390], "extraction_method": "docling",
         "ocr_confidence": None, "extraction_warnings": []}
    p.update(kw)
    return p


def document_record() -> dict[str, Any]:
    return {"record_type": "document", "document": document_meta(), "display_label": "DOC_001",
            "file_size_bytes": 123_456, "page_count": 40, "status": "PROCESSED"}


def page_record() -> dict[str, Any]:
    return {"record_type": "page", "page_id": ids.make_page_id(DOC_ID, PAGE), "document": document_meta(),
            "page_num": PAGE, "width_pt": 612.0, "height_pt": 792.0, "rotation": 0, "page_type": "DIGITAL",
            "classification_signals": {"native_char_count": 2100, "image_coverage_ratio": 0.05},
            "classification_reasons": ["text layer present", "low image coverage"],
            "extraction_methods": ["docling", "pymupdf_native"],
            "element_ids": [ELEMENT_ID], "table_ids": [TABLE_ID]}


def element_record() -> dict[str, Any]:
    return {"record_type": "element", "element_id": ELEMENT_ID, "document": document_meta(),
            "provenance": provenance(bbox=[72, 100, 540, 130]),
            "content": {"type": "paragraph", "text_representation": "Research spending rose in 2025."},
            "relationships": {"parent_section": "Financial_Performance",
                              "section_path": ["Financial Performance"]},
            "reading_order": 3}


def table_data() -> dict[str, Any]:
    return {"table_id": TABLE_ID, "n_rows": 1, "n_cols": 3,
            "header_rows": [["Department", "2024", "2025"]],
            "headers": ["Department", "2024", "2025"],
            "rows": [["Research", "50", "65"]],
            "cells": [
                {"row": 0, "col": 0, "raw_text": "Department", "is_header": True},
                {"row": 1, "col": 0, "raw_text": "Research"},
                {"row": 1, "col": 1, "raw_text": "50", "parsed_value": 50},
                {"row": 1, "col": 2, "raw_text": "65", "parsed_value": 65},
            ],
            "column_units": [None, None, None], "page_nums": [PAGE], "is_multipage": False}


def table_record() -> dict[str, Any]:
    return {"record_type": "table", "table_id": TABLE_ID, "document": document_meta(),
            "provenance": [provenance()],
            "content": {"type": "table",
                        "text_representation": "| Department | 2024 | 2025 |\n| Research | 50 | 65 |",
                        "structured_data": table_data()},
            "relationships": {"parent_section": "Financial_Performance"}}


def chunk_record() -> dict[str, Any]:
    """Mirrors the spec §5.3 illustrative record (with the agreed structural deviations)."""
    return {"record_type": "chunk", "chunk_id": CHUNK_ID,
            "document": document_meta(), "chunk_level": "child",
            "provenance": [provenance()],
            "content": {"type": "table",
                        "text_representation": "| Department | 2024 | 2025 |\n| Research | 50 | 65 |",
                        "structured_data": table_data()},
            "relationships": {"parent_section": "Financial_Performance", "related_chunks": [],
                              "table_ids": [TABLE_ID], "evidence_ids": [EVIDENCE_ID]},
            "token_count": 24, "tokenizer_id": "BAAI/bge-small-en-v1.5"}


def evidence_record() -> dict[str, Any]:
    c = chunk_record()
    return {"record_type": "evidence", "evidence_id": EVIDENCE_ID, "query_id": QUERY_ID,
            "chunk_id": CHUNK_ID, "document": c["document"], "provenance": c["provenance"],
            "content": c["content"], "relationships": c["relationships"],
            "scores": {"dense_rank": 2, "dense_score": 0.81, "bm25_rank": 1, "bm25_score": 12.4,
                       "rrf_rank": 1, "rrf_score": 0.0325, "rerank_rank": 1, "rerank_score": 0.97,
                       "final_rank": 1},
            "index_build_id": INDEX_ID}


def claim_record() -> dict[str, Any]:
    return {"record_type": "claim", "claim_id": CLAIM_ID, "answer_id": ANSWER_ID, "claim_index": 0,
            "text": "Research spending was 65 in 2025.", "cited_evidence_ids": [EVIDENCE_ID],
            "is_numerical": True}


def citation_validation(valid: bool = True) -> dict[str, Any]:
    v = {"evidence_exists": True, "document_exists": True, "page_exists": True,
         "page_matches_evidence": True, "region_contains_evidence": True, "supports_claim": True,
         "is_stale": False, "is_valid": True, "failure_reasons": []}
    if not valid:
        v.update(page_matches_evidence=False, is_valid=False, failure_reasons=["cited page 13 != evidence page 12"])
    return v


def citation_record(valid: bool = True) -> dict[str, Any]:
    return {"record_type": "citation", "citation_id": CITATION_ID, "claim_id": CLAIM_ID,
            "evidence_id": EVIDENCE_ID, "doc_id": DOC_ID, "page_num": PAGE,
            "bbox": [120, 250, 480, 390], "validation": citation_validation(valid)}


def verification_result(status: str = "SUPPORTED") -> dict[str, Any]:
    v = {"record_type": "verification", "claim_id": CLAIM_ID, "status": status,
         "supporting_evidence_ids": [EVIDENCE_ID] if status == "SUPPORTED" else [],
         "contradicting_evidence_ids": [EVIDENCE_ID] if status == "CONTRADICTED" else [],
         "nli_results": [{"evidence_ids": [EVIDENCE_ID], "label": "entailment",
                          "scores": {"entailment": 0.9, "neutral": 0.08, "contradiction": 0.02},
                          "model_id": "cross-encoder/nli-deberta-v3-large"}],
         "numerical_checks": [{
             "operands": [{"value": 65, "raw_text": "65", "evidence_id": EVIDENCE_ID, "page_num": PAGE,
                           "table_id": TABLE_ID, "row": 1, "col": 2, "period": "2025"}],
             "formula": "lookup(Research, 2025)", "computed_value": 65, "claimed_value": 65,
             "matches": True, "units_consistent": None}],
         "citation_ids": [CITATION_ID],
         "decision_trace": ["nli=entailment", "numeric_match=True", "citation_valid=True"]}
    return v


def final_answer(status: str = "VERIFIED") -> dict[str, Any]:
    return {"record_type": "final_answer", "answer_id": ANSWER_ID, "query_id": QUERY_ID,
            "question": "How much was research spending in 2025?",
            "answer_text": "Research spending was 65 in 2025 [1].",
            "overall_status": status, "abstained": status == "INSUFFICIENT_EVIDENCE",
            "abstention_reason": "no supporting evidence" if status == "INSUFFICIENT_EVIDENCE" else None,
            "claims": [claim_record()], "verifications": [verification_result()],
            "citations": [citation_record()], "evidence": [evidence_record()],
            "generation": {"provider": "test", "model_id": "test-model", "prompt_version": "v1",
                           "temperature": 0.0, "max_output_tokens": 512},
            "index_build_id": INDEX_ID, "stage_timings_s": {"retrieval": 0.4, "verification": 1.2}}


BUILDERS = {
    S.DocumentRecord: document_record, S.PageRecord: page_record, S.ElementRecord: element_record,
    S.TableRecord: table_record, S.ChunkRecord: chunk_record, S.EvidenceRecord: evidence_record,
    S.ClaimRecord: claim_record, S.CitationRecord: citation_record,
    S.VerificationResult: verification_result, S.FinalAnswer: final_answer,
}


def build(model: type[S.RecordBase], data: dict[str, Any] | None = None) -> S.RecordBase:
    return model.model_validate(copy.deepcopy(data if data is not None else BUILDERS[model]()))


