"""Cross-record provenance checks."""

from __future__ import annotations

import copy

import pytest

import factories as F
from trustqa.exceptions import ProvenanceError
from trustqa.schemas import schema as S
from trustqa.schemas.consistency import assert_consistent, bbox_within_page, check_records_against_pages, check_unique_ids


def _recs():
    return [F.build(S.ElementRecord), F.build(S.TableRecord), F.build(S.ChunkRecord), F.build(S.EvidenceRecord)]


def test_consistent_chain_has_no_problems():
    problems = check_records_against_pages(_recs(), [F.build(S.PageRecord)], [F.build(S.DocumentRecord)])
    assert problems == []
    assert_consistent(problems)


def test_bbox_outside_page_detected():
    e = F.element_record()
    e["provenance"]["bbox"] = [72, 700, 540, 900]   # page is 792 pt tall
    problems = check_records_against_pages([F.build(S.ElementRecord, e)], [F.build(S.PageRecord)])
    assert any("outside page" in p for p in problems)
    with pytest.raises(ProvenanceError):
        assert_consistent(problems)


def test_bbox_edge_tolerance():
    assert bbox_within_page((0, 0, 612.5, 792.4), 612, 792)
    assert not bbox_within_page((0, 0, 615, 792), 612, 792)


def test_missing_page_record_detected():
    problems = check_records_against_pages(_recs(), [])
    assert problems and all("has no PageRecord" in p for p in problems)


def test_page_beyond_page_count_detected():
    d = F.document_record()
    d["page_count"] = 5
    problems = check_records_against_pages([], [F.build(S.PageRecord)], [F.build(S.DocumentRecord, d)])
    assert any("exceeds page_count" in p for p in problems)


def test_unregistered_document_and_hash_mismatch():
    assert any("not registered" in p for p in check_records_against_pages(_recs(), [F.build(S.PageRecord)], []))
    d = F.document_record()
    d["document"]["filename"] = "renamed.pdf"
    problems = check_records_against_pages(_recs(), [F.build(S.PageRecord)], [F.build(S.DocumentRecord, d)])
    assert any("differ" in p for p in problems)


def test_duplicate_pages_and_ids():
    p = F.build(S.PageRecord)
    assert any("duplicate PageRecord" in x for x in check_records_against_pages([], [p, copy.deepcopy(p)]))
    c = F.build(S.ChunkRecord)
    assert check_unique_ids([c, c]) and not check_unique_ids([c])
