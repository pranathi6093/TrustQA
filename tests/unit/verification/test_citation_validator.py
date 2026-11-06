"""Citation ground truth against stored records; support is the verifier's decision, never wording."""

from __future__ import annotations

from verification_builders import claim, pages_for, text_ev
from trustqa.verification.citation_validator import (
    CITATION_TO_UNKNOWN_EVIDENCE,
    CitationValidator,
    DocumentPages,
    SupportDecision,
    in_memory_pages,
)

EV = text_ev("Revenue rose 12 percent in 2025.")
YES = {EV.evidence_id: SupportDecision(True, "NLI P(entailment)=0.95")}


def run(pages, support=YES, stale=None, ev=EV, cited=None):
    c = claim("Revenue rose 12 percent in 2025.", cited or [ev])
    return CitationValidator(pages).validate(c, {ev.evidence_id: ev}, support, stale or {})


def test_valid_citation_checks_every_ground_truth_field():
    (cit,), warnings = run(pages_for([EV]))
    v = cit.validation
    assert v.is_valid and warnings == []
    assert (v.evidence_exists, v.document_exists, v.page_exists, v.page_matches_evidence,
            v.region_contains_evidence, v.supports_claim, v.is_stale) == (True, True, True, True, True, True, False)
    assert (cit.doc_id, cit.page_num, cit.bbox) == (EV.document.doc_id, 1, (72.0, 100.0, 540.0, 300.0))


def test_identical_wording_is_not_enough():
    (cit,), _ = run(pages_for([EV]), support={EV.evidence_id: SupportDecision(False, "no entailment")})
    assert not cit.validation.is_valid and cit.validation.supports_claim is False
    assert "no entailment" in cit.validation.failure_reasons


def test_unknown_evidence_is_flagged_never_invented():
    cits, warnings = run(pages_for([EV]), cited=["EV_q1_ffffffffffff"])
    assert cits == [] and [w.code for w in warnings] == [CITATION_TO_UNKNOWN_EVIDENCE]


def test_unregistered_document_and_missing_page():
    (cit,), _ = run(in_memory_pages({}))
    assert not cit.validation.document_exists and not cit.validation.page_exists
    assert any("not registered" in r for r in cit.validation.failure_reasons)
    short = in_memory_pages({EV.document.doc_id: DocumentPages(page_count=0)})
    (cit,), _ = run(short)
    assert cit.validation.document_exists and not cit.validation.page_exists


def test_page_text_must_contain_the_evidence():
    (cit,), _ = run(pages_for([EV], texts={1: "A different page about staff numbers."}))
    assert cit.validation.region_contains_evidence is False and not cit.validation.is_valid
    assert any("do not occur in the stored text of page 1" in r for r in cit.validation.failure_reasons)


def test_bbox_outside_the_stored_page():
    pages = pages_for([EV])
    p = pages(EV.document.doc_id).pages[1]
    pages(EV.document.doc_id).pages[1] = p.model_copy(update={"width_pt": 100.0, "height_pt": 100.0})
    (cit,), _ = run(pages)
    assert cit.validation.region_contains_evidence is False
    assert any("lies outside page 1" in r for r in cit.validation.failure_reasons)


def test_stale_evidence_invalidates_the_citation():
    (cit,), _ = run(pages_for([EV]), stale={EV.evidence_id: "OTHER_INDEX_BUILD"})
    assert cit.validation.is_stale and not cit.validation.is_valid
    assert "evidence is stale: OTHER_INDEX_BUILD" in cit.validation.failure_reasons


def test_without_a_page_source_the_region_is_not_claimed():
    (cit,), _ = run(None)
    assert cit.validation.region_contains_evidence is None and cit.validation.is_valid
