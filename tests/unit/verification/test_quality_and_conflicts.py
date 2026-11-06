"""Part V §4 (quality kept distinct from support, applied only under quality_aware) and spec §8
(periods, units, definitions, scope, population and version checked before a contradiction)."""

from __future__ import annotations

import pytest

from verification_builders import E, C, FakeNLI, claim, config, contains_rule, demo_table, generated, pages_for, \
    text_ev
from trustqa.schemas.schema import AnswerStatus, ClaimStatus
from trustqa.verification.answer_verifier import CLAIM_QUALIFIED, AnswerVerifier
from trustqa.verification.contradiction_detector import explain_difference


def run(claims, evidence, rule=None, *, quality_aware=True, nli=None):
    nli = nli or FakeNLI(contains_rule(rule or {}))
    rep = AnswerVerifier(config(quality_aware=quality_aware), nli, pages=pages_for(evidence)).verify(
        generated("q?", evidence, claims), evidence)
    return rep, {v.claim_id: v for v in rep.final_answer.verifications}, {r.claim_id: r for r in rep.claims}


LOW_OCR = text_ev("Scanned appendix: the field survey recorded forty two stations in total.", 0, ocr=0.62,
                  tag="scan")
SURVEY = claim("The field survey recorded forty two stations in total.", [LOW_OCR])
SURVEY_RULE = {("forty two stations", "forty two stations"): E}


@pytest.mark.parametrize("quality_aware", [True, False])
def test_support_is_decided_without_quality(quality_aware):
    rep, v, r = run([SURVEY], [LOW_OCR], SURVEY_RULE, quality_aware=quality_aware)
    rr = r[SURVEY.claim_id]
    assert rr.semantic_status is ClaimStatus.SUPPORTED                    # same in both settings
    assert rr.quality["ocr_confidence_min"] == 0.62                         # quality always recorded
    assert rr.quality["numeric_operand_flags"] and rr.quality_aware is quality_aware
    if quality_aware:
        assert rr.quality_actions == ["abstention"] and "uncalibrated" in rr.quality_reasons[0]
        assert v[SURVEY.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE
        assert rep.final_answer.overall_status is AnswerStatus.INSUFFICIENT_EVIDENCE
    else:
        assert rr.quality_actions == [] and v[SURVEY.claim_id].status is ClaimStatus.SUPPORTED
        assert rr.score == rr.semantic_score
        assert any("quality_aware=false" in t for t in v[SURVEY.claim_id].decision_trace)


@pytest.mark.parametrize("quality_aware", [True, False])
def test_low_quality_page_with_real_support_is_qualified_not_dropped(quality_aware):
    weak = text_ev("The institute opened new laboratories in three cities.", 0, ocr=0.80,
                   warnings=("LOW_OCR_CONFIDENCE",))
    c = claim("The institute opened new laboratories.", [weak])
    rep, v, r = run([c], [weak], {("opened new laboratories", "opened new laboratories"): E},
                    quality_aware=quality_aware)
    assert v[c.claim_id].status is ClaimStatus.SUPPORTED                  # relevant evidence on a weak page
    codes = [w.code for w in rep.final_answer.warnings]
    if quality_aware:
        assert r[c.claim_id].quality_actions == ["score_reduction", "qualification"]
        assert r[c.claim_id].score < r[c.claim_id].semantic_score and CLAIM_QUALIFIED in codes
    else:
        assert r[c.claim_id].quality_actions == [] and CLAIM_QUALIFIED not in codes


def test_clean_extraction_does_not_prove_support():
    clean = text_ev("The institute opened new laboratories in three cities.")
    c = claim("The institute closed two plants.", [clean])
    _, v, r = run([c], [clean])
    assert r[c.claim_id].quality["warning_codes"] == [] and v[c.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize("quality_aware", [True, False])
def test_table_numbers_with_warnings_stay_supported_and_are_qualified(quality_aware):
    t = demo_table()
    c = claim("The revenue for the North region was 1,234.5 USD million.", [t])
    _, v, r = run([c], [t], quality_aware=quality_aware)
    assert v[c.claim_id].status is ClaimStatus.SUPPORTED
    assert set(r[c.claim_id].quality["warning_codes"]) >= {"NO_TABLE_HEADER", "MISSING_UNIT"}
    assert ("qualification" in r[c.claim_id].quality_actions) is quality_aware


def test_explain_difference_kinds():
    assert explain_difference("Adjusted revenue was 4.2 bn", "Reported revenue was 3.9 bn") == \
        ["different definitions: ['adjusted'] vs ['reported']"]
    assert explain_difference("Revenue in 2025", "Revenue in 2025") == []
    assert explain_difference("full-time staff: 120", "headcount: 140") == \
        ["different populations: ['full-time'] vs ['headcount']"]
    assert "different versions" in explain_difference("Restated revenue", "Preliminary revenue")[0]
    assert explain_difference("Group revenue", "Segment revenue", kinds=("scope",)) == \
        ["different scopes: ['group'] vs ['segment']"]


def test_definition_difference_explains_a_cross_document_conflict():
    a = text_ev("Adjusted revenue reached 4.2 billion euros in 2025.", 0, tag="annual_report")
    b = text_ev("Reported revenue reached 3.9 billion euros in 2025.", 1, tag="press_release")
    c = claim("Adjusted revenue reached 4.2 billion euros in 2025.", [a])
    rep, v, _ = run([c], [a, b], {("4.2 billion", "4.2 billion"): E, ("3.9 billion", "4.2 billion"): C})
    assert v[c.claim_id].status is ClaimStatus.SUPPORTED
    resolved = [x for x in rep.final_answer.conflicts if x.is_resolved]
    assert resolved and "different definitions: ['adjusted'] vs ['reported']" in resolved[0].resolution
    assert rep.final_answer.overall_status is AnswerStatus.VERIFIED


def test_scope_difference_in_the_cited_evidence_is_not_a_contradiction():
    seg = text_ev("Segment revenue reached 3.9 billion euros in 2025.")
    c = claim("Group revenue reached 4.5 billion euros in 2025.", [seg])
    _, v, _ = run([c], [seg])
    assert v[c.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE      # not CONTRADICTED
    assert any("different scopes" in t for t in v[c.claim_id].decision_trace)


def test_unexplained_conflict_stays_unresolved_and_shows_both_sources():
    a = text_ev("Revenue reached 4.2 billion euros in 2025.", 0, tag="annual_report")
    b = text_ev("Revenue reached 3.9 billion euros in 2025.", 1, tag="press_release")
    c = claim("Revenue reached 4.2 billion euros in 2025.", [a])
    rep, v, _ = run([c], [a, b], {("4.2 billion", "4.2 billion"): E, ("3.9 billion", "4.2 billion"): C})
    conflict = next(x for x in rep.final_answer.conflicts if not x.is_resolved)
    assert conflict.values == ["4.2", "3.9"] and conflict.resolution is None
    line = next(t for t in v[c.claim_id].decision_trace if t.startswith("UNRESOLVED"))
    assert "annual_report.pdf p.1" in line and "press_release.pdf p.1" in line
    assert "no detectable period/unit/definition/scope/population/version difference" in line
