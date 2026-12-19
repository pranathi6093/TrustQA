"""Answer verification scenarios with a mocked NLI model (no network, no LLM)."""

from __future__ import annotations

import pytest

from verification_builders import (
    C,
    E,
    FakeNLI,
    claim,
    config,
    contains_rule,
    demo_table,
    flag,
    generated,
    pages_for,
    table_ev,
    text_ev,
)
from trustqa.schemas.schema import AnswerStatus, ClaimStatus, FinalAnswer, NLILabel
from trustqa.verification.answer_verifier import NLI_PAIR_TRUNCATED, AnswerVerifier, verify_answer

LAB = text_ev("The institute opened three new laboratories in Lyon, Graz and Porto.", 0, tag="research")
RESEARCH = table_ev(["Department", "2024", "2025"], [["Research", "50", "65"]], 1, units=[None, "EUR m", "EUR m"])


def verify(claims, evidence, rule=None, *, cfg=None, nli=None, warnings=(), pages=None, stale=None, **kw):
    nli = nli or FakeNLI(contains_rule(rule or {}))
    g = generated("q?", evidence, claims, warnings=warnings, **kw)
    rep = AnswerVerifier(cfg or config(), nli, pages=pages or pages_for(evidence)).verify(g, evidence, stale)
    return rep, {v.claim_id: v for v in rep.final_answer.verifications}


def test_verified_answer_text_and_table_claims():
    c0 = claim("The institute opened three new laboratories.", [LAB], 0)
    c1 = claim("Research spending was EUR 65 m in 2025.", [RESEARCH], 1)
    rep, v = verify([c0, c1], [LAB, RESEARCH], {("laboratories", "laboratories"): E})
    fa = rep.final_answer
    assert fa.overall_status is AnswerStatus.VERIFIED and not fa.abstained
    assert v[c0.claim_id].status is ClaimStatus.SUPPORTED and v[c1.claim_id].status is ClaimStatus.SUPPORTED
    assert v[c1.claim_id].numerical_checks[0].matches is True
    assert all(x.validation.is_valid for x in fa.citations)
    assert fa.confidence is None and fa.calibration_method is None        # uncalibrated: never a probability
    assert rep.score_method == "uncalibrated-heuristic-v1" and "UNCALIBRATED" in rep.thresholds["note"]
    assert all(0 < r.score <= 1 for r in rep.claims) and rep.answer_score == min(r.score for r in rep.claims)
    FinalAnswer.model_validate_json(fa.model_dump_json())                  # contract round trip


def test_arithmetic_error_is_contradicted_and_the_answer_abstains():
    c = claim("Research spending rose 20% from 2024 to 2025.", [RESEARCH])
    rep, v = verify([c], [RESEARCH])
    assert v[c.claim_id].status is ClaimStatus.CONTRADICTED
    assert v[c.claim_id].contradicting_evidence_ids == [RESEARCH.evidence_id]
    assert any("arithmetic error: claimed 20, computed 30" in n for ch in v[c.claim_id].numerical_checks
               for n in ch.notes)
    fa = rep.final_answer
    assert fa.overall_status is AnswerStatus.INSUFFICIENT_EVIDENCE and fa.abstained
    assert "contradicted" in fa.abstention_reason


def test_unsupported_claim_abstains():
    c = claim("The institute closed two plants.", [LAB])
    rep, v = verify([c], [LAB])                                               # NLI: neutral everywhere
    assert v[c.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE
    assert rep.final_answer.overall_status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert rep.final_answer.citations[0].validation.supports_claim is False


def test_invalid_citation_prevents_verified():
    other = text_ev("Three new laboratories opened in Lyon, Graz and Porto.", 2, tag="news")
    c = claim("Three new laboratories opened.", [LAB, other])
    rep, v = verify([c], [LAB, other], {("Three new laboratories opened in", "laboratories"): E})
    assert v[c.claim_id].status is ClaimStatus.SUPPORTED
    cits = {x.evidence_id: x for x in rep.final_answer.citations}
    assert cits[other.evidence_id].validation.is_valid and not cits[LAB.evidence_id].validation.is_valid
    assert rep.final_answer.overall_status is AnswerStatus.PARTIALLY_SUPPORTED     # one citation does not support


def test_contradictory_documents_give_an_unresolved_conflict():
    a = text_ev("Revenue reached 4.2 billion euros in 2025.", 0, tag="annual_report")
    b = text_ev("Revenue reached 3.9 billion euros in 2025.", 1, tag="press_release")
    c = claim("Revenue reached 4.2 billion euros in 2025.", [a])
    rep, v = verify([c], [a, b], {("4.2 billion", "4.2 billion"): E, ("3.9 billion", "4.2 billion"): C})
    ver = v[c.claim_id]
    assert ver.status is ClaimStatus.INSUFFICIENT_EVIDENCE
    assert ver.supporting_evidence_ids == [a.evidence_id] and b.evidence_id in ver.contradicting_evidence_ids
    conflicts = [x for x in rep.final_answer.conflicts if not x.is_resolved]
    assert conflicts and set(conflicts[0].evidence_ids) == {a.evidence_id, b.evidence_id}
    assert any("cross-document conflict" in t for t in ver.decision_trace)
    assert rep.final_answer.overall_status is AnswerStatus.INSUFFICIENT_EVIDENCE


def test_different_reporting_periods_are_not_a_contradiction():
    a = text_ev("Revenue reached 4.2 billion euros in 2024.", 0, tag="report_2024")
    b = text_ev("Revenue reached 4.6 billion euros in 2025.", 1, tag="report_2025")
    c = claim("Revenue reached 4.6 billion euros in 2025.", [b])
    rep, v = verify([c], [a, b], {("4.6 billion", "4.6 billion"): E})
    assert v[c.claim_id].status is ClaimStatus.SUPPORTED
    resolved = [x for x in rep.final_answer.conflicts if x.is_resolved]
    assert resolved and resolved[0].resolution.startswith("different reporting periods")
    assert rep.final_answer.overall_status is AnswerStatus.VERIFIED             # resolved conflicts are allowed


def test_different_units():
    eur = text_ev("Revenue reached 4.2 billion euros in 2025.")
    wrong = claim("Revenue reached 4.2 billion dollars in 2025.", [eur])
    _, v = verify([wrong], [eur])
    assert v[wrong.claim_id].status is ClaimStatus.CONTRADICTED
    assert v[wrong.claim_id].numerical_checks[0].units_consistent is False
    scaled = claim("Revenue reached 4,200 million euros in 2025.", [eur])
    _, v = verify([scaled], [eur], {("4.2 billion", "4,200 million"): E})
    assert v[scaled.claim_id].status is ClaimStatus.SUPPORTED


def test_missing_evidence_and_no_claims_abstain():
    rep, _ = verify([], [])
    fa = rep.final_answer
    assert fa.overall_status is AnswerStatus.INSUFFICIENT_EVIDENCE and fa.abstained
    assert "no claims" in fa.abstention_reason


def test_low_score_abstains_on_the_claim():
    weak = text_ev("The institute opened new laboratories.", 0, ocr=0.40,
                   warnings=("LOW_OCR_CONFIDENCE", "GARBAGE_TEXT_LAYER", "PARSER_FALLBACK"))
    c = claim("The institute opened new laboratories.", [weak])          # no number: the score rule decides
    nli = FakeNLI(contains_rule({("laboratories", "laboratories"): E}), confidence=0.75)
    rep, v = verify([c], [weak], nli=nli)
    assert v[c.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE
    assert any("below verification.min_claim_score" in t for t in v[c.claim_id].decision_trace)
    assert {w.code for w in v[c.claim_id].quality_warnings} >= {"LOW_OCR_CONFIDENCE", "GARBAGE_TEXT_LAYER"}


def test_phase5_flags_need_a_deterministic_proof():
    t = demo_table()
    c0 = claim("The revenue for the North region was 1,234.5 USD million.", [t], 0)
    c1 = claim("The revenue for the South region was -65 USD m.", [t], 1)
    flags = [flag("UNIT_NOT_VERBATIM", c0.claim_id, "USD million"), flag("NUMBER_NOT_VERBATIM", c1.claim_id, "-65")]
    rep, v = verify([c0, c1], [t], warnings=flags)
    for c in (c0, c1):
        assert v[c.claim_id].status is ClaimStatus.SUPPORTED
        assert any("resolved by deterministic proof" in x for x in v[c.claim_id].decision_trace)
    assert any("unit equivalence" in n for n in v[c0.claim_id].numerical_checks[0].notes)
    assert any("accounting negative" in n for n in v[c1.claim_id].numerical_checks[0].notes)
    unproven = claim("Revenue was 1,234.5 USD million.", [t], 2)                 # no row label: cannot bind
    _, v = verify([unproven], [t], warnings=[flag("UNIT_NOT_VERBATIM", unproven.claim_id, "USD million")])
    assert v[unproven.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE


def test_ocr_suspect_cell_cannot_support():
    t = demo_table()
    c = claim("South had 105 staff.", [t])
    _, v = verify([c], [t])
    assert v[c.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE


def test_truncated_pair_is_never_support():
    long = text_ev("The institute opened three new laboratories. " + "Filler sentence about staffing. " * 60)
    c = claim("The institute opened three new laboratories.", [long])
    nli = FakeNLI(contains_rule({("laboratories", "laboratories"): E}), max_length=64)
    rep, v = verify([c], [long], nli=nli)
    assert v[c.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE
    assert NLI_PAIR_TRUNCATED in [w.code for w in rep.final_answer.warnings]
    assert all(r.premise_truncated for r in v[c.claim_id].nli_results) and rep.nli["truncated_pairs"] == 1


def test_multi_premise_concatenation_within_the_limit():
    a = text_ev("The laboratory in Lyon opened in March.", 0, tag="lyon")
    b = text_ev("The laboratory in Graz opened in May.", 1, tag="graz")
    c = claim("Laboratories opened in Lyon in March and in Graz in May.", [a, b])
    rule = lambda p, h: E if ("Lyon" in p and "Graz" in p) else None      # only both together entail
    rep, v = verify([c], [a, b], nli=FakeNLI(rule))
    ver = v[c.claim_id]
    assert ver.status is ClaimStatus.SUPPORTED
    joint = [r for r in ver.nli_results if r.premise_strategy == "concatenated"]
    assert joint and set(joint[0].evidence_ids) == {a.evidence_id, b.evidence_id} and joint[0].label is NLILabel.ENTAILMENT
    rep2, v2 = verify([c], [a, b], nli=FakeNLI(rule, max_length=20))      # the joint pair would be truncated
    assert v2[c.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE


def test_stale_evidence_invalidates_citations():
    c = claim("Research spending was EUR 65 m in 2025.", [RESEARCH])
    rep, _ = verify([c], [RESEARCH], stale={RESEARCH.evidence_id: "OTHER_INDEX_BUILD"})
    assert rep.final_answer.citations[0].validation.is_stale
    assert rep.final_answer.overall_status is AnswerStatus.PARTIALLY_SUPPORTED   # claim true, citation stale
    assert "STALE_EVIDENCE" in [w.code for w in rep.final_answer.warnings]


def test_nli_is_batched_and_cpu_time_reported():
    c0 = claim("The institute opened three new laboratories.", [LAB], 0)
    c1 = claim("Research spending was EUR 65 m in 2025.", [RESEARCH], 1)
    nli = FakeNLI()
    rep, _ = verify([c0, c1], [LAB, RESEARCH], nli=nli)
    assert len(nli.calls) == 1 and len(nli.calls[0]) == 4                   # 2 claims x 2 evidence, one batch
    assert rep.nli["pairs"] == 4 and "cpu_seconds_per_claim" in rep.nli
    assert rep.nli["id2label"] == {0: "neutral", 1: "CONTRADICTION", 2: "Entailment"}


def test_retrieval_models_released_before_nli_only_when_configured():
    calls = []
    g = generated("q?", [LAB], [claim("The institute opened three new laboratories.", [LAB])])
    AnswerVerifier(config(), FakeNLI(), pages=pages_for([LAB]), release_models=lambda: calls.append(1)).verify(g, [LAB])
    assert calls == [1]
    AnswerVerifier(config(unload_retrieval_models=False), FakeNLI(), pages=pages_for([LAB]),
                   release_models=lambda: calls.append(2)).verify(g, [LAB])
    assert calls == [1]


def test_no_llm_is_ever_called(monkeypatch):
    from trustqa.generation import llm_client

    def boom(*a, **k):
        raise AssertionError("verification must never call the LLM")

    monkeypatch.setattr(llm_client.OllamaClient, "complete", boom)
    monkeypatch.setattr(llm_client.OllamaClient, "__init__", boom)
    c = claim("Research spending was EUR 65 m in 2025.", [RESEARCH])
    fa = verify_answer(generated("q?", [RESEARCH], [c]), [RESEARCH], config(), nli=FakeNLI(),
                       pages=pages_for([RESEARCH]))
    assert fa.overall_status is AnswerStatus.VERIFIED


def test_generator_conflicts_are_kept():
    from trustqa.ids import make_conflict_id
    from trustqa.schemas.schema import ConflictRecord
    from factories import ANSWER_ID

    a = text_ev("Staff in 2025: 120.", 0, tag="a")
    b = text_ev("Staff in 2025: 125.", 1, tag="b")
    gen_conflict = ConflictRecord(conflict_id=make_conflict_id(ANSWER_ID, 0), evidence_ids=[a.evidence_id, b.evidence_id],
                                  attribute="staff in 2025", values=["120", "125"])
    c = claim("Staff in 2025 was 120.", [a])
    rep, _ = verify([c], [a, b], conflicts=[gen_conflict])
    assert rep.final_answer.conflicts[0] == gen_conflict
    assert rep.final_answer.overall_status is not AnswerStatus.VERIFIED


def test_uncited_nli_contradiction_can_be_switched_off_but_numbers_still_conflict():
    enc = text_ev("The encoder is composed of a stack of six identical layers.", 0, tag="enc")
    dec = text_ev("The decoder is also composed of a stack of identical layers with a third sub-layer.", 1, tag="dec")
    c = claim("The encoder has six identical layers.", [enc])
    rule = {("The encoder is", "encoder"): E, ("The decoder", "encoder"): C}
    _, v = verify([c], [enc, dec], rule)                                      # default: any retrieved passage
    assert v[c.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE
    rep, v = verify([c], [enc, dec], rule, cfg=config(uncited_nli_conflicts=False))
    assert v[c.claim_id].status is ClaimStatus.SUPPORTED
    assert any("did not cite; ignored" in t for t in v[c.claim_id].decision_trace)
    # a numerical mismatch from an uncited passage is deterministic and still a conflict
    a = text_ev("Revenue reached 4.2 billion euros in 2025.", 0, tag="annual_report")
    b = text_ev("Revenue reached 3.9 billion euros in 2025.", 1, tag="press_release")
    c2 = claim("Revenue reached 4.2 billion euros in 2025.", [a])
    _, v = verify([c2], [a, b], {("4.2 billion", "4.2 billion"): E}, cfg=config(uncited_nli_conflicts=False))
    assert v[c2.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE


def test_numeric_text_support_without_entailment_only_when_configured():
    ev = text_ev("On the WMT 2014 English-to-French task, our model establishes a BLEU score of 41.8.", 0, tag="mt")
    c = claim("The big Transformer achieves a BLEU score of 41.8 on WMT 2014 English-to-French.", [ev], numerical=True)
    _, v = verify([c], [ev])                                                  # NLI neutral: default needs entailment
    assert v[c.claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE
    rep, v = verify([c], [ev], cfg=config(numeric_text_support="not_contradicted"))
    assert v[c.claim_id].status is ClaimStatus.SUPPORTED
    assert rep.claims[0].semantic_score >= 0.5
    # ... but never when a premise stating the value contradicts the claim
    _, v = verify([c], [ev], {("41.8", "41.8"): C}, cfg=config(numeric_text_support="not_contradicted"))
    assert v[c.claim_id].status is not ClaimStatus.SUPPORTED
