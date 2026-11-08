"""Known issue 50 (Phase 6 fix): a bare claimed number vs a column-scaled table value.

The three claims are verbatim the D-01 model's claims from the real-model API run (2026-11-06,
question "What was the revenue of the North region?" on the table_heavy demo PDF). Two of them were
falsely CONTRADICTED because the bare 1,234.5 was compared with 1,234,500,000 (USD m from the column
label) in base units. Mocked NLI only; no model, no LLM.
"""

from __future__ import annotations

import pytest

from verification_builders import FakeNLI, claim, config, contains_rule, demo_table, generated, pages_for
from trustqa.schemas.schema import AnswerStatus, ClaimStatus
from trustqa.verification.answer_verifier import AnswerVerifier
from trustqa.verification.numerical_validator import NumericalValidator, claim_unit_mentions, extract_quantities

REAL_E2E_CLAIMS = [
    "The revenue of the North region was 1,234.5 USD m.",
    "The revenue (USD m) for the North region is 1,234.5.",
    "The value in the 'Revenue (USD m)' column for the North region is 1,234.5.",
]


def verify(texts, *, quality_aware=True):
    t = demo_table()
    claims = [claim(x, [t], i) for i, x in enumerate(texts)]
    cfg = config(quality_aware=quality_aware)
    rep = AnswerVerifier(cfg, FakeNLI(contains_rule({})), pages=pages_for([t])).verify(
        generated("What was the revenue of the North region?", [t], claims), [t])
    return t, claims, rep, {v.claim_id: v for v in rep.final_answer.verifications}


def numbers(text):
    t = demo_table()
    v = NumericalValidator(config().verification)
    return v.check_claim(claim(text, [t]), [t], v.operands([t]))


@pytest.mark.parametrize("quality_aware", [True, False])
def test_the_three_real_e2e_claims_are_supported(quality_aware):
    t, claims, rep, v = verify(REAL_E2E_CLAIMS, quality_aware=quality_aware)
    for c in claims:
        r = v[c.claim_id]
        assert r.status is ClaimStatus.SUPPORTED, (c.text, r.decision_trace)
        assert r.supporting_evidence_ids == [t.evidence_id] and r.contradicting_evidence_ids == []
        ch = r.numerical_checks[0]
        assert ch.matches is True and ch.units_consistent is True
    assert rep.final_answer.overall_status is AnswerStatus.VERIFIED
    assert not rep.final_answer.conflicts


@pytest.mark.parametrize("text", REAL_E2E_CLAIMS[1:])
def test_bare_number_uses_the_unit_mentioned_in_the_claim_and_the_cell_as_written(text):
    r = numbers(text)
    assert r.all_matched and not r.failed
    ch = r.checks[0]
    assert (ch.claimed_value, ch.computed_value, ch.claimed_unit, ch.computed_unit) == (1234.5, 1234.5, "USD m",
                                                                                       "USD m")
    assert "as written" in ch.formula
    notes = " | ".join(ch.notes)
    assert "taken from the column label 'Revenue (USD m)'" in notes
    assert "taken from its mention elsewhere in the claim" in notes
    assert "the evidence unit 'USD m' was taken from the column" in notes


def test_unit_next_to_the_number_still_compares_in_base_units():
    ch = numbers(REAL_E2E_CLAIMS[0]).checks[0]
    assert ch.formula == "identity: claimed value = evidence value (base units)"
    assert ch.claimed_value == pytest.approx(1.2345e9) and ch.matches is True


@pytest.mark.parametrize("text", ["The revenue (USD m) for the North region is 1,300.",
                                  "The value in the 'Revenue (USD m)' column for the North region is 1,300.",
                                  "The revenue of the North region was 1,300 USD m."])
def test_a_truly_wrong_number_is_still_contradicted(text):
    _, claims, _, v = verify([text])
    r = v[claims[0].claim_id]
    assert r.status is ClaimStatus.CONTRADICTED
    ch = r.numerical_checks[0]
    assert ch.matches is False and ch.units_consistent is True
    assert numbers(text).outcomes[0].status == "mismatch"


@pytest.mark.parametrize("text", ["The revenue of the North region was 1,234.5 EUR m.",
                                  "The revenue (EUR m) for the North region is 1,234.5."])
def test_a_different_currency_is_still_caught(text):
    _, claims, _, v = verify([text])
    r = v[claims[0].claim_id]
    assert r.status is ClaimStatus.CONTRADICTED
    assert r.numerical_checks[0].units_consistent is False and r.numerical_checks[0].matches is False
    assert numbers(text).outcomes[0].status == "unit_mismatch"


def test_unknown_units_are_unverified_never_a_mismatch():
    # no unit anywhere in the claim: the value is compared as written, the unit stays unverified
    right = numbers("The North region revenue was 1,234.5.")
    assert right.all_matched
    ch = right.checks[0]
    assert ch.units_consistent is None and ch.claimed_value == 1234.5 and ch.computed_value == 1234.5
    assert any("not in base units" in n and "taken from the column" in n for n in ch.notes)
    wrong = numbers("The North region revenue was 1,300.")
    assert wrong.outcomes[0].status == "unverified_unit" and not wrong.failed
    assert wrong.checks[0].units_consistent is None and wrong.checks[0].matches is None
    _, claims, _, v = verify(["The North region revenue was 1,300."])
    assert v[claims[0].claim_id].status is ClaimStatus.INSUFFICIENT_EVIDENCE        # never CONTRADICTED


def test_arithmetic_with_a_bare_total_follows_the_same_rule():
    assert numbers("North and South had a combined revenue of 1,169.5.").all_matched      # 1,234.5 + (65), as written
    unknown = numbers("North and South had a combined revenue of 1,300.")
    assert unknown.outcomes[0].status == "unverified_arithmetic" and not unknown.failed
    known = numbers("North and South had a combined revenue (USD m) of 1,300.")
    assert known.outcomes[0].status == "arithmetic_error" and known.failed


def test_unit_mentions_exclude_units_attached_to_numbers():
    def mentions(text):
        return [raw for _, raw in claim_unit_mentions(text, extract_quantities(text))]

    assert mentions("The revenue (USD m) for the North region is 1,234.5.") == ["(USD m)"]
    assert mentions("The value in the 'Revenue (USD m)' column for the North region is 1,234.5.") == ["(USD m)"]
    assert mentions("The revenue of the North region was 1,234.5 USD m.") == []
    assert mentions("Research spending rose by USD 15 m.") == []
    assert mentions("South was (65) in total.") == []
