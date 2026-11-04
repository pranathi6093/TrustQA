"""Claim records from draft claims: citations, verbatim numbers, page references, decomposition modes."""

from __future__ import annotations

import pytest

from factories import ANSWER_ID
from generation_builders import FakeLLM, survey_evidence, table_evidence
from trustqa.exceptions import LLMOutputError
from trustqa.generation.claim_decomposer import (
    CLAIM_USES_FLAGGED_EVIDENCE,
    INVALID_CITATION,
    NUMBER_NOT_VERBATIM,
    PAGE_REFERENCE_IN_TEXT,
    UNCITED_CLAIM,
    UNIT_NOT_VERBATIM,
    ClaimDecomposer,
    build_claims,
    check_answer_text,
    number_tokens,
    unit_tokens,
)
from trustqa.generation.prompts import DraftClaim, render_evidence


@pytest.fixture
def ctx():
    return render_evidence([table_evidence(), survey_evidence()], 5000)      # E1 table, E2 survey


def claim(text, ids=("E1",), num=False):
    return DraftClaim(text=text, evidence_ids=list(ids), is_numerical=num)


def codes(warnings):
    return [w.code for w in warnings]


@pytest.mark.parametrize("text,expected", [
    ("North was 1,234.5 USD m and South (65) USD m.", ["1,234.5", "(65)"]),
    ("South was -65.", ["-65"]),
    ("East grew 12% to $4.2 in 2025.", ["12%", "$4.2", "2025"]),
    ("The survey recorded forty two stations.", ["forty two"]),
    ("Staff: 1O5 (OCR-suspect).", []),
    ("Q3-2025 results", ["2025"]),
])
def test_number_tokens(text, expected):
    assert number_tokens(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("North was 1,234.5 USD m.", ["USD m"]),
    ("North was 1,234.5 USD million.", ["USD million"]),
    ("South was (65) USD m.", ["USD m"]),
    ("Revenue rose 12 percent to 4.2 billion euros.", ["percent", "billion euros"]),
    ("Line 25 was EUR 125 in total.", ["EUR"]),
    ("Output was 1,000 MWh.", ["MWh"]),
    ("Staff was 120 in 2025 and East grew 12%.", []),            # "%" is part of the number token
    ("The survey recorded forty two stations.", []),
])
def test_unit_tokens(text, expected):
    assert unit_tokens(text) == expected


def test_unit_rewritten_is_flagged_not_fixed(ctx):
    """v1 defect: "USD m" became "USD million"."""
    claims, warnings = build_claims([claim("North revenue was 1,234.5 USD million.")], ANSWER_ID, "", ctx)
    flagged = [w for w in warnings if w.code == UNIT_NOT_VERBATIM]
    assert [(w.details["unit"], w.details["location"]) for w in flagged] == [("USD million", "claim")]
    assert NUMBER_NOT_VERBATIM not in codes(warnings) and claims[0].text.endswith("USD million.")
    _, ok = build_claims([claim("North revenue was 1,234.5 USD m.")], ANSWER_ID, "", ctx)
    assert UNIT_NOT_VERBATIM not in codes(ok)
    _, pct = build_claims([claim("East grew 12 percent.")], ANSWER_ID, "", ctx)   # evidence says "12%"
    assert [w.details["unit"] for w in pct if w.code == UNIT_NOT_VERBATIM] == ["percent"]


def test_answer_text_checked_against_claim_citations(ctx):
    claims, _ = build_claims([claim("North revenue was 1,234.5 USD m.")], ANSWER_ID, "", ctx)
    w = check_answer_text("North revenue was 1,234.5 USD million; the survey had 42 stations.", "q?", claims, ctx)
    assert [(x.code, x.details.get("token") or x.details.get("unit")) for x in w] == \
        [(NUMBER_NOT_VERBATIM, "42"), (UNIT_NOT_VERBATIM, "USD million")]
    assert all(x.details["location"] == "answer" and x.details["claim_id"] is None for x in w)
    assert check_answer_text("North revenue was 1,234.5 USD m.", "q?", claims, ctx) == []


def test_verbatim_numbers_pass(ctx):
    claims, warnings = build_claims(
        [claim("The revenue of the North region was 1,234.5 USD m.", num=True),
         claim("The revenue of the South region was (65) USD m.", num=True),
         claim("The field survey recorded forty two stations in total.", ("E2",))], ANSWER_ID, "", ctx)
    assert NUMBER_NOT_VERBATIM not in codes(warnings)
    assert [c.is_numerical for c in claims] == [True, True, True]          # number words count as numerical


def test_accounting_negative_rewritten_as_minus_is_flagged(ctx):
    """Benchmark failure of the 7B candidate: "(65)" became "-65"."""
    _, warnings = build_claims([claim("The revenue of the South region was -65 USD m.")], ANSWER_ID, "", ctx)
    flagged = [w for w in warnings if w.code == NUMBER_NOT_VERBATIM]
    assert [w.details["token"] for w in flagged] == ["-65"]


def test_number_words_rewritten_as_digits_are_flagged(ctx):
    """Benchmark observation for the 4B model: "forty two" became "42" in the answer."""
    _, warnings = build_claims([claim("The field survey recorded 42 stations.", ("E2",))], ANSWER_ID, "", ctx)
    assert [w.details["token"] for w in warnings if w.code == NUMBER_NOT_VERBATIM] == ["42"]


def test_number_must_be_in_the_cited_evidence_not_just_any(ctx):
    _, warnings = build_claims([claim("North revenue was 1,234.5 USD m.", ("E2",))], ANSWER_ID, "", ctx)
    assert NUMBER_NOT_VERBATIM in codes(warnings)


def test_invented_citation_dropped_and_uncited_claim_flagged(ctx):
    claims, warnings = build_claims(
        [claim("North revenue was 1,234.5 USD m.", ("E1", "E7", "e1")),
         claim("Profit was strong.", ("E9", "page 3"))], ANSWER_ID, "", ctx)
    assert claims[0].cited_evidence_ids == [ctx.aliases["E1"]]               # deduplicated, E7 dropped
    assert claims[1].cited_evidence_ids == []
    assert codes(warnings).count(INVALID_CITATION) == 3 and UNCITED_CLAIM in codes(warnings)
    assert all(c.claim_id == f"{ANSWER_ID}_CL{i}" for i, c in enumerate(claims))


def test_page_reference_flagged_and_flagged_evidence_noted(ctx):
    _, warnings = build_claims([claim("On page 7, North revenue was 1,234.5 USD m.")], ANSWER_ID, "", ctx)
    assert PAGE_REFERENCE_IN_TEXT in codes(warnings)
    noted = next(w for w in warnings if w.code == CLAIM_USES_FLAGGED_EVIDENCE)
    assert noted.details["codes"] == ["MISSING_UNIT", "NO_TABLE_HEADER"] and noted.severity.value == "info"


def test_offsets_and_empty_claims(ctx):
    answer = "The revenue of the North region was 1,234.5 USD m. Nothing else."
    claims, warnings = build_claims([claim("The revenue of the North region was 1,234.5 USD m."), claim("  ")],
                                    ANSWER_ID, answer, ctx)
    assert len(claims) == 1 and (claims[0].answer_char_start, claims[0].answer_char_end) == (0, 50)
    assert answer[0:50] == claims[0].text and "EMPTY_CLAIM" in codes(warnings)
    other, _ = build_claims([claim("Not in the answer text.")], ANSWER_ID, answer, ctx)
    assert other[0].answer_char_start is None


def test_inline_mode_makes_no_call(ctx):
    llm = FakeLLM()
    claims, _, responses = ClaimDecomposer("inline", llm).decompose(
        "q", "North was 1,234.5 USD m.", [claim("North was 1,234.5 USD m.")], ANSWER_ID, ctx)
    assert len(claims) == 1 and responses == [] and llm.requests == []


def test_llm_mode_uses_a_second_call(ctx):
    llm = FakeLLM({"claims": [{"text": "North revenue was 1,234.5 USD m.", "evidence_ids": ["E1"],
                               "is_numerical": True}]})
    claims, warnings, responses = ClaimDecomposer("llm", llm).decompose(
        "q", "North revenue was 1,234.5 USD m.", [], ANSWER_ID, ctx)
    assert [r.purpose for r in responses] == ["decompose"] and llm.requests[0].purpose == "decompose"
    assert claims[0].cited_evidence_ids == [ctx.aliases["E1"]] and warnings[-1].code == CLAIM_USES_FLAGGED_EVIDENCE
    with pytest.raises(LLMOutputError):
        ClaimDecomposer("llm", FakeLLM("{bad")).decompose("q", "answer", [], ANSWER_ID, ctx)


def test_mode_validation():
    with pytest.raises(ValueError):
        ClaimDecomposer("other")
    with pytest.raises(ValueError):
        ClaimDecomposer("llm", None)
