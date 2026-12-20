"""Grouped numbers in evidence ("1,240", "9,500", Indian "1,00,000") are values, not two numbers or "unknown
format", so a claim that repeats them verbatim is verified and a different number is not."""

from __future__ import annotations

from verification_builders import E, FakeNLI, claim, config, generated, pages_for, text_ev
from trustqa.ingestion.numbers import parse_number
from trustqa.schemas.schema import AnswerStatus
from trustqa.verification.answer_verifier import AnswerVerifier
from trustqa.verification.numerical_validator import extract_quantities

FLEET = "The company operates a fleet of 1,240 electric delivery vans across 18 cities."


def test_grouped_numbers_in_evidence_text():
    vals = lambda t: [q.value for q in extract_quantities(t, locale=None)]
    assert vals(FLEET) == [1240.0, 18.0]
    assert vals("1,00,000 trees, 9,500 staff and 12,34,567 rupees") == [100000.0, 9500.0, 1234567.0]
    assert vals("Umsatz 3,5 Mio, 1,240 Stück") == [3.5, 1.24]           # a German text keeps its decimal comma
    assert parse_number("1,00,000", "en").value == 100000.0


def _status(text: str):
    ev = text_ev(FLEET, 0)
    rep = AnswerVerifier(config(), FakeNLI(lambda p, h: E), pages=pages_for([ev])).verify(
        generated("q", [ev], [claim(text, [ev], 0, numerical=True)]), [ev])
    return rep.final_answer.overall_status


def test_fleet_claim_verified_and_wrong_count_rejected():
    assert _status("Greenleaf operates a fleet of 1,240 electric delivery vans.") == AnswerStatus.VERIFIED
    assert _status("The company operates 1240 electric vans.") == AnswerStatus.VERIFIED
    assert _status("Greenleaf operates a fleet of 1,420 electric delivery vans.") != AnswerStatus.VERIFIED
