"""Times of day are one quantity each ("8:00 AM" is never the numbers 8 and 0), and binding a claim to its
evidence ignores accents and plural/verb -s ("café opens" binds to "Cafe ... open")."""

from __future__ import annotations

from verification_builders import E, FakeNLI, claim, config, generated, pages_for, text_ev
from trustqa.schemas.schema import AnswerStatus
from trustqa.verification.answer_verifier import AnswerVerifier
from trustqa.verification.numerical_validator import content_words, extract_quantities

HOURS = ("2. Opening hours\nAll branches open at 7:00 AM and close at 10:00 PM, Monday to Saturday. On Sundays we "
         "open at\n8:00 AM and close at 9:00 PM. We are closed on Diwali day.")


def test_times_are_single_quantities_in_minutes():
    qs = extract_quantities("Open 8:00 AM, close 9 pm, kitchen 21:30, bake before 6:30 a.m., ratio 3.5")
    assert [(q.raw, q.value, q.unit.family) for q in qs] == [
        ("8:00 AM", 480.0, "clock"), ("9 pm", 1260.0, "clock"), ("21:30", 1290.0, "clock"),
        ("6:30 a.m.", 390.0, "clock"), ("3.5", 3.5, None)]
    assert extract_quantities("8 AM")[0].value == extract_quantities("08:00")[0].value


def test_accents_fold():
    assert "cafe" in content_words("The café opens")


def _status(text: str):
    ev = text_ev(HOURS, 0)
    c = claim(text, [ev], 0, numerical=True)
    rep = AnswerVerifier(config(), FakeNLI(lambda p, h: E), pages=pages_for([ev])).verify(
        generated("q", [ev], [c]), [ev])
    return rep.final_answer.overall_status


def test_correct_time_is_verified_and_a_wrong_time_is_not():
    assert _status("The café opens at 8:00 AM on Sundays.") == AnswerStatus.VERIFIED
    assert _status("The café opens at 8 AM on Sundays.") == AnswerStatus.VERIFIED
    assert _status("The café opens at 9:00 AM on Sundays.") != AnswerStatus.VERIFIED
