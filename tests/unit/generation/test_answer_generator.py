"""AnswerGenerator with a scripted fake LLM: grounding, derived status, malformed output, memory."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from factories import QUERY_ID
from generation_builders import (
    DIGEST,
    MODEL,
    OLLAMA_VERSION,
    FakeLLM,
    answer_json,
    gen_config,
    make_evidence,
    survey_evidence,
    table_evidence,
)
from trustqa.exceptions import GenerationError, LLMOutputError, StaleEvidenceError
from trustqa.generation.answer_generator import (
    CONFLICT_NOT_STRUCTURED,
    FRESHNESS_NOT_CHECKED,
    NO_EVIDENCE,
    STATUS_MISMATCH,
    AnswerGenerator,
    DraftStatus,
    GeneratedAnswer,
    generate_answer,
)
from trustqa.generation.claim_decomposer import NUMBER_NOT_VERBATIM, UNIT_NOT_VERBATIM

NORTH = "The revenue of the North region was 1,234.5 USD m."
SOUTH = "The revenue of the South region was (65) USD m."
TABLE_ANSWER = answer_json(f"{NORTH} {SOUTH}", claims=((NORTH, ["E1"], True), (SOUTH, ["E1"], True)),
                           notes=("The table has no header row; the unit comes from a body cell.",))


class Fresh:
    def __init__(self, exc=None):
        self.seen, self.exc = [], exc

    def __call__(self, evidence):
        self.seen.append([e.evidence_id for e in evidence])
        if self.exc:
            raise self.exc


def make(llm, fresh=None, **gen):
    return AnswerGenerator(gen_config(**gen), llm, assert_current=fresh or Fresh())


def test_grounded_answer_maps_claims_to_real_evidence_and_records_metadata():
    t, s = table_evidence(), survey_evidence()
    llm, fresh = FakeLLM(TABLE_ANSWER), Fresh()
    out = make(llm, fresh).generate("What was the revenue of the North and South regions?", [t, s])
    assert out.status is DraftStatus.ANSWERED and out.status_mismatch is False
    assert [c.text for c in out.claims] == [NORTH, SOUTH]
    assert all(c.cited_evidence_ids == [t.evidence_id] and c.is_numerical for c in out.claims)
    assert out.claims[1].answer_char_start == len(NORTH) + 1
    assert out.evidence_aliases == {"E1": t.evidence_id, "E2": s.evidence_id}
    assert out.query_id == QUERY_ID and out.index_build_id == t.index_build_id
    assert fresh.seen == [[t.evidence_id, s.evidence_id]]
    assert NUMBER_NOT_VERBATIM not in [w.code for w in out.warnings]
    g = out.generation
    assert (g.provider, g.model_id, g.prompt_version, g.temperature, g.max_output_tokens) == \
        ("ollama", MODEL, "v2", 0.0, 2048)
    assert g.api_version == f"ollama {OLLAMA_VERSION}"
    x = g.extra_params
    assert (x["seed"], x["num_ctx"], x["num_predict"], x["model_digest"], x["ollama_version"]) == \
        (42, 8192, 2048, DIGEST, OLLAMA_VERSION)
    assert x["llm_calls"] == 1 == out.llm_calls and x["cache_hits"] == 0 and len(x["calls"]) == 1
    assert (g.input_tokens, g.output_tokens) == (800, 120)
    assert llm.unloads == 1                                                       # D-05: unloaded afterwards


def test_extraction_warnings_recorded_whatever_the_model_says():
    t, s = table_evidence(), survey_evidence()
    silent = answer_json(f"{NORTH}", claims=((NORTH, ["E1"], True),))           # model mentions no problem
    out = make(FakeLLM(silent)).generate("q?", [t, s])
    assert [w.code for w in out.evidence_quality[t.evidence_id]] == ["NO_TABLE_HEADER", "MISSING_UNIT"]
    assert s.evidence_id not in out.evidence_quality                             # OCR alone is not a warning
    assert out.uncertainty_notes == []
    req = FakeLLM(silent)
    make(req).generate("q?", [t, s])
    assert ('quality="NO_TABLE_HEADER (page 1): NO_TABLE_HEADER on this item; MISSING_UNIT (page 1): '
            'MISSING_UNIT on this item"') in req.requests[0].user
    assert "OCR text (tesseract_ocr; min confidence 0.62)" in req.requests[0].user


def test_status_is_derived_and_model_status_mismatch_flagged():
    """Benchmark: both candidates said insufficient_evidence while answering."""
    wrong = answer_json(NORTH, claims=((NORTH, ["E1"], True),), status="insufficient_evidence")
    out = make(FakeLLM(wrong)).generate("q?", [table_evidence()])
    assert out.status is DraftStatus.ANSWERED and out.model_reported_status == "insufficient_evidence"
    assert out.status_mismatch is True and STATUS_MISMATCH in [w.code for w in out.warnings]
    partial = answer_json(NORTH, claims=((NORTH, ["E1"], True),), status="partially_answered")
    assert make(FakeLLM(partial)).generate("q?", [table_evidence()]).status_mismatch is False
    claims_free = answer_json("The evidence does not say.", status="answered")
    out = make(FakeLLM(claims_free)).generate("q?", [table_evidence()])
    assert out.status is DraftStatus.INSUFFICIENT_EVIDENCE and out.status_mismatch is True


def test_insufficient_evidence_answer():
    abstain = answer_json("The provided evidence does not answer the question.",
                          notes=("No passage reports net profit.",), status="insufficient_evidence")
    out = make(FakeLLM(abstain)).generate("What was the net profit?", [survey_evidence()])
    assert out.status is DraftStatus.INSUFFICIENT_EVIDENCE and out.claims == [] and not out.status_mismatch
    assert out.uncertainty_notes == ["No passage reports net profit."]


def test_empty_answer_with_claims_is_malformed_and_model_still_unloaded():
    """Benchmark: the 7B candidate left `answer` empty in 4 of 6 calls."""
    llm = FakeLLM(answer_json("", claims=((NORTH, ["E1"], True),)))
    with pytest.raises(LLMOutputError, match="answer is empty"):
        make(llm).generate("q?", [table_evidence()])
    assert llm.unloads == 1


@pytest.mark.parametrize("content", ["no json at all", '{"answer": "x"}'])
def test_malformed_output_raises_and_unloads(content):
    llm = FakeLLM(content)
    with pytest.raises(LLMOutputError):
        make(llm).generate("q?", [table_evidence()])
    assert llm.unloads == 1


def test_truncated_output_raises():
    with pytest.raises(LLMOutputError, match="truncated"):
        make(FakeLLM(TABLE_ANSWER, done_reason="length")).generate("q?", [table_evidence()])


def test_numbers_reformatted_by_the_model_are_flagged_not_fixed():
    bad = answer_json("South was -65 USD m and the survey had 42 stations.",
                      claims=(("South was -65 USD m.", ["E1"], True), ("The survey recorded 42 stations.", ["E2"], True)))
    out = make(FakeLLM(bad)).generate("q?", [table_evidence(), survey_evidence()])
    flagged = [(w.details["location"], w.details["token"]) for w in out.warnings if w.code == NUMBER_NOT_VERBATIM]
    assert flagged == [("claim", "-65"), ("claim", "42"), ("answer", "-65"), ("answer", "42")]
    assert [c.text for c in out.claims] == ["South was -65 USD m.", "The survey recorded 42 stations."]


def test_answer_text_is_checked_even_when_claims_are_verbatim():
    """v1 defect: the answer said "USD million" while the claims kept "USD m"."""
    answer = "The North region had 1,234.5 USD million and the South region -65 USD m."
    out = make(FakeLLM(answer_json(answer, claims=((NORTH, ["E1"], True), (SOUTH, ["E1"], True))))).generate(
        "q?", [table_evidence()])
    by_loc = {(w.code, w.details["location"]): w for w in out.warnings
              if w.code in (NUMBER_NOT_VERBATIM, UNIT_NOT_VERBATIM)}
    assert set(by_loc) == {(UNIT_NOT_VERBATIM, "answer"), (NUMBER_NOT_VERBATIM, "answer")}
    assert by_loc[(UNIT_NOT_VERBATIM, "answer")].details["unit"] == "USD million"
    assert by_loc[(NUMBER_NOT_VERBATIM, "answer")].details["token"] == "-65"
    assert out.answer_text == answer                                              # flagged, never corrected


def test_values_restated_from_the_question_are_not_flagged():
    abstain = answer_json("The evidence does not report net profit for 2026.", status="insufficient_evidence")
    out = make(FakeLLM(abstain)).generate("What was the net profit in 2026?", [survey_evidence()])
    assert NUMBER_NOT_VERBATIM not in [w.code for w in out.warnings]


def test_prompt_version_must_match_the_prompts_module():
    from trustqa.exceptions import ConfigError
    with pytest.raises(ConfigError, match="prompt_version"):
        AnswerGenerator(gen_config(prompt_version="v1"), FakeLLM())


def test_conflicts_become_records_or_notes():
    a = make_evidence("Staff in 2025: 120.", 0)
    b = make_evidence("Staff in 2025: 125.", 1)
    out = make(FakeLLM(answer_json("Sources disagree: 120 vs 125.", claims=(("Staff in 2025 was 120.", ["E1"], True),),
                                   conflicts=(("staff in 2025", ["120", "125"], ["E1", "E2"]),),
                                   status="conflicting_evidence"))).generate("Staff?", [a, b])
    assert out.status is DraftStatus.CONFLICTING_EVIDENCE and not out.status_mismatch
    c = out.conflicts[0]
    assert c.evidence_ids == [a.evidence_id, b.evidence_id] and c.values == ["120", "125"]
    assert c.conflict_id == f"{out.answer_id}_CF0"
    weak = make(FakeLLM(answer_json("Unclear.", conflicts=(("staff", ["120"], ["E1", "E5"]),),
                                    status="conflicting_evidence"))).generate("Staff?", [a, b])
    assert weak.conflicts == [] and CONFLICT_NOT_STRUCTURED in [w.code for w in weak.warnings]
    assert weak.uncertainty_notes == ["Reported conflict (staff): 120"]


def test_no_evidence_means_no_call():
    llm = FakeLLM()
    out = make(llm).generate("What was the net profit?", [])
    assert out.status is DraftStatus.INSUFFICIENT_EVIDENCE and out.llm_calls == 0 and llm.requests == []
    assert NO_EVIDENCE in [w.code for w in out.warnings] and llm.unloads == 0


def test_evidence_that_cannot_fit_means_no_call():
    llm = FakeLLM()
    huge = make_evidence("word " * 20000, 0)
    out = make(llm).generate("q?", [huge])
    assert out.omitted_evidence_ids == [huge.evidence_id] and llm.requests == []
    assert out.status is DraftStatus.INSUFFICIENT_EVIDENCE


def test_budget_keeps_the_prompt_under_num_ctx_minus_num_predict():
    evs = [make_evidence(f"Paragraph {i}. " + "alpha beta gamma " * 250, i) for i in range(8)]
    llm = FakeLLM(answer_json("Nothing relevant.", status="insufficient_evidence"))
    out = make(llm).generate("q?", evs)
    assert out.omitted_evidence_ids and len(out.evidence_ids) + len(out.omitted_evidence_ids) == 8
    assert llm.requests[0].estimated_prompt_tokens() <= 8192 - 2048


def test_stale_evidence_stops_before_the_model():
    llm = FakeLLM(TABLE_ANSWER)
    stale = StaleEvidenceError("stale", details={"stale": [{"reason": "OTHER_INDEX_BUILD"}]})
    with pytest.raises(StaleEvidenceError):
        make(llm, Fresh(stale)).generate("q?", [table_evidence()])
    assert llm.requests == []


def test_freshness_not_checked_is_recorded():
    out = AnswerGenerator(gen_config(), FakeLLM(TABLE_ANSWER)).generate("q?", [table_evidence()])
    assert FRESHNESS_NOT_CHECKED in [w.code for w in out.warnings]


def test_input_validation():
    gen = make(FakeLLM())
    with pytest.raises(GenerationError):
        gen.generate("  ", [table_evidence()])
    with pytest.raises(GenerationError, match="more than one query"):
        gen.generate("q?", [table_evidence(), survey_evidence(query_id="Q_other")])
    with pytest.raises(GenerationError, match="more than one index build"):
        gen.generate("q?", [table_evidence(), survey_evidence(build="IDX_other")])
    with pytest.raises(GenerationError, match="duplicate"):
        gen.generate("q?", [table_evidence(), table_evidence()])
    with pytest.raises(GenerationError):
        gen.generate("q?", [table_evidence()], query_id="Q_other")


def test_unload_can_be_disabled():
    llm = FakeLLM(TABLE_ANSWER)
    make(llm, unload_after_generation=False).generate("q?", [table_evidence()])
    assert llm.unloads == 0


def test_llm_decomposition_mode_costs_two_calls():
    decomposition = {"claims": [{"text": NORTH, "evidence_ids": ["E1"], "is_numerical": True}]}
    llm = FakeLLM(answer_json(NORTH, claims=()), decomposition)
    out = make(llm, claim_decomposition="llm").generate("q?", [table_evidence()])
    assert [r.purpose for r in llm.requests] == ["answer", "decompose"]
    assert out.llm_calls == 2 and [c["purpose"] for c in out.generation.extra_params["calls"]] == ["answer", "decompose"]
    assert out.claims[0].text == NORTH and out.generation.input_tokens == 1600


def test_generated_answer_round_trips_as_json():
    out = make(FakeLLM(TABLE_ANSWER)).generate("q?", [table_evidence(), survey_evidence()])
    again = GeneratedAnswer.model_validate_json(out.model_dump_json())
    assert again == out


def test_generate_answer_uses_the_retriever_freshness_check():
    fresh = Fresh()
    retriever = SimpleNamespace(cfg=gen_config(), assert_evidence_current=fresh)
    out = generate_answer("q?", [table_evidence()], client=FakeLLM(TABLE_ANSWER), retriever=retriever)
    assert fresh.seen and out.status is DraftStatus.ANSWERED
