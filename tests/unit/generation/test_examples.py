"""The committed Phase 5 examples (real v2 output, 2026-11-04) still validate against the current models."""

from __future__ import annotations

from trustqa.config import REPO_ROOT
from trustqa.generation.answer_generator import DraftStatus, GeneratedAnswer

EXAMPLES = REPO_ROOT / "examples" / "generation"


def load(name: str) -> GeneratedAnswer:
    return GeneratedAnswer.model_validate_json((EXAMPLES / f"generated_answer.{name}.json").read_text("utf-8"))


def codes(answer: GeneratedAnswer) -> list[str]:
    return [w.code for w in answer.warnings]


def test_table_example():
    a = load("table_question")
    assert a.generation.prompt_version == "v2"
    assert a.status is DraftStatus.ANSWERED and a.model_reported_status == "answered" and not a.status_mismatch
    claims = " ".join(c.text for c in a.claims)
    assert "1,234.5" in claims and "(65)" in claims
    assert all(c.cited_evidence_ids == [a.evidence_aliases["E1"]] for c in a.claims)
    assert {"NO_TABLE_HEADER", "MISSING_UNIT"} <= {w.code for w in a.evidence_quality[a.evidence_aliases["E1"]]}
    assert "NUMBER_NOT_VERBATIM" not in codes(a) and "STATUS_MISMATCH" not in codes(a)
    # remaining v2 defect (Known issue 24): "USD m" written as "USD million"; flagged, never corrected
    units = [(w.details["location"], w.details["unit"]) for w in a.warnings if w.code == "UNIT_NOT_VERBATIM"]
    assert units == [("claim", "USD million"), ("claim", "USD million"), ("answer", "USD million")]
    assert any("1O5" in n for n in a.uncertainty_notes)                     # OCR warning attributed to its cell
    call = a.generation.extra_params["calls"][0]
    assert call["cache_hit"] is False and call["prompt_tokens"] and call["output_tokens"]
    assert a.generation.extra_params["model_digest"] == a.generation.extra_params["configured_model_digest"]


def test_text_and_unanswerable_examples():
    t = load("text_question")
    assert t.status is DraftStatus.ANSWERED and "forty two" in t.answer_text and "forty two" in t.claims[0].text
    assert not {"NUMBER_NOT_VERBATIM", "UNIT_NOT_VERBATIM"} & set(codes(t))
    n = load("unanswerable")
    assert n.status is DraftStatus.INSUFFICIENT_EVIDENCE and n.claims == [] and not n.status_mismatch


def test_prompt_example():
    prompt = (EXAMPLES / "answer_request.v2.txt").read_text("utf-8")
    assert "OCR_SUSPECT_NUMBER (page 1): cell (2,2) raw='1O5'" in prompt
    assert 'quality="IRREGULAR_ROW_LENGTH (page 1): 1 grid position(s) have no cell; NO_TABLE_HEADER' in prompt
    assert "Valid evidence IDs: E1, E2, E3, E4, E5" in prompt
