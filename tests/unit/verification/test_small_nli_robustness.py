"""Verification robustness for small NLI models: sentence windows, line-break hyphens, name numbers, prose cells."""

from __future__ import annotations

from verification_builders import E, FakeNLI, claim, config, generated, pages_for, text_ev
from trustqa.schemas.schema import AnswerStatus, ClaimStatus
from trustqa.verification.answer_verifier import AnswerVerifier, premise_windows

CHUNK = ("3 Model Architecture\n\nMost competitive models have an encoder-decoder structure. The decoder generates "
         "an output sequence one element at a time.\n\n3.1 Encoder and Decoder Stacks\n\nEncoder: The encoder is "
         "composed of a stack of N = 6 identical layers. Each layer has two sub-layers.")


def test_windows_rank_the_sentence_that_states_the_fact_first():
    w = premise_windows(CHUNK, "The encoder stack has 6 identical layers.", 3)
    assert w and w[0] == "Encoder: The encoder is composed of a stack of N = 6 identical layers."
    assert len(w) <= 3 and CHUNK.replace("\n\n", " ") not in w


def test_windows_off_or_without_overlap():
    assert premise_windows(CHUNK, "The encoder stack has 6 identical layers.", 0) == []
    assert premise_windows("One sentence only.", "only sentence", 4) == []
    assert premise_windows(CHUNK, "Bananas are yellow.", 4) == []


def _rule(premise: str, hypothesis: str):
    # emulate a small NLI model: entails only when the premise is short and states the fact
    if "N = 6 identical layers" in premise and len(premise) < 120:
        return E
    return None


def _verify(windows: int):
    ev = text_ev(CHUNK, 0, tag="attention")
    c = claim("The encoder is composed of six identical layers.", [ev])
    g = generated("How many layers?", [ev], [c])
    rep = AnswerVerifier(config(sentence_windows=windows), FakeNLI(_rule), pages=pages_for([ev])).verify(g, [ev])
    return rep, rep.final_answer.verifications[0]


def test_window_entailment_supports_a_claim_the_whole_chunk_does_not():
    rep, v = _verify(4)
    assert v.status is ClaimStatus.SUPPORTED
    assert any(r.premise_strategy == "window" for r in v.nli_results)
    assert rep.final_answer.overall_status is AnswerStatus.VERIFIED


def test_without_windows_the_same_claim_is_not_supported():
    _, v = _verify(0)
    assert v.status is ClaimStatus.INSUFFICIENT_EVIDENCE


def test_dehyphenate_line_breaks_but_not_compounds():
    from trustqa.verification.answer_verifier import dehyphenate

    text = "We compare this with dynamic mask-ing, where masking changes. It uses multi-head attention."
    out = dehyphenate(text, "RoBERTa uses dynamic masking.")
    assert "dynamic masking," in out and "multi-head" in out
    assert dehyphenate("self-attention layers", "The self-attention is fast.") == "self-attention layers"


def test_model_name_numbers_are_not_quantities_and_prose_cells_are_read_as_text():
    from verification_builders import table_ev
    from trustqa.verification.numerical_validator import NumericalValidator

    nv = NumericalValidator(config().verification)
    ev = table_ev(["Model Details"], [["Overview Llama 2 was pretrained on 2 trillion tokens of data from public "
                                       "sources."]], 0)
    ok = claim("Llama 2 was pretrained on 2 trillion tokens of data.", [ev], numerical=True)
    res = nv.check_claim(ok, [ev], nv.operands([ev]))
    assert [q.raw for q in res.quantities] == ["2"] and res.all_matched          # only "2 trillion" is checked
    assert any("part of a name" in t for t in res.trace)
    bad = claim("Llama 2 was pretrained on 3 trillion tokens of data.", [ev], numerical=True)
    assert nv.check_claim(bad, [ev], nv.operands([ev])).failed
