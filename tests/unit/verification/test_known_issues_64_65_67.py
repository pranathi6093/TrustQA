"""Known issues 64, 65 and 67 (Phase 6 fix, approved 2026-11-16), from the real smoke run `pilot1`.

The evidence texts below are verbatim chunk texts of attention_2017.pdf ("Attention Is All You Need")
as extracted by Docling in the pilot1 workspace; the claims are the D-01 model's claims from that run.

* 64: a claimed number was compared with a DIFFERENT number of the same evidence sentence
  ("300,000" vs "1.0") and a verbatim source sentence became CONTRADICTED.
* 65: unrelated numbers in other passages (section numbers, citation markers, "dmodel = 512") were
  recorded as unresolved conflicts and downgraded the supported claim "The base model has N = 6."
* 67: the real same-quantity conflict 41.8 vs 41.0 BLEU was "explained" as different reporting
  periods because only one side mentions a year ("WMT 2014"), so the 41.8 claim stayed SUPPORTED.
"""

from __future__ import annotations

import pytest

from verification_builders import E, FakeNLI, claim, config, contains_rule, generated, pages_for, table_ev, \
    text_ev
from trustqa.schemas.schema import AnswerStatus, ClaimStatus
from trustqa.verification.answer_verifier import AnswerVerifier
from trustqa.verification.contradiction_detector import explain_difference
from trustqa.verification.numerical_validator import NumericalValidator, extract_quantities, quantity_label, \
    same_quantity, text_operands

# --- verbatim pilot1 evidence (attention_2017.pdf) --------------------------------------------------------
P7_HARDWARE = (
    "5.2 Hardware and Schedule\n\nWe trained our models on one machine with 8 NVIDIA P100 GPUs. For our base models "
    "using the hyperparameters described throughout the paper, each training step took about 0.4 seconds. We trained "
    "the base models for a total of 100,000 steps or 12 hours. For our big models,(described on the bottom line of "
    "table 3), step time was 1.0 seconds. The big models were trained for 300,000 steps (3.5 days).")
P3_STACKS = (
    "3.1 Encoder and Decoder Stacks\n\nEncoder: The encoder is composed of a stack of N = 6 identical layers. Each "
    "layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, "
    "positionwise fully connected feed-forward network. We employ a residual connection [11] around each of the two "
    "sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm(x + "
    "Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer itself. To facilitate these "
    "residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of "
    "dimension dmodel = 512.")
P2_ARCHITECTURE = (
    "3 Model Architecture\n\nMost competitive neural sequence transduction models have an encoder-decoder structure "
    "[5, 2, 35]. Here, the encoder maps an input sequence of symbol representations (x1, ..., xn) to a sequence of "
    "continuous representations z = (z1, ..., zn). Given z, the decoder then generates an output sequence (y1, ..., "
    "ym) of symbols one element at a time. At each step the model is auto-regressive [10], consuming the previously "
    "generated symbols as additional input when generating the next.")
P1_ABSTRACT = (
    "Abstract\n\nThe dominant sequence transduction models are based on complex recurrent or convolutional neural "
    "networks that include an encoder and a decoder. Our model achieves 28.4 BLEU on the WMT 2014 Englishto-German "
    "translation task, improving over the existing best results, including ensembles, by over 2 BLEU. On the WMT "
    "2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score "
    "of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models "
    "from the literature.")
P8_RESULTS = (
    "6.1 Machine Translation\n\nOn the WMT 2014 English-to-German translation task, the big transformer model "
    "(Transformer (big) in Table 2) outperforms the best previously reported models (including ensembles) by more "
    "than 2.0 BLEU, establishing a new state-of-the-art BLEU score of 28.4. The configuration of this model is listed "
    "in the bottom line of Table 3. Training took 3.5 days on 8 P100 GPUs.\n\nOn the WMT 2014 English-to-French "
    "translation task, our big model achieves a BLEU score of 41.0, outperforming all of the previously published "
    "single models, at less than 1/4 the training cost of the previous state-of-the-art model. The Transformer (big) "
    "model trained for English-to-French used dropout rate Pdrop = 0.1, instead of 0.3.")

# the D-01 model's claims in pilot1 (Q31, Q01, Q41)
Q31_VERBATIM = "For our big models, step time was 1.0 seconds. The big models were trained for 300,000 steps (3.5 days)."
Q31_DERIVED = "300,000 steps at 1.0 seconds per step equals 300,000 seconds."
Q01_N = "The base model has N = 6."
Q41_418 = "The Transformer (big) achieves a BLEU score of 41.8 on the WMT 2014 English-to-French translation task."


def run(claims, evidence, rule=None):
    nli = FakeNLI(contains_rule(rule or {}))
    rep = AnswerVerifier(config(), nli, pages=pages_for(evidence)).verify(generated("q?", evidence, claims), evidence)
    return rep, {v.claim_id: v for v in rep.final_answer.verifications}


def failed_checks(ver):
    return [ch for ch in ver.numerical_checks if ch.matches is False]


# --------------------------------------------------------------------------- Known issue 64
def test_q31_verbatim_source_sentence_is_never_contradicted():
    p7 = text_ev(P7_HARDWARE, 0, tag="attention_2017", page=7)
    c1 = claim(Q31_VERBATIM, [p7], 0)
    c2 = claim(Q31_DERIVED, [p7], 1)
    _, v = run([c1, c2], [p7], {("300,000 steps (3.5 days)", "trained for 300,000 steps"): E})
    for c in (c1, c2):
        assert v[c.claim_id].status is not ClaimStatus.CONTRADICTED, v[c.claim_id].decision_trace
        assert failed_checks(v[c.claim_id]) == []                        # never compared with '1.0' and failed
        assert not any(ch.claimed_value == 300000 and ch.computed_value == 1.0 for ch in v[c.claim_id].numerical_checks)
    # '1.0' is still matched with its own sentence; '300,000' is read in the text's English format and matched
    # with "trained for 300,000 steps", never a mismatch
    for c in (c1, c2):
        trace = " ".join(v[c.claim_id].decision_trace)
        assert "'1.0': matched" in trace
        assert "'300,000': mismatch" not in trace
    assert "'300,000': matched" in " ".join(v[c1.claim_id].decision_trace)


def test_q31_numbers_are_compared_with_the_same_quantity_only():
    p7 = text_ev(P7_HARDWARE, 0, tag="attention_2017", page=7)
    ops = text_operands(p7, 0.7)
    by_raw = {o.operand.raw_text: o for o in ops}
    q = next(x for x in extract_quantities(Q31_VERBATIM) if x.raw == "1.0")
    assert same_quantity(Q31_VERBATIM, q, by_raw["1.0"])                   # "step time was 1.0 seconds" both sides
    q300 = extract_quantities(Q31_VERBATIM)[-1]
    assert q300.raw == "300,000"
    assert not same_quantity(Q31_VERBATIM, q300, by_raw["1.0"])            # "trained ... steps" vs "step time"
    # "12" in "100,000 steps or 12 hours" is about hours: its label does not borrow "steps"
    label12, _ = quantity_label(by_raw["12"].context, *by_raw["12"].span)
    assert "step" not in label12 and "hour" in label12


def test_a_genuinely_wrong_number_in_the_same_sentence_is_still_contradicted():
    p7 = text_ev(P7_HARDWARE, 0, tag="attention_2017", page=7)
    wrong = claim("For our big models, step time was 2.0 seconds.", [p7])
    _, v = run([wrong], [p7])
    ver = v[wrong.claim_id]
    assert ver.status is ClaimStatus.CONTRADICTED
    (ch,) = failed_checks(ver)
    assert ch.claimed_value == 2.0 and ch.computed_value == 1.0 and ch.units_consistent is True


def test_a_wrong_bleu_score_is_still_contradicted():
    p8 = text_ev(P8_RESULTS, 0, tag="attention_2017", page=8)
    wrong = claim("On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 39.5.",
                  [p8])
    _, v = run([wrong], [p8])
    assert v[wrong.claim_id].status is ClaimStatus.CONTRADICTED
    assert [ch.computed_value for ch in failed_checks(v[wrong.claim_id])] == [41.0]


def test_verbatim_guard_does_not_hide_a_unit_mismatch():
    eur = text_ev("Revenue reached 4.2 billion euros in 2025.")
    wrong = claim("Revenue reached 4.2 billion dollars in 2025.", [eur])
    _, v = run([wrong], [eur])
    assert v[wrong.claim_id].status is ClaimStatus.CONTRADICTED            # '4.2' is written, but in euros


# --------------------------------------------------------------------------- Known issue 65
def test_q01_unrelated_numbers_never_create_conflicts():
    table = table_ev(["", "N", "dmodel", "dff", "h"], [["base", "6", "512", "2048", "8"]], 0, tag="attention_2017",
                     page=9)
    p3 = text_ev(P3_STACKS, 1, tag="attention_2017", page=3)
    p2 = text_ev(P2_ARCHITECTURE, 2, tag="attention_2017", page=2)
    c = claim(Q01_N, [table])
    rep, v = run([c], [table, p3, p2])
    ver = v[c.claim_id]
    assert ver.status is ClaimStatus.SUPPORTED, ver.decision_trace
    assert ver.contradicting_evidence_ids == []
    assert rep.final_answer.conflicts == []                                # neither unresolved nor "resolved"
    assert not any("conflict" in t.lower() for t in ver.decision_trace)
    assert rep.final_answer.overall_status is AnswerStatus.VERIFIED


def test_identifiers_must_match_and_section_numbers_are_not_quantities():
    p3 = text_ev(P3_STACKS, 1, tag="attention_2017", page=3)
    p2 = text_ev(P2_ARCHITECTURE, 2, tag="attention_2017", page=2)
    q = extract_quantities(Q01_N)[0]
    assert quantity_label(Q01_N, q.start, q.end)[1] == "N"
    ops3 = {o.operand.raw_text: o for o in text_operands(p3, 0.7)}
    assert same_quantity(Q01_N, q, ops3["6"])                              # "N = 6" in the encoder sentence
    assert not same_quantity(Q01_N, q, ops3["512"])                        # "dmodel = 512"
    assert not any(same_quantity(Q01_N, q, o) for o in text_operands(p2, 0.7))   # "3 Model ...", "[10]"
    nv = NumericalValidator(config().verification)
    res = nv.check_claim(claim(Q01_N, [p2]), [p2], nv.operands([p2]))
    assert [o.status for o in res.outcomes] == ["unbound"] and not res.failed


# --------------------------------------------------------------------------- Known issue 67
@pytest.mark.parametrize("support", ["table", "abstract"])
def test_q41_same_quantity_conflict_is_detected_and_not_explained_by_a_one_sided_year(support):
    table = table_ev(["Model", "BLEU EN-DE", "BLEU EN-FR"], [["Transformer (big)", "28.4", "41.8"]], 0,
                     tag="attention_2017", page=8)
    p1 = text_ev(P1_ABSTRACT, 1, tag="attention_2017", page=1)
    p8 = text_ev(P8_RESULTS, 2, tag="attention_2017", page=8)
    cited = table if support == "table" else p1
    c = claim(Q41_418, [cited])
    rep, v = run([c], [table, p1, p8], {("BLEU score of 41.8", "41.8"): E})
    ver = v[c.claim_id]
    assert p8.evidence_id in ver.contradicting_evidence_ids
    assert ver.status is ClaimStatus.INSUFFICIENT_EVIDENCE                  # support + unresolved conflict
    unresolved = [x for x in rep.final_answer.conflicts if not x.is_resolved]
    assert any(set(x.values) >= {"41.8", "41.0"} and p8.evidence_id in x.evidence_ids for x in unresolved)
    assert not any(x.is_resolved and "reporting periods" in (x.resolution or "") for x in rep.final_answer.conflicts)
    assert rep.final_answer.overall_status is AnswerStatus.INSUFFICIENT_EVIDENCE


def test_one_sided_qualifiers_do_not_resolve_a_conflict():
    a, b = "BLEU score of 41.0 on the WMT 2014 English-to-French task", "Transformer (big) | BLEU EN-FR 41.8"
    assert explain_difference(a, b) == ["different reporting periods: ['2014'] vs ['not stated']"]   # unchanged
    assert explain_difference(a, b, require_both=True) == []
    assert explain_difference("Revenue in 2024", "Revenue in 2025", require_both=True) == \
        ["different reporting periods: ['2024'] vs ['2025']"]


def test_a_real_cross_document_conflict_is_still_detected():
    a = text_ev("Revenue reached 4.2 billion euros in 2025.", 0, tag="annual_report")
    b = text_ev("Revenue reached 3.9 billion euros in 2025.", 1, tag="press_release")
    c = claim("Revenue reached 4.2 billion euros in 2025.", [a])
    rep, v = run([c], [a, b], {("4.2 billion", "4.2 billion"): E})
    assert b.evidence_id in v[c.claim_id].contradicting_evidence_ids
    conflict = next(x for x in rep.final_answer.conflicts if not x.is_resolved)
    assert conflict.values == ["4.2", "3.9"]
