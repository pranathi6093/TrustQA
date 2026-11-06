"""The REAL NLI model (D-04: cross-encoder/nli-deberta-v3-large) from the local cache only.

Skipped when its weights are not cached (no download is ever attempted here)."""

from __future__ import annotations

import os

import pytest

from verification_builders import claim, config, demo_table, generated, pages_for, text_ev
from trustqa.schemas.schema import AnswerStatus, ClaimStatus, NLILabel

pytestmark = [pytest.mark.integration, pytest.mark.requires_models, pytest.mark.slow]
MODEL = "cross-encoder/nli-deberta-v3-large"


def _cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    p = try_to_load_from_cache(MODEL, "model.safetensors")
    return isinstance(p, str) and os.path.exists(p)


@pytest.fixture(scope="module")
def nli():
    if not _cached():
        pytest.skip(f"{MODEL} weights are not in the local Hugging Face cache")
    from trustqa.verification.nli_verifier import get_nli_model

    cfg = config()
    cfg.models.allow_download = False
    return get_nli_model(cfg)


def test_labels_and_limit_come_from_the_installed_model(nli):
    assert set(nli.labels.values()) == set(NLILabel)
    assert nli.id2label == {0: "contradiction", 1: "entailment", 2: "neutral"}      # read, not assumed
    assert nli.max_length == 512
    assert len(nli.revision) == 40


def test_entailment_neutral_contradiction(nli):
    premise = "The institute opened three new laboratories in Lyon, Graz and Porto in 2025."
    out = nli.predict([(premise, "The institute opened new laboratories."),
                       (premise, "The institute closed all of its laboratories."),
                       (premise, "The institute hired a new director.")])
    assert max(out[0], key=out[0].get) is NLILabel.ENTAILMENT
    assert max(out[1], key=out[1].get) is NLILabel.CONTRADICTION
    assert max(out[2], key=out[2].get) is NLILabel.NEUTRAL


def test_demo_claims_with_the_real_model(nli):
    from trustqa.verification.answer_verifier import AnswerVerifier

    t = demo_table()
    lab = text_ev("Scanned appendix: the field survey recorded forty two stations in total.", 5, tag="mixed")
    c0 = claim("The revenue for the North region was 1,234.5 USD million.", [t], 0)
    c1 = claim("The field survey recorded forty two stations in total.", [lab], 1)
    rep = AnswerVerifier(config(), nli, pages=pages_for([t, lab])).verify(generated("q?", [t, lab], [c0, c1]),
                                                                          [t, lab])
    v = {x.claim_id: x for x in rep.final_answer.verifications}
    assert v[c0.claim_id].status is ClaimStatus.SUPPORTED                 # structured table proof
    assert v[c1.claim_id].status is ClaimStatus.SUPPORTED                 # number + real NLI entailment
    assert rep.final_answer.overall_status is AnswerStatus.VERIFIED
    assert rep.nli["truncated_pairs"] == 0 and rep.nli["cpu_seconds"] > 0
