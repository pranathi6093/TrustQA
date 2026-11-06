"""NLI: labels read from config.id2label (never hard-coded), input limit, batching, truncation flags.

A tiny RANDOM DeBERTa-v2 model is built and saved locally (no download), so the real HFNLIModel
code path (from_pretrained, id2label, max length, batching, softmax) runs offline. Its outputs
are meaningless; only the plumbing is tested here."""

from __future__ import annotations

import pytest

from retrieval_builders import VOCAB, local_tokenizer
from verification_builders import FakeNLI, contains_rule, E, C
from trustqa.exceptions import ModelLoadError
from trustqa.retrieval.models import ModelPool
from trustqa.schemas.schema import NLILabel
from trustqa.verification.nli_verifier import HFNLIModel, NLIJob, NLIVerifier, label_map_from_config


def test_label_map_reads_names_not_positions():
    assert label_map_from_config({0: "contradiction", 1: "entailment", 2: "neutral"}) == {
        0: NLILabel.CONTRADICTION, 1: NLILabel.ENTAILMENT, 2: NLILabel.NEUTRAL}       # the real model's order
    assert label_map_from_config({"0": "ENTAILMENT", "1": "Neutral", "2": "contradiction"})[0] is NLILabel.ENTAILMENT


@pytest.mark.parametrize("id2label", [{0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
                                      {0: "entailment", 1: "entailment", 2: "neutral"},
                                      {0: "entailment", 1: "contradiction"}])
def test_incompatible_labels_are_refused(id2label):
    with pytest.raises(ModelLoadError):
        label_map_from_config(id2label)


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    import torch
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

    d = tmp_path_factory.mktemp("tiny_nli")
    local_tokenizer(d, model_max_length=512)
    torch.manual_seed(0)
    cfg = DebertaV2Config(vocab_size=len(VOCAB) + 8, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                          intermediate_size=32, max_position_embeddings=64, num_labels=3,
                          id2label={0: "neutral", 1: "contradiction", 2: "entailment"},
                          label2id={"neutral": 0, "contradiction": 1, "entailment": 2})
    DebertaV2ForSequenceClassification(cfg).save_pretrained(d)
    return d


def tiny(d, batch_size=2):
    return HFNLIModel(str(d), None, "cpu", None, False, batch_size, ModelPool(1))


def test_real_code_path_on_a_tiny_local_model(tiny_model_dir):
    m = tiny(tiny_model_dir)
    assert m.labels == {0: NLILabel.NEUTRAL, 1: NLILabel.CONTRADICTION, 2: NLILabel.ENTAILMENT}
    assert m.max_length == 64                     # min(tokenizer 512, max_position_embeddings 64)
    pairs = [("revenue rose in the north", "revenue rose")] * 5
    probs = m.predict(pairs)
    assert len(probs) == 5 and all(abs(sum(p.values()) - 1) < 1e-5 and set(p) == set(NLILabel) for p in probs)
    assert m.revision is None                     # local directory: no Hub revision


def test_verifier_flags_truncated_pairs_and_records_the_limit(tiny_model_dir):
    m = tiny(tiny_model_dir)
    long_premise = " ".join(["revenue rose in the north region"] * 40)
    run = NLIVerifier(m).run([NLIJob("C0", "revenue rose", ["EV_q1_aaaaaaaaaaaa"], "revenue rose", "single"),
                              NLIJob("C0", "revenue rose", ["EV_q1_bbbbbbbbbbbb"], long_premise, "single")])
    assert [o.truncated for o in run.outcomes] == [False, True]
    assert run.outcomes[1].pair_tokens > run.max_length == 64
    assert run.outcomes[1].result.premise_truncated is True
    assert run.id2label == {0: "neutral", 1: "contradiction", 2: "entailment"}


def test_batches_follow_the_configured_size(tiny_model_dir, monkeypatch):
    m = tiny(tiny_model_dir, batch_size=2)
    model = m._get()
    sizes = []
    orig = model.forward

    def spy(*a, **kw):
        sizes.append(kw["input_ids"].shape[0])
        return orig(*a, **kw)

    monkeypatch.setattr(model, "forward", spy)
    m.predict([("a", "b")] * 5)
    assert sizes == [2, 2, 1]


def test_fake_model_results_are_mapped_by_label_name():
    nli = FakeNLI(contains_rule({("rose", "rose"): E, ("fell", "rose"): C}))
    run = NLIVerifier(nli).run([NLIJob("C0", "revenue rose", ["EV_q1_aaaaaaaaaaaa"], "revenue rose"),
                                NLIJob("C0", "revenue rose", ["EV_q1_bbbbbbbbbbbb"], "revenue fell")])
    assert [o.result.label for o in run.outcomes] == [NLILabel.ENTAILMENT, NLILabel.CONTRADICTION]
    assert run.outcomes[0].p(NLILabel.ENTAILMENT) == pytest.approx(0.92)
    assert len(nli.calls) == 1 and len(nli.calls[0]) == 2       # one batched call for all pairs
    assert set(run.cpu_seconds_by_claim) == {"C0"}
