"""Token counters: real HF tokenizer path (local, no network) and labelled estimate."""

from __future__ import annotations

import pytest

from trustqa.chunking.tokenization import ApproxTokenCounter, HFTokenCounter, get_token_counter, reset_token_counter_cache
from trustqa.config import load_config
from trustqa.exceptions import ModelLoadError


@pytest.fixture(autouse=True)
def _fresh():
    reset_token_counter_cache()
    yield
    reset_token_counter_cache()


def _local_wordpiece(tmp_path):
    """Build and save a real (tiny) WordPiece tokenizer so the HF path runs offline."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "research", "rose", "in",
                                         "20", "##25", "."])}
    tok = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
                                   pad_token="[PAD]", model_max_length=512)
    d = tmp_path / "tok"
    fast.save_pretrained(d)
    return d


def test_real_tokenizer_path_offline(tmp_path):
    d = _local_wordpiece(tmp_path)
    cfg = load_config(env={}, overrides={"chunking": {"tokenizer_id": str(d), "allow_tokenizer_download": False}}).chunking
    c = get_token_counter(cfg)
    assert isinstance(c, HFTokenCounter) and c.is_exact and c.tokenizer_id == str(d)
    assert c.count("The research rose in 2025.") == 7          # the research rose in 20 ##25 .  (no specials)
    assert c.model_max_length == 512
    assert c.count("") == 0


def test_fallback_estimate_is_labelled(tmp_path):
    cfg = load_config(env={}, overrides={"chunking": {"tokenizer_id": str(tmp_path / "missing"),
                                                      "allow_tokenizer_download": False}}).chunking
    c = get_token_counter(cfg)
    assert isinstance(c, ApproxTokenCounter) and not c.is_exact
    assert c.tokenizer_id.startswith("approx-wordpiece-v1(target=")
    assert get_token_counter(cfg) is c                          # failure memoised: no repeated slow attempts


def test_fallback_can_be_disabled(tmp_path):
    cfg = load_config(env={}, overrides={"chunking": {"tokenizer_id": str(tmp_path / "missing"),
                                                      "allow_tokenizer_download": False,
                                                      "allow_approximate_tokenizer": False}}).chunking
    with pytest.raises(ModelLoadError, match="approximation disabled"):
        get_token_counter(cfg)


@pytest.mark.parametrize("text,n", [
    ("", 0), ("the research", 3), ("internationalisation", 4), ("2025", 2), ("a, b.", 4), ("研究支出", 4),
])
def test_estimate_is_deterministic(text, n):
    # Documented rule (not calibrated): "research" (8 letters) -> ceil(8/5)=2, so it overcounts real
    # WordPiece; overcounting is the safe direction for a budget cap.
    _ = None
    assert ApproxTokenCounter("x").count(text) == n
