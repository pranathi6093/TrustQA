"""Token counting for chunk sizing (D-07).

* ``HFTokenCounter`` — the real tokenizer of the embedding model (``chunking.tokenizer_id``,
  default ``BAAI/bge-small-en-v1.5``). Loaded from the local Hugging Face cache first
  (instant), then — only if ``allow_tokenizer_download`` — with one download attempt.
  The outcome (success or failure) is memoised per process: a failed download took
  ~50 s of retries in the sandbox and must never repeat per chunk.
* ``ApproxTokenCounter`` — deterministic WordPiece-style ESTIMATE used only when the
  real tokenizer is unavailable and ``allow_approximate_tokenizer`` is true. Its
  ``tokenizer_id`` starts with ``approx-`` so every chunk records that its counts are
  estimates; Phase 4 must re-chunk with the real tokenizer before building an index.
  It is not calibrated against BGE (that tokenizer was unavailable when written).
"""

from __future__ import annotations

import math
import re
from typing import Optional, Protocol

from trustqa.config import ChunkingConfig
from trustqa.exceptions import ModelLoadError
from trustqa.logging_utils import get_logger

log = get_logger("chunking.tokenization")


class TokenCounter(Protocol):
    tokenizer_id: str
    is_exact: bool

    def count(self, text: str) -> int: ...


class HFTokenCounter:
    is_exact = True

    def __init__(self, tokenizer, tokenizer_id: str) -> None:
        self._tok = tokenizer
        self.tokenizer_id = tokenizer_id
        self.model_max_length: Optional[int] = getattr(tokenizer, "model_max_length", None)
        # counting long texts is intended; silence the "sequence too long" notice
        tokenizer.model_max_length = 10**9

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tok.encode(text, add_special_tokens=False))


# CJK ideographs, kana, hangul: BERT-style tokenizers emit roughly one token per char.
_CJK = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
_APPROX_TOKEN = re.compile(rf"[{_CJK}]|[^\W\d_{_CJK}]+|\d+|[^\w\s]", re.UNICODE)


class ApproxTokenCounter:
    """Deterministic estimate: alphabetic words of <= 6 chars count 1, longer words
    ceil(len/5) (sub-word pieces); digit runs ceil(len/3); each punctuation mark and
    CJK character 1."""

    is_exact = False
    VERSION = "approx-wordpiece-v1"

    def __init__(self, target_tokenizer_id: str) -> None:
        self.tokenizer_id = f"{self.VERSION}(target={target_tokenizer_id})"

    def count(self, text: str) -> int:
        n = 0
        for tok in _APPROX_TOKEN.findall(text or ""):
            if tok.isdigit():
                n += math.ceil(len(tok) / 3)
            elif tok[0].isalpha() and len(tok) > 1:
                n += 1 if len(tok) <= 6 else math.ceil(len(tok) / 5)
            else:
                n += 1
        return n


_CACHE: dict[tuple, TokenCounter] = {}
_FAILED: dict[tuple, str] = {}


def _load_hf(name: str, revision: Optional[str], cache_dir: Optional[str], allow_download: bool):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name, revision=revision, cache_dir=cache_dir, local_files_only=True)
    except Exception as local_err:
        if not allow_download:
            raise local_err
        return AutoTokenizer.from_pretrained(name, revision=revision, cache_dir=cache_dir)


def get_token_counter(cfg: ChunkingConfig, cache_dir: Optional[str] = None) -> TokenCounter:
    key = (cfg.tokenizer_id, cfg.tokenizer_revision, cache_dir, cfg.allow_tokenizer_download)
    if key in _CACHE:
        return _CACHE[key]
    if key not in _FAILED:
        try:
            tok = _load_hf(cfg.tokenizer_id, cfg.tokenizer_revision, cache_dir, cfg.allow_tokenizer_download)
            counter: TokenCounter = HFTokenCounter(tok, cfg.tokenizer_id)
            _CACHE[key] = counter
            return counter
        except Exception as e:  # network, missing cache, missing files
            _FAILED[key] = f"{type(e).__name__}: {str(e)[:200]}"
    reason = _FAILED[key]
    if not cfg.allow_approximate_tokenizer:
        raise ModelLoadError(f"tokenizer {cfg.tokenizer_id} unavailable and approximation disabled: {reason}")
    log.warning("tokenizer %s unavailable (%s); using labelled estimate %s", cfg.tokenizer_id, reason,
                ApproxTokenCounter.VERSION)
    counter = ApproxTokenCounter(cfg.tokenizer_id)
    _CACHE[key] = counter
    return counter


def reset_token_counter_cache() -> None:
    _CACHE.clear()
    _FAILED.clear()
