"""Embedding and reranking models: lazy, CPU-first, revision-recorded.

Installed APIs (introspected on sentence-transformers 6.2.0 / transformers 5.22.1):

* ``SentenceTransformer(name, *, device, cache_folder, revision, local_files_only)``;
  ``encode(inputs, prompt=..., batch_size=..., normalize_embeddings=..., convert_to_numpy=...,
  show_progress_bar=...)``; ``max_seq_length``; ``get_embedding_dimension()``
  (``get_sentence_embedding_dimension`` is deprecated in 6.x).
* ``CrossEncoder(name, *, device, cache_folder, revision, local_files_only, max_length)``;
  ``predict(pairs, batch_size=..., convert_to_numpy=..., show_progress_bar=...)``;
  ``max_seq_length`` (``max_length`` is deprecated in 6.x); ``activation_fn``
  (``Sigmoid`` for the 1-label ``BAAI/bge-reranker-base``).
* bge-small-en-v1.5 ships empty ``prompts``; the query instruction comes from
  ``models.embedding.query_prompt``.

Both wrappers load their tokenizer separately (``AutoTokenizer``, a few MB) so token-length
checks never require the full model, and load the model itself only on first use. Loading
tries the local Hugging Face cache first and downloads only if ``models.allow_download``.
The resolved commit hash (snapshot directory name) is recorded as ``revision``.

``ModelPool`` enforces ``limits.max_loaded_models``: loading a model beyond the limit
unloads the least recently used one first (D-05).
"""

from __future__ import annotations

import gc
import time
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import numpy as np

from trustqa.config import TrustQAConfig
from trustqa.exceptions import ConfigError, ModelLoadError
from trustqa.logging_utils import get_logger

log = get_logger("retrieval.models")


# --------------------------------------------------------------------------- protocols
@runtime_checkable
class Embedder(Protocol):
    model_id: str

    @property
    def revision(self) -> Optional[str]: ...
    @property
    def dim(self) -> int: ...
    @property
    def max_seq_length(self) -> int: ...
    @property
    def tokenizer_max_length(self) -> int: ...
    def count_tokens(self, text: str) -> int: ...           # incl. special tokens
    def encode_documents(self, texts: list[str]) -> np.ndarray: ...   # (n, dim) float32, unit rows
    def encode_query(self, text: str) -> np.ndarray: ...    # (dim,) float32, unit
    def query_tokens(self, text: str) -> int: ...           # tokens of prompt + query, incl. special


@runtime_checkable
class Reranker(Protocol):
    model_id: str

    @property
    def revision(self) -> Optional[str]: ...
    @property
    def max_seq_length(self) -> int: ...
    @property
    def tokenizer_max_length(self) -> int: ...
    @property
    def activation(self) -> str: ...
    def count_tokens(self, text: str) -> int: ...           # one segment, incl. special tokens
    def pair_length(self, query: str, text: str) -> int: ...
    def score(self, query: str, texts: list[str]) -> list[float]: ...


# --------------------------------------------------------------------------- helpers
def resolve_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    import torch

    if device in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if device in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    if device != "auto":
        log.warning("device %s unavailable; falling back to cpu", device)
    return "cpu"


def resolve_revision(model_id: str, revision: Optional[str], cache_dir: Optional[str]) -> Optional[str]:
    """Commit hash of the cached snapshot that was loaded (None for a local directory)."""
    if Path(model_id).exists():
        return None
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(model_id, revision=revision, cache_dir=cache_dir,
                                      local_files_only=True)).name
    except Exception as e:  # pragma: no cover - only if the cache vanished after loading
        log.warning("could not resolve revision of %s: %s", model_id, e)
        return revision


def _load_local_first(factory, model_id: str, allow_download: bool, what: str, **kwargs):
    try:
        return factory(model_id, local_files_only=True, **kwargs)
    except Exception as local_err:
        if not allow_download:
            raise ModelLoadError(f"{what} {model_id} is not in the local cache and downloads are disabled: "
                                 f"{type(local_err).__name__}: {str(local_err)[:200]}") from local_err
    try:
        return factory(model_id, **kwargs)
    except Exception as e:
        raise ModelLoadError(f"cannot load {what} {model_id}: {type(e).__name__}: {str(e)[:300]}") from e


class ModelPool:
    """At most ``capacity`` heavy models resident; LRU eviction (holders implement ``_unload``)."""

    def __init__(self, capacity: int = 1) -> None:
        self.capacity = capacity
        self._loaded: "OrderedDict[int, object]" = OrderedDict()

    def touch(self, holder) -> None:
        self._loaded.move_to_end(id(holder))

    def admit(self, holder) -> None:
        while len(self._loaded) >= self.capacity:
            _, old = self._loaded.popitem(last=False)
            log.info("unloading %s to respect max_loaded_models=%d", getattr(old, "model_id", old), self.capacity)
            old._unload()  # type: ignore[attr-defined]
            gc.collect()
        self._loaded[id(holder)] = holder

    def release(self, holder) -> None:
        self._loaded.pop(id(holder), None)

    @property
    def loaded(self) -> list[str]:
        return [getattr(h, "model_id", "?") for h in self._loaded.values()]


MODEL_POOL = ModelPool()


class _HFModel:
    _what = "model"

    def __init__(self, model_id: str, revision: Optional[str], device: str, cache_dir: Optional[str],
                 allow_download: bool, batch_size: int, pool: ModelPool) -> None:
        self.model_id = model_id
        self._revision_cfg = revision
        self.device = device
        self.cache_dir = cache_dir
        self.allow_download = allow_download
        self.batch_size = batch_size
        self._pool = pool
        self._model = None
        self._tok = None
        self._tok_max: Optional[int] = None
        self._revision: Optional[str] = None
        self.load_seconds: Optional[float] = None
        self.load_count = 0

    # tokenizer (cheap) -------------------------------------------------------------
    def _tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            tok = _load_local_first(AutoTokenizer.from_pretrained, self.model_id, self.allow_download,
                                    f"{self._what} tokenizer", revision=self._revision_cfg, cache_dir=self.cache_dir)
            self._tok_max = int(tok.model_max_length)
            tok.model_max_length = 10**9  # counting long texts is intended; never truncate when counting
            self._tok = tok
        return self._tok

    @property
    def tokenizer_max_length(self) -> int:
        self._tokenizer()
        assert self._tok_max is not None
        return self._tok_max

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer()(text, add_special_tokens=True, truncation=False)["input_ids"])

    # model (heavy) -----------------------------------------------------------------
    def _construct(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def _get(self):
        if self._model is None:
            self._pool.admit(self)
            t0 = time.perf_counter()
            self._model = self._construct()
            self._model.eval()
            self.load_seconds = time.perf_counter() - t0
            self.load_count += 1
            self._revision = resolve_revision(self.model_id, self._revision_cfg, self.cache_dir)
            log.info("loaded %s %s (revision %s) on %s in %.1f s", self._what, self.model_id, self._revision,
                     self.device, self.load_seconds)
        else:
            self._pool.touch(self)
        return self._model

    def _unload(self) -> None:
        self._model = None

    def unload(self) -> None:
        self._pool.release(self)
        self._unload()
        gc.collect()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def revision(self) -> Optional[str]:
        if self._revision is None:
            if Path(self.model_id).exists():
                return None
            self._revision = resolve_revision(self.model_id, self._revision_cfg, self.cache_dir)
        return self._revision


class SentenceTransformerEmbedder(_HFModel):
    _what = "embedding model"

    def __init__(self, *args, query_prompt: Optional[str] = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.query_prompt = query_prompt or None

    def _construct(self):
        from sentence_transformers import SentenceTransformer

        m = _load_local_first(SentenceTransformer, self.model_id, self.allow_download, self._what,
                              device=self.device, cache_folder=self.cache_dir, revision=self._revision_cfg)
        return m

    @property
    def dim(self) -> int:
        return int(self._get().get_embedding_dimension())

    @property
    def max_seq_length(self) -> int:
        return int(self._get().max_seq_length)

    def _encode(self, texts: list[str], prompt: Optional[str]) -> np.ndarray:
        out = self._get().encode(texts, prompt=prompt, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
        return np.ascontiguousarray(out, dtype=np.float32)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode(list(texts), None)

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode([text], self.query_prompt)[0]

    def query_tokens(self, text: str) -> int:
        return self.count_tokens((self.query_prompt or "") + text)


class CrossEncoderReranker(_HFModel):
    _what = "reranker"

    def _construct(self):
        from sentence_transformers import CrossEncoder

        return _load_local_first(CrossEncoder, self.model_id, self.allow_download, self._what,
                                 device=self.device, cache_folder=self.cache_dir, revision=self._revision_cfg)

    @property
    def max_seq_length(self) -> int:
        return int(self._get().max_seq_length)

    @property
    def activation(self) -> str:
        fn = getattr(self._get(), "activation_fn", None)
        return type(fn).__name__ if fn is not None else "none"

    def pair_length(self, query: str, text: str) -> int:
        return len(self._tokenizer()(query, text, add_special_tokens=True, truncation=False)["input_ids"])

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        out = self._get().predict([(query, t) for t in texts], batch_size=self.batch_size, convert_to_numpy=True,
                                  show_progress_bar=False)
        return [float(x) for x in np.asarray(out, dtype=np.float64).reshape(-1)]


# --------------------------------------------------------------------------- factories
_EMBEDDERS: dict[tuple, SentenceTransformerEmbedder] = {}
_RERANKERS: dict[tuple, CrossEncoderReranker] = {}


def _cache_dir(cfg: TrustQAConfig) -> Optional[str]:
    return str(cfg.paths.model_cache_dir) if cfg.paths.model_cache_dir else None


def get_embedder(cfg: TrustQAConfig) -> SentenceTransformerEmbedder:
    spec = cfg.models.embedding
    if not spec.normalize_embeddings:
        raise ConfigError("models.embedding.normalize_embeddings must be true: the FAISS index is inner product "
                          "over unit vectors (cosine similarity)")
    MODEL_POOL.capacity = cfg.limits.max_loaded_models
    key = (spec.model_id, spec.revision, cfg.models.device, _cache_dir(cfg), spec.query_prompt, spec.batch_size,
           cfg.models.allow_download)
    if key not in _EMBEDDERS:
        _EMBEDDERS[key] = SentenceTransformerEmbedder(
            spec.model_id, spec.revision, resolve_device(cfg.models.device), _cache_dir(cfg),
            cfg.models.allow_download, spec.batch_size, MODEL_POOL, query_prompt=spec.query_prompt)
    return _EMBEDDERS[key]


def get_reranker(cfg: TrustQAConfig) -> CrossEncoderReranker:
    spec = cfg.models.reranker
    MODEL_POOL.capacity = cfg.limits.max_loaded_models
    key = (spec.model_id, spec.revision, cfg.models.device, _cache_dir(cfg), spec.batch_size,
           cfg.models.allow_download)
    if key not in _RERANKERS:
        _RERANKERS[key] = CrossEncoderReranker(
            spec.model_id, spec.revision, resolve_device(cfg.models.device), _cache_dir(cfg),
            cfg.models.allow_download, spec.batch_size, MODEL_POOL)
    return _RERANKERS[key]
