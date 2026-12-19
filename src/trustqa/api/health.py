"""``GET /health``: what the backend needs, checked WITHOUT loading any model.

* Ollama: server reachable, the D-01 model installed, its digest equal to ``generation.model_digest``
  (``OllamaClient.model_info`` with a short timeout), and which models Ollama has loaded.
* Embedder, reranker and NLI model: weights present in the local Hugging Face cache (or the local
  model directory), with the cached commit hash. Nothing is downloaded or loaded.
* Index: ``current`` | ``stale`` | ``empty`` (| ``error`` if it cannot be read), from
  ``IndexManager.status()``.
* RAM: available physical memory vs ``generation.model_ram_gb`` (the measured LLM footprint).
* Tesseract (needed for OCR during ingestion); cached for 5 minutes.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

from trustqa.api.models import ComponentStatus, HealthResponse
from trustqa.config import TrustQAConfig
from trustqa.exceptions import LLMError, ModelLoadError, TrustQAError
from trustqa.generation.llm_client import available_ram_bytes
from trustqa.logging_utils import get_logger

log = get_logger("api.health")
GB = 1024 ** 3
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json",
                "pytorch_model.bin.index.json")
_TESS_CACHE: dict[str, tuple[float, ComponentStatus]] = {}
_TESS_LOCK = threading.Lock()
TESSERACT_CACHE_S = 300


def ollama_status(cfg: TrustQAConfig, http: Optional[httpx.Client] = None, timeout_s: float = 3.0) -> ComponentStatus:
    from trustqa.generation.llm_client import make_llm_client

    g = cfg.generation
    detail = {"provider": g.provider, "base_url": g.base_url, "model_id": g.model_id, "configured_digest": g.model_digest,
              "reachable": False, "model_present": False, "installed_digest": None, "digest_matches": None,
              "server_version": None, "loaded_models": None}
    own = http is None
    http = http or httpx.Client(base_url=g.base_url, timeout=httpx.Timeout(timeout_s, connect=timeout_s))
    try:
        client = make_llm_client(cfg, http=http, use_cache=False)
        try:
            info = client.model_info()
        except ModelLoadError as e:                       # reachable, but model missing or wrong digest
            detail["reachable"] = True
            installed = e.details.get("installed_digest")
            detail.update(model_present=installed is not None, installed_digest=installed,
                          digest_matches=False if installed else None)
            detail["loaded_models"] = client.loaded_models()
            return ComponentStatus(ok=False, detail=detail, message=e.message)
        except LLMError as e:
            return ComponentStatus(ok=False, detail=detail, message=e.message)
        detail.update(reachable=True, model_present=True, installed_digest=info.get("model_digest"),
                      digest_matches=(info.get("model_digest") == g.model_digest) if g.model_digest else None,
                      server_version=info.get("server_version"), loaded_models=client.loaded_models())
        return ComponentStatus(ok=True, detail=detail)
    except TrustQAError as e:
        return ComponentStatus(ok=False, detail=detail, message=e.message)
    finally:
        if own:
            http.close()


def cached_weights(model_id: str, revision: Optional[str], cache_dir: Optional[str]) -> ComponentStatus:
    """Are the model's config and weights on disk? Never downloads, never loads the model."""
    p = Path(model_id)
    if p.exists():
        weights = [f for f in WEIGHT_FILES if (p / f).exists()]
        has_cfg = (p / "config.json").exists()
        return ComponentStatus(ok=bool(weights) and has_cfg,
                               detail={"model_id": model_id, "source": "local_directory", "config": has_cfg,
                                       "weights": weights, "revision": None},
                               message=None if weights and has_cfg else "config.json or weights missing")
    from huggingface_hub import try_to_load_from_cache

    def cached(name: str) -> Optional[str]:
        try:
            r = try_to_load_from_cache(model_id, name, cache_dir=cache_dir, revision=revision)
        except Exception:  # noqa: BLE001 - invalid ids and the like simply mean "not cached"
            return None
        return r if isinstance(r, str) else None

    cfg_path = cached("config.json")
    weights = [f for f in WEIGHT_FILES if cached(f)]
    ok = cfg_path is not None and bool(weights)
    return ComponentStatus(ok=ok, detail={"model_id": model_id, "source": "huggingface_cache",
                                          "config": cfg_path is not None, "weights": weights,
                                          "revision": Path(cfg_path).parent.name if cfg_path else None},
                           message=None if ok else "weights not in the local Hugging Face cache")


def index_status(manager) -> ComponentStatus:
    try:
        st = manager.status()
        if st.index_build_id is None:
            return ComponentStatus(ok=False, detail={"state": "empty", "index_build_id": None,
                                                     "not_indexed": st.not_indexed},
                                   message="no index has been built")
        build = manager.load_current()
        detail = {"index_build_id": st.index_build_id, "counts": dict(build.counts),
                  "settings_changed": st.settings_changed, "stale_documents": st.stale_documents,
                  "not_indexed": st.not_indexed}
        if not build.docs:
            return ComponentStatus(ok=False, detail={"state": "empty", **detail}, message="the index has no documents")
        if st.is_stale or st.not_indexed:
            return ComponentStatus(ok=False, detail={"state": "stale", **detail},
                                   message="the index does not reflect the processed documents; refresh it")
        return ComponentStatus(ok=True, detail={"state": "current", **detail})
    except TrustQAError as e:
        return ComponentStatus(ok=False, detail={"state": "error"}, message=e.message)


def ram_status(cfg: TrustQAConfig, probe: Callable[[], Optional[int]] = available_ram_bytes) -> ComponentStatus:
    avail = probe()
    need = cfg.generation.model_ram_gb
    detail = {"available_bytes": avail, "available_gb": round(avail / GB, 2) if avail is not None else None,
              "llm_model_ram_gb": need}
    if avail is None:
        return ComponentStatus(ok=False, detail=detail, message="available RAM could not be determined")
    if need and avail < need * GB:
        return ComponentStatus(ok=False, detail=detail,
                               message=f"{avail / GB:.2f} GB available < {need} GB needed by the LLM; close other "
                                       "applications (Known issue 22)")
    return ComponentStatus(ok=True, detail=detail)


def tesseract_status(cfg: TrustQAConfig) -> ComponentStatus:
    from trustqa.environment import check_tesseract

    key = str(cfg.ocr.tesseract_cmd)
    with _TESS_LOCK:
        hit = _TESS_CACHE.get(key)
        if hit and time.monotonic() - hit[0] < TESSERACT_CACHE_S:
            return hit[1]
        st = check_tesseract(cfg.ocr.tesseract_cmd, timeout_s=10)
        out = ComponentStatus(ok=st.found, detail={"path": st.path, "version": st.version, "languages": st.languages},
                              message=st.error)
        _TESS_CACHE[key] = (time.monotonic(), out)
        return out


def health_report(service, jobs, *, ollama_http: Optional[httpx.Client] = None,
                  ram_probe: Callable[[], Optional[int]] = available_ram_bytes) -> HealthResponse:
    from trustqa.retrieval.models import MODEL_POOL

    cfg = service.cfg
    cache_dir = str(cfg.paths.model_cache_dir) if cfg.paths.model_cache_dir else None
    m = cfg.models
    models = {"embedder": cached_weights(m.embedding.model_id, m.embedding.revision, cache_dir),
              "nli": cached_weights(m.nli.model_id, m.nli.revision, cache_dir)}
    if cfg.retrieval.use_reranker:
        models["reranker"] = cached_weights(m.reranker.model_id, m.reranker.revision, cache_dir)
    ollama = ollama_status(cfg, ollama_http)
    index = service.index_component()      # non-blocking file guard (service.read_files)
    ram = ram_status(cfg, ram_probe)
    tess = tesseract_status(cfg)
    ok = ollama.ok and all(s.ok for s in models.values()) and index.ok and ram.ok and tess.ok
    return HealthResponse(status="ok" if ok else "degraded", ollama=ollama, models=models, index=index, ram=ram,
                          tesseract=tess, jobs=jobs.counts(), models_loaded_in_process=MODEL_POOL.loaded,
                          checked_at=datetime.now(timezone.utc))
