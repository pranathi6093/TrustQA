"""Phase 7 test helpers: an API wired to fake models (no model load, no network, no key).

* retrieval: ``FakeEmbedder`` / ``FakeReranker`` (Phase 4 builders) over a REAL index on disk;
* chunking: the tiny local WordPiece tokenizer (exact counts, offline);
* ingestion: the PyMuPDF baseline parser (no Docling model download);
* generation: the real ``OllamaClient`` against ``OllamaMock`` (httpx mock transport);
* verification: ``FakeNLI``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx

from generation_builders import OllamaMock, answer_json, chat_body, mock_client
from retrieval_builders import FakeEmbedder, FakeReranker, local_tokenizer, retrieval_config
from verification_builders import FakeNLI, contains_rule
from trustqa.api.app import create_app
from trustqa.api.service import TrustQAService
from trustqa.config import TrustQAConfig

GB = 1024 ** 3

with warnings.catch_warnings():          # starlette: "Using httpx with starlette.testclient is deprecated"
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient


@dataclass
class APIEnv:
    cfg: TrustQAConfig
    service: TrustQAService
    app: Any
    client: TestClient
    llm: OllamaMock
    nli: FakeNLI


def api_config(base: Path, **limits) -> TrustQAConfig:
    tok = local_tokenizer(base / "tok")
    cfg = retrieval_config(base / "data", tok)
    cfg.paths.llm_cache_dir = base / "llm_cache"
    if limits:
        cfg.limits = cfg.limits.model_copy(update=limits)
    return cfg


def make_env(tmp_path: Path, *, chat: Optional[list] = None, nli_rules: Optional[dict] = None,
             cfg: Optional[TrustQAConfig] = None, ram_gb: float = 8.0, **limits) -> APIEnv:
    cfg = cfg or api_config(tmp_path, **limits)
    llm = OllamaMock(chat)
    nli = FakeNLI(contains_rule(nli_rules or {}))
    service = TrustQAService(cfg, embedder=FakeEmbedder(), reranker=FakeReranker(),
                             llm_client=mock_client(cfg, llm), nli=nli)
    ollama_http = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(llm))
    app = create_app(service, ollama_http=ollama_http, ram_probe=lambda: int(ram_gb * GB))
    return APIEnv(cfg, service, app, TestClient(app, base_url="http://127.0.0.1"), llm, nli)


def wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    t0 = time.monotonic()
    while True:
        r = client.get(f"/jobs/{job_id}")
        assert r.status_code == 200, r.text
        job = r.json()
        if job["state"] in ("done", "failed"):
            return job
        if time.monotonic() - t0 > timeout_s:
            raise AssertionError(f"job {job_id} still {job['state']} after {timeout_s} s: {job}")
        time.sleep(0.05)


def upload(client: TestClient, *paths: Path, names: Optional[list[str]] = None) -> dict:
    files = [("files", ((names[i] if names else p.name), p.read_bytes(), "application/pdf"))
             for i, p in enumerate(paths)]
    r = client.post("/documents/upload", files=files)
    assert r.status_code == 200, r.text
    return r.json()


__all__ = ["APIEnv", "GB", "TestClient", "answer_json", "api_config", "chat_body", "make_env", "upload", "wait_job"]
