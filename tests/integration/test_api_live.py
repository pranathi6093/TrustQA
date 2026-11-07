"""OPT-IN real-model end-to-end test of the API (no fakes): real Docling/PyMuPDF ingestion, real
embedder + reranker, the D-01 Ollama model and the real NLI model.

Runs only with ``TRUSTQA_RUN_E2E_TESTS=1``; needs Ollama running with the configured model and
digest, and the embedder, reranker and NLI weights in the local cache. Takes several minutes on the
target laptop and uses about 4 GB of RAM at the peak (close other applications, Known issue 22).
Data goes to a temporary directory; the LLM response cache is the temporary one too.
"""

from __future__ import annotations

import os
import warnings

import pytest

import pdf_factory as F
from api_builders import upload, wait_job
from trustqa.config import load_config

pytestmark = [pytest.mark.integration, pytest.mark.requires_models, pytest.mark.requires_ollama, pytest.mark.slow]

if os.environ.get("TRUSTQA_RUN_E2E_TESTS") != "1":
    pytest.skip("opt-in: set TRUSTQA_RUN_E2E_TESTS=1 to run the real-model API test", allow_module_level=True)


class _Sampler:
    """Every 0.5 s: this process's peak working set, minimum available system RAM, Ollama's loaded size."""

    def __init__(self, base_url: str) -> None:
        import threading

        import httpx

        from trustqa.generation.llm_client import available_ram_bytes

        self._avail = available_ram_bytes
        self._http = httpx.Client(base_url=base_url, timeout=2.0)
        self.min_available = None
        self.max_ollama_bytes = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            a = self._avail()
            if a is not None:
                self.min_available = a if self.min_available is None else min(self.min_available, a)
            try:
                size = sum(m.get("size", 0) for m in self._http.get("/api/ps").json().get("models") or [])
                self.max_ollama_bytes = max(self.max_ollama_bytes, size)
            except Exception:  # noqa: BLE001 - diagnostics only
                pass
            self._stop.wait(0.5)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def _peak_wset_mb():
    try:
        import psutil  # installed transitively; used for measurement only (as scripts/measure_model_memory.py)
    except ImportError:
        return None
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20)


def _stage_durations(job):
    st = job["stages"]
    from datetime import datetime

    t = [datetime.fromisoformat(x["started_at"]) for x in st] + [datetime.fromisoformat(job["finished_at"])]
    return [(x["stage"], round((t[i + 1] - t[i]).total_seconds(), 1)) for i, x in enumerate(st)]


def test_real_models_end_to_end(tmp_path):
    import httpx

    from trustqa.api.app import create_app

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from fastapi.testclient import TestClient

    paths = {k: str(tmp_path / k) for k in ("uploads_dir", "extracted_dir", "indexes_dir", "logs_dir", "eval_dir",
                                            "llm_cache_dir")}
    cfg = load_config(overrides={"paths": paths, "models": {"allow_download": False}})
    app = create_app(config=cfg)
    gb = 2**30
    with TestClient(app, base_url="http://127.0.0.1") as client, _Sampler(cfg.generation.base_url) as ram:
        h = client.get("/health").json()
        if not (h["ollama"]["ok"] and all(m["ok"] for m in h["models"].values())):
            pytest.skip(f"real models unavailable: ollama={h['ollama']}, models={h['models']}")
        print()
        print("E2E start:", f"available RAM {h['ram']['detail']['available_gb']} GB, health {h['status']}")
        up = upload(client, F.table_heavy(tmp_path / "table_heavy.pdf"))
        job = client.post("/documents/process", json={"upload_ids": [up["accepted"][0]["upload_id"]]}).json()
        ing = wait_job(client, job["job_id"], timeout_s=1800)
        assert ing["state"] == "done", ing
        assert ing["result"]["items"][0]["outcome"] == "processed", ing["result"]
        print("E2E ingest:", ing["result"]["items"][0]["parser_used"], ing["result"]["items"][0]["warning_codes"],
              "stages", _stage_durations(ing))
        q = client.post("/ask_trustqa", json={"question": "What was the revenue of the North region?"}).json()
        ask = wait_job(client, q["job_id"], timeout_s=1800)
        assert ask["state"] == "done", ask
        fa = ask["result"]["report"]["final_answer"]
        assert fa["confidence"] is None and fa["overall_status"] in ("VERIFIED", "PARTIALLY_SUPPORTED",
                                                                     "INSUFFICIENT_EVIDENCE")
        assert [s["stage"] for s in ask["stages"]] == ["retrieval", "generation", "verification"]
        loaded_after = [m.get("name") for m in httpx.get(f"{cfg.generation.base_url}/api/ps", timeout=10)
                        .json().get("models") or []]
        assert cfg.generation.model_id not in loaded_after          # D-05: the LLM is unloaded after the answer
        codes = [w["code"] for w in fa["warnings"]]
        for c in ask["result"]["report"]["claims"]:
            print("E2E claim:", c["semantic_status"], "->", c["status"], c["quality_actions"],
                  f"score {c['score']:.3f} (uncalibrated)")
        print("E2E answer:", fa["overall_status"], "|", fa["answer_text"])
        print("E2E ask stages (s):", _stage_durations(ask), "| stage_timings_s:", fa["stage_timings_s"])
        print("E2E LLM calls:", ask["result"]["generation"]["llm_calls"], "| NLI:",
              {k: ask["result"]["report"]["nli"].get(k) for k in ("pairs", "cpu_seconds", "wall_seconds")})
        print("E2E warnings:", codes, "| LOW_AVAILABLE_RAM raised:", "LOW_AVAILABLE_RAM" in codes)
    print(f"E2E RAM: python peak working set {_peak_wset_mb()} MB; min available system RAM "
          f"{None if ram.min_available is None else round(ram.min_available / gb, 2)} GB; max Ollama loaded "
          f"{round(ram.max_ollama_bytes / gb, 2)} GB; Ollama loaded after: {loaded_after}")
