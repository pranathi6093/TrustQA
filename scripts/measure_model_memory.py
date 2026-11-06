"""Measure process memory of the Phase 4 and Phase 6 models (decision D-05).

Every scenario runs in a FRESH subprocess so peaks do not mix. Reported per scenario:
resident memory (RSS / working set) after import, after loading, after use, and the
process PEAK (Windows ``peak_wset``; Linux/macOS ``ru_maxrss``), plus load / use times.

Scenarios:
  baseline   import torch + sentence_transformers only
  embedder   load the embedder, embed 64 child-sized texts (~440 tokens, worst case) in config batches
  reranker   load the reranker, score 20 query+child pairs (the rrf_top_k candidates)
  both       both models resident at once (max_loaded_models=2), then a full rerank
  nli        (Phase 6) load the NLI model, score 20 claim + child pairs (~448-token premises), batched
  all3       embedder + reranker + NLI resident at once (max_loaded_models=3)
  verification  retrieval models used, then RELEASED, then the NLI model (the proposed D-05 flow)

Models must already be in the local Hugging Face cache (no downloads are attempted).
Requires psutil (installed transitively in the project venv; not a declared dependency).

Usage:  python scripts/measure_model_memory.py [--json] [--scenario NAME]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SCENARIOS = ("baseline", "embedder", "reranker", "both", "nli", "all3", "verification")
TEXT = ("The audit committee reviewed the methodology and confirmed that the reported revenue of 4,200 million "
        "euros follows the same accounting definitions as the previous reporting period. ")


def _mem() -> dict:
    import psutil

    mi = psutil.Process().memory_info()
    out = {"rss_mb": round(mi.rss / 2**20, 1)}
    peak = getattr(mi, "peak_wset", None)
    if peak is None:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    out["peak_mb"] = round(peak / 2**20, 1)
    return out


def run_scenario(name: str) -> dict:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    res: dict = {"scenario": name}
    t = time.perf_counter()
    import sentence_transformers  # noqa: F401
    import torch  # noqa: F401

    from trustqa.config import load_config
    from trustqa.retrieval.models import MODEL_POOL, get_embedder, get_reranker

    res["import_s"] = round(time.perf_counter() - t, 2)
    res["after_import"] = _mem()
    if name == "baseline":
        return res
    cap = {"both": 2, "all3": 3, "verification": 2}.get(name, 1)
    cfg = load_config(overrides={"models": {"allow_download": False}, "limits": {"max_loaded_models": cap}})
    emb = get_embedder(cfg) if name in ("embedder", "both", "all3", "verification") else None
    rr = get_reranker(cfg) if name in ("reranker", "both", "all3", "verification") else None
    long_text = TEXT * 15  # ~440 BGE tokens (child budget 448); measured count is reported
    if emb is not None:
        t = time.perf_counter()
        res["embedder"] = {"model_id": emb.model_id, "dim": emb.dim, "revision": emb.revision}
        res["embedder"]["load_s"] = round(time.perf_counter() - t, 2)
        res["after_embedder_load"] = _mem()
        res["embedder"]["text_tokens"] = emb.count_tokens(long_text)
        t = time.perf_counter()
        emb.encode_documents([long_text + str(i) for i in range(64)])
        res["embedder"]["embed_64_s"] = round(time.perf_counter() - t, 2)
        t = time.perf_counter()
        emb.encode_query("What revenue did the audit committee confirm?")
        res["embedder"]["query_s"] = round(time.perf_counter() - t, 3)
        res["after_embedding"] = _mem()
    if rr is not None:
        t = time.perf_counter()
        res["reranker"] = {"model_id": rr.model_id, "max_seq_length": rr.max_seq_length, "revision": rr.revision}
        res["reranker"]["load_s"] = round(time.perf_counter() - t, 2)
        res["after_reranker_load"] = _mem()
        t = time.perf_counter()
        rr.score("What revenue did the audit committee confirm?", [long_text + str(i) for i in range(20)])
        res["reranker"]["rerank_20_s"] = round(time.perf_counter() - t, 2)
        res["after_rerank"] = _mem()
    if name == "verification":
        for m in (emb, rr):
            m.unload()
        res["after_release"] = _mem()
    if name in ("nli", "all3", "verification"):
        from trustqa.verification.nli_verifier import get_nli_model

        nli = get_nli_model(cfg)
        t = time.perf_counter()
        res["nli"] = {"model_id": nli.model_id, "max_length": nli.max_length, "revision": nli.revision,
                      "id2label": nli.id2label}
        res["nli"]["load_s"] = round(time.perf_counter() - t, 2)
        res["after_nli_load"] = _mem()
        claim = "The audit committee confirmed reported revenue of 4,200 million euros."
        premise = TEXT * 14
        res["nli"]["pair_tokens"] = nli.pair_length(premise, claim)
        t, c = time.perf_counter(), time.process_time()
        nli.predict([(premise + str(i), claim) for i in range(20)])
        res["nli"]["score_20_s"] = round(time.perf_counter() - t, 2)
        res["nli"]["score_20_cpu_s"] = round(time.process_time() - c, 2)
        res["nli"]["batch_size"] = nli.batch_size
        res["after_nli"] = _mem()
    res["models_loaded_at_end"] = MODEL_POOL.loaded
    res["final"] = _mem()
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", choices=SCENARIOS)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.scenario:  # child process
        print(json.dumps(run_scenario(a.scenario)))
        return 0
    results = []
    for s in SCENARIOS:
        p = subprocess.run([sys.executable, __file__, "--scenario", s], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        line = (p.stdout.strip().splitlines() or [""])[-1]
        if p.returncode != 0 or not line.startswith("{"):
            results.append({"scenario": s, "error": (p.stderr or p.stdout)[-800:]})
        else:
            results.append(json.loads(line))
    if a.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            if "error" in r:
                print(f"{r['scenario']:9s} ERROR: {r['error']}")
                continue
            print(f"{r['scenario']:9s} peak {r['final' if 'final' in r else 'after_import']['peak_mb']:8.1f} MB  "
                  f"rss {r.get('final', r['after_import'])['rss_mb']:8.1f} MB  "
                  + " ".join(f"{k}={v}" for k in ("embedder", "reranker", "nli") if k in r for v in [r[k]]))
    return 1 if any("error" in r for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
