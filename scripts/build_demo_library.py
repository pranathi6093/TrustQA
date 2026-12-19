"""Build the hosted demo's pre-built library (deploy/demo_library.tar.gz). Run by .github/workflows/demo-library.yml.

    python scripts/build_demo_library.py build  deploy/demo_library.tar.gz
    python scripts/build_demo_library.py verify deploy/demo_library.tar.gz   # in a fresh checkout

``build`` downloads the 5 demo papers, processes and indexes them through the real in-process API with the cloud
profile (configs/cloud.yaml: PyMuPDF parser, its embedder and child-budget tokenizers), checks that retrieval works
and packs the library. ``verify`` unpacks the archive into an empty data dir the way the app does on boot, then
checks every document is indexed (not stale) and that a retrieval returns evidence from it. No LLM is called.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TRUSTQA_CONFIG", str(ROOT / "configs" / "cloud.yaml"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from trustqa.cloud import (BootstrapState, DEMO_PAPERS, bootstrap_demo_corpus, pack_demo_library,  # noqa: E402
                           restore_demo_library, start_backend)
from trustqa.config import load_config  # noqa: E402
from trustqa.logging_utils import setup_logging  # noqa: E402
from trustqa.ui.client import TrustQAClient  # noqa: E402

QUESTION = "How many identical layers make up the Transformer's encoder?"


def _check(client: TrustQAClient) -> None:
    docs = client.documents()["documents"]
    states = {d["filename"]: d["index_state"] for d in docs}
    print("documents:", json.dumps(states, indent=2))
    assert len(docs) == len(DEMO_PAPERS), f"expected {len(DEMO_PAPERS)} documents, got {len(docs)}"
    assert set(states.values()) == {"indexed"}, f"not all indexed: {states}"
    job = client.retrieve(QUESTION)
    while job["state"] not in ("done", "failed"):
        time.sleep(1)
        job = client.job(job["job_id"])
    assert job["state"] == "done", job.get("error")
    ev = job["result"]["evidence"]
    assert ev, "retrieval returned no evidence"
    print("top evidence:", ev[0]["document"]["filename"], "p.", ev[0].get("page_num"))


def build(archive: Path) -> None:
    cfg = load_config(load_dotenv_file=False)
    setup_logging("INFO", log_dir=None)
    client = TrustQAClient(start_backend(cfg), timeout_s=600.0)
    state = BootstrapState()
    bootstrap_demo_corpus(client, state, cfg, poll_s=2.0, warm=lambda c: None)
    assert state.stage == "ready", f"{state.stage}: {state.message} {state.error or ''}"
    _check(client)
    meta = pack_demo_library(cfg, archive)
    print("packed", archive, f"{archive.stat().st_size / 1e6:.1f} MB", json.dumps(meta, indent=2))


def verify(archive: Path) -> None:
    data = ROOT / "data"
    meta = restore_demo_library(archive, data)
    assert meta, "nothing restored (data dir not empty?)"
    os.environ["TRUSTQA__MODELS__EMBEDDING__REVISION"] = meta["embedding_revision"]
    os.environ["TRUSTQA__API__PORT"] = "8011"
    cfg = load_config(load_dotenv_file=False)
    setup_logging("INFO", log_dir=None)
    _check(TrustQAClient(start_backend(cfg), timeout_s=600.0))
    print("verified", archive)


if __name__ == "__main__":
    mode, path = sys.argv[1], Path(sys.argv[2]).resolve()
    {"build": build, "verify": verify}[mode](path)
