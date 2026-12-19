"""Hosted demo support (Streamlit Community Cloud): one process runs both the API and the UI.

Locally, TrustQA runs as two processes (``scripts/run_api.py`` + ``scripts/run_ui.py``). Free hosts give one
process, so ``deploy/streamlit_app.py`` calls :func:`start_backend` once per server process: it starts the same
FastAPI app with uvicorn in a daemon thread on the loopback interface, and the unchanged Streamlit UI talks to it
over HTTP exactly as it does locally.

:func:`bootstrap_demo_corpus` then fills an empty library with the five public papers the team evaluated
(downloaded from arXiv), and pre-downloads the reranker and NLI weights, so a visitor can ask right away.
Progress is kept in a :class:`BootstrapState` the UI shows as a banner.
"""

from __future__ import annotations

import io
import json
import shutil
import tarfile
import threading
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Optional

import httpx

from trustqa.config import TrustQAConfig, load_config
from trustqa.logging_utils import get_logger

log = get_logger("cloud")

# The evaluation corpus (data/eval/dataset.yaml), by the filenames the gold questions use.
DEMO_PAPERS: tuple[tuple[str, str], ...] = (
    ("attention_2017.pdf", "https://arxiv.org/pdf/1706.03762"),
    ("bert_2018.pdf", "https://arxiv.org/pdf/1810.04805"),
    ("gemma_2024.pdf", "https://arxiv.org/pdf/2403.08295"),
    ("llama2_2023.pdf", "https://arxiv.org/pdf/2307.09288"),
    ("mistral_7b_2023.pdf", "https://arxiv.org/pdf/2310.06825"),
)


@dataclass
class BootstrapState:
    stage: str = "starting"            # starting | downloading | processing | warming | ready | failed | skipped
    message: str = "Starting the backend…"
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None

    @property
    def done(self) -> bool:
        return self.stage in ("ready", "failed", "skipped")

    def set(self, stage: str, message: str, error: Optional[str] = None) -> None:
        self.stage, self.message, self.error = stage, message, error
        if self.done:
            self.finished_at = time.time()
        log.info("demo bootstrap: %s: %s%s", stage, message, f" ({error})" if error else "")


def start_backend(cfg: Optional[TrustQAConfig] = None, *, timeout_s: float = 120.0) -> str:
    """Start the API in a daemon thread (idempotent per port) and wait until it answers. Returns its base URL."""
    import uvicorn

    from trustqa.api.app import create_app

    cfg = cfg or load_config()
    base = f"http://{cfg.api.host}:{cfg.api.port}"
    if _answers(base):
        return base
    server = uvicorn.Server(uvicorn.Config(create_app(config=cfg), host=cfg.api.host, port=cfg.api.port,
                                           workers=1, log_level="warning"))
    threading.Thread(target=server.run, name="trustqa-api", daemon=True).start()
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _answers(base):
            log.info("API started in-process at %s", base)
            return base
        time.sleep(0.5)
    raise RuntimeError(f"the TrustQA API did not start within {timeout_s:.0f} s")


def _answers(base: str) -> bool:
    try:
        return httpx.get(f"{base}/openapi.json", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


def bootstrap_demo_corpus(client, state: BootstrapState, cfg: Optional[TrustQAConfig] = None, *,
                          papers: tuple[tuple[str, str], ...] = DEMO_PAPERS,
                          fetch: Optional[Callable[[str], bytes]] = None, poll_s: float = 3.0,
                          warm: Optional[Callable[[TrustQAConfig], None]] = None) -> None:
    """Load the demo papers into an empty library, then warm the models. Never raises: failures go to ``state``.

    ``client`` is a :class:`trustqa.ui.client.TrustQAClient` pointed at the in-process API."""
    cfg = cfg or load_config()
    fetch = fetch or _download
    try:
        docs = client.documents().get("documents", [])
        if docs:
            state.set("warming", "Library already loaded; warming up the models…")
        else:
            files = []
            for n, (name, url) in enumerate(papers, 1):
                state.set("downloading", f"Downloading the demo papers ({n}/{len(papers)}): {name}")
                files.append((name, fetch(url)))
            staged = client.upload(files)
            if staged.get("rejected"):
                raise ValueError(f"demo papers rejected: {staged['rejected']}")
            ids = [u["upload_id"] for u in staged["accepted"]]
            state.set("processing", "Reading, chunking and indexing the 5 demo papers (first start only, a few "
                                    "minutes)…")
            job = client.process(ids, parser=cfg.ingestion.parser)
            _wait(client, job["job_id"], state, poll_s)
            if state.stage == "failed":
                return
            state.set("warming", "Papers indexed; warming up the reranker and verifier…")
        (warm or _warm_models)(cfg)
        state.set("ready", "Demo library ready.")
    except Exception as e:  # noqa: BLE001 - the UI still works (users can upload their own PDFs)
        log.exception("demo bootstrap failed")
        state.set("failed", "The demo papers could not be loaded automatically. You can still upload PDFs in "
                            "the Documents tab.", error=f"{type(e).__name__}: {e}")


def _wait(client, job_id: str, state: BootstrapState, poll_s: float) -> None:
    while True:
        job = client.job(job_id)
        if job["state"] == "done":
            return
        if job["state"] == "failed":
            err = job.get("error") or {}
            state.set("failed", "Processing the demo papers failed.", error=f"[{err.get('code')}] {err.get('message')}")
            return
        if job.get("stage"):
            state.message = f"Indexing the demo papers: {job['stage']}…"
        time.sleep(poll_s)


def _download(url: str) -> bytes:
    r = httpx.get(url, follow_redirects=True, timeout=120.0,
                  headers={"User-Agent": "TrustQA-demo/1.0 (portfolio demo; one download per cold start)"})
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError(f"{url} did not return a PDF")
    return r.content


def _warm_models(cfg: TrustQAConfig) -> None:
    """Download (never load) the embedder, reranker and NLI weights so the first question does not wait for them
    (with a pre-built library nothing on this machine has needed the embedder yet)."""
    from huggingface_hub import snapshot_download

    m = cfg.models
    for spec in (m.embedding, m.reranker, m.nli):
        path = snapshot_download(spec.model_id, revision=spec.revision, cache_dir=cfg.paths.model_cache_dir,
                                 allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"])
        if not any(Path(path).glob("*.safetensors")):     # older repos ship only PyTorch .bin weights
            snapshot_download(spec.model_id, revision=spec.revision, cache_dir=cfg.paths.model_cache_dir,
                              allow_patterns=["pytorch_model.bin"])


# --------------------------------------------------------------------------- pre-built demo library
# Indexing the 5 papers on a free CPU takes minutes (and got the app throttled), so a GitHub Actions job
# (.github/workflows/demo-library.yml -> scripts/build_demo_library.py) builds the library once with exactly the
# cloud profile's models and commits it as deploy/demo_library.tar.gz. On boot the app unpacks it instead.
LIBRARY_META = "demo_library.json"
_PARTS = ("extracted", "indexes", "uploads")


def pack_demo_library(cfg: TrustQAConfig, archive: Path) -> dict:
    """Archive the processed and indexed library (registry, extraction outputs, chunks, index, PDFs)."""
    from trustqa.retrieval.lifecycle import IndexManager

    build = IndexManager(cfg).load_current()
    meta = {"index_build_id": build.build_id, "embedding_model_id": build.settings.embedding_model_id,
            "embedding_revision": build.settings.embedding_revision, "documents": sorted(build.docs),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    dirs = {"extracted": cfg.paths.extracted_dir, "indexes": cfg.paths.indexes_dir, "uploads": cfg.paths.uploads_dir}

    def keep(info: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
        name = info.name.split("/", 1)[-1]
        if name.startswith(("_staging", ".tmp-")) or name.endswith(("owners.json", ".gitkeep", LIBRARY_META)):
            return None
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for part, d in dirs.items():
            tar.add(d, arcname=part, filter=keep)
        raw = json.dumps(meta, indent=2).encode("utf-8")
        info = tarfile.TarInfo(LIBRARY_META)
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    return meta


def restore_demo_library(archive: Path, data_dir: Path) -> Optional[dict]:
    """Unpack a pre-built library into an EMPTY data dir (``data/extracted``, ``indexes``, ``uploads``) and point
    the registry at the PDFs' new location. Returns the library's metadata whenever this data dir holds a restored
    library (so the caller can pin the embedder revision it was indexed with), else None."""
    archive, data_dir = Path(archive), Path(data_dir)
    marker = data_dir / "extracted" / LIBRARY_META          # written once this data dir was restored from an archive
    if marker.exists():
        current = json.loads(marker.read_text(encoding="utf-8"))
        shipped = _archive_meta(archive)
        if not shipped or shipped.get("index_build_id") == current.get("index_build_id"):
            return current
        # a newer library ships with this version of the app (e.g. rebuilt for other models): replace the restored
        # one. Visitors' private uploads are temporary and go with it.
        log.info("replacing the restored demo library %s with %s", current.get("index_build_id"),
                 shipped.get("index_build_id"))
        for part in _PARTS:
            shutil.rmtree(data_dir / part, ignore_errors=True)
    elif not archive.is_file() or (data_dir / "extracted" / "registry.jsonl").exists():
        return None                                         # no archive, or a library built here: leave it alone
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.name.split("/", 1)[0] in _PARTS]
        tar.extractall(data_dir, members=members, filter="data")
        meta = json.loads(tar.extractfile(LIBRARY_META).read().decode("utf-8"))
    _relocate_registry(data_dir)
    marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("restored the pre-built demo library (%d documents, built %s)", len(meta.get("documents", [])),
             meta.get("built_at"))
    return meta


def _archive_meta(archive: Path) -> Optional[dict]:
    if not Path(archive).is_file():
        return None
    with tarfile.open(archive, "r:gz") as tar:
        f = tar.extractfile(LIBRARY_META)
        return json.loads(f.read().decode("utf-8")) if f else None


def _relocate_registry(data_dir: Path) -> None:
    from trustqa.io.jsonl import read_jsonl, write_jsonl
    from trustqa.schemas.schema import DocumentRecord

    path = data_dir / "extracted" / "registry.jsonl"
    records = read_jsonl(path, model=DocumentRecord).records
    fixed = []
    for rec in records:
        pdf = data_dir / "uploads" / f"{rec.document.doc_id}.pdf"
        fixed.append(rec.model_copy(update={"source_path": str(pdf.resolve())}) if pdf.exists() else rec)
    write_jsonl(path, fixed)
