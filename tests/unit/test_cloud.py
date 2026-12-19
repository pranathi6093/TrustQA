"""Hosted-demo bootstrap (trustqa.cloud) with a scripted API client: no network, no models."""

from __future__ import annotations

from trustqa.cloud import DEMO_PAPERS, BootstrapState, bootstrap_demo_corpus
from trustqa.config import load_config


class FakeClient:
    def __init__(self, docs=(), job_states=("running", "done"), rejected=()):
        self.docs, self.job_states, self.rejected = list(docs), list(job_states), list(rejected)
        self.uploaded: list[str] = []
        self.processed: list[tuple[list[str], str]] = []

    def documents(self):
        return {"documents": self.docs}

    def upload(self, files):
        self.uploaded = [n for n, _ in files]
        return {"accepted": [{"upload_id": f"UP_{i}"} for i, _ in enumerate(files)], "rejected": self.rejected}

    def process(self, ids, parser=None):
        self.processed.append((list(ids), parser))
        return {"job_id": "JOB_1"}

    def job(self, job_id):
        state = self.job_states.pop(0)
        return {"state": state, "stage": "indexing",
                "error": {"code": "X", "message": "boom"} if state == "failed" else None}


def cfg():
    return load_config(env={}, overrides={"ingestion": {"parser": "pymupdf"}})


def test_empty_library_downloads_processes_and_warms():
    c, st, warmed = FakeClient(), BootstrapState(), []
    bootstrap_demo_corpus(c, st, cfg(), fetch=lambda url: b"%PDF-1.7", poll_s=0, warm=warmed.append)
    assert st.stage == "ready" and st.done and st.error is None
    assert c.uploaded == [name for name, _ in DEMO_PAPERS]
    assert c.processed == [([f"UP_{i}" for i in range(len(DEMO_PAPERS))], "pymupdf")]
    assert len(warmed) == 1


def test_existing_library_is_not_reloaded():
    c, st = FakeClient(docs=[{"doc_id": "DOC_1"}]), BootstrapState()
    bootstrap_demo_corpus(c, st, cfg(), fetch=lambda url: 1 / 0, poll_s=0, warm=lambda _: None)
    assert st.stage == "ready" and c.uploaded == [] and c.processed == []


def test_failures_are_reported_never_raised():
    st = BootstrapState()
    bootstrap_demo_corpus(FakeClient(job_states=["failed"]), st, cfg(), fetch=lambda url: b"%PDF", poll_s=0,
                          warm=lambda _: None)
    assert st.stage == "failed" and "boom" in st.error

    def offline(url):
        raise OSError("no network")

    st = BootstrapState()
    bootstrap_demo_corpus(FakeClient(), st, cfg(), fetch=offline, poll_s=0, warm=lambda _: None)
    assert st.stage == "failed" and "no network" in st.error and "upload" in st.message

    st = BootstrapState()
    bootstrap_demo_corpus(FakeClient(rejected=[{"filename": "x"}]), st, cfg(), fetch=lambda url: b"%PDF", poll_s=0,
                          warm=lambda _: None)
    assert st.stage == "failed" and "rejected" in st.error


def test_cloud_profile_loads_and_needs_no_ollama():
    from pathlib import Path

    from trustqa.config import REPO_ROOT

    c = load_config(path=Path(REPO_ROOT) / "configs" / "cloud.yaml", env={})
    assert c.generation.provider == "openai_compatible" and c.generation.api_key_env == "GROQ_API_KEY"
    assert c.generation.model_digest is None and c.ingestion.parser == "pymupdf"
    assert c.models.nli.model_id in c.chunking.child_budget_tokenizers
    assert c.models.reranker.model_id in c.chunking.child_budget_tokenizers
