"""api.private_uploads: a visitor's uploads are listed, opened and retrieved only for that visitor; documents
uploaded without an owner stay public; expired private uploads are removed from the index and the disk."""

from __future__ import annotations

import time

import pytest

import pdf_factory as F
from api_builders import api_config, make_env, upload, wait_job
from trustqa.api.owners import OwnerStore, owner_key

pytestmark = pytest.mark.integration
ALICE, BOB = {"X-TrustQA-Owner": "alice-token"}, {"X-TrustQA-Owner": "bob-token"}


@pytest.fixture
def env(tmp_path):
    cfg = api_config(tmp_path)
    cfg.api = cfg.api.model_copy(update={"private_uploads": True})
    return make_env(tmp_path, cfg=cfg)


def _process(env, path, headers=None):
    up = upload(env.client, path)
    r = env.client.post("/documents/process", json={"upload_ids": [a["upload_id"] for a in up["accepted"]]},
                        headers=headers or {})
    assert r.status_code == 202, r.text
    job = wait_job(env.client if not headers else _Owned(env.client, headers), r.json()["job_id"])
    assert job["state"] == "done", job
    return job["result"]["items"][0]["doc_id"]


class _Owned:
    """A TestClient that always sends one visitor's header (wait_job polls with it)."""

    def __init__(self, client, headers):
        self.client, self.headers = client, headers

    def get(self, url, **kw):
        return self.client.get(url, headers=self.headers, **kw)


def _names(env, headers=None):
    return {d["filename"] for d in env.client.get("/documents", headers=headers or {}).json()["documents"]}


def _evidence_docs(env, query, headers):
    r = env.client.post("/retrieve", json={"query": query}, headers=headers)
    job = wait_job(_Owned(env.client, headers), r.json()["job_id"])
    assert job["state"] == "done", job
    return {e["document"]["doc_id"] for e in job["result"]["evidence"]}


def test_private_uploads_are_only_seen_and_searched_by_their_owner(env, tmp_path):
    public = _process(env, F.digital(tmp_path / "public.pdf"))                  # e.g. the demo papers
    private = _process(env, F.table_heavy(tmp_path / "alice.pdf"), ALICE)

    assert _names(env, ALICE) == {"public.pdf", "alice.pdf"}
    assert _names(env, BOB) == {"public.pdf"}
    assert _names(env) == {"public.pdf"}

    assert env.client.get(f"/documents/{private}", headers=ALICE).status_code == 200
    assert env.client.get(f"/documents/{private}", headers=BOB).status_code == 404
    assert env.client.get(f"/documents/{private}/pages/1/image", headers=BOB).status_code == 404

    query = "revenue region table"
    assert private in _evidence_docs(env, query, ALICE)
    bob = _evidence_docs(env, query, BOB)
    assert private not in bob and public in bob

    # Bob cannot read Alice's jobs either
    alice_jobs = env.client.get("/jobs", headers=ALICE).json()
    assert alice_jobs and all(j["params"].get("owner") in (None, owner_key("alice-token")) for j in alice_jobs)
    bob_jobs = env.client.get("/jobs", headers=BOB).json()
    assert all(j["params"].get("owner") in (None, owner_key("bob-token")) for j in bob_jobs)
    alice_job = next(j["job_id"] for j in alice_jobs if j["params"].get("owner"))
    assert env.client.get(f"/jobs/{alice_job}", headers=BOB).status_code == 404


def test_re_uploading_a_public_document_never_makes_it_private(env, tmp_path):
    pdf = F.digital(tmp_path / "paper.pdf")
    doc = _process(env, pdf)
    assert _process(env, pdf, ALICE) == doc                                      # duplicate of a public doc
    assert _names(env, BOB) == {"paper.pdf"}


def test_expired_private_uploads_are_removed_everywhere(env, tmp_path):
    public = _process(env, F.digital(tmp_path / "public.pdf"))
    private = _process(env, F.table_heavy(tmp_path / "alice.pdf"), ALICE)
    assert env.service.purge_expired_uploads() == []                            # still fresh

    time.sleep(0.05)
    assert env.service.purge_expired_uploads(max_age_s=0.01) == [private]
    assert _names(env, ALICE) == {"public.pdf"}
    assert not (env.cfg.paths.extracted_dir / private).exists()
    assert not (env.cfg.paths.uploads_dir / f"{private}.pdf").exists()
    assert private not in env.service.manager.load_current().docs
    assert public in env.service.manager.load_current().docs
    assert public in _evidence_docs(env, "revenue region table", ALICE)


def test_owner_store_round_trip(tmp_path):
    s = OwnerStore(tmp_path / "owners.json")
    a = owner_key("alice-token")
    s.claim(["DOC_1", "DOC_2"], a, was_public=["DOC_2"])
    assert s.is_private("DOC_1") and not s.is_private("DOC_2")
    again = OwnerStore(tmp_path / "owners.json")
    assert again.visible("DOC_1", a) and not again.visible("DOC_1", owner_key("bob-token"))
    assert again.hidden_for(None) == frozenset({"DOC_1"}) and again.hidden_for(a) == frozenset()
    assert owner_key("") is None and owner_key("alice-token") != "alice-token"


def test_a_visitor_can_delete_only_their_own_upload(env, tmp_path):
    public = _process(env, F.digital(tmp_path / "public.pdf"))
    private = _process(env, F.table_heavy(tmp_path / "alice.pdf"), ALICE)
    docs = {d["filename"]: d for d in env.client.get("/documents", headers=ALICE).json()["documents"]}
    assert docs["alice.pdf"]["private"] and not docs["public.pdf"]["private"]

    assert env.client.delete(f"/documents/{private}", headers=BOB).status_code == 404     # not Bob's
    assert env.client.delete(f"/documents/{public}", headers=ALICE).status_code == 404    # public stays
    r = env.client.delete(f"/documents/{private}", headers=ALICE)
    assert r.status_code == 200 and r.json()["removed_from_disk"] is True
    assert _names(env, ALICE) == {"public.pdf"}
    assert private not in env.service.manager.load_current().docs
    assert not (env.cfg.paths.uploads_dir / f"{private}.pdf").exists()


def test_owner_store_release_keeps_a_shared_upload(tmp_path):
    s = OwnerStore(tmp_path / "owners.json")
    a, b = owner_key("alice-token"), owner_key("bob-token")
    s.claim(["DOC_1"], a)
    s.claim(["DOC_1"], b)
    assert s.release("DOC_1", a) is False and s.visible("DOC_1", b) and not s.visible("DOC_1", a)
    assert s.release("DOC_1", b) is True
