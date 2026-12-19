"""Pre-built demo library: pack on one machine, restore into an empty data dir elsewhere (registry points at
the restored PDFs), and leave a data dir that already has a library alone."""

from __future__ import annotations

import tarfile

import pytest

import pdf_factory as F
from api_builders import make_env, upload, wait_job
from trustqa.cloud import LIBRARY_META, pack_demo_library, restore_demo_library
from trustqa.io.jsonl import read_jsonl
from trustqa.schemas.schema import DocumentRecord


@pytest.fixture
def built(tmp_path):
    env = make_env(tmp_path / "a")
    up = upload(env.client, F.digital(tmp_path / "paper.pdf"))
    r = env.client.post("/documents/process", json={"upload_ids": [a["upload_id"] for a in up["accepted"]]})
    assert wait_job(env.client, r.json()["job_id"])["state"] == "done"
    archive = tmp_path / "lib.tar.gz"
    return env, archive, pack_demo_library(env.cfg, archive)


def test_pack_and_restore_elsewhere(built, tmp_path):
    env, archive, meta = built
    assert len(meta["documents"]) == 1 and meta["index_build_id"].startswith("IDX_")
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert LIBRARY_META in names and not any("_staging" in n for n in names)

    data = tmp_path / "elsewhere" / "data"
    got = restore_demo_library(archive, data)
    assert got == meta
    doc = meta["documents"][0]
    rec = read_jsonl(data / "extracted" / "registry.jsonl", model=DocumentRecord).records[0]
    assert rec.source_path == str((data / "uploads" / f"{doc}.pdf").resolve())
    assert (data / "indexes").is_dir() and (data / "extracted" / doc).is_dir()
    assert restore_demo_library(archive, data) == meta                # marker: still reports the library


def test_restore_never_overwrites_an_existing_library(built, tmp_path):
    _, archive, _ = built
    data = tmp_path / "data"
    (data / "extracted").mkdir(parents=True)
    (data / "extracted" / "registry.jsonl").write_text("", encoding="utf-8")
    assert restore_demo_library(archive, data) is None
    assert restore_demo_library(tmp_path / "missing.tar.gz", tmp_path / "empty") is None


def test_a_newer_shipped_library_replaces_the_restored_one(built, tmp_path):
    _, archive, meta = built
    data = tmp_path / "live" / "data"
    assert restore_demo_library(archive, data) == meta
    old = dict(meta, index_build_id="IDX_old")                       # what an earlier version of the app restored
    (data / "extracted" / LIBRARY_META).write_text(__import__("json").dumps(old), encoding="utf-8")
    (data / "uploads" / "visitor.pdf").write_bytes(b"%PDF temp")
    assert restore_demo_library(archive, data) == meta
    assert not (data / "uploads" / "visitor.pdf").exists()
    assert (data / "extracted" / "registry.jsonl").exists()
