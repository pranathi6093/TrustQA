"""Index build: add / remove documents, FAISS-BM25-snapshot consistency, persistence, corruption."""

from __future__ import annotations

import json

import pytest

from retrieval_builders import FakeEmbedder, FakeReranker, make_chunks
from trustqa.chunking.tokenization import ApproxTokenCounter
from trustqa.config import load_config
from trustqa.exceptions import ConfigError, IndexConsistencyError, ModelLoadError
from trustqa.retrieval import gate as G
from trustqa.retrieval.store import DENSE, MANIFEST, DocEntry, IndexBuild, IndexSettings
from trustqa.retrieval.text import index_text
from trustqa.schemas.schema import ChunkLevel

EMB = FakeEmbedder(dim=32)


def _settings(**kw) -> IndexSettings:
    base = dict(embedding_model_id=EMB.model_id, embedding_revision=EMB.revision, dim=EMB.dim,
                index_section_path=False, bm25_k1=1.5, bm25_b=0.75)
    return IndexSettings(**{**base, **kw})


def _add(build: IndexBuild, tag: str):
    chunks = make_chunks(tag)
    kids = [c for c in chunks if c.chunk_level is ChunkLevel.CHILD]
    doc = chunks[0].document
    entry = DocEntry(doc.doc_id, doc.filename, doc.file_hash, "0" * 64, {}, chunks[0].tokenizer_id, "v",
                     [c.chunk_id for c in chunks], [c.chunk_id for c in kids])
    build.add_document(entry, chunks, EMB.encode_documents([index_text(c) for c in kids]), {})
    return doc.doc_id, chunks


def test_add_remove_keep_faiss_bm25_and_snapshot_consistent():
    b = IndexBuild.empty(_settings(), {})
    fin, fin_chunks = _add(b, "finance")
    aud, _ = _add(b, "audit")
    assert b.problems() == []
    assert b.dense.chunk_ids == b.bm25.chunk_ids == b.children_ids()
    assert set(b.chunks) == {cid for d in b.docs.values() for cid in d.chunk_ids}
    assert any(c.chunk_level is ChunkLevel.PARENT for c in b.chunks.values())   # parents kept in the snapshot
    n_fin_kids = len(b.docs[fin].child_chunk_ids)
    b.remove_document(fin)
    assert b.problems() == [] and fin not in b.docs
    assert not any(c.startswith(fin) for c in [*b.dense.chunk_ids, *b.bm25.chunk_ids, *b.chunks])
    with pytest.raises(IndexConsistencyError):
        b.remove_document(fin)
    before = b.dense.next_id
    _add(b, "finance")                                # re-adding after delete works with NEW FAISS ids
    assert b.problems() == [] and b.dense.next_id == before + n_fin_kids
    assert min(i for i, _ in b.dense.id_pairs() if _.startswith(fin)) >= before


def test_add_rejects_duplicates_and_mismatched_entries():
    b = IndexBuild.empty(_settings(), {})
    _add(b, "finance")
    with pytest.raises(IndexConsistencyError):
        _add(b, "finance")
    chunks = make_chunks("audit")
    doc = chunks[0].document
    bad = DocEntry(doc.doc_id, doc.filename, doc.file_hash, "0" * 64, {}, "t", "v", [], ["wrong"])
    with pytest.raises(IndexConsistencyError, match="child ids"):
        b.add_document(bad, chunks, EMB.encode_documents([]), {})


def test_problems_detect_tampering():
    b = IndexBuild.empty(_settings(), {})
    _add(b, "finance")
    b.bm25.remove([b.bm25.chunk_ids[0]])
    assert any("BM25" in p for p in b.problems())
    with pytest.raises(IndexConsistencyError):
        b.assert_consistent()


def test_save_load_round_trip_and_derive(tmp_path):
    b = IndexBuild.empty(_settings(), {"x": 1})
    _add(b, "finance")
    _add(b, "audit")
    b.save(tmp_path)
    m = json.loads((tmp_path / b.build_id / MANIFEST).read_text())
    assert m["index_build_id"] == b.build_id and m["settings"]["embedding_revision"] == "fakerev1"
    assert m["counts"] == {"documents": 2, "chunks": len(b.chunks), "children": len(b.dense)}
    loaded = IndexBuild.load(tmp_path / b.build_id)
    q = EMB.encode_query("revenue rose")
    assert loaded.dense.search(q, 5) == b.dense.search(q, 5)
    assert loaded.bm25.scores(["revenue"]) == b.bm25.scores(["revenue"])
    assert loaded.chunks == b.chunks and loaded.settings == b.settings
    child = loaded.derive()
    assert child.build_id != b.build_id and child.parent_build_id == b.build_id
    child.remove_document(next(iter(child.docs)))
    assert len(loaded.docs) == 2                                         # derive never mutates its source
    with pytest.raises(IndexConsistencyError):
        b.save(tmp_path)                                                 # builds are immutable


def test_load_detects_corrupted_files(tmp_path):
    b = IndexBuild.empty(_settings(), {})
    _add(b, "finance")
    b.save(tmp_path)
    p = tmp_path / b.build_id / DENSE
    data = bytearray(p.read_bytes())
    data[len(data) // 2] ^= 0xFF                                         # flip one byte inside the vectors
    p.write_bytes(bytes(data))
    with pytest.raises(IndexConsistencyError, match="corrupted"):
        IndexBuild.load(tmp_path / b.build_id)


def test_settings_diff():
    assert _settings().diff(_settings()) == []
    assert _settings().diff(_settings(embedding_revision="other", bm25_k1=1.2)) == ["bm25_k1", "embedding_revision"]


# --------------------------------------------------------------------------- gate (no filesystem)
def test_model_limits_pass_and_fail():
    cfg = load_config(env={})
    rep = G.verify_model_limits(cfg, FakeEmbedder(), FakeReranker())
    assert rep["required_min"] == 512 and rep["embedder"]["tokenizer_model_max_length"] == 512
    with pytest.raises(ModelLoadError, match="reranker"):
        G.verify_model_limits(cfg, FakeEmbedder(), FakeReranker(tokenizer_max_length=256))
    with pytest.raises(ModelLoadError, match="embedder"):
        G.verify_model_limits(cfg, FakeEmbedder(tokenizer_max_length=128))


def test_gate_refuses_approximate_counter():
    cfg = load_config(env={})
    with pytest.raises(ModelLoadError, match="approximate"):
        G.exact_counters(cfg, ApproxTokenCounter(cfg.chunking.tokenizer_id))


def test_budget_must_cover_every_consuming_model():
    cfg = load_config(env={})
    assert cfg.chunking.child_tokenizer_ids == ["BAAI/bge-small-en-v1.5", "BAAI/bge-reranker-base",
                                                "cross-encoder/nli-deberta-v3-large"]
    G.check_budget_coverage(cfg)                              # defaults cover embedder + reranker + NLI (Phase 6)
    bad = load_config(env={}, overrides={"chunking": {"child_budget_tokenizers": []}})
    with pytest.raises(ConfigError, match="reranker"):
        G.check_budget_coverage(bad)
    no_nli = load_config(env={}, overrides={"chunking": {"child_budget_tokenizers": ["BAAI/bge-reranker-base"]}})
    with pytest.raises(ConfigError, match="nli"):
        G.check_budget_coverage(no_nli)                       # Known issue 15: the NLI premise must fit too
    G.check_budget_coverage(load_config(env={}, overrides={
        "chunking": {"child_budget_tokenizers": ["cross-encoder/nli-deberta-v3-large"]},
        "retrieval": {"use_reranker": False}}))
