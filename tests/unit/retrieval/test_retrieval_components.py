"""BM25 tokenization and determinism, RRF maths, BM25 scoring, FAISS dense index."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from trustqa.exceptions import IndexConsistencyError
from trustqa.retrieval.bm25_index import BM25Index
from trustqa.retrieval.dense_index import DenseIndex
from trustqa.retrieval.fusion import RankedHit, rank_scored, rrf_fuse
from trustqa.retrieval.text import bm25_tokenize, index_text
from retrieval_builders import FakeEmbedder


# --------------------------------------------------------------------------- tokenizer
def test_bm25_tokenizer_rules():
    assert bm25_tokenize("Revenue ROSE 1,234.5 USD in Q3-2024.") == ["revenue", "rose", "1,234.5", "usd", "in", "q3",
                                                                    "2024"]
    assert bm25_tokenize("ﬁnancial") == ["financial"]                 # ligature via normalize_text
    assert bm25_tokenize("Straße") == ["strasse"]                     # casefold
    assert bm25_tokenize("收入增长") == ["收", "入", "增", "长"]          # CJK per character
    assert bm25_tokenize("x² — ½!") == ["x²", "½"]                    # no NFKC: x² stays distinct from x
    assert bm25_tokenize("") == [] and bm25_tokenize("  ... ") == []
    assert bm25_tokenize("5. 1O5 2024revenue") == ["5", "1o5", "2024revenue"]   # OCR-suspect token kept whole
    assert bm25_tokenize("12.5% of 1,234") == ["12.5", "of", "1,234"]


def test_bm25_tokenizer_is_deterministic():
    text = "The audit committee reviewed 3,400 records; Revenue = 12.5% in FY2025 (restated)."
    first = bm25_tokenize(text)
    assert all(bm25_tokenize(text) == first for _ in range(20))


def test_index_text_section_prefix_switch():
    from factories import build
    from trustqa.schemas.schema import ChunkRecord

    chunk = build(ChunkRecord)
    chunk.relationships.section_path = ["Report", "Finance"]
    assert index_text(chunk) == chunk.content.text_representation
    assert index_text(chunk, True) == "Report > Finance\n\n" + chunk.content.text_representation


# --------------------------------------------------------------------------- RRF maths
def test_rrf_scores_are_exact():
    dense = [RankedHit("A", 1, 0.9), RankedHit("B", 2, 0.8), RankedHit("C", 3, 0.7)]
    bm25 = [RankedHit("C", 1, 12.0), RankedHit("A", 2, 9.0), RankedHit("D", 3, 1.0)]
    fused = rrf_fuse({"dense": dense, "bm25": bm25}, k=60, top_k=10)
    got = {f.chunk_id: f.rrf_score for f in fused}
    assert got["A"] == pytest.approx(1 / 61 + 1 / 62, abs=1e-15)
    assert got["C"] == pytest.approx(1 / 63 + 1 / 61, abs=1e-15)
    assert got["B"] == pytest.approx(1 / 62, abs=1e-15)
    assert got["D"] == pytest.approx(1 / 63, abs=1e-15)
    assert [f.chunk_id for f in fused] == ["A", "C", "B", "D"]
    assert [f.rrf_rank for f in fused] == [1, 2, 3, 4]
    a = fused[0]
    assert a.ranks == {"dense": 1, "bm25": 2} and a.scores == {"dense": 0.9, "bm25": 9.0}
    assert fused[3].ranks == {"bm25": 3}


def test_rrf_k_changes_scores_and_topk_truncates():
    hits = {"dense": [RankedHit("A", 1, 1.0), RankedHit("B", 2, 0.5)]}
    f = rrf_fuse(hits, k=1, top_k=1)
    assert len(f) == 1 and f[0].chunk_id == "A" and f[0].rrf_score == pytest.approx(0.5)


def test_rrf_ties_break_by_best_rank_then_chunk_id():
    # exact score tie (rank 1 in one stage each) and same best rank -> chunk id decides
    f = rrf_fuse({"dense": [RankedHit("Q2", 1, 1.0)], "bm25": [RankedHit("P1", 1, 3.0)]}, k=60, top_k=5)
    assert [h.chunk_id for h in f] == ["P1", "Q2"]
    f = rrf_fuse({"dense": [RankedHit("M", 1, 1.0), RankedHit("B", 2, .5)],
                  "bm25": [RankedHit("N", 1, 1.0), RankedHit("A", 2, .5)]}, k=60, top_k=5)
    assert [h.chunk_id for h in f] == ["M", "N", "A", "B"]


def test_rrf_is_order_independent_and_rejects_duplicates():
    d = [RankedHit("A", 1, 1.0), RankedHit("B", 2, 0.5)]
    b = [RankedHit("B", 1, 2.0), RankedHit("C", 2, 1.0)]
    one = rrf_fuse({"dense": d, "bm25": b}, 60, 10)
    two = rrf_fuse({"bm25": b, "dense": d}, 60, 10)
    assert [(h.chunk_id, h.rrf_score) for h in one] == [(h.chunk_id, h.rrf_score) for h in two]
    with pytest.raises(ValueError):
        rrf_fuse({"dense": [RankedHit("A", 1, 1.0), RankedHit("A", 2, 0.5)]}, 60, 10)
    assert rrf_fuse({"dense": [], "bm25": []}, 60, 10) == []


def test_rank_scored_sorts_by_score_then_id():
    hits = rank_scored([("b", 1.0), ("a", 1.0), ("c", 2.0)], top_k=2)
    assert [(h.chunk_id, h.rank) for h in hits] == [("c", 1), ("a", 2)]


# --------------------------------------------------------------------------- BM25
DOCS = {"c1": "revenue rose in the north region", "c2": "the audit committee reviewed revenue figures",
        "c3": "laboratory network expanded in three regions", "c4": "costs fell"}


def _bm25(order=None) -> BM25Index:
    idx = BM25Index(1.5, 0.75)
    for cid in order or DOCS:
        idx.add(cid, bm25_tokenize(DOCS[cid]))
    return idx


def test_bm25_is_deterministic_and_insertion_order_independent():
    q = bm25_tokenize("revenue in the north")
    ref = _bm25().scores(q)
    for seed in range(5):
        order = list(DOCS)
        random.Random(seed).shuffle(order)
        assert _bm25(order).scores(q) == ref          # exact float equality
    assert set(ref) == {"c1", "c2", "c3"}             # c4 shares no token -> never returned


def test_bm25_score_matches_hand_computed_lucene_idf():
    idx = BM25Index(1.5, 0.75)
    idx.add("x", ["apple", "banana"])
    idx.add("y", ["cherry"])
    s = idx.scores(["apple"])
    n_docs, n, tf, dl, avgdl, k1, b = 2, 1, 1, 2, 1.5, 1.5, 0.75
    idf = math.log(1 + (n_docs - n + 0.5) / (n + 0.5))
    expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    assert s == {"x": pytest.approx(expected, rel=1e-12)}


def test_bm25_positive_idf_fixes_rank_bm25_zero_idf_in_small_corpus():
    corpus = [["apple", "banana"], ["cherry"]]
    assert BM25Okapi(corpus).get_scores(["apple"]).tolist() == [0.0, 0.0]   # the library's ATIRE idf
    idx = BM25Index()
    idx.add("x", corpus[0])
    idx.add("y", corpus[1])
    assert idx.scores(["apple"])["x"] > 0                                    # TrustQA: positive


def test_bm25_persistence_remove_and_errors():
    idx = _bm25()
    again = BM25Index.from_dict(idx.to_dict())
    q = bm25_tokenize("revenue regions")
    assert again.scores(q) == idx.scores(q) and again.chunk_ids == idx.chunk_ids
    idx.remove(["c1"])
    assert "c1" not in idx.scores(q) and idx.chunk_ids == ["c2", "c3", "c4"]
    with pytest.raises(IndexConsistencyError):
        idx.remove(["c1"])
    with pytest.raises(IndexConsistencyError):
        idx.add("c2", ["x"])
    assert BM25Index().scores(["x"]) == {} and idx.scores([]) == {}


# --------------------------------------------------------------------------- FAISS
def _vecs(emb, texts):
    return emb.encode_documents(texts)


def test_dense_index_search_is_cosine_and_keyed_by_chunk_id():
    emb = FakeEmbedder(dim=32)
    idx = DenseIndex(32)
    ids = list(DOCS)
    idx.add(ids, _vecs(emb, [DOCS[c] for c in ids]))
    q = emb.encode_query(DOCS["c3"])
    hits = idx.search(q, 10)
    assert hits[0][0] == "c3" and hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert {c for c, _ in hits} == set(ids) and len(hits) == 4          # k > ntotal: no -1 padding leaks
    for cid, s in hits:
        assert s == pytest.approx(float(np.dot(q, idx.vector(cid))), abs=1e-5)
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)


def test_dense_index_remove_persist_and_ids_never_reused():
    emb = FakeEmbedder(dim=16)
    idx = DenseIndex(16)
    idx.add(["a", "b"], _vecs(emb, ["alpha", "beta"]))
    idx.remove(["a"])
    idx.add(["c"], _vecs(emb, ["gamma"]))
    assert idx.id_pairs() == [[1, "b"], [2, "c"]] and idx.next_id == 3
    again = DenseIndex.from_parts(16, idx.to_bytes(), idx.id_pairs(), idx.next_id)
    q = emb.encode_query("gamma")
    assert again.search(q, 5) == idx.search(q, 5) and again.problems() == []
    with pytest.raises(IndexConsistencyError):
        DenseIndex.from_parts(16, idx.to_bytes(), [[1, "b"]], 3)          # id map does not match FAISS


def test_dense_index_rejects_bad_vectors_and_duplicates():
    idx = DenseIndex(4)
    with pytest.raises(IndexConsistencyError, match="normalized"):
        idx.add(["a"], np.array([[1.0, 1.0, 0, 0]], dtype=np.float32))
    with pytest.raises(IndexConsistencyError, match="shape"):
        idx.add(["a"], np.ones((1, 3), dtype=np.float32))
    with pytest.raises(IndexConsistencyError, match="NaN"):
        idx.add(["a"], np.array([[np.nan, 0, 0, 0]], dtype=np.float32))
    idx.add(["a"], np.eye(4, dtype=np.float32)[:1])
    with pytest.raises(IndexConsistencyError, match="duplicate"):
        idx.add(["a"], np.eye(4, dtype=np.float32)[1:2])
    with pytest.raises(IndexConsistencyError):
        idx.remove(["zzz"])
    assert DenseIndex(4).search(np.eye(4, dtype=np.float32)[0], 3) == []
