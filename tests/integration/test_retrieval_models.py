"""Real BAAI/bge-small-en-v1.5 + BAAI/bge-reranker-base on PDFs (CPU). Skipped unless both models and
the BGE tokenizer are already in the local Hugging Face cache (these tests never download)."""

from __future__ import annotations

import re

import numpy as np
import pytest

import pdf_factory as PF
from retrieval_builders import chunk_approx, retrieval_config
from trustqa.chunking.pipeline import load_chunks
from trustqa.chunking.tokenization import reset_token_counter_cache
from trustqa.ingestion.pipeline import IngestionPipeline
from trustqa.retrieval import gate as G
from trustqa.retrieval.lifecycle import IndexManager
from trustqa.retrieval.models import MODEL_POOL
from trustqa.retrieval.retriever import Retriever
from trustqa.schemas.schema import ChunkLevel, ContentType

EMBEDDER, RERANKER = "BAAI/bge-small-en-v1.5", "BAAI/bge-reranker-base"


def _cached(repo: str, filename: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo, filename), str)


MODELS_CACHED = all(_cached(r, f) for r in (EMBEDDER, RERANKER) for f in ("config.json", "model.safetensors"))
pytestmark = [pytest.mark.integration, pytest.mark.requires_models,
              pytest.mark.skipif(not MODELS_CACHED, reason=f"{EMBEDDER} / {RERANKER} not in the local HF cache")]
HEX40 = re.compile(r"^[0-9a-f]{40}$")


@pytest.fixture(scope="module")
def indexed(tmp_path_factory):
    reset_token_counter_cache()
    tmp = tmp_path_factory.mktemp("real")
    cfg = retrieval_config(tmp / "data")                     # default models, downloads disabled
    pipe = IngestionPipeline(cfg)
    docs = {name: pipe.process_pdf(maker(tmp / f"{name}.pdf")).document.document.doc_id
            for name, maker in (("digital", PF.digital), ("table", PF.table_heavy), ("multi", PF.multipage_table),
                                ("large", PF.large_multipage_table))}
    for d in docs.values():
        chunk_approx(cfg, d)                                 # simulate sandbox chunks with estimated counts
    mgr = IndexManager(cfg)
    rep = mgr.refresh()
    return cfg, docs, mgr, rep


def test_gate_rechunked_with_the_real_tokenizer_and_checked_512(indexed):
    cfg, docs, mgr, rep = indexed
    assert not rep.failed and sorted(rep.added) == sorted(docs.values())
    assert all(G.TOKENIZER_APPROXIMATE in r for r in rep.rechunked.values()) and len(rep.rechunked) == 4
    assert rep.model_limits["embedder"]["tokenizer_model_max_length"] == 512
    assert rep.model_limits["reranker"]["tokenizer_model_max_length"] == 512
    build = mgr.load_current()
    # D-07 amendment (D-22): the child budget is the MAX over the embedder and reranker tokenizers, so
    # NO child exceeds either model's budget (before D-22, two 3-page-table row groups needed 536 / 548
    # XLM-R tokens).
    assert rep.over_length == {} and build.over_length == {}
    # Phase 6 (Known issue 15): the NLI tokenizer is part of the child budget too
    nli_id = cfg.models.nli.model_id
    child_id = f"max({EMBEDDER},{RERANKER},{nli_id})"
    assert {c.tokenizer_id for c in build.chunks.values() if c.chunk_level is ChunkLevel.PARENT} == {EMBEDDER}
    assert {c.tokenizer_id for c in build.chunks.values() if c.chunk_level is ChunkLevel.CHILD} == {child_id}
    emb, rr = mgr.embedder, mgr.reranker
    assert emb.max_seq_length == 512 and emb.dim == 384
    from transformers import AutoTokenizer

    nli_tok = AutoTokenizer.from_pretrained(nli_id, local_files_only=True)
    budget = cfg.chunking.child_max_tokens
    for c in build.chunks.values():
        text = c.content.text_representation
        n_emb, n_rr = emb.count_tokens(text) - 2, rr.count_tokens(text) - 2   # minus [CLS]/[SEP], <s>/</s>
        n_nli = len(nli_tok.encode(text, add_special_tokens=False))
        if c.chunk_level is ChunkLevel.CHILD:
            assert n_emb <= budget and n_rr <= budget and n_nli <= budget, (c.chunk_id, n_emb, n_rr, n_nli)
            assert c.token_count == max(n_emb, n_rr, n_nli)  # real counts from all three tokenizers
        else:
            assert c.token_count == n_emb                   # parents: embedder tokenizer only


def test_manifest_records_model_revision_and_unit_vectors(indexed):
    cfg, docs, mgr, rep = indexed
    build = mgr.load_current()
    assert build.settings.embedding_model_id == EMBEDDER and HEX40.match(build.settings.embedding_revision)
    assert build.settings.dim == 384 and build.problems() == []
    norms = [float(np.linalg.norm(build.dense.vector(c))) for c in build.dense.chunk_ids]
    assert max(abs(n - 1.0) for n in norms) < 1e-3
    assert HEX40.match(mgr.reranker.revision)


def test_real_hybrid_retrieval_finds_the_right_chunks(indexed):
    cfg, docs, mgr, _ = indexed
    r = Retriever(cfg, manager=mgr)
    res = r.search("What was the revenue by region in USD?", query_id="Q_real1")
    top = res.evidence[0]
    assert top.document.doc_id == docs["table"] and top.content.type is ContentType.TABLE
    assert res.models["reranker"]["activation"] == "Sigmoid"
    for e in res.evidence:
        assert 0.0 < e.scores.rerank_score < 1.0
        if e.scores.dense_score is not None:
            assert -1.0 <= e.scores.dense_score <= 1.0 + 1e-6
        chunk = mgr.load_current().chunks[e.chunk_id]
        assert e.provenance == chunk.provenance and e.content == chunk.content
    res = r.search("How much did research spending rise and why?")
    assert res.evidence[0].document.doc_id == docs["digital"]
    res = r.search("Expenditure schedule: amount in EUR for Line 25")
    assert res.evidence[0].document.doc_id == docs["multi"]


def test_large_table_row_group_children_are_retrievable(indexed):
    cfg, docs, mgr, _ = indexed
    kids = [c for c in load_chunks(docs["large"], cfg)
            if c.chunk_level is ChunkLevel.CHILD and c.content.type is ContentType.TABLE]
    assert len(kids) >= 2 and all(c.relationships.table_row_range for c in kids)   # row groups, real tokenizer
    target = kids[-1]
    last_row = target.content.structured_data.rows[-1]
    q = " ".join(x for x in last_row if x)
    res = Retriever(cfg, manager=mgr).search(q)
    assert target.chunk_id in [e.chunk_id for e in res.evidence]
    build, rr = mgr.load_current(), mgr.reranker
    # D-22: no query+chunk pair is truncated by the reranker any more
    assert all(rr.pair_length(q, build.chunks[cid].content.text_representation) <= rr.max_seq_length
               for cid, _ in res.reranked)
    assert "RERANK_INPUT_TRUNCATED" not in [w.code for w in res.warnings]


def test_real_retrieval_is_deterministic_and_respects_max_loaded_models(indexed):
    cfg, docs, mgr, _ = indexed
    r = Retriever(cfg, manager=mgr)
    q = "audit committee accounting definitions"
    a = [(e.evidence_id, e.scores) for e in r.retrieve(q, "Q_det")]
    b = [(e.evidence_id, e.scores) for e in r.retrieve(q, "Q_det")]
    assert a == b
    assert len(MODEL_POOL.loaded) <= cfg.limits.max_loaded_models
