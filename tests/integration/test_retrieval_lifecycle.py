"""Tokenizer gate, index lifecycle (add / delete / rebuild / refresh), staleness, retrieval and
evidence provenance, on real files with deterministic fake models (no downloads)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import pdf_factory as PF
from retrieval_builders import (
    CORPUS,
    LETTERS,
    FakeEmbedder,
    FakeReranker,
    chunk_approx,
    local_tokenizer,
    retrieval_config,
    write_corpus,
    write_extraction,
)
from trustqa.chunking.normalize import normalize_text
from trustqa.chunking.pipeline import MANIFEST_FILE, chunk_document, load_chunks
from trustqa.exceptions import (
    ConfigError,
    IndexConsistencyError,
    IndexError_,
    ModelLoadError,
    RetrievalError,
    StaleEvidenceError,
)
from trustqa.ids import make_evidence_id
from trustqa.ingestion.pipeline import IngestionPipeline
from trustqa.io.jsonl import read_jsonl, write_jsonl
from trustqa.retrieval import gate as G
from trustqa.retrieval.lifecycle import CHUNKS_CHANGED, CURRENT, DOCUMENT_REMOVED, IndexManager
from trustqa.retrieval.retriever import INDEX_EMPTY, RERANK_INPUT_TRUNCATED, Retriever
from trustqa.retrieval.store import MANIFEST
from trustqa.retrieval.text import index_text
from trustqa.schemas.schema import ChunkLevel, ContentType, EvidenceRecord

pytestmark = pytest.mark.integration


@pytest.fixture
def env(tmp_path):
    tok = local_tokenizer(tmp_path / "tok")
    cfg = retrieval_config(tmp_path / "data", tok)
    emb, rr = FakeEmbedder(), FakeReranker()
    return SimpleNamespace(cfg=cfg, tok=tok, emb=emb, rr=rr, tmp=tmp_path,
                           mgr=IndexManager(cfg, embedder=emb, reranker=rr))


def _retriever(env, mgr=None) -> Retriever:
    return Retriever(env.cfg, manager=mgr or env.mgr)


def _children(cfg, doc_id):
    return [c for c in load_chunks(doc_id, cfg) if c.chunk_level is ChunkLevel.CHILD]


def _indexed_texts(cfg, doc_id):
    """What gets embedded for a document's children (honours retrieval.index_section_path)."""
    return [index_text(c, cfg.retrieval.index_section_path) for c in _children(cfg, doc_id)]


# --------------------------------------------------------------------------- tokenizer gate
def test_gate_rechunks_approximate_and_stale_documents(env):
    ids = write_corpus(env.cfg)
    fin = ids["finance"]
    chunk_approx(env.cfg, fin)
    st = G.chunk_status(env.cfg, fin)
    assert {G.TOKENIZER_APPROXIMATE, G.TOKENIZER_CHANGED} <= set(st.reasons)
    assert G.chunk_status(env.cfg, ids["audit"]).reasons == [G.CHUNKS_MISSING]

    res = {r.doc_id: r for r in G.ensure_chunks_current(env.cfg)}
    assert res[fin].rechunked and G.TOKENIZER_APPROXIMATE in res[fin].reasons
    assert res[ids["audit"]].rechunked and res[ids["audit"]].reasons == [G.CHUNKS_MISSING]
    m = json.loads((env.cfg.paths.extracted_dir / fin / MANIFEST_FILE).read_text())
    assert m["tokenizer_exact"] is True and m["tokenizer_id"] == str(env.tok)
    assert {c.tokenizer_id for c in load_chunks(fin, env.cfg)} == {str(env.tok)}
    assert not any(r.rechunked for r in G.ensure_chunks_current(env.cfg))      # now current: no-op

    write_extraction(env.cfg, "finance", [["Revenue fell sharply in 2026."]], heading="Financial Results")
    assert G.chunk_status(env.cfg, fin).reasons == [G.EXTRACTION_CHANGED]
    cfg2 = retrieval_config(env.tmp / "data", env.tok)
    cfg2.chunking.overlap_tokens = 40
    assert G.CHUNKING_CONFIG_CHANGED in G.chunk_status(cfg2, ids["audit"]).reasons


def test_gate_rechunks_documents_chunked_under_the_pre_d22_rule(env):
    """Child budget = max over every consuming model's tokenizer (D-07 amendment). A document chunked with
    the embedder tokenizer alone must be re-chunked, and afterwards no child exceeds ANY tokenizer's budget."""
    from trustqa.chunking.tokenization import HFTokenCounter
    from transformers import AutoTokenizer

    tok2 = local_tokenizer(env.tmp / "tok_chars", vocab=LETTERS)        # character-level: many more tokens
    long_text = " ".join(CORPUS["finance"][0] * 12)
    write_extraction(env.cfg, "long", [[long_text]], heading="Long")
    doc = G.processed_doc_ids(env.cfg)[0]
    G.ensure_chunks_current(env.cfg)                                    # old rule: one tokenizer
    old_children = _children(env.cfg, doc)

    cfg2 = retrieval_config(env.tmp / "data", env.tok, extra_tokenizers=(tok2,))
    st = G.chunk_status(cfg2, doc)
    assert G.TOKENIZER_CHANGED in st.reasons and G.CHUNKING_CONFIG_CHANGED in st.reasons
    (r,) = G.ensure_chunks_current(cfg2)
    assert r.rechunked and G.chunk_status(cfg2, doc).is_current
    m = json.loads((cfg2.paths.extracted_dir / doc / MANIFEST_FILE).read_text())
    assert m["child_tokenizer_id"] == f"max({env.tok},{tok2})" and m["tokenizer_exact"] is True
    assert {t["tokenizer_id"]: t["role"] for t in m["tokenizers"]} == {str(env.tok): "parent+child",
                                                                       str(tok2): "child"}
    counters = [HFTokenCounter(AutoTokenizer.from_pretrained(str(t)), str(t)) for t in (env.tok, tok2)]
    new_children = _children(cfg2, doc)
    assert len(new_children) > len(old_children)
    for c in new_children:
        assert all(k.count(c.content.text_representation) <= cfg2.chunking.child_max_tokens for k in counters)
    # a legacy manifest (written before D-22: no child tokenizer id) is re-chunked too
    path = cfg2.paths.extracted_dir / doc / MANIFEST_FILE
    legacy = json.loads(path.read_text())
    del legacy["child_tokenizer_id"]
    path.write_text(json.dumps(legacy))
    assert G.TOKENIZER_CHANGED in G.chunk_status(cfg2, doc).reasons
    # the index refuses a configuration whose reranker is not covered by the child budget
    bad = retrieval_config(env.tmp / "data", env.tok)
    bad.models.reranker.model_id = "some/other-reranker"
    with pytest.raises(ConfigError, match="reranker"):
        IndexManager(bad, embedder=env.emb, reranker=env.rr).refresh()


def test_gate_refuses_when_the_real_tokenizer_is_unavailable(env):
    cfg = retrieval_config(env.tmp / "data", env.tmp / "no-such-tokenizer")
    write_corpus(cfg, ("finance",))
    with pytest.raises(ModelLoadError, match="approximate"):
        G.ensure_chunks_current(cfg)
    with pytest.raises(ModelLoadError):
        IndexManager(cfg, embedder=env.emb, reranker=env.rr).refresh()


# --------------------------------------------------------------------------- build / lifecycle
def test_build_from_approximate_chunks_rechunks_and_records_manifest(env):
    ids = write_corpus(env.cfg)
    for d in ids.values():
        chunk_approx(env.cfg, d)
    rep = env.mgr.refresh()
    assert rep.changed and rep.full_rebuild and sorted(rep.added) == sorted(ids.values())
    assert all(G.TOKENIZER_APPROXIMATE in r for r in rep.rechunked.values()) and len(rep.rechunked) == 3
    assert rep.model_limits["embedder"]["tokenizer_model_max_length"] == 512
    assert rep.model_limits["reranker"]["tokenizer_model_max_length"] == 512
    build = env.mgr.load_current()
    assert build.problems() == [] and (env.cfg.paths.indexes_dir / CURRENT).read_text() == rep.index_build_id
    assert all(not c.tokenizer_id.startswith("approx-") for c in build.chunks.values())
    m = json.loads((env.cfg.paths.indexes_dir / "builds" / rep.index_build_id / MANIFEST).read_text())
    assert m["settings"]["embedding_model_id"] == "fake/embedder" and m["settings"]["embedding_revision"] == "fakerev1"
    assert m["settings"]["bm25_tokenizer"] == "trustqa-bm25-tok-1" and m["parent_build_id"] is None
    fin = m["documents"][ids["finance"]]
    assert fin["tokenizer_id"] == str(env.tok) and fin["child_chunk_ids"] == [c.chunk_id for c in
                                                                               _children(env.cfg, ids["finance"])]
    assert set(m["files_sha256"]) == {"dense.faiss", "dense_ids.json", "bm25.json", "chunks.jsonl"}
    assert sorted(build.dense.chunk_ids) == sorted(build.bm25.chunk_ids) == sorted(
        c.chunk_id for d in ids.values() for c in _children(env.cfg, d))


def test_refresh_without_changes_is_a_noop(env):
    write_corpus(env.cfg)
    first = env.mgr.refresh()
    n = len(env.emb.encoded)
    again = env.mgr.refresh()
    assert not again.changed and again.index_build_id == first.index_build_id and len(again.unchanged) == 3
    assert len(env.emb.encoded) == n                                   # nothing re-embedded


def test_add_document_embeds_only_the_new_document(env):
    ids = write_corpus(env.cfg, ("finance", "audit"))
    first = env.mgr.add_documents(list(ids.values()))
    n = len(env.emb.encoded)
    res_id = write_extraction(env.cfg, "research", [CORPUS["research"][0]], heading=CORPUS["research"][1])
    rep = env.mgr.add_documents([res_id])
    assert rep.added == [res_id] and rep.parent_build_id == first.index_build_id
    assert env.emb.encoded[n:] == _indexed_texts(env.cfg, res_id)
    ev = _retriever(env).retrieve("laboratory network expanded")
    assert ev[0].document.doc_id == res_id
    with pytest.raises(IndexConsistencyError, match="not processed"):
        env.mgr.add_documents(["DOC_ffffffffffffffff"])


def test_delete_document_removes_it_everywhere(env):
    ids = write_corpus(env.cfg)
    env.mgr.refresh()
    aud = ids["audit"]
    rep = env.mgr.delete_documents([aud])
    b = env.mgr.load_current()
    assert rep.removed == [aud] and aud not in b.docs and b.problems() == []
    assert not any(c.startswith(aud) for c in [*b.dense.chunk_ids, *b.bm25.chunk_ids, *b.chunks])
    ev = _retriever(env).retrieve("audit committee reviewed the methodology")
    assert all(e.document.doc_id != aud for e in ev)
    assert env.mgr.status().not_indexed == [aud]                       # still processed, no longer indexed
    with pytest.raises(IndexConsistencyError):
        env.mgr.delete_documents([aud])


def test_rebuild_document_and_full_rebuild_match_incremental(env):
    ids = write_corpus(env.cfg)
    for d in ids.values():                                             # incremental, one at a time
        env.mgr.add_documents([d])
    queries = ["revenue rose in 2025", "audit committee", "new laboratories in Lyon"]
    inc = {q: [(e.chunk_id, e.scores) for e in _retriever(env).retrieve(q, "Q_a")] for q in queries}
    before = env.mgr.current_build_id()
    n = len(env.emb.encoded)
    rep = env.mgr.rebuild_document(ids["finance"])
    assert rep.replaced == [ids["finance"]] and rep.index_build_id != before
    assert env.emb.encoded[n:] == _indexed_texts(env.cfg, ids["finance"])
    full = env.mgr.rebuild()
    assert full.full_rebuild and sorted(full.added) == sorted(ids.values())
    for q in queries:
        assert [(e.chunk_id, e.scores) for e in _retriever(env).retrieve(q, "Q_a")] == inc[q]


def test_stale_detection_and_refresh(env):
    ids = write_corpus(env.cfg)
    env.mgr.refresh()
    fin, aud = ids["finance"], ids["audit"]
    assert not env.mgr.status().is_stale

    write_extraction(env.cfg, "finance", [["Revenue fell sharply in 2026 after the merger."]], heading="Results")
    st = env.mgr.status()
    assert st.is_stale and st.stale_documents == {fin: [G.EXTRACTION_CHANGED]}
    chunk_document(fin, env.cfg)                                       # chunks.jsonl now differs from the index
    assert CHUNKS_CHANGED in env.mgr.status().stale_documents[fin]
    with pytest.raises(IndexConsistencyError, match="stale"):
        _retriever(env).retrieve("revenue")

    import shutil
    shutil.rmtree(env.cfg.paths.extracted_dir / aud)                   # document removed from disk
    assert DOCUMENT_REMOVED in env.mgr.status().stale_documents[aud]
    rep = env.mgr.refresh()
    assert rep.replaced == [fin] and rep.removed == [aud] and not env.mgr.status().is_stale
    ev = _retriever(env).retrieve("revenue fell after the merger")
    assert "merger" in ev[0].content.text_representation


def test_settings_or_model_change_marks_the_whole_index_stale(env):
    write_corpus(env.cfg)
    env.mgr.refresh()
    cfg2 = retrieval_config(env.tmp / "data", env.tok, bm25_k1=1.2)
    mgr2 = IndexManager(cfg2, embedder=env.emb, reranker=env.rr)
    assert mgr2.status().settings_changed == ["bm25_k1"]
    with pytest.raises(IndexConsistencyError, match="bm25_k1"):
        Retriever(cfg2, manager=mgr2).retrieve("revenue")
    assert mgr2.refresh().full_rebuild and not mgr2.status().is_stale
    mgr3 = IndexManager(cfg2, embedder=FakeEmbedder(revision="fakerev2"), reranker=env.rr)
    assert mgr3.status().settings_changed == ["embedding_revision"]


def test_failed_document_is_reported_in_place_and_others_indexed(env):
    ids = write_corpus(env.cfg)
    (env.cfg.paths.extracted_dir / ids["audit"] / "elements.jsonl").write_text("{not json\n", encoding="utf-8")
    rep = env.mgr.refresh()
    assert list(rep.failed) == [ids["audit"]] and sorted(rep.added) == sorted([ids["finance"], ids["research"]])


def test_old_builds_are_pruned(env):
    ids = write_corpus(env.cfg)
    env.mgr.refresh()
    env.mgr.rebuild_document(ids["finance"])
    env.mgr.rebuild_document(ids["audit"])
    builds = [d.name for d in (env.cfg.paths.indexes_dir / "builds").iterdir()]
    assert len(builds) == 2 and env.mgr.current_build_id() in builds   # current + keep_previous_builds=1


# --------------------------------------------------------------------------- retrieval and evidence
def test_evidence_records_copy_provenance_and_carry_stage_scores(env):
    ids = write_corpus(env.cfg)
    env.mgr.refresh()
    r = _retriever(env)
    res = r.search("Revenue rose 12 percent in 2025", query_id="Q_test1")
    build = env.mgr.load_current()
    assert 1 <= len(res.evidence) <= env.cfg.retrieval.reranker_top_k
    assert res.evidence[0].document.doc_id == ids["finance"]
    dense = {h.chunk_id: h for h in res.dense}
    bm25 = {h.chunk_id: h for h in res.bm25}
    fused = {f.chunk_id: f for f in res.fused}
    rerank = {cid: (i, s) for i, (cid, s) in enumerate(res.reranked, start=1)}
    on_disk = {c.chunk_id: c for d in ids.values() for c in load_chunks(d, env.cfg)}
    for i, ev in enumerate(res.evidence, start=1):
        chunk = build.chunks[ev.chunk_id]
        assert chunk.chunk_level is ChunkLevel.CHILD
        assert ev.evidence_id == make_evidence_id("Q_test1", ev.chunk_id) and ev.query_id == "Q_test1"
        assert ev.index_build_id == build.build_id
        assert ev.provenance == chunk.provenance == on_disk[ev.chunk_id].provenance
        assert ev.content == chunk.content and ev.document == chunk.document
        assert ev.relationships == chunk.relationships
        s = ev.scores
        assert s.final_rank == i
        assert (s.rrf_rank, s.rrf_score) == (fused[ev.chunk_id].rrf_rank, fused[ev.chunk_id].rrf_score)
        assert (s.rerank_rank, s.rerank_score) == rerank[ev.chunk_id]
        if ev.chunk_id in dense:
            assert (s.dense_rank, s.dense_score) == (dense[ev.chunk_id].rank, dense[ev.chunk_id].score)
        else:
            assert s.dense_rank is None and s.dense_score is None
        if ev.chunk_id in bm25:
            assert (s.bm25_rank, s.bm25_score) == (bm25[ev.chunk_id].rank, bm25[ev.chunk_id].score)
        else:
            assert s.bm25_rank is None
    ev0 = res.evidence[0]
    ev0.provenance[0].page_num = 1
    ev0.provenance[0].engine_version = "mutated"
    assert build.chunks[ev0.chunk_id].provenance[0].engine_version != "mutated"   # deep copy
    out = env.tmp / "evidence.jsonl"
    write_jsonl(out, res.evidence)
    assert len(read_jsonl(out, model=EvidenceRecord).records) == len(res.evidence)


def test_retrieval_is_deterministic_and_survives_reload(env):
    write_corpus(env.cfg)
    env.mgr.refresh()
    q = "external auditors issued an opinion"
    a = _retriever(env).retrieve(q, "Q_det")
    b = _retriever(env).retrieve(q, "Q_det")
    fresh = IndexManager(env.cfg, embedder=FakeEmbedder(), reranker=FakeReranker())
    c = Retriever(env.cfg, manager=fresh).retrieve(q, "Q_det")
    key = lambda evs: [(e.evidence_id, e.scores, e.content, e.provenance) for e in evs]  # noqa: E731
    assert key(a) == key(b) == key(c)


def test_stale_evidence_error(env):
    ids = write_corpus(env.cfg, ("finance", "audit"))
    env.mgr.refresh()
    r = _retriever(env)
    old = r.retrieve("revenue rose", "Q_old")
    r.assert_evidence_current(old)                                     # current: no error
    tampered = old[0].model_copy(deep=True)
    tampered.content.text_representation = "Revenue rose 99 percent."
    with pytest.raises(StaleEvidenceError) as e:
        r.assert_evidence_current([tampered])
    assert e.value.details["stale"][0]["reason"] == "CHUNK_CHANGED"
    write_extraction(env.cfg, "research", [CORPUS["research"][0]], heading=CORPUS["research"][1])
    env.mgr.refresh()                                                  # new build
    with pytest.raises(StaleEvidenceError) as e:
        r.assert_evidence_current(old)
    assert e.value.details["stale"][0]["reason"] == "OTHER_INDEX_BUILD"
    r.assert_evidence_current(r.retrieve("revenue rose", "Q_new"))


def test_ablation_switches(env):
    write_corpus(env.cfg)
    env.mgr.refresh()
    q = "audit committee reviewed figures"
    cfg = retrieval_config(env.tmp / "data", env.tok, use_reranker=False)
    rr = FakeReranker()
    res = Retriever(cfg, manager=IndexManager(cfg, embedder=env.emb, reranker=rr)).search(q)
    assert rr.calls == 0 and all(e.scores.rerank_rank is None for e in res.evidence)
    assert [e.chunk_id for e in res.evidence] == [f.chunk_id for f in res.fused][: cfg.retrieval.reranker_top_k]
    cfg = retrieval_config(env.tmp / "data", env.tok, use_dense=False)
    res = Retriever(cfg, manager=IndexManager(cfg, embedder=env.emb, reranker=env.rr)).search(q)
    assert res.dense == [] and all(e.scores.dense_rank is None and e.scores.bm25_rank for e in res.evidence)
    cfg = retrieval_config(env.tmp / "data", env.tok, use_bm25=False)
    res = Retriever(cfg, manager=IndexManager(cfg, embedder=env.emb, reranker=env.rr)).search(q)
    assert res.bm25 == [] and all(e.scores.bm25_rank is None and e.scores.dense_rank for e in res.evidence)


def test_limits_and_errors(env):
    with pytest.raises(IndexError_, match="no index"):
        _retriever(env).retrieve("revenue")
    write_corpus(env.cfg)
    mgr = IndexManager(env.cfg, embedder=FakeEmbedder(max_seq_length=8), reranker=FakeReranker(max_seq_length=12))
    rep = mgr.refresh()
    assert rep.over_length and all("embedder_tokens" in v for v in rep.over_length.values())
    m = json.loads((env.cfg.paths.indexes_dir / "builds" / rep.index_build_id / MANIFEST).read_text())
    assert m["over_length"] == rep.over_length
    res = Retriever(env.cfg, manager=mgr).search("revenue rose in the northern region")
    assert RERANK_INPUT_TRUNCATED in [w.code for w in res.warnings]
    with pytest.raises(RetrievalError):
        _retriever(env).retrieve("   ")


def test_empty_index_returns_no_evidence_with_warning(env):
    write_extraction(env.cfg, "blank", [[]])
    env.mgr.refresh()
    res = _retriever(env).search("anything")
    assert res.evidence == [] and [w.code for w in res.warnings] == [INDEX_EMPTY]


# --------------------------------------------------------------------------- from real PDFs
def test_pdf_to_evidence_traces_back_to_the_pdf(env):
    import pymupdf

    cfg = env.cfg
    pipe = IngestionPipeline(cfg)
    docs = {name: pipe.process_pdf(maker(env.tmp / f"{name}.pdf")).document.document.doc_id
            for name, maker in (("digital", PF.digital), ("table", PF.table_heavy), ("multi", PF.multipage_table))}
    for d in docs.values():
        chunk_approx(cfg, d)                                           # as produced without the real tokenizer
    rep = env.mgr.refresh()
    assert sorted(rep.added) == sorted(docs.values()) and len(rep.rechunked) == 3
    r = _retriever(env)
    ev = r.retrieve("Expenditure Schedule Item Amount EUR Line 25")
    assert ev[0].document.doc_id == docs["multi"] and ev[0].content.type is ContentType.TABLE
    assert ev[0].content.structured_data.column_units == [None, "EUR"] and ev[0].relationships.table_ids
    ev = r.retrieve("research spending rose sharply laboratory network")   # PARA1 occurs only in digital.pdf
    top = ev[0]
    assert top.document.doc_id == docs["digital"]
    pdf = pymupdf.open(env.tmp / "digital.pdf")
    for p in top.provenance:
        page_text = "".join(normalize_text(pdf[p.page_num - 1].get_text()).split())
        span = "".join(top.content.text_representation[p.char_start:p.char_end].split())
        assert span in page_text
