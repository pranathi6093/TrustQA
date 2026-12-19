"""Hybrid retrieval: dense (FAISS) + sparse (BM25) -> RRF -> cross-encoder rerank -> evidence.

``Retriever.search(query)`` returns a ``RetrievalResult`` (evidence plus diagnostics:
per-stage candidate lists, warnings, timings, model revisions). ``retrieve(query)`` is the
spec §10 function and returns only ``list[EvidenceRecord]``.

Stages (``retrieval.*`` config):
1. dense: ``dense_top_k`` children by cosine (query embedded with ``query_prompt``);
2. BM25: ``bm25_top_k`` children sharing at least one query token;
3. RRF over the stages that ran (``rrf_k``), keep ``rrf_top_k``;
4. rerank all RRF candidates with the cross-encoder; keep ``reranker_top_k``
   (with ``use_reranker: false`` the first ``reranker_top_k`` RRF results are kept).

Evidence: ``make_evidence_id(query_id, chunk_id)``; document, provenance, content and
relationships are deep copies of the INDEXED child chunk; scores carry every stage's
1-based rank and raw score (``None`` where a stage did not return the chunk);
``index_build_id`` names the build. ``assert_evidence_current`` raises
``StaleEvidenceError`` for evidence from another build or whose chunk changed.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Optional

from trustqa.config import TrustQAConfig, load_config
from trustqa.exceptions import IndexConsistencyError, RetrievalError, StaleEvidenceError
from trustqa.ids import make_evidence_id, make_query_id
from trustqa.ingestion.warnings import make_warning
from trustqa.logging_utils import get_logger
from trustqa.retrieval.fusion import FusedHit, RankedHit, rank_scored, rrf_fuse
from trustqa.retrieval.lifecycle import BuildReport, IndexManager
from trustqa.retrieval.store import IndexBuild
from trustqa.retrieval.text import bm25_tokenize, index_text
from trustqa.schemas.schema import EvidenceRecord, ExtractionWarning, RetrievalScores, Severity

log = get_logger("retrieval.retriever")

INDEX_EMPTY = "INDEX_EMPTY"
QUERY_NO_BM25_TOKENS = "QUERY_NO_BM25_TOKENS"
QUERY_TRUNCATED = "QUERY_TRUNCATED"
RERANK_INPUT_TRUNCATED = "RERANK_INPUT_TRUNCATED"
NO_CANDIDATES = "NO_CANDIDATES"
DENSE, SPARSE = "dense", "bm25"


@dataclass
class RetrievalResult:
    query_id: str
    query: str
    index_build_id: str
    evidence: list[EvidenceRecord]
    dense: list[RankedHit] = field(default_factory=list)
    bm25: list[RankedHit] = field(default_factory=list)
    fused: list[FusedHit] = field(default_factory=list)
    reranked: list[tuple[str, float]] = field(default_factory=list)
    warnings: list[ExtractionWarning] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)
    models: dict = field(default_factory=dict)


def _warn(code: str, message: str, **details) -> ExtractionWarning:
    return make_warning(code, message, Severity.WARNING, component="retrieval", **details)


class Retriever:
    def __init__(self, config: Optional[TrustQAConfig] = None, embedder=None, reranker=None,
                 manager: Optional[IndexManager] = None) -> None:
        self.cfg = config or (manager.cfg if manager else load_config())
        self.manager = manager or IndexManager(self.cfg, embedder=embedder, reranker=reranker)

    @property
    def embedder(self):
        return self.manager.embedder

    @property
    def reranker(self):
        return self.manager.reranker

    # ------------------------------------------------------------------ search
    def _load_checked(self) -> IndexBuild:
        build = self.manager.load_current()
        if self.cfg.retrieval.check_stale_on_query:
            problems = self.manager.quick_stale_problems(build)
            if problems:
                raise IndexConsistencyError(
                    f"index build {build.build_id} is stale; run refresh before retrieving: " + "; ".join(problems[:5]),
                    details={"index_build_id": build.build_id, "problems": problems})
        return build

    def search(self, query: str, query_id: Optional[str] = None,
               exclude_docs: Optional[frozenset[str]] = None) -> RetrievalResult:
        """``exclude_docs``: documents that must never be returned (another visitor's private uploads)."""
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("query must be a non-empty string")
        r = self.cfg.retrieval
        qid = query_id or make_query_id()
        timings: dict[str, float] = {}
        t_all = time.perf_counter()
        build = self._load_checked()
        res = RetrievalResult(qid, query, build.build_id, [], timings_s=timings)
        if not len(build.dense):
            res.warnings.append(_warn(INDEX_EMPTY, f"index build {build.build_id} contains no child chunks"))
            return res

        rankings: dict[str, list[RankedHit]] = {}
        if r.use_dense:
            t = time.perf_counter()
            n_q = self.embedder.query_tokens(query)
            if n_q > self.embedder.max_seq_length:
                res.warnings.append(_warn(QUERY_TRUNCATED, f"query has {n_q} embedder tokens > "
                                          f"{self.embedder.max_seq_length}; the embedder truncates it",
                                          tokens=n_q))
            qv = self.embedder.encode_query(query)
            k = len(build.dense) if exclude_docs else r.dense_top_k      # filter first, then keep the top k
            res.dense = rank_scored(self._allowed(build, build.dense.search(qv, k), exclude_docs), r.dense_top_k)
            rankings[DENSE] = res.dense
            timings["dense"] = time.perf_counter() - t
        if r.use_bm25:
            t = time.perf_counter()
            toks = bm25_tokenize(query)
            if not toks:
                res.warnings.append(_warn(QUERY_NO_BM25_TOKENS, "query has no BM25 tokens"))
            scored = dict(self._allowed(build, build.bm25.scores(toks).items(), exclude_docs))
            res.bm25 = rank_scored(scored.items(), r.bm25_top_k) if scored else []
            rankings[SPARSE] = res.bm25
            timings["bm25"] = time.perf_counter() - t

        t = time.perf_counter()
        res.fused = rrf_fuse(rankings, r.rrf_k, r.rrf_top_k)
        timings["rrf"] = time.perf_counter() - t
        if not res.fused:
            res.warnings.append(_warn(NO_CANDIDATES, "no retriever returned a candidate"))
            timings["total"] = time.perf_counter() - t_all
            return res

        rerank: dict[str, tuple[int, float]] = {}
        if r.use_reranker:
            t = time.perf_counter()
            texts = [index_text(build.chunks[f.chunk_id], build.settings.index_section_path) for f in res.fused]
            rr = self.reranker
            limit = int(rr.max_seq_length)
            over = [f.chunk_id for f, tx in zip(res.fused, texts) if rr.pair_length(query, tx) > limit]
            if over:
                res.warnings.append(_warn(RERANK_INPUT_TRUNCATED, f"{len(over)} query+chunk pairs exceed the "
                                          f"reranker's {limit} tokens and are truncated", chunk_ids=over))
            scores = rr.score(query, texts)
            order = sorted(zip(res.fused, scores), key=lambda fs: (-fs[1], fs[0].rrf_rank))
            res.reranked = [(f.chunk_id, s) for f, s in order]
            rerank = {cid: (i, s) for i, (cid, s) in enumerate(res.reranked, start=1)}
            final = [f for f, _ in order][: r.reranker_top_k]
            timings["rerank"] = time.perf_counter() - t
            res.models["reranker"] = {"model_id": rr.model_id, "revision": rr.revision, "activation": rr.activation}
        else:
            final = res.fused[: r.reranker_top_k]

        for i, f in enumerate(final, start=1):
            res.evidence.append(self._evidence(build, qid, f, rerank.get(f.chunk_id), i))
        if r.use_dense:
            res.models["embedder"] = {"model_id": self.embedder.model_id, "revision": self.embedder.revision}
        timings["total"] = time.perf_counter() - t_all
        for k in timings:
            timings[k] = round(timings[k], 4)
        return res

    @staticmethod
    def _allowed(build: IndexBuild, hits, exclude_docs: Optional[frozenset[str]]) -> list[tuple[str, float]]:
        hits = list(hits)
        if not exclude_docs:
            return hits
        return [(cid, s) for cid, s in hits if build.chunks[cid].document.doc_id not in exclude_docs]

    @staticmethod
    def _evidence(build: IndexBuild, query_id: str, f: FusedHit, rerank: Optional[tuple[int, float]],
                  final_rank: int) -> EvidenceRecord:
        chunk = build.chunks[f.chunk_id]
        scores = RetrievalScores(
            dense_rank=f.ranks.get(DENSE), dense_score=f.scores.get(DENSE),
            bm25_rank=f.ranks.get(SPARSE), bm25_score=f.scores.get(SPARSE),
            rrf_rank=f.rrf_rank, rrf_score=f.rrf_score,
            rerank_rank=rerank[0] if rerank else None, rerank_score=rerank[1] if rerank else None,
            final_rank=final_rank)
        return EvidenceRecord(
            evidence_id=make_evidence_id(query_id, chunk.chunk_id), query_id=query_id, chunk_id=chunk.chunk_id,
            document=chunk.document.model_copy(deep=True),
            provenance=[p.model_copy(deep=True) for p in chunk.provenance],
            content=chunk.content.model_copy(deep=True),
            relationships=chunk.relationships.model_copy(deep=True),
            scores=scores, index_build_id=build.build_id)

    def retrieve(self, query: str, query_id: Optional[str] = None) -> list[EvidenceRecord]:
        return self.search(query, query_id).evidence

    # ------------------------------------------------------------------ evidence freshness
    def assert_evidence_current(self, evidence: Iterable[EvidenceRecord]) -> None:
        """Raise StaleEvidenceError unless every record comes from the current build and its
        chunk is still indexed with identical content, provenance and relationships."""
        build = self.manager.load_current()
        stale: list[dict] = []
        for ev in evidence:
            chunk = build.chunks.get(ev.chunk_id)
            if ev.index_build_id != build.build_id:
                stale.append({"evidence_id": ev.evidence_id, "reason": "OTHER_INDEX_BUILD",
                              "evidence_build": ev.index_build_id})
            elif chunk is None:
                stale.append({"evidence_id": ev.evidence_id, "reason": "CHUNK_NOT_INDEXED"})
            elif (chunk.content != ev.content or chunk.provenance != ev.provenance
                  or chunk.relationships != ev.relationships or chunk.document != ev.document):
                stale.append({"evidence_id": ev.evidence_id, "reason": "CHUNK_CHANGED"})
        if stale:
            raise StaleEvidenceError(f"{len(stale)} evidence record(s) are stale relative to index build "
                                     f"{build.build_id}", details={"current_build": build.build_id, "stale": stale})


# --------------------------------------------------------------------------- spec §10 functions
_DEFAULT: Optional[Retriever] = None


def build_index(config: Optional[TrustQAConfig] = None, doc_ids: Optional[list[str]] = None,
                rebuild: bool = False) -> BuildReport:
    """Run the tokenizer gate and bring the index up to date (all documents, or ``doc_ids``)."""
    mgr = IndexManager(config)
    if rebuild:
        return mgr.rebuild()
    return mgr.refresh() if doc_ids is None else mgr.add_documents(doc_ids)


def retrieve(query: str, config: Optional[TrustQAConfig] = None, query_id: Optional[str] = None
             ) -> list[EvidenceRecord]:
    """Spec §10: query -> ranked evidence records from the current index build."""
    global _DEFAULT
    if config is not None:
        return Retriever(config).retrieve(query, query_id)
    if _DEFAULT is None:
        _DEFAULT = Retriever()
    return _DEFAULT.retrieve(query, query_id)
