"""Index lifecycle: build, add, delete and rebuild per document; staleness detection.

Layout under ``paths.indexes_dir``::

    CURRENT                      # text file: the active index_build_id (replaced atomically)
    builds/<index_build_id>/     # immutable builds (store.py)

Every mutation runs the tokenizer gate for the affected documents, derives a NEW build from
the current one (only added / changed documents are embedded; others keep their vectors),
verifies FAISS / BM25 / snapshot consistency, saves it, and then switches ``CURRENT``.
A crash before the switch leaves the previous build active. Evidence produced by any other
build is stale (``retriever.assert_evidence_current``).

Staleness (``status``): the index settings differ from the configuration (embedding model
or revision, BM25 parameters, index-text options), or an indexed document's ``chunks.jsonl``
changed / vanished, or its chunks are themselves out of date (gate reasons, e.g. the PDF was
re-ingested). ``refresh`` repairs all of it; a settings change forces a full rebuild.

``max_concurrent_jobs: 1``: there is no cross-process lock; run one writer at a time.
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from trustqa.chunking.pipeline import CHUNKS_FILE, load_chunks
from trustqa.chunking.tokenization import TokenCounter
from trustqa.config import TrustQAConfig, load_config
from trustqa.exceptions import IndexConsistencyError, IndexError_
from trustqa.ids import sha256_file
from trustqa.logging_utils import get_logger
from trustqa.retrieval import gate as G
from trustqa.retrieval.models import get_embedder, get_reranker
from trustqa.retrieval.store import DocEntry, IndexBuild, IndexSettings
from trustqa.retrieval.text import index_text
from trustqa.schemas.schema import ChunkLevel, ChunkRecord

log = get_logger("retrieval.lifecycle")
CURRENT = "CURRENT"
BUILDS = "builds"

# staleness reasons beyond the gate's
CHUNKS_CHANGED = "CHUNKS_CHANGED"
DOCUMENT_REMOVED = "DOCUMENT_REMOVED"


@dataclass
class StalenessReport:
    index_build_id: Optional[str]
    settings_changed: list[str] = field(default_factory=list)
    stale_documents: dict[str, list[str]] = field(default_factory=dict)
    not_indexed: list[str] = field(default_factory=list)

    @property
    def is_stale(self) -> bool:
        return bool(self.settings_changed or self.stale_documents)

    def to_dict(self) -> dict:
        return {"index_build_id": self.index_build_id, "is_stale": self.is_stale,
                "settings_changed": self.settings_changed, "stale_documents": self.stale_documents,
                "not_indexed": self.not_indexed}


@dataclass
class BuildReport:
    index_build_id: Optional[str]
    parent_build_id: Optional[str]
    changed: bool
    full_rebuild: bool = False
    added: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    rechunked: dict[str, list[str]] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    over_length: dict[str, dict] = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    model_limits: dict = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class IndexManager:
    def __init__(self, config: Optional[TrustQAConfig] = None, embedder=None, reranker=None,
                 counter: Optional[TokenCounter] = None) -> None:
        self.cfg = config or load_config()
        self._embedder = embedder
        self._reranker = reranker
        self.counter = counter
        self.root = Path(self.cfg.paths.indexes_dir)
        self.builds_dir = self.root / BUILDS
        self._cache: Optional[IndexBuild] = None

    # ------------------------------------------------------------------ models
    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = get_embedder(self.cfg)
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None and self.cfg.retrieval.use_reranker:
            self._reranker = get_reranker(self.cfg)
        return self._reranker

    # ------------------------------------------------------------------ builds
    def current_build_id(self) -> Optional[str]:
        p = self.root / CURRENT
        if not p.exists():
            return None
        bid = p.read_text(encoding="utf-8").strip()
        return bid or None

    def load_current(self) -> IndexBuild:
        bid = self.current_build_id()
        if bid is None:
            raise IndexError_(f"no index has been built in {self.root}; run build_index first")
        if self._cache is None or self._cache.build_id != bid:
            self._cache = IndexBuild.load(self.builds_dir / bid)
        return self._cache

    def _switch(self, build: IndexBuild) -> None:
        build.save(self.builds_dir)
        tmp = self.root / f".{CURRENT}.tmp"
        tmp.write_text(build.build_id, encoding="utf-8")
        os.replace(tmp, self.root / CURRENT)
        self._cache = build
        self._prune(build.build_id)
        log.info("index build %s is current (%s)", build.build_id, build.counts)

    def _prune(self, current: str) -> None:
        keep = self.cfg.retrieval.keep_previous_builds
        dirs = [d for d in self.builds_dir.iterdir() if d.is_dir()]
        for d in dirs:
            if d.name.startswith(".tmp-"):
                shutil.rmtree(d, ignore_errors=True)
        old = sorted((d for d in dirs if d.name != current and not d.name.startswith(".tmp-")),
                     key=lambda d: d.stat().st_mtime, reverse=True)
        for d in old[keep:]:
            shutil.rmtree(d, ignore_errors=True)

    # ------------------------------------------------------------------ settings
    def _configured_settings_fields(self) -> dict:
        r = self.cfg.retrieval
        return {"embedding_model_id": self.embedder.model_id, "embedding_revision": self.embedder.revision,
                "index_section_path": r.index_section_path, "bm25_k1": float(r.bm25_k1), "bm25_b": float(r.bm25_b)}

    def expected_settings(self) -> IndexSettings:
        return IndexSettings(dim=int(self.embedder.dim), **self._configured_settings_fields())

    def settings_diff(self, build: IndexBuild) -> list[str]:
        """Settings fields that differ, without loading the embedding model."""
        probe = IndexSettings(dim=build.settings.dim, **self._configured_settings_fields())
        return build.settings.diff(probe)

    # ------------------------------------------------------------------ staleness
    def _chunks_file(self, doc_id: str) -> Path:
        return self.cfg.paths.extracted_dir / doc_id / CHUNKS_FILE

    def quick_stale_problems(self, build: IndexBuild) -> list[str]:
        """Cheap per-query check: settings and the SHA-256 of each indexed chunks.jsonl."""
        out = [f"setting changed: {k}" for k in self.settings_diff(build)]
        for doc_id, e in build.docs.items():
            f = self._chunks_file(doc_id)
            if not f.exists():
                out.append(f"{doc_id}: chunks.jsonl removed")
            elif sha256_file(f) != e.chunks_sha256:
                out.append(f"{doc_id}: chunks.jsonl changed since indexing")
        return out

    def status(self) -> StalenessReport:
        processed = set(G.processed_doc_ids(self.cfg))
        bid = self.current_build_id()
        if bid is None:
            return StalenessReport(None, not_indexed=sorted(processed))
        build = self.load_current()
        rep = StalenessReport(bid, settings_changed=self.settings_diff(build),
                              not_indexed=sorted(processed - set(build.docs)))
        for doc_id, e in build.docs.items():
            reasons: list[str] = []
            if doc_id not in processed:
                reasons.append(DOCUMENT_REMOVED)
            f = self._chunks_file(doc_id)
            if not f.exists() or sha256_file(f) != e.chunks_sha256:
                reasons.append(CHUNKS_CHANGED)
            if doc_id in processed:
                st = G.chunk_status(self.cfg, doc_id)
                reasons.extend(r for r in st.reasons if r not in reasons)
                if st.manifest and st.manifest.get("input_sha256") != e.chunk_inputs_sha256 \
                        and G.EXTRACTION_CHANGED not in reasons:
                    reasons.append(G.EXTRACTION_CHANGED)
            if reasons:
                rep.stale_documents[doc_id] = reasons
        return rep

    # ------------------------------------------------------------------ document loading
    def _load_doc(self, doc_id: str) -> tuple[DocEntry, list[ChunkRecord]]:
        m = G.read_chunk_manifest(self.cfg, doc_id)
        if m is None:
            raise IndexConsistencyError(f"{doc_id}: chunks_manifest.json missing")
        chunks = load_chunks(doc_id, self.cfg)
        want = {ChunkLevel.PARENT: m["tokenizer_id"], ChunkLevel.CHILD: m.get("child_tokenizer_id", m["tokenizer_id"])}
        bad = [c.chunk_id for c in chunks if c.tokenizer_id != want[c.chunk_level] or "approx-" in c.tokenizer_id]
        if bad:
            raise IndexConsistencyError(f"{doc_id}: chunks with approximate or mismatched tokenizer ids: {bad[:5]}")
        if any(c.document.doc_id != doc_id for c in chunks):
            raise IndexConsistencyError(f"{doc_id}: chunks.jsonl contains chunks of another document")
        children = [c for c in chunks if c.chunk_level is ChunkLevel.CHILD]
        meta = chunks[0].document if chunks else None
        entry = DocEntry(doc_id=doc_id, filename=meta.filename if meta else "", file_hash=m["file_hash"],
                         chunks_sha256=sha256_file(self._chunks_file(doc_id)),
                         chunk_inputs_sha256=m.get("input_sha256", {}), tokenizer_id=m["tokenizer_id"],
                         chunker_version=m["chunker_version"], chunk_ids=[c.chunk_id for c in chunks],
                         child_chunk_ids=[c.chunk_id for c in children])
        return entry, chunks

    def _embed_and_add(self, build: IndexBuild, entry: DocEntry, chunks: list[ChunkRecord]) -> dict:
        children = [c for c in chunks if c.chunk_level is ChunkLevel.CHILD]
        texts = [index_text(c, build.settings.index_section_path) for c in children]
        # D-22: every child must fit the child budget in EACH consuming model's own tokenizer.
        # Content tokens = count with special tokens minus the model's special tokens for one segment.
        over: dict[str, dict] = {}
        budget = self.cfg.chunking.child_max_tokens
        models = [("embedder", self.embedder)] + ([("reranker", self.reranker)] if self.reranker else [])
        specials = {role: m.count_tokens("") for role, m in models} if texts else {}
        emb_max = int(self.embedder.max_seq_length) if texts else 0
        for c, t in zip(children, texts):
            info = {}
            for role, m in models:
                n = m.count_tokens(t)
                if n - specials[role] > budget or (role == "embedder" and n > emb_max):
                    info[f"{role}_tokens"], info["budget"] = n - specials[role], budget
            if info:
                over[c.chunk_id] = info
        if over:
            log.warning("%s: %d child chunks exceed a model input limit and would be truncated: %s",
                        entry.doc_id, len(over), sorted(over)[:5])
        vectors = self.embedder.encode_documents(texts)
        build.add_document(entry, chunks, vectors, over)
        return over

    # ------------------------------------------------------------------ mutations
    def _sync(self, doc_ids: Optional[list[str]], *, remove_missing: bool, force_replace: frozenset = frozenset(),
              force_rechunk: bool = False, from_scratch: bool = False) -> BuildReport:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        processed = G.processed_doc_ids(self.cfg)
        targets = processed if doc_ids is None else list(doc_ids)
        missing = [d for d in targets if d not in processed]
        if missing and doc_ids is not None:
            raise IndexConsistencyError(f"documents not processed (no extraction outputs): {missing}")

        cur_id = self.current_build_id()
        cur = self.load_current() if cur_id else None
        full = from_scratch or cur is None
        if cur is not None and not from_scratch:
            diff = self.settings_diff(cur)
            if diff:
                log.warning("index settings changed (%s): full rebuild", diff)
                full = True
        if full and doc_ids is not None and cur is not None:
            # a full rebuild must cover every document, not just the requested ones
            targets = processed

        t = time.perf_counter()
        gate_results = G.ensure_chunks_current(self.cfg, targets, self.counter, force=force_rechunk)
        timings["gate"] = time.perf_counter() - t
        limits = G.verify_model_limits(self.cfg, self.embedder, self.reranker)

        if full:
            build = IndexBuild.empty(self.expected_settings(), G.chunking_config_json(self.cfg),
                                     parent_build_id=cur.build_id if cur else None)
        else:
            assert cur is not None
            build = cur.derive()
            build.chunking_config = G.chunking_config_json(self.cfg)
        rep = BuildReport(None, build.parent_build_id, False, full_rebuild=full, model_limits=limits)
        build.extra["model_limits"] = limits

        t = time.perf_counter()
        for g in gate_results:
            if g.rechunked:
                rep.rechunked[g.doc_id] = g.reasons
            if not g.ok:
                rep.failed[g.doc_id] = f"{type(g.error).__name__}: {g.error}"
                if g.doc_id in build.docs:  # never keep chunks that could not be brought up to date
                    build.remove_document(g.doc_id)
                    rep.removed.append(g.doc_id)
                continue
            try:
                entry, chunks = self._load_doc(g.doc_id)
            except Exception as e:
                rep.failed[g.doc_id] = f"{type(e).__name__}: {e}"
                if g.doc_id in build.docs:
                    build.remove_document(g.doc_id)
                    rep.removed.append(g.doc_id)
                continue
            old = build.docs.get(g.doc_id)
            if old is not None:
                if (old.chunks_sha256 == entry.chunks_sha256 and old.chunk_inputs_sha256 == entry.chunk_inputs_sha256
                        and g.doc_id not in force_replace):
                    rep.unchanged.append(g.doc_id)
                    continue
                build.remove_document(g.doc_id)
                rep.replaced.append(g.doc_id)
            else:
                rep.added.append(g.doc_id)
            rep.over_length.update(self._embed_and_add(build, entry, chunks))
        timings["embed_and_index"] = time.perf_counter() - t

        if remove_missing:
            for doc_id in sorted(set(build.docs) - set(processed)):
                build.remove_document(doc_id)
                rep.removed.append(doc_id)

        rep.changed = full or bool(rep.added or rep.replaced or rep.removed)
        if rep.changed:
            t = time.perf_counter()
            self._switch(build)
            timings["save"] = time.perf_counter() - t
            rep.index_build_id = build.build_id
        else:
            rep.index_build_id = cur.build_id if cur else None
            rep.parent_build_id = cur.parent_build_id if cur else None
        rep.counts = (build if rep.changed else cur).counts  # type: ignore[union-attr]
        timings["total"] = time.perf_counter() - t0
        rep.timings_s = {k: round(v, 3) for k, v in timings.items()}
        return rep

    def refresh(self) -> BuildReport:
        """Bring the index in line with every processed document (add, replace, remove)."""
        return self._sync(None, remove_missing=True)

    def add_documents(self, doc_ids: list[str]) -> BuildReport:
        """Index (or update, if changed) the given processed documents."""
        return self._sync(list(doc_ids), remove_missing=False)

    def rebuild_document(self, doc_id: str, rechunk: bool = False) -> BuildReport:
        """Re-embed one document unconditionally (optionally re-chunk it first)."""
        return self._sync([doc_id], remove_missing=False, force_replace=frozenset([doc_id]), force_rechunk=rechunk)

    def rebuild(self, rechunk: bool = False) -> BuildReport:
        """Full rebuild of every processed document into a fresh build."""
        return self._sync(None, remove_missing=True, force_rechunk=rechunk, from_scratch=True)

    def delete_documents(self, doc_ids: list[str]) -> BuildReport:
        t0 = time.perf_counter()
        cur = self.load_current()
        unknown = [d for d in doc_ids if d not in cur.docs]
        if unknown:
            raise IndexConsistencyError(f"documents not in index build {cur.build_id}: {unknown}")
        build = cur.derive()
        for d in doc_ids:
            build.remove_document(d)
        self._switch(build)
        return BuildReport(build.build_id, cur.build_id, True, removed=list(doc_ids), counts=build.counts,
                           timings_s={"total": round(time.perf_counter() - t0, 3)})
