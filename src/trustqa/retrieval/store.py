"""One immutable index build: FAISS + BM25 + chunk snapshot + manifest.

A build lives in ``indexes_dir/builds/<index_build_id>/``:

* ``manifest.json`` — format, ``index_build_id``, ``parent_build_id``, settings (embedding
  model id + resolved revision + dim, BM25 tokenizer version / k1 / b / idf variant,
  index-text version, section-path switch), chunking config, one entry per document
  (``file_hash``, SHA-256 of its ``chunks.jsonl``, the chunk manifest's input hashes,
  tokenizer id, chunk ids), over-length chunks, counts, and the SHA-256 of every file below;
* ``dense.faiss`` + ``dense_ids.json`` — serialized FAISS index and its int64 -> chunk_id map;
* ``bm25.json`` — token lists per child chunk;
* ``chunks.jsonl`` — every chunk (parents and children) of the indexed documents, so
  evidence is always built from exactly the version that was indexed.

Builds are never modified after saving; every add / delete / rebuild derives a new build
with a new ``index_build_id`` (lifecycle.py switches the ``CURRENT`` pointer atomically).
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import faiss

from trustqa.exceptions import IndexConsistencyError
from trustqa.ids import make_index_build_id, sha256_file
from trustqa.io.jsonl import read_jsonl, write_jsonl
from trustqa.retrieval.bm25_index import IDF_VARIANT, BM25Index
from trustqa.retrieval.dense_index import FAISS_INDEX_TYPE, DenseIndex
from trustqa.retrieval.text import BM25_TOKENIZER_VERSION, INDEX_TEXT_VERSION, bm25_tokenize, index_text
from trustqa.schemas.schema import SCHEMA_VERSION, ChunkLevel, ChunkRecord

INDEX_FORMAT = "trustqa-index-1"
MANIFEST = "manifest.json"
DENSE = "dense.faiss"
DENSE_IDS = "dense_ids.json"
BM25 = "bm25.json"
CHUNKS = "chunks.jsonl"
DATA_FILES = (DENSE, DENSE_IDS, BM25, CHUNKS)


@dataclass(frozen=True)
class IndexSettings:
    """Everything that determines index CONTENT. Any difference requires a full rebuild."""

    embedding_model_id: str
    embedding_revision: Optional[str]
    dim: int
    index_section_path: bool
    bm25_k1: float
    bm25_b: float
    bm25_tokenizer: str = BM25_TOKENIZER_VERSION
    bm25_idf: str = IDF_VARIANT
    index_text_version: str = INDEX_TEXT_VERSION
    faiss_index_type: str = FAISS_INDEX_TYPE
    normalized_embeddings: bool = True

    def diff(self, other: "IndexSettings") -> list[str]:
        a, b = asdict(self), asdict(other)
        return sorted(k for k in a if a[k] != b[k])


@dataclass
class DocEntry:
    doc_id: str
    filename: str
    file_hash: str
    chunks_sha256: str
    chunk_inputs_sha256: dict
    tokenizer_id: str
    chunker_version: str
    chunk_ids: list[str] = field(default_factory=list)        # all levels, file order
    child_chunk_ids: list[str] = field(default_factory=list)


def _canon(data) -> bytes:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _write_bytes(path: Path, data: bytes) -> None:
    with open(path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


class IndexBuild:
    def __init__(self, build_id: str, settings: IndexSettings, chunking_config: dict,
                 parent_build_id: Optional[str] = None) -> None:
        self.build_id = build_id
        self.parent_build_id = parent_build_id
        self.settings = settings
        self.chunking_config = chunking_config
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.dense = DenseIndex(settings.dim)
        self.bm25 = BM25Index(settings.bm25_k1, settings.bm25_b)
        self.chunks: dict[str, ChunkRecord] = {}
        self.docs: dict[str, DocEntry] = {}
        self.over_length: dict[str, dict] = {}
        self.extra: dict = {}

    # ------------------------------------------------------------------ construction
    @classmethod
    def empty(cls, settings: IndexSettings, chunking_config: dict, parent_build_id: Optional[str] = None
              ) -> "IndexBuild":
        return cls(make_index_build_id(), settings, chunking_config, parent_build_id)

    def derive(self) -> "IndexBuild":
        """A mutable copy with a NEW build id whose parent is this build."""
        new = IndexBuild(make_index_build_id(), self.settings, self.chunking_config, self.build_id)
        new.dense = self.dense.copy()
        new.bm25 = self.bm25.copy()
        new.chunks = dict(self.chunks)
        new.docs = {k: DocEntry(**asdict(v)) for k, v in self.docs.items()}
        new.over_length = dict(self.over_length)
        new.extra = dict(self.extra)
        return new

    # ------------------------------------------------------------------ mutation
    def add_document(self, entry: DocEntry, chunks: list[ChunkRecord], vectors, over_length: dict) -> None:
        if entry.doc_id in self.docs:
            raise IndexConsistencyError(f"{entry.doc_id} is already in build {self.build_id}")
        children = [c for c in chunks if c.chunk_level is ChunkLevel.CHILD]
        if [c.chunk_id for c in children] != entry.child_chunk_ids:
            raise IndexConsistencyError(f"{entry.doc_id}: child ids do not match the document entry")
        for c in chunks:
            if c.document.doc_id != entry.doc_id or c.chunk_id in self.chunks:
                raise IndexConsistencyError(f"chunk {c.chunk_id} is foreign or duplicated")
        self.dense.add(entry.child_chunk_ids, vectors)
        for c in children:
            self.bm25.add(c.chunk_id, bm25_tokenize(index_text(c, self.settings.index_section_path)))
        for c in chunks:
            self.chunks[c.chunk_id] = c
        self.docs[entry.doc_id] = entry
        self.over_length.update(over_length)

    def remove_document(self, doc_id: str) -> DocEntry:
        entry = self.docs.pop(doc_id, None)
        if entry is None:
            raise IndexConsistencyError(f"{doc_id} is not in build {self.build_id}")
        self.dense.remove(entry.child_chunk_ids)
        self.bm25.remove(entry.child_chunk_ids)
        for cid in entry.chunk_ids:
            self.chunks.pop(cid, None)
            self.over_length.pop(cid, None)
        return entry

    # ------------------------------------------------------------------ queries
    def children_ids(self) -> list[str]:
        return sorted(c for e in self.docs.values() for c in e.child_chunk_ids)

    def problems(self) -> list[str]:
        out = list(self.dense.problems())
        kids = self.children_ids()
        stored_kids = sorted(cid for cid, c in self.chunks.items() if c.chunk_level is ChunkLevel.CHILD)
        if self.dense.chunk_ids != kids:
            out.append("FAISS chunk ids differ from the manifest's child chunk ids")
        if self.bm25.chunk_ids != kids:
            out.append("BM25 chunk ids differ from the manifest's child chunk ids")
        if stored_kids != kids:
            out.append("chunk snapshot children differ from the manifest's child chunk ids")
        all_ids = sorted(c for e in self.docs.values() for c in e.chunk_ids)
        if all_ids != sorted(self.chunks):
            out.append("chunk snapshot differs from the manifest's chunk ids")
        if self.dense.dim != self.settings.dim:
            out.append("dense dim differs from settings")
        return out

    def assert_consistent(self) -> None:
        p = self.problems()
        if p:
            raise IndexConsistencyError(f"index build {self.build_id} is inconsistent: " + "; ".join(p),
                                        details={"problems": p})

    @property
    def counts(self) -> dict:
        return {"documents": len(self.docs), "chunks": len(self.chunks), "children": len(self.dense)}

    # ------------------------------------------------------------------ persistence
    def manifest(self, file_hashes: dict) -> dict:
        return {
            "format": INDEX_FORMAT,
            "schema_version": SCHEMA_VERSION,
            "index_build_id": self.build_id,
            "parent_build_id": self.parent_build_id,
            "created_at": self.created_at,
            "settings": asdict(self.settings),
            "faiss_version": faiss.__version__,
            "next_int_id": self.dense.next_id,
            "chunking_config": self.chunking_config,
            "documents": {k: asdict(v) for k, v in sorted(self.docs.items())},
            "over_length": self.over_length,
            "counts": self.counts,
            "files_sha256": file_hashes,
            "extra": self.extra,
        }

    def save(self, builds_dir: Path) -> Path:
        self.assert_consistent()
        builds_dir.mkdir(parents=True, exist_ok=True)
        final = builds_dir / self.build_id
        if final.exists():
            raise IndexConsistencyError(f"build directory {final} already exists")
        tmp = builds_dir / f".tmp-{self.build_id}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        try:
            _write_bytes(tmp / DENSE, self.dense.to_bytes())
            _write_bytes(tmp / DENSE_IDS, _canon(self.dense.id_pairs()))
            _write_bytes(tmp / BM25, _canon(self.bm25.to_dict()))
            ordered = [self.chunks[c] for e in sorted(self.docs.values(), key=lambda e: e.doc_id) for c in e.chunk_ids]
            write_jsonl(tmp / CHUNKS, ordered)
            hashes = {f: sha256_file(tmp / f) for f in DATA_FILES}
            _write_bytes(tmp / MANIFEST, json.dumps(self.manifest(hashes), indent=2, sort_keys=True,
                                                    ensure_ascii=False).encode("utf-8"))
            os.replace(tmp, final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return final

    @classmethod
    def load(cls, build_dir: Path) -> "IndexBuild":
        mpath = build_dir / MANIFEST
        if not mpath.exists():
            raise IndexConsistencyError(f"index manifest missing: {mpath}")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if m.get("format") != INDEX_FORMAT:
            raise IndexConsistencyError(f"unsupported index format {m.get('format')!r}")
        for f in DATA_FILES:
            if not (build_dir / f).exists() or sha256_file(build_dir / f) != m["files_sha256"].get(f):
                raise IndexConsistencyError(f"index file {f} in {build_dir} is missing or corrupted (hash mismatch)")
        settings = IndexSettings(**m["settings"])
        b = cls(m["index_build_id"], settings, m["chunking_config"], m.get("parent_build_id"))
        b.created_at = m["created_at"]
        b.dense = DenseIndex.from_parts(settings.dim, (build_dir / DENSE).read_bytes(),
                                        json.loads((build_dir / DENSE_IDS).read_text(encoding="utf-8")),
                                        m["next_int_id"])
        b.bm25 = BM25Index.from_dict(json.loads((build_dir / BM25).read_text(encoding="utf-8")))
        b.chunks = {c.chunk_id: c for c in read_jsonl(build_dir / CHUNKS, model=ChunkRecord).records}  # type: ignore[union-attr]
        b.docs = {k: DocEntry(**v) for k, v in m["documents"].items()}
        b.over_length = m.get("over_length", {})
        b.extra = m.get("extra", {})
        b.assert_consistent()
        return b
