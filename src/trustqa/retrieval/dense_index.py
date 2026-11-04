"""FAISS dense index keyed by ``chunk_id``.

``faiss.IndexIDMap2(faiss.IndexFlatIP(dim))``: exact inner product over unit vectors
(= cosine similarity). FAISS needs int64 ids, so each chunk gets a monotonically
increasing integer that is never reused within an index lineage; the mapping is
persisted next to the index. ``IndexIDMap2`` supports ``remove_ids`` (per-document
delete without re-embedding the rest of the corpus).

Installed API (faiss-cpu 1.15.1, introspected): ``add_with_ids``, ``remove_ids``,
``search`` (pads missing results with id ``-1``), ``serialize_index`` /
``deserialize_index`` (numpy uint8 buffers; used instead of ``write_index`` so paths
are handled by Python), ``vector_to_array(index.id_map)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import faiss
import numpy as np

from trustqa.exceptions import IndexConsistencyError

FAISS_INDEX_TYPE = "IndexIDMap2(IndexFlatIP)"
NORM_TOLERANCE = 1e-3


def check_unit_vectors(vectors: np.ndarray, dim: int) -> np.ndarray:
    v = np.ascontiguousarray(vectors, dtype=np.float32)
    if v.ndim != 2 or v.shape[1] != dim:
        raise IndexConsistencyError(f"expected vectors of shape (n, {dim}), got {v.shape}")
    if not np.all(np.isfinite(v)):
        raise IndexConsistencyError("embeddings contain NaN or inf")
    if v.shape[0]:
        norms = np.linalg.norm(v, axis=1)
        if np.max(np.abs(norms - 1.0)) > NORM_TOLERANCE:
            raise IndexConsistencyError(
                f"embeddings are not L2-normalized (norms {norms.min():.4f}..{norms.max():.4f}); "
                "inner product would not be cosine similarity")
    return v


class DenseIndex:
    def __init__(self, dim: int) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self._int_of: dict[str, int] = {}
        self._chunk_of: dict[int, str] = {}
        self.next_id = 0

    def __len__(self) -> int:
        return len(self._int_of)

    @property
    def chunk_ids(self) -> list[str]:
        return sorted(self._int_of)

    def add(self, chunk_ids: Sequence[str], vectors: np.ndarray) -> None:
        v = check_unit_vectors(vectors, self.dim)
        if len(chunk_ids) != v.shape[0]:
            raise IndexConsistencyError(f"{len(chunk_ids)} chunk ids for {v.shape[0]} vectors")
        if len(set(chunk_ids)) != len(chunk_ids) or any(c in self._int_of for c in chunk_ids):
            raise IndexConsistencyError("dense: duplicate chunk id")
        if not chunk_ids:
            return
        ids = np.arange(self.next_id, self.next_id + len(chunk_ids), dtype=np.int64)
        self._index.add_with_ids(v, ids)
        for cid, i in zip(chunk_ids, ids.tolist()):
            self._int_of[cid] = i
            self._chunk_of[i] = cid
        self.next_id += len(chunk_ids)

    def remove(self, chunk_ids: Sequence[str]) -> None:
        missing = [c for c in chunk_ids if c not in self._int_of]
        if missing:
            raise IndexConsistencyError(f"dense: chunks not indexed: {missing[:5]}")
        if not chunk_ids:
            return
        ids = np.array([self._int_of[c] for c in chunk_ids], dtype=np.int64)
        removed = self._index.remove_ids(ids)
        if removed != len(chunk_ids):
            raise IndexConsistencyError(f"dense: removed {removed} vectors, expected {len(chunk_ids)}")
        for c in chunk_ids:
            del self._chunk_of[self._int_of.pop(c)]

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if not self._int_of:
            return []
        q = check_unit_vectors(np.asarray(query_vector, dtype=np.float32).reshape(1, -1), self.dim)
        scores, ids = self._index.search(q, min(top_k, len(self._int_of)))
        out = [(self._chunk_of[i], float(s)) for s, i in zip(scores[0].tolist(), ids[0].tolist()) if i != -1]
        return sorted(out, key=lambda cs: (-cs[1], cs[0]))

    def vector(self, chunk_id: str) -> np.ndarray:
        return self._index.reconstruct(self._int_of[chunk_id])

    def problems(self) -> list[str]:
        out = []
        faiss_ids = set(faiss.vector_to_array(self._index.id_map).tolist())
        if self._index.ntotal != len(self._int_of):
            out.append(f"FAISS holds {self._index.ntotal} vectors but the id map has {len(self._int_of)}")
        if faiss_ids != set(self._chunk_of):
            out.append("FAISS ids differ from the chunk id map")
        if any(i >= self.next_id for i in faiss_ids):
            out.append("FAISS id >= next_id")
        return out

    # ------------------------------------------------------------------ persistence
    def to_bytes(self) -> bytes:
        return faiss.serialize_index(self._index).tobytes()

    def id_pairs(self) -> list[list]:
        return [[i, self._chunk_of[i]] for i in sorted(self._chunk_of)]

    @classmethod
    def from_parts(cls, dim: int, data: bytes, id_pairs: list[list], next_id: int) -> "DenseIndex":
        idx = cls(dim)
        idx._index = faiss.deserialize_index(np.frombuffer(data, dtype=np.uint8))
        if idx._index.d != dim:
            raise IndexConsistencyError(f"FAISS index dim {idx._index.d} != manifest dim {dim}")
        for i, cid in id_pairs:
            idx._int_of[cid] = int(i)
            idx._chunk_of[int(i)] = cid
        idx.next_id = next_id
        problems = idx.problems()
        if problems:
            raise IndexConsistencyError("dense index inconsistent: " + "; ".join(problems))
        return idx

    def copy(self) -> "DenseIndex":
        return DenseIndex.from_parts(self.dim, self.to_bytes(), self.id_pairs(), self.next_id)
