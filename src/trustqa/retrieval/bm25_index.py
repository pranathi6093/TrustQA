"""BM25 sparse index keyed by ``chunk_id``.

Scoring uses ``rank_bm25.BM25Okapi`` (term frequencies, document lengths, k1/b) with
one change: the IDF. rank-bm25 0.2.2 uses the ATIRE idf ``log((N-n+0.5)/(n+0.5))``,
which is exactly 0 for a term found in half the corpus and negative above that (it is
then floored to ``epsilon * mean idf``). In a small corpus (e.g. 2 chunks) a term that
occurs in one chunk therefore contributes nothing. TrustQA uses the always-positive
Lucene/BM25+ idf ``log(1 + (N-n+0.5)/(n+0.5))`` instead (decision D-21), so every
matching term increases the score. A chunk is returned only if its score is > 0,
i.e. it shares at least one query term; non-matching chunks are never padded in.

Documents are kept sorted by ``chunk_id`` and the BM25 model is rebuilt from the
stored token lists, so results do not depend on insertion order. Persistence is plain
JSON (token lists), never pickle.
"""

from __future__ import annotations

import math
from typing import Optional

from rank_bm25 import BM25Okapi

from trustqa.exceptions import IndexConsistencyError

IDF_VARIANT = "lucene: log(1 + (N - n + 0.5) / (n + 0.5))"


class _PositiveIdfBM25(BM25Okapi):
    def _calc_idf(self, nd):  # noqa: D401 - overrides rank_bm25's ATIRE idf (see module docstring)
        n_docs = self.corpus_size
        for word, n in nd.items():
            self.idf[word] = math.log(1.0 + (n_docs - n + 0.5) / (n + 0.5))
        self.average_idf = (sum(self.idf.values()) / len(self.idf)) if self.idf else 0.0


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._docs: dict[str, list[str]] = {}
        self._model: Optional[_PositiveIdfBM25] = None
        self._order: list[str] = []

    # ------------------------------------------------------------------ mutation
    def add(self, chunk_id: str, tokens: list[str]) -> None:
        if chunk_id in self._docs:
            raise IndexConsistencyError(f"BM25: chunk {chunk_id} already indexed")
        self._docs[chunk_id] = list(tokens)
        self._model = None

    def remove(self, chunk_ids) -> None:
        for cid in chunk_ids:
            if self._docs.pop(cid, None) is None:
                raise IndexConsistencyError(f"BM25: chunk {cid} is not indexed")
        self._model = None

    # ------------------------------------------------------------------ queries
    @property
    def chunk_ids(self) -> list[str]:
        return sorted(self._docs)

    def __len__(self) -> int:
        return len(self._docs)

    def _ensure_model(self) -> None:
        if self._model is None and self._docs:
            self._order = sorted(self._docs)
            self._model = _PositiveIdfBM25([self._docs[c] for c in self._order], k1=self.k1, b=self.b)

    def scores(self, query_tokens: list[str]) -> dict[str, float]:
        """Score of every chunk sharing at least one query token (score > 0)."""
        if not query_tokens or not self._docs:
            return {}
        self._ensure_model()
        assert self._model is not None
        raw = self._model.get_scores(query_tokens)
        return {cid: float(s) for cid, s in zip(self._order, raw) if s > 0.0}

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {"k1": self.k1, "b": self.b, "idf": IDF_VARIANT,
                "docs": [[cid, self._docs[cid]] for cid in sorted(self._docs)]}

    @classmethod
    def from_dict(cls, data: dict) -> "BM25Index":
        idx = cls(data["k1"], data["b"])
        if data.get("idf") != IDF_VARIANT:
            raise IndexConsistencyError(f"BM25 idf variant {data.get('idf')!r} is not {IDF_VARIANT!r}")
        for cid, toks in data["docs"]:
            idx.add(cid, toks)
        return idx

    def copy(self) -> "BM25Index":
        return BM25Index.from_dict(self.to_dict())
