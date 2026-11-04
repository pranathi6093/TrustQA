"""Ranking helpers and Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, 2009).

``rrf_score(d) = sum over stages s that returned d of 1 / (k + rank_s(d))`` with 1-based
ranks. Ties are broken deterministically: higher RRF score, then better (smaller) best
single-stage rank, then ``chunk_id``. Stage contributions are summed in sorted stage-name
order so floating-point results are reproducible.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RankedHit:
    chunk_id: str
    rank: int      # 1-based
    score: float   # raw stage score (cosine / BM25 / reranker)


@dataclass
class FusedHit:
    chunk_id: str
    rrf_score: float
    rrf_rank: int
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)


def rank_scored(scored: Iterable[tuple[str, float]], top_k: int) -> list[RankedHit]:
    """Sort by (-score, chunk_id), keep ``top_k``, assign 1-based ranks."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    ordered = sorted(scored, key=lambda cs: (-cs[1], cs[0]))[:top_k]
    return [RankedHit(cid, i, float(s)) for i, (cid, s) in enumerate(ordered, start=1)]


def rrf_fuse(rankings: Mapping[str, Sequence[RankedHit]], k: int, top_k: int) -> list[FusedHit]:
    if k < 1 or top_k < 1:
        raise ValueError("rrf k and top_k must be >= 1")
    acc: dict[str, FusedHit] = {}
    for stage in sorted(rankings):
        seen: set[str] = set()
        for hit in rankings[stage]:
            if hit.chunk_id in seen:
                raise ValueError(f"stage {stage!r} ranks {hit.chunk_id} twice")
            seen.add(hit.chunk_id)
            f = acc.setdefault(hit.chunk_id, FusedHit(hit.chunk_id, 0.0, 0))
            f.rrf_score += 1.0 / (k + hit.rank)
            f.ranks[stage] = hit.rank
            f.scores[stage] = hit.score
    ordered = sorted(acc.values(), key=lambda f: (-f.rrf_score, min(f.ranks.values()), f.chunk_id))[:top_k]
    for i, f in enumerate(ordered, start=1):
        f.rrf_rank = i
    return ordered
