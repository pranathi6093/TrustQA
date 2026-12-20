"""Locate a quoted passage in another rendering of the same text (PDF words, chunk text), ignoring case,
whitespace, punctuation and line-break hyphens, which differ between extraction paths."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import Optional


def _norm_chars(text: str) -> tuple[str, list[int]]:
    """Lower-cased alphanumerics of ``text`` and, for each, its index in ``text``."""
    out, idx = [], []
    for i, ch in enumerate(text or ""):
        for c in unicodedata.normalize("NFKC", ch).lower():
            if c.isalnum():
                out.append(c)
                idx.append(i)
    return "".join(out), idx


def locate(text: str, quote: str, min_chars: int = 12) -> Optional[tuple[int, int]]:
    """(start, end) of ``quote`` in ``text`` (end exclusive), or None. When the whole quote is not found, the
    longest found prefix and suffix (at least ``min_chars`` normalised characters each) bound the span."""
    hay, idx = _norm_chars(text)
    needle, _ = _norm_chars(quote)
    if not hay or len(needle) < min_chars:
        return None
    pos = hay.find(needle)
    if pos >= 0:
        return idx[pos], idx[pos + len(needle) - 1] + 1
    head = _longest_found(hay, needle, from_start=True, min_chars=min_chars)
    tail = _longest_found(hay, needle, from_start=False, min_chars=min_chars)
    if head is None and tail is None:
        return None
    if head is not None and tail is not None and tail[0] >= head[0] and tail[1] - head[0] <= 2 * len(needle):
        s, e = head[0], tail[1]
    else:
        s, e = head or tail  # type: ignore[misc]
    return idx[s], idx[e - 1] + 1


def _longest_found(hay: str, needle: str, from_start: bool, min_chars: int) -> Optional[tuple[int, int]]:
    lo, hi, best = min_chars, len(needle), None
    while lo <= hi:                                   # a longer piece found implies every shorter one is found
        mid = (lo + hi) // 2
        piece = needle[:mid] if from_start else needle[-mid:]
        p = hay.find(piece)
        if p >= 0:
            best, lo = (p, p + mid), mid + 1
        else:
            hi = mid - 1
    return best


def word_spans(words: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    """Text of the words joined by spaces and each word's (start, end) in it."""
    parts, spans, pos = [], [], 0
    for w in words:
        spans.append((pos, pos + len(w)))
        parts.append(w)
        pos += len(w) + 1
    return " ".join(parts), spans
