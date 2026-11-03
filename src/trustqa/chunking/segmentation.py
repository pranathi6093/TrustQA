"""Sentence segmentation and token-budgeted windows (used only when a unit is too
long to keep whole).

Everything is expressed as character offsets into ONE normalized unit text, so a
window is always an exact substring of its source element: traceability by
construction.

Overlap (``overlap_tokens``) is applied only where a cut is NOT a natural
structural boundary — i.e. inside a long paragraph/list item/table-free text
unit. Paragraph and section boundaries need no overlap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from trustqa.chunking.tokenization import TokenCounter

_ABBREV = {
    "e.g", "i.e", "etc", "fig", "figs", "no", "nos", "vs", "dr", "mr", "mrs", "ms", "prof", "inc", "ltd",
    "co", "corp", "approx", "cf", "al", "eq", "eqs", "sec", "vol", "pp", "p", "st", "jr", "sr", "dept",
    "est", "ref", "refs", "tab", "art", "para", "u.s", "u.k",
}
_END = re.compile(r"[.!?…]['\"”’)\]]*\s+(?=[\"“‘(\[]?[A-Z0-9À-ÖØ-Þ])|[。！？]\s*")
_WS = re.compile(r"\s+")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Half-open (start, end) spans; trailing whitespace excluded; covers all text."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _END.finditer(text):
        cut = m.end()
        before = text[start:m.start() + 1].rstrip(".!?…'\"”’)]").split()
        last = before[-1].lower() if before else ""
        if last in _ABBREV or (len(last) == 1 and last.isalpha()):
            continue  # abbreviation or initial, not a sentence end
        seg_end = m.start() + len(m.group(0).rstrip())
        if seg_end > start:
            spans.append((start, seg_end))
        start = cut
    if start < len(text):
        end = len(text.rstrip())
        if end > start:
            spans.append((start, end))
    return spans


def _word_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    out, pos = [], start
    for m in _WS.finditer(text, start, end):
        if m.start() > pos:
            out.append((pos, m.start()))
        pos = m.end()
    if pos < end:
        out.append((pos, end))
    return out


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    forced: bool  # True if a sentence had to be cut at a word boundary


def windows(text: str, counter: TokenCounter, budget: int, overlap: int) -> list[Window]:
    """Pack sentences into windows of <= ``budget`` tokens; consecutive windows share
    up to ``overlap`` tokens of trailing whole sentences. A single sentence longer
    than the budget is cut at word boundaries (``forced``). A single WORD longer than
    the budget becomes its own window (cannot be cut further without breaking text)."""
    if counter.count(text) <= budget:
        return [Window(0, len(text), False)]
    units: list[tuple[int, int, bool]] = []
    for s, e in sentence_spans(text):
        if counter.count(text[s:e]) <= budget:
            units.append((s, e, False))
        else:
            units.extend((ws, we, True) for ws, we in _word_spans(text, s, e))
    # merge forced word units back into budget-sized runs
    out: list[Window] = []
    i = 0
    n = len(units)
    while i < n:
        j = i
        while j + 1 < n and counter.count(text[units[i][0]:units[j + 1][1]]) <= budget:
            j += 1
        out.append(Window(units[i][0], units[j][1], any(u[2] for u in units[i:j + 1])))
        if j + 1 >= n:
            break
        # overlap: back up over trailing units of this window that fit in `overlap`
        # Overlap: back up over trailing units of this window that fit in `overlap`,
        # but only while the next window still has room for the next new unit
        # (guarantees every window advances past the previous one).
        k = j + 1
        while (k - 1 > i
               and counter.count(text[units[k - 1][0]:units[j][1]]) <= overlap
               and counter.count(text[units[k - 1][0]:units[j + 1][1]]) <= budget):
            k -= 1
        i = k
    return out
