"""Sentence spans and token-budgeted windows with overlap."""

from __future__ import annotations

import pytest

import chunk_builders as CB
from trustqa.chunking.segmentation import sentence_spans, windows
from trustqa.chunking.tokenization import ApproxTokenCounter

C = ApproxTokenCounter("test")


def sents(text):
    return [text[s:e] for s, e in sentence_spans(text)]


def test_sentence_boundaries_and_abbreviations():
    t = "Revenue rose 3.5% in 2025. See Fig. 2 for details, e.g. regional data. Dr. Rao agreed! Done?"
    assert sents(t) == ["Revenue rose 3.5% in 2025.", "See Fig. 2 for details, e.g. regional data.",
                        "Dr. Rao agreed!", "Done?"]


def test_initials_and_cjk():
    assert sents("J. Smith wrote it. It was fine.") == ["J. Smith wrote it.", "It was fine."]
    assert sents("研究增加。结果良好。") == ["研究增加。", "结果良好。"]


def test_spans_cover_all_non_space_text():
    t = CB.words(12)
    covered = "".join(t[s:e] for s, e in sentence_spans(t))
    assert covered.replace(" ", "") == t.replace(" ", "")


@pytest.mark.parametrize("budget,overlap", [(60, 20), (100, 30), (200, 80)])
def test_windows_respect_budget_overlap_and_coverage(budget, overlap):
    t = CB.words(40)
    ws = windows(t, C, budget, overlap)
    assert len(ws) > 1
    for w in ws:
        assert C.count(t[w.start:w.end]) <= budget and not w.forced
    assert ws[0].start == 0 and ws[-1].end == len(t.rstrip())
    for a, b in zip(ws, ws[1:]):
        assert b.start > a.start and b.end > a.end            # always advances
        assert b.start <= a.end + 1                           # no gap (only whitespace between)
        if b.start < a.end:
            assert C.count(t[b.start:a.end]) <= overlap       # overlap bounded


def test_long_sentence_is_force_split_at_word_boundaries():
    t = " ".join(["token"] * 300)                             # one "sentence", no punctuation
    ws = windows(t, C, 50, 10)
    assert all(w.forced for w in ws) and all(C.count(t[w.start:w.end]) <= 50 for w in ws)
    assert all(t[w.start] != " " and t[w.end - 1] != " " for w in ws)


def test_short_text_single_window():
    assert windows("Short text.", C, 50, 10)[0].end == len("Short text.")
