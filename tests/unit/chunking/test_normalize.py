"""Normalization rules and the furniture / boilerplate exclusion policy."""

from __future__ import annotations

import pytest

import chunk_builders as CB
from trustqa.chunking.normalize import find_exclusions, normalize_text
from trustqa.config import load_config
from trustqa.schemas.schema import ContentType

CFG = load_config(env={}).chunking


@pytest.mark.parametrize("raw,expected", [
    ("e\u0301cole", "\u00e9cole"),                       # NFC
    ("\ufb01nance \ufb02ow", "finance flow"),             # ligatures
    ("infor\u00admation", "information"),                # soft hyphen
    ("infor- mation", "infor-mation"),                   # line-break hyphen: space removed, hyphen kept
    ("well- known", "well-known"),
    ("A  \t B", "A B"),
    ("p1\n\n\n\np2", "p1\n\np2"),
    ("x² + ½ = y₃", "x² + ½ = y₃"),                      # NOT NFKC: meaning preserved
    ("bell\x07 ok", "bell ok"),
    ("  padded  ", "padded"),
    ("Total - 5", "Total - 5"),                          # a spaced dash is not a hyphenation break
])
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


def test_normalize_is_idempotent():
    s = "  \ufb01rst- line\n\n\n  second\u00ad   line x² "
    assert normalize_text(normalize_text(s)) == normalize_text(s)


def test_furniture_excluded_and_recorded():
    b = CB.DocBuilder()
    h = b.element("Institute Confidential", ctype=ContentType.PAGE_HEADER)
    b.element("Body text.")
    doc, pages, els, _ = b.build()
    ex = find_exclusions(els, len(pages), CFG)
    assert [(x.element_id, x.reason) for x in ex] == [(h.element_id, "furniture")]


def test_furniture_kept_when_configured():
    b = CB.DocBuilder()
    b.element("Header", ctype=ContentType.PAGE_FOOTER)
    _, pages, els, _ = b.build()
    cfg = CFG.model_copy(update={"exclude_furniture": False})
    assert find_exclusions(els, 1, cfg) == []


def test_repeated_boilerplate_detected_across_pages():
    b = CB.DocBuilder(n_pages=4)
    for p in range(1, 5):
        b.element(f"Page {p} of 4", page=p)
        b.element(CB.words(2, f"p{p}"), page=p)
    _, pages, els, _ = b.build()
    ex = find_exclusions(els, len(pages), CFG)
    assert {x.reason for x in ex} == {"repeated_boilerplate"} and len(ex) == 4


def test_boilerplate_rule_not_applied_to_short_documents():
    b = CB.DocBuilder(n_pages=2)
    b.element("Page 1 of 2", page=1)
    b.element("Page 2 of 2", page=2)
    _, pages, els, _ = b.build()
    assert find_exclusions(els, len(pages), CFG) == []


def test_empty_after_normalization_recorded():
    b = CB.DocBuilder()
    e = b.element("\u00ad\u200b")
    _, pages, els, _ = b.build()
    assert [(x.element_id, x.reason) for x in find_exclusions(els, 1, CFG)] == [(e.element_id, "empty_after_normalization")]
