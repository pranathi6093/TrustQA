"""The citation points at the page and sentence that support the claim, not the first page of a 2-page chunk."""

from __future__ import annotations

import pymupdf

from verification_builders import E, FakeNLI, _prov, claim, config, generated, pages_for, text_ev
from trustqa.api.service import quote_line_boxes
from trustqa.schemas.schema import ClaimStatus
from trustqa.textmatch import locate
from trustqa.verification.answer_verifier import AnswerVerifier

P2 = "3 Model Architecture\n\nMost competitive models have an encoder-decoder structure."
P3 = "3.1 Encoder and Decoder Stacks\n\nEncoder: The encoder is composed of a stack of N = 6 identical layers."


def test_locate_ignores_case_spacing_punctuation_and_line_break_hyphens():
    text = "We compare this with dynamic mask-\ning where the pattern changes. Next sentence."
    s, e = locate(text, "dynamic masking where the pattern changes")
    assert text[s:e].startswith("dynamic mask-") and text[s:e].endswith("changes")
    assert locate(text, "completely different words here") is None


def test_citation_page_and_quote_follow_the_supporting_sentence():
    text = P2 + "\n\n" + P3
    ev = text_ev(text, 0, tag="attention", page=2)
    ev = ev.model_copy(update={"provenance": [_prov(2, None, (), start=0, end=len(P2)),
                                              _prov(3, None, (), start=len(P2) + 2, end=len(text))]})
    c = claim("The encoder is composed of six identical layers.", [ev])
    rule = lambda p, h: E if "N = 6 identical layers" in p and len(p) < 120 else None   # noqa: E731
    g = generated("How many layers?", [ev], [c])
    rep = AnswerVerifier(config(sentence_windows=4), FakeNLI(rule), pages=pages_for([ev])).verify(g, [ev])
    assert rep.final_answer.verifications[0].status is ClaimStatus.SUPPORTED
    cit = rep.final_answer.citations[0]
    assert cit.page_num == 3
    assert "N = 6 identical layers" in cit.quoted_span


def test_quote_is_highlighted_line_by_line_on_the_pdf_page():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 300, 400), "Intro text first. Encoder: The encoder is composed of a "
                        "stack of N = 6 identical layers. Each layer has two sub-layers.", fontsize=11)
    boxes = quote_line_boxes(page, "The encoder is composed of a stack of N = 6 identical layers.")
    assert len(boxes) >= 2 and all(72 <= b[0] < b[2] <= 300 for b in boxes)
    assert quote_line_boxes(page, "Nothing like this is on the page at all.") == []


def test_quote_is_narrowed_to_the_sentence_the_answer_comes_from():
    from trustqa.verification.answer_verifier import narrow_quote

    w = ("CC-NEWS, which we collected from the CommonCrawl News dataset (Nagel, 2016). The data contains 63 million "
         "English news articles (76GB after filtering).")
    assert narrow_quote(w, "The CC-News dataset contains 76GB of data after filtering.").startswith("The data contains")
