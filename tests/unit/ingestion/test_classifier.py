"""Multi-signal page classification. Synthetic PageNative inputs isolate each signal."""

from __future__ import annotations

import pytest

from trustqa.config import ClassificationConfig
from trustqa.ingestion.classifier import classify_page
from trustqa.ingestion.types import PageNative, Word
from trustqa.schemas.schema import PageType

CFG = ClassificationConfig()
W_, H_ = 612.0, 792.0
FULL = (0.0, 0.0, W_, H_)


def native(text="", images=(), invisible=0, ink=0.05, word_area=(72, 72, 540, 300)) -> PageNative:
    toks = text.split()
    words = []
    if toks:
        x0, y0, x1, y1 = word_area
        step = (x1 - x0) / max(1, min(len(toks), 10))
        for i, t in enumerate(toks):
            r, c = divmod(i, 10)
            words.append(Word(t, (x0 + c * step, y0 + r * 14, x0 + c * step + step * 0.8, y0 + r * 14 + 10)))
    vis = sum(len(t) for t in toks) - invisible
    return PageNative(1, W_, H_, 0, text, words, list(images), invisible, max(0, vis), ink)


PROSE = ("TrustQA verifies every answer against its sources and records where each claim came from "
         "so that reviewers can check the evidence quickly. ") * 3


def test_digital():
    _, r = classify_page(native(PROSE), CFG)
    assert r.page_type is PageType.DIGITAL and not r.needs_ocr and r.ocr_scope == "none"


def test_scanned_no_text_full_page_image():
    _, r = classify_page(native("", images=[FULL]), CFG)
    assert r.page_type is PageType.SCANNED and r.needs_ocr and r.ocr_scope == "full_page"


def test_mixed_text_plus_text_free_image_region():
    region = (72, 400, 540, 600)
    s, r = classify_page(native(PROSE, images=[region]), CFG)
    assert r.page_type is PageType.MIXED and r.ocr_scope == "regions" and r.ocr_regions == [region]
    assert s.image_coverage_ratio < CFG.high_image_coverage


def test_image_containing_native_text_is_not_ocr_region():
    s, r = classify_page(native(PROSE, images=[(60, 60, 560, 320)]), CFG)  # words lie inside the image
    assert r.page_type is PageType.DIGITAL and not r.needs_ocr


def test_blank_page():
    _, r = classify_page(native("", ink=0.0), CFG)
    assert r.page_type is PageType.UNKNOWN and not r.needs_ocr
    assert [w.code for w in r.warnings] == ["BLANK_PAGE"]


def test_vector_only_content_is_unknown_and_ocrd():
    _, r = classify_page(native("", ink=0.08), CFG)
    assert r.page_type is PageType.UNKNOWN and r.needs_ocr and r.ocr_scope == "full_page"
    assert "CLASSIFICATION_UNCERTAIN" in [w.code for w in r.warnings]


def test_garbage_hidden_layer_on_scan_is_discarded():
    junk = " ".join(["@#$%", "^&*()", "~~||", "}{][", "<<>>"] * 20)
    s, r = classify_page(native(junk, images=[FULL], invisible=len(junk.replace(" ", ""))), CFG)
    assert r.page_type is PageType.SCANNED and r.needs_ocr and r.discard_text_layer
    assert s.garbage_token_ratio > CFG.max_garbage_token_ratio
    assert "GARBAGE_TEXT_LAYER" in [w.code for w in r.warnings]


def test_text_length_alone_does_not_decide():
    """Plenty of characters, but replacement characters make the layer unusable."""
    broken = ("Rev\ufffdnue gr\ufffdw by \ufffd2% ") * 20
    s, r = classify_page(native(broken), CFG)
    assert s.native_char_count > 200
    assert r.discard_text_layer and r.needs_ocr


def test_usable_embedded_ocr_layer_is_used_with_warning():
    _, r = classify_page(native(PROSE, images=[FULL], invisible=len(PROSE.replace(" ", ""))), CFG)
    assert r.page_type is PageType.SCANNED and not r.needs_ocr and not r.discard_text_layer
    assert "EMBEDDED_OCR_LAYER" in [w.code for w in r.warnings]


def test_reocr_embedded_layer_when_configured():
    cfg = ClassificationConfig(reocr_embedded_text_layers=True)
    _, r = classify_page(native(PROSE, images=[FULL], invisible=len(PROSE.replace(" ", ""))), cfg)
    assert r.needs_ocr and r.discard_text_layer


@pytest.mark.parametrize("text", [
    "研究支出在2025年大幅增加，研究所在三个地区扩大了实验室网络。" * 4,          # Chinese
    "अनुसंधान व्यय 2025 में तेज़ी से बढ़ा क्योंकि संस्थान ने अपना नेटवर्क बढ़ाया " * 4,  # Hindi
    "Η δαπάνη έρευνας αυξήθηκε απότομα το 2025 σε τρεις περιοχές της χώρας " * 4,     # Greek
])
def test_non_ascii_text_is_not_treated_as_garbage(text):
    s, r = classify_page(native(text), CFG)
    assert r.page_type is PageType.DIGITAL and not r.needs_ocr, s


def test_math_notation_page_stays_digital():
    text = "Let f(x) = x² + 2x + 1 and g(x) = √x. Then f'(x) = 2x + 2 for all x ∈ ℝ and α ≤ β. " * 4
    _, r = classify_page(native(text), CFG)
    assert r.page_type is PageType.DIGITAL


def test_short_clean_text_is_digital_not_ocrd():
    _, r = classify_page(native("Appendix A"), CFG)
    assert r.page_type is PageType.DIGITAL and not r.needs_ocr


def test_signals_are_recorded():
    s, r = classify_page(native(PROSE, images=[(72, 400, 540, 600)]), CFG)
    assert s.native_word_count == len(PROSE.split()) and s.has_invisible_text_layer is False
    assert s.extra["n_text_free_image_regions"] == 1 and r.reasons
