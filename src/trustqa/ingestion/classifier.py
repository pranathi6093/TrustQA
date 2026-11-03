"""Page-level classification (spec §4.2): DIGITAL, SCANNED, MIXED or UNKNOWN.

Signals (all recorded in ``PageSignals``; none decides alone):
  * native text quantity (chars, words);
  * text-layer quality: printable ratio, replacement / private-use char ratio,
    garbage-token ratio (script-agnostic: uses ``str.isalnum`` so CJK, Cyrillic,
    Devanagari etc. count as letters — multilingual text is not "garbage");
  * image coverage (union area, no double counting) and text area coverage;
  * invisible text layer (render mode 3 — typical scanner OCR layer);
  * visible ink in a low-resolution render (blank vs vector-only pages);
  * image regions that carry no native text (candidate OCR regions).

Rules (first match wins; thresholds in ``ingestion.classification``):
  1. no text, no images, no ink              -> UNKNOWN, blank, no OCR
  2. text layer present but unusable          -> discard layer, OCR full page;
     SCANNED if image coverage is high, else UNKNOWN
  3. image coverage >= high:
       usable invisible layer                 -> SCANNED, embedded OCR layer used (warned)
       no usable text                         -> SCANNED, OCR full page
       usable visible text                    -> MIXED if text-free image regions remain, else DIGITAL
  4. image coverage < high:
       usable text                            -> MIXED if text-free image regions, else DIGITAL
       short but clean text, few images       -> DIGITAL (quantity alone never forces OCR)
       no text, image coverage >= low         -> SCANNED (partial scan), OCR full page
       no text, ink but no images             -> UNKNOWN (vector outlines?), OCR full page
       otherwise                              -> UNKNOWN
"""

from __future__ import annotations

import unicodedata

from trustqa.config import ClassificationConfig
from trustqa.ingestion import warnings as W
from trustqa.ingestion.coordinates import area, overlap_fraction, union_area_ratio
from trustqa.ingestion.types import ClassificationResult, PageNative
from trustqa.schemas.schema import PageSignals, PageType, Severity

_GARBAGE_MAX_TOKEN_LEN = 40


def _is_bad_char(ch: str) -> bool:
    if ch == "\ufffd":
        return True
    cat = unicodedata.category(ch)
    return cat in ("Co", "Cs")  # private use (broken font maps), surrogates


def _token_is_garbage(tok: str) -> bool:
    # Over-long runs are only suspicious in space-separated (ASCII) scripts; CJK/Thai
    # sentences legitimately contain no spaces and must not be flagged.
    if len(tok) > _GARBAGE_MAX_TOKEN_LEN and tok.isascii():
        return True
    if any(_is_bad_char(ch) for ch in tok):
        return True
    if len(tok) < 2:
        return False
    alnum = sum(1 for ch in tok if ch.isalnum())
    return alnum / len(tok) < 0.5


def compute_signals(native: PageNative, cfg: ClassificationConfig) -> tuple[PageSignals, list]:
    text = native.text or ""
    chars = [ch for ch in text if not ch.isspace()]
    n_chars = len(chars)
    tokens = text.split()
    printable = sum(1 for ch in chars if ch.isprintable()) / n_chars if n_chars else None
    replacement = sum(1 for ch in chars if _is_bad_char(ch)) / n_chars if n_chars else None
    garbage = sum(1 for t in tokens if _token_is_garbage(t)) / len(tokens) if tokens else None
    w, h = native.width_pt, native.height_pt
    page_area = w * h
    img_cov = union_area_ratio(native.image_bboxes, w, h)
    text_cov = union_area_ratio([wd.bbox for wd in native.words], w, h)

    regions = []
    for b in native.image_bboxes:
        if page_area <= 0 or area(b) / page_area < cfg.min_ocr_region_area_ratio:
            continue
        inside = sum(1 for wd in native.words if overlap_fraction(wd.bbox, b) >= 0.5)
        if inside <= cfg.max_native_words_in_ocr_region:
            regions.append(b)

    signals = PageSignals(
        native_char_count=n_chars,
        native_word_count=len(tokens),
        printable_char_ratio=None if printable is None else round(printable, 6),
        replacement_char_ratio=None if replacement is None else round(replacement, 6),
        garbage_token_ratio=None if garbage is None else round(garbage, 6),
        image_coverage_ratio=round(img_cov, 6),
        text_area_ratio=round(text_cov, 6),
        has_invisible_text_layer=native.invisible_char_count > 0,
        extra={
            "invisible_char_count": native.invisible_char_count,
            "visible_char_count": native.visible_char_count,
            "ink_ratio": native.ink_ratio,
            "n_images": len(native.image_bboxes),
            "n_text_free_image_regions": len(regions),
        },
    )
    return signals, regions


def classify_page(native: PageNative, cfg: ClassificationConfig) -> tuple[PageSignals, ClassificationResult]:
    s, regions = compute_signals(native, cfg)
    p = native.page_num
    n = s.native_char_count or 0
    has_text = n > 0
    clean = (
        (s.replacement_char_ratio or 0) <= cfg.max_replacement_char_ratio
        and (s.garbage_token_ratio or 0) <= cfg.max_garbage_token_ratio
        and (s.printable_char_ratio if s.printable_char_ratio is not None else 1.0) >= cfg.min_printable_ratio
    )
    usable = has_text and clean and n >= cfg.min_native_chars  # quality AND quantity
    img = s.image_coverage_ratio or 0.0
    ink = native.ink_ratio
    invisible_dominant = native.invisible_char_count > 0 and native.invisible_char_count >= native.visible_char_count
    reasons = [
        f"native_chars={n}", f"image_coverage={img:.2f}", f"garbage_token_ratio={s.garbage_token_ratio}",
        f"replacement_ratio={s.replacement_char_ratio}", f"invisible_layer={s.has_invisible_text_layer}",
    ]
    warns = []

    def result(pt, needs, scope, regs=(), discard=False, why=""):
        if why:
            reasons.append(why)
        return s, ClassificationResult(pt, needs, scope, list(regs), discard, reasons, warns)

    # 1. blank
    if not has_text and not native.image_bboxes and (ink is not None and ink <= cfg.blank_ink_ratio):
        warns.append(W.make_warning(W.BLANK_PAGE, "page has no text, images or visible ink", Severity.INFO,
                                    component="classifier", page_num=p))
        return result(PageType.UNKNOWN, False, "none", why="blank page")

    # 2. text layer present but unusable (short layers are judged by quantity rule below)
    if has_text and not clean and n >= cfg.min_native_chars:
        warns.append(W.make_warning(
            W.GARBAGE_TEXT_LAYER,
            "text layer failed quality checks (garbage/replacement/non-printable characters); "
            "it is discarded and the page is OCR'd",
            component="classifier", page_num=p,
            garbage_token_ratio=s.garbage_token_ratio, replacement_char_ratio=s.replacement_char_ratio,
        ))
        pt = PageType.SCANNED if img >= cfg.high_image_coverage else PageType.UNKNOWN
        if pt is PageType.UNKNOWN:
            warns.append(W.make_warning(W.CLASSIFICATION_UNCERTAIN, "unusable text layer without scan image",
                                        component="classifier", page_num=p))
        return result(pt, True, "full_page", discard=True, why="unusable text layer")

    # 3. image-dominated page
    if img >= cfg.high_image_coverage:
        if usable and invisible_dominant:
            if cfg.reocr_embedded_text_layers:
                return result(PageType.SCANNED, True, "full_page", discard=True,
                              why="embedded OCR layer re-OCR'd (configured)")
            warns.append(W.make_warning(
                W.EMBEDDED_OCR_LAYER,
                "scanned page with an invisible OCR text layer of unknown origin; the layer passed "
                "quality checks and is used as-is",
                component="classifier", page_num=p,
            ))
            return result(PageType.SCANNED, False, "none", why="scan with usable embedded OCR layer")
        if not usable:
            return result(PageType.SCANNED, True, "full_page", discard=has_text,
                          why="image-dominated page without usable text")
        if regions:
            return result(PageType.MIXED, True, "regions", regions, why="text plus text-free image regions")
        return result(PageType.DIGITAL, False, "none", why="visible text over background image")

    # 4. text-dominated or sparse page
    if usable:
        if regions:
            return result(PageType.MIXED, True, "regions", regions, why="text plus text-free image regions")
        return result(PageType.DIGITAL, False, "none", why="usable native text layer")
    if has_text and clean and img < cfg.low_image_coverage and not regions:
        return result(PageType.DIGITAL, False, "none", why="short but clean native text layer")
    if img >= cfg.low_image_coverage:
        return result(PageType.SCANNED, True, "full_page", discard=has_text, why="partial-page scan without text")
    if not native.image_bboxes and (ink is None or ink > cfg.blank_ink_ratio):
        warns.append(W.make_warning(
            W.CLASSIFICATION_UNCERTAIN,
            "visible content without a usable text layer or images (e.g. vector-outlined text)",
            component="classifier", page_num=p,
        ))
        return result(PageType.UNKNOWN, True, "full_page", discard=has_text, why="ink without text or images")
    warns.append(W.make_warning(W.CLASSIFICATION_UNCERTAIN, "inconclusive page signals",
                                component="classifier", page_num=p))
    if regions:
        return result(PageType.UNKNOWN, True, "regions", regions, why="sparse text, small images")
    return result(PageType.UNKNOWN, False, "none", why="sparse text only")
