"""Tesseract OCR fallback (spec §4.3) via pytesseract.

Runs only when the pipeline decides a page/region needs OCR and Docling has not
already OCR'd it (D-06). Renders the DISPLAYED page with PyMuPDF, so pixel
coordinates map to contract coordinates by ``72 / dpi`` (+ crop offset).

Confidence: Tesseract word confidences (0-100) are averaged per paragraph and
rescaled to [0, 1] for ``Provenance.ocr_confidence``. They are raw engine scores,
not calibrated probabilities. Low-confidence or digit/letter-confusable numeric
tokens are flagged; text is never altered.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Optional

from trustqa.config import OCRConfig
from trustqa.environment import require_tesseract
from trustqa.exceptions import DependencyError, OCRError
from trustqa.ingestion import warnings as W
from trustqa.ingestion.coordinates import pixels_to_points, points_to_pixels, union_bbox
from trustqa.ingestion.numbers import is_ocr_suspect_token
from trustqa.ingestion.types import BBoxT, DraftElement, Word
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import ContentType, ExtractionMethod, ExtractionWarning, Severity

log = get_logger("ingestion.ocr")


@dataclass
class OCRResult:
    page_num: int
    elements: list[DraftElement] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    mean_confidence: Optional[float] = None  # [0,1]
    warnings: list[ExtractionWarning] = field(default_factory=list)
    failed: bool = False


class TesseractOCR:
    def __init__(self, cfg: OCRConfig, page_timeout_s: int) -> None:
        self.cfg = cfg
        self.timeout = page_timeout_s
        self._version: Optional[str] = None

    @property
    def version(self) -> str:
        if self._version is None:
            st = require_tesseract(self.cfg.tesseract_cmd, self.cfg.languages)
            self._version = f"tesseract {st.version}"
            import pytesseract

            if self.cfg.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.cfg.tesseract_cmd
        return self._version

    def render(self, page):
        from PIL import Image

        pix = page.get_pixmap(dpi=self.cfg.render_dpi, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    def ocr_page(self, page, page_num: int, regions: Optional[list[BBoxT]] = None) -> OCRResult:
        """OCR the full displayed page, or only ``regions`` (points, displayed coords)."""
        try:
            version = self.version
        except DependencyError as e:
            res = OCRResult(page_num, failed=True)
            res.warnings.append(W.make_warning(W.OCR_FAILED, f"Tesseract unavailable: {e.message}",
                                               Severity.ERROR, component="tesseract", page_num=page_num))
            return res
        image = self.render(page)
        dpi = self.cfg.render_dpi
        targets: list[tuple[BBoxT, tuple[float, float], object]] = []
        if regions:
            for r in regions:
                px = points_to_pixels(r, dpi)
                px = (max(0, px[0]), max(0, px[1]), min(image.width, px[2]), min(image.height, px[3]))
                if px[2] - px[0] < 8 or px[3] - px[1] < 8:
                    continue
                targets.append((r, (px[0] * 72 / dpi, px[1] * 72 / dpi), image.crop(px)))
        else:
            targets.append(((0, 0, page.rect.width, page.rect.height), (0.0, 0.0), image))

        result = OCRResult(page_num)
        for _, offset, img in targets:
            try:
                self._ocr_image(img, page_num, offset, version, result)
            except RuntimeError as e:  # pytesseract signals timeouts with RuntimeError
                code = W.OCR_TIMEOUT if "timeout" in str(e).lower() else W.OCR_FAILED
                result.failed = True
                result.warnings.append(W.make_warning(code, f"Tesseract failed: {e}", Severity.ERROR,
                                                      component="tesseract", page_num=page_num))
            except Exception as e:
                raise OCRError(f"Tesseract error on page {page_num}: {e}") from e
        confs = [w.confidence for w in result.words if w.confidence is not None]
        result.mean_confidence = round(statistics.fmean(confs) / 100, 4) if confs else None
        if result.mean_confidence is not None and result.mean_confidence < self.cfg.low_page_confidence:
            result.warnings.append(W.make_warning(
                W.LOW_OCR_CONFIDENCE,
                f"mean OCR word confidence {result.mean_confidence:.2f} < {self.cfg.low_page_confidence}",
                component="tesseract", page_num=page_num, mean_confidence=result.mean_confidence,
            ))
        return result

    def _ocr_image(self, img, page_num: int, offset: tuple[float, float], version: str, result: OCRResult) -> None:
        import pytesseract

        config = f"--psm {self.cfg.psm}" if self.cfg.psm is not None else ""
        data = pytesseract.image_to_data(img, lang=self.cfg.languages, config=config,
                                         output_type=pytesseract.Output.DICT, timeout=self.timeout)
        dpi = self.cfg.render_dpi
        paragraphs: dict[tuple[int, int], list[tuple[int, Word]]] = {}
        for i, text in enumerate(data["text"]):
            conf = float(data["conf"][i])
            if not text or not text.strip() or conf < 0:
                continue
            l, t, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            word = Word(text, pixels_to_points((l, t, l + w, t + h), dpi, offset), conf)
            result.words.append(word)
            paragraphs.setdefault((data["block_num"][i], data["par_num"][i]), []).append((data["line_num"][i], word))

        for key in sorted(paragraphs):
            items = paragraphs[key]
            lines: dict[int, list[str]] = {}
            for ln, wd in items:
                lines.setdefault(ln, []).append(wd.text)
            text = " ".join(" ".join(ws) for _, ws in sorted(lines.items()))
            words = [wd for _, wd in items]
            mean = statistics.fmean(wd.confidence for wd in words) / 100  # type: ignore[misc]
            warns: list[ExtractionWarning] = []
            uncertain = [(wd.text, wd.confidence) for wd in words
                         if any(ch.isdigit() for ch in wd.text) and wd.confidence < self.cfg.min_word_confidence]
            suspect = [wd.text for wd in words if is_ocr_suspect_token(wd.text)]
            if uncertain:
                warns.append(W.make_warning(
                    W.OCR_UNCERTAIN_NUMBER, f"{len(uncertain)} numeric token(s) below confidence "
                    f"{self.cfg.min_word_confidence}; values kept as recognised", component="tesseract",
                    page_num=page_num, tokens=[{"text": t, "conf": c} for t, c in uncertain]))
            if suspect:
                warns.append(W.make_warning(
                    W.OCR_SUSPECT_NUMBER, "numeric token(s) mix digits with OCR-confusable letters; not corrected",
                    component="tesseract", page_num=page_num, tokens=suspect))
            if mean < self.cfg.low_page_confidence:
                warns.append(W.make_warning(W.LOW_OCR_CONFIDENCE, f"paragraph OCR confidence {mean:.2f}",
                                            component="tesseract", page_num=page_num))
            result.elements.append(DraftElement(
                page_num=page_num, content_type=ContentType.PARAGRAPH, text=text,
                bbox=union_bbox(wd.bbox for wd in words), method=ExtractionMethod.TESSERACT_OCR,
                engine_version=version, ocr_confidence=round(min(1.0, max(0.0, mean)), 4), warnings=warns,
            ))
