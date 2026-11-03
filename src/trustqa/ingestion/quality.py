"""Extraction quality assessment (spec §3 "Extraction quality assessment", Part V §4).

Produces warnings only; it never edits extracted content. Signals are kept
separate from semantic support: a flagged page may still hold valid evidence.
"""

from __future__ import annotations

import re
from typing import Optional

from trustqa.ingestion import warnings as W
from trustqa.ingestion.types import ClassificationResult, DraftElement, PageNative
from trustqa.schemas.schema import ExtractionWarning, PageType, Severity, TableData

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokset(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN.findall(text or "") if len(t) > 1 or t.isdigit()}


def text_recall(extracted_text: str, reference_text: str) -> Optional[float]:
    """Fraction of reference tokens (native text layer) present in the extraction."""
    ref = _tokset(reference_text)
    if not ref:
        return None
    return len(ref & _tokset(extracted_text)) / len(ref)


def assess_page(
    native: PageNative,
    cls: ClassificationResult,
    elements: list[DraftElement],
    tables: list[TableData],
    parser_name: str,
    min_overlap: float,
) -> list[ExtractionWarning]:
    p = native.page_num
    out: list[ExtractionWarning] = []
    extracted = " ".join([e.text for e in elements] + [t.headers and " ".join(t.headers) or "" for t in tables]
                         + [" ".join(c or "" for row in t.rows for c in row) for t in tables]
                         + [" ".join(c or "" for row in t.header_rows for c in row) for t in tables])
    is_blank = any(w.code == W.BLANK_PAGE for w in cls.warnings)
    if not is_blank and not extracted.strip():
        out.append(W.make_warning(
            W.NO_TEXT_EXTRACTED, f"no text extracted from a non-blank {cls.page_type.value} page",
            Severity.ERROR, component="quality", page_num=p))
    if (parser_name == "docling" and cls.page_type is PageType.DIGITAL and not cls.discard_text_layer
            and native.text.strip()):
        rec = text_recall(extracted, native.text)
        if rec is not None and rec < min_overlap:
            out.append(W.make_warning(
                W.PARSER_TEXT_MISMATCH,
                f"layout parser recovered {rec:.0%} of native text tokens (< {min_overlap:.0%})",
                component="quality", page_num=p, recall=round(rec, 4)))
    return out


def assess_document(page_types: list[PageType], page_warnings: list[list[ExtractionWarning]]) -> list[ExtractionWarning]:
    out: list[ExtractionWarning] = []
    if page_warnings and all(any(w.code == W.BLANK_PAGE for w in ws) for ws in page_warnings):
        out.append(W.make_warning(W.BLANK_DOCUMENT, "every page is blank; nothing to index", Severity.ERROR,
                                  component="quality"))
    return out
