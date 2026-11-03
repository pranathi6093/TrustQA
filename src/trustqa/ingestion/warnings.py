"""Catalogue of extraction-quality warning codes (one place, documented).

Warnings are data: they travel with records into chunking, retrieval and
verification (Part V §4). Never drop them; never use them to "fix" values.
"""

from __future__ import annotations

from typing import Any, Optional

from trustqa.schemas.schema import ExtractionWarning, Severity

# document level
PDF_REPAIRED = "PDF_REPAIRED"                      # MuPDF had to repair the file structure
PDF_OWNER_PASSWORD = "PDF_OWNER_PASSWORD"          # encrypted, opens without a user password
PARSER_FALLBACK = "PARSER_FALLBACK"                # Docling failed; PyMuPDF baseline used
DOCLING_PARTIAL_SUCCESS = "DOCLING_PARTIAL_SUCCESS"
BLANK_DOCUMENT = "BLANK_DOCUMENT"
# page level
BLANK_PAGE = "BLANK_PAGE"
CLASSIFICATION_UNCERTAIN = "CLASSIFICATION_UNCERTAIN"
GARBAGE_TEXT_LAYER = "GARBAGE_TEXT_LAYER"          # unusable text layer discarded, page OCR'd instead
EMBEDDED_OCR_LAYER = "EMBEDDED_OCR_LAYER"          # invisible (scanner) text layer used as-is
NO_TEXT_EXTRACTED = "NO_TEXT_EXTRACTED"
LOW_OCR_CONFIDENCE = "LOW_OCR_CONFIDENCE"
OCR_FAILED = "OCR_FAILED"
OCR_TIMEOUT = "OCR_TIMEOUT"
OCR_UNCERTAIN_NUMBER = "OCR_UNCERTAIN_NUMBER"      # numeric token with low OCR confidence
OCR_SUSPECT_NUMBER = "OCR_SUSPECT_NUMBER"          # digits mixed with OCR-confusable letters (1O5)
DOCLING_PAGE_EMPTY = "DOCLING_PAGE_EMPTY"          # page had native text but Docling returned nothing
DOCLING_OCR_EMPTY = "DOCLING_OCR_EMPTY"            # page needed OCR, Docling produced no OCR text
PARSER_TEXT_MISMATCH = "PARSER_TEXT_MISMATCH"      # layout parser text disagrees with native text layer
BBOX_OUT_OF_PAGE = "BBOX_OUT_OF_PAGE"              # engine box outside the page -> bbox withheld
COORDINATE_SYSTEM_MISMATCH = "COORDINATE_SYSTEM_MISMATCH"
# table level
MALFORMED_TABLE = "MALFORMED_TABLE"
IRREGULAR_ROW_LENGTH = "IRREGULAR_ROW_LENGTH"
MERGED_CELLS = "MERGED_CELLS"
POSSIBLE_MERGED_CELL = "POSSIBLE_MERGED_CELL"      # PyMuPDF cannot report spans; layout suggests one
MULTILEVEL_HEADER = "MULTILEVEL_HEADER"
NO_TABLE_HEADER = "NO_TABLE_HEADER"
EMPTY_COLUMN_HEADER = "EMPTY_COLUMN_HEADER"
MISSING_UNIT = "MISSING_UNIT"
TABLE_LEVEL_UNIT_IN_CAPTION = "TABLE_LEVEL_UNIT_IN_CAPTION"
MULTIPAGE_TABLE_MERGED = "MULTIPAGE_TABLE_MERGED"
REPEATED_HEADER_REMOVED = "REPEATED_HEADER_REMOVED"
# cell level (numeric interpretation)
AMBIGUOUS_NUMBER_FORMAT = "AMBIGUOUS_NUMBER_FORMAT"
LOCALE_NUMBER_FORMAT = "LOCALE_NUMBER_FORMAT"
ACCOUNTING_NEGATIVE = "ACCOUNTING_NEGATIVE"
FOOTNOTE_MARKER = "FOOTNOTE_MARKER"
PLACEHOLDER_VALUE = "PLACEHOLDER_VALUE"


def make_warning(
    code: str,
    message: str,
    severity: Severity = Severity.WARNING,
    component: Optional[str] = None,
    page_num: Optional[int] = None,
    **details: Any,
) -> ExtractionWarning:
    return ExtractionWarning(
        code=code, message=message, severity=severity, component=component, page_num=page_num, details=details
    )


def has_blocking_severity(warnings: list[ExtractionWarning]) -> bool:
    return any(w.severity in (Severity.WARNING, Severity.ERROR) for w in warnings)
