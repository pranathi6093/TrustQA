"""Display rules shared by the API and the Streamlit UI (standard library only, so the UI can import
it without pulling in any model code)."""

from __future__ import annotations

# Extraction-warning codes that concern OCR quality (Phase 2 catalogue, ingestion/warnings.py).
OCR_QUALITY_CODES = frozenset({
    "LOW_OCR_CONFIDENCE", "OCR_FAILED", "OCR_TIMEOUT", "OCR_UNCERTAIN_NUMBER", "OCR_SUSPECT_NUMBER",
    "GARBAGE_TEXT_LAYER", "EMBEDDED_OCR_LAYER", "DOCLING_OCR_EMPTY", "NO_TEXT_EXTRACTED",
})

SCORE_LABEL = "uncalibrated score"
SCORE_NOTE = ("Scores are uncalibrated heuristic scores (method {method}). They are not probabilities or "
              "confidence percentages. Calibrated confidence is not available until Phase 8.")
TRACE_NOTE = ("Decision trace: rule outcomes recorded by the independent verifier (NLI, numbers, citations, "
              "conflicts, quality policy). This is not model reasoning; no LLM chain-of-thought is requested "
              "or shown.")
REGION_UNAVAILABLE = ("Region unavailable: no bounding box was recorded for this evidence on this page. "
                      "The whole page and the extracted passage are shown; no region is highlighted.")
