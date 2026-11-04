"""TrustQA exception hierarchy.

Every module raises a subclass of ``TrustQAError`` so the API layer can map
failures to explicit, user-visible status messages (spec §4.1, §10). Errors
carry a stable ``code`` and structured ``details``; they are never swallowed.
"""

from __future__ import annotations

from typing import Any, Optional


class TrustQAError(Exception):
    code: str = "TRUSTQA_ERROR"
    user_message: str = "TrustQA encountered an error."

    def __init__(self, message: str, *, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


# --- configuration / environment -------------------------------------------
class ConfigError(TrustQAError):
    code = "CONFIG_ERROR"


class DependencyError(TrustQAError):
    """A required package, executable (e.g. Tesseract) or model is missing."""

    code = "DEPENDENCY_ERROR"


# --- data contract -----------------------------------------------------------
class SchemaValidationError(TrustQAError):
    code = "SCHEMA_VALIDATION_ERROR"


class ProvenanceError(SchemaValidationError):
    code = "PROVENANCE_ERROR"


class JSONLError(TrustQAError):
    code = "JSONL_ERROR"


class MalformedRecordError(JSONLError):
    code = "MALFORMED_RECORD"


# --- ingestion (Phase 2) -------------------------------------------------------
class PDFValidationError(TrustQAError):
    code = "PDF_VALIDATION_ERROR"


class EncryptedPDFError(PDFValidationError):
    code = "PDF_ENCRYPTED"


class EmptyPDFError(PDFValidationError):
    code = "PDF_EMPTY"


class CorruptedPDFError(PDFValidationError):
    code = "PDF_CORRUPTED"


class ResourceLimitExceeded(TrustQAError):
    """A configured limit was hit. Documents are never silently truncated."""

    code = "RESOURCE_LIMIT_EXCEEDED"


class DuplicateDocumentError(TrustQAError):
    code = "DUPLICATE_DOCUMENT"


class ExtractionError(TrustQAError):
    code = "EXTRACTION_ERROR"


class OCRError(ExtractionError):
    code = "OCR_ERROR"


class StageTimeoutError(TrustQAError):
    code = "STAGE_TIMEOUT"


# --- retrieval (Phase 4) -------------------------------------------------------
class IndexError_(TrustQAError):  # trailing underscore avoids shadowing builtin IndexError
    code = "INDEX_ERROR"


class IndexConsistencyError(IndexError_):
    code = "INDEX_CONSISTENCY_ERROR"


class StaleEvidenceError(IndexError_):
    code = "STALE_EVIDENCE"


class RetrievalError(TrustQAError):
    code = "RETRIEVAL_ERROR"


# --- models / generation / verification ------------------------------------------
class ModelLoadError(TrustQAError):
    code = "MODEL_LOAD_ERROR"


class LLMError(TrustQAError):
    code = "LLM_ERROR"


class LLMOutputError(LLMError):
    """LLM returned malformed or schema-invalid structured output."""

    code = "LLM_OUTPUT_ERROR"


class GenerationError(TrustQAError):
    """Invalid input to answer generation (empty question, evidence from mixed queries or builds)."""

    code = "GENERATION_ERROR"


class LLMTimeoutError(LLMError):
    """The LLM call exceeded ``limits.llm_timeout_s`` on every attempt."""

    code = "LLM_TIMEOUT"


class LLMUnavailableError(LLMError):
    """The LLM server could not be reached, or kept failing after all retries."""

    code = "LLM_UNAVAILABLE"


class VerificationError(TrustQAError):
    code = "VERIFICATION_ERROR"
