"""PDF validation and safe loading (spec §4.1, Part V §2).

Every failure is an explicit, typed error; limits are never handled by silently
truncating a document. Non-fatal findings (repaired structure, owner-password
encryption) are returned as warnings on the inspection result.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

from trustqa.config import LimitsConfig
from trustqa.exceptions import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFValidationError,
    ResourceLimitExceeded,
)
from trustqa.ids import sha256_file
from trustqa.ingestion import warnings as W
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import ExtractionWarning, Severity

log = get_logger("ingestion.validation")
_PDF_MAGIC = b"%PDF-"
_MAGIC_SEARCH_BYTES = 1024  # the PDF spec allows leading junk before the header


@dataclass
class PDFInspection:
    path: Path
    file_hash: str
    file_size_bytes: int
    page_count: int
    is_encrypted: bool
    is_repaired: bool
    metadata: dict[str, str]
    warnings: list[ExtractionWarning] = field(default_factory=list)


def _open(path: Path):
    import pymupdf

    try:
        return pymupdf.open(path, filetype="pdf")
    except Exception as e:  # MuPDF raises several types for broken files
        raise CorruptedPDFError(f"cannot open {path.name}: {e}", details={"path": str(path)}) from e


@contextmanager
def open_pdf(path: Union[str, Path]) -> Iterator["object"]:
    """Open a PDF that has passed validation; always closes it."""
    path = Path(path)
    doc = _open(path)
    try:
        if doc.needs_pass:
            raise EncryptedPDFError(f"{path.name} is password protected", details={"path": str(path)})
        yield doc
    finally:
        doc.close()


def validate_pdf(path: Union[str, Path], limits: LimitsConfig) -> PDFInspection:
    path = Path(path)
    details = {"path": str(path)}
    if not path.is_file():
        raise PDFValidationError(f"file not found: {path}", details=details)

    size = path.stat().st_size
    if size == 0:
        raise EmptyPDFError(f"{path.name} is empty (0 bytes)", details=details)
    if size > limits.max_upload_bytes:
        raise ResourceLimitExceeded(
            f"{path.name} is {size / 1_048_576:.1f} MB; limit is {limits.max_upload_mb} MB "
            "(raise limits.max_upload_mb to process it)",
            details={**details, "size_bytes": size, "limit_mb": limits.max_upload_mb},
        )
    with open(path, "rb") as fh:
        head = fh.read(_MAGIC_SEARCH_BYTES)
    if _PDF_MAGIC not in head:
        raise PDFValidationError(f"{path.name} is not a PDF (no %PDF- header)", details=details)

    warnings: list[ExtractionWarning] = []
    doc = _open(path)
    try:
        if not doc.is_pdf:
            raise PDFValidationError(f"{path.name} is not a PDF document", details=details)
        if doc.needs_pass:
            raise EncryptedPDFError(
                f"{path.name} is password protected; supply an unlocked copy", details=details
            )
        encrypt_entry = doc.xref_get_key(-1, "Encrypt")
        is_encrypted = encrypt_entry[0] != "null"
        if is_encrypted:
            warnings.append(W.make_warning(
                W.PDF_OWNER_PASSWORD, "PDF is encrypted with an owner password only; content is readable",
                Severity.INFO, component="validation",
            ))
        page_count = doc.page_count
        if page_count == 0:
            raise EmptyPDFError(f"{path.name} has no pages", details=details)
        if page_count > limits.max_pages_per_pdf:
            raise ResourceLimitExceeded(
                f"{path.name} has {page_count} pages; limit is {limits.max_pages_per_pdf} "
                "(raise limits.max_pages_per_pdf to process it; pages are never dropped silently)",
                details={**details, "page_count": page_count, "limit": limits.max_pages_per_pdf},
            )
        # Touch every page so structural corruption surfaces now, not mid-pipeline.
        for i in range(page_count):
            try:
                _ = doc[i].rect
            except Exception as e:
                raise CorruptedPDFError(f"{path.name}: page {i + 1} cannot be loaded: {e}", details=details) from e
        is_repaired = bool(doc.is_repaired)
        if is_repaired:
            warnings.append(W.make_warning(
                W.PDF_REPAIRED, "PDF structure was damaged and repaired on load; content may be incomplete",
                Severity.WARNING, component="pymupdf",
            ))
        metadata = {k: str(v) for k, v in (doc.metadata or {}).items() if v}
    finally:
        doc.close()

    return PDFInspection(
        path=path, file_hash=sha256_file(path), file_size_bytes=size, page_count=page_count,
        is_encrypted=is_encrypted, is_repaired=is_repaired, metadata=metadata, warnings=warnings,
    )
