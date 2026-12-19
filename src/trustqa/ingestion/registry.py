"""Document registration (spec §3 step 1).

* ``doc_id`` is derived from the SHA-256 of the file bytes (D-03), so re-uploading
  the same bytes under any filename maps to the same document and is detected as
  a duplicate rather than indexed twice.
* The registry is a JSONL file of ``DocumentRecord`` rewritten atomically on change.
* A canonical copy of each PDF is kept at ``uploads_dir/<doc_id>.pdf`` so source
  navigation never depends on the user's original path.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from trustqa.ids import make_display_label, make_doc_id
from trustqa.ingestion.validation import PDFInspection
from trustqa.io.jsonl import read_jsonl, write_jsonl
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import DocumentMeta, DocumentRecord, DocumentStatus, ExtractionWarning

log = get_logger("ingestion.registry")


@dataclass
class RegistrationResult:
    record: DocumentRecord
    is_new: bool  # False -> identical bytes already registered (duplicate upload)
    uploaded_filename: str


class DocumentRegistry:
    def __init__(self, registry_path: Path, uploads_dir: Optional[Path] = None) -> None:
        self.path = Path(registry_path)
        self.uploads_dir = Path(uploads_dir) if uploads_dir else None
        self._records: dict[str, DocumentRecord] = {}
        if self.path.exists():
            for rec in read_jsonl(self.path, model=DocumentRecord).records:
                self._records[rec.document.doc_id] = rec  # type: ignore[union-attr]

    # -- queries -------------------------------------------------------------
    def get(self, doc_id: str) -> Optional[DocumentRecord]:
        return self._records.get(doc_id)

    def find_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        return next((r for r in self._records.values() if r.document.file_hash == file_hash), None)

    def all(self) -> list[DocumentRecord]:
        return list(self._records.values())

    def __len__(self) -> int:
        return len(self._records)

    # -- mutations -----------------------------------------------------------
    def register(self, inspection: PDFInspection, copy_upload: bool = True) -> RegistrationResult:
        uploaded_name = inspection.path.name
        existing = self.find_by_hash(inspection.file_hash)
        if existing is not None:
            log.info("duplicate upload %s matches %s (%s)", uploaded_name, existing.document.doc_id,
                     existing.document.filename)
            return RegistrationResult(existing, False, uploaded_name)

        doc_id = make_doc_id(inspection.file_hash)
        source_path = inspection.path
        if copy_upload and self.uploads_dir is not None:
            self.uploads_dir.mkdir(parents=True, exist_ok=True)
            dest = self.uploads_dir / f"{doc_id}.pdf"
            if dest.resolve() != inspection.path.resolve():
                shutil.copy2(inspection.path, dest)
            source_path = dest

        record = DocumentRecord(
            document=DocumentMeta(doc_id=doc_id, filename=uploaded_name, file_hash=inspection.file_hash),
            display_label=make_display_label(len(self._records) + 1),
            file_size_bytes=inspection.file_size_bytes,
            page_count=inspection.page_count,
            status=DocumentStatus.REGISTERED,
            is_encrypted=inspection.is_encrypted,
            source_path=str(source_path),
            pdf_metadata=inspection.metadata,
            warnings=list(inspection.warnings),
        )
        self._records[doc_id] = record
        self._save()
        return RegistrationResult(record, True, uploaded_name)

    def update(
        self,
        doc_id: str,
        status: DocumentStatus,
        extra_warnings: Optional[list[ExtractionWarning]] = None,
    ) -> DocumentRecord:
        rec = self._records[doc_id]
        data = rec.model_dump()
        data["status"] = status
        if extra_warnings:
            seen = {(w.code, w.message) for w in rec.warnings}
            data["warnings"] = [*data["warnings"], *[
                w.model_dump() for w in extra_warnings if (w.code, w.message) not in seen
            ]]
        new = DocumentRecord.model_validate(data)
        self._records[doc_id] = new
        self._save()
        return new

    def remove(self, doc_id: str) -> Optional[DocumentRecord]:
        """Forget a document and delete the registry's copy of its PDF (other outputs are the caller's)."""
        rec = self._records.pop(doc_id, None)
        if rec is not None:
            if self.uploads_dir is not None:
                (self.uploads_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
            self._save()
        return rec

    def _save(self) -> None:
        write_jsonl(self.path, list(self._records.values()))
