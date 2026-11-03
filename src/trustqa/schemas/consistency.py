"""Cross-record consistency checks.

Single-record rules live in ``schema.py`` validators. Rules that need several
records (e.g. "is this bbox inside its page?", "does this page exist?") live
here so every phase can run the same checks on its outputs.

All functions return a list of human-readable problems (empty = consistent);
``assert_consistent`` raises ``ProvenanceError`` instead.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

from trustqa.exceptions import ProvenanceError
from trustqa.schemas.schema import (
    BBox,
    ChunkRecord,
    DocumentRecord,
    ElementRecord,
    EvidenceRecord,
    PageRecord,
    Provenance,
    RecordBase,
    TableRecord,
)

# Tolerance (in PDF points) for boxes that touch the page edge after
# coordinate conversion / floating point rounding.
BBOX_EDGE_TOLERANCE_PT = 1.0


def bbox_within_page(
    bbox: BBox, width_pt: float, height_pt: float, tolerance: float = BBOX_EDGE_TOLERANCE_PT
) -> bool:
    x0, y0, x1, y1 = bbox
    return x1 <= width_pt + tolerance and y1 <= height_pt + tolerance and x0 >= -tolerance and y0 >= -tolerance


def _provenances(record: RecordBase) -> list[Provenance]:
    if isinstance(record, ElementRecord):
        return [record.provenance]
    if isinstance(record, (TableRecord, ChunkRecord, EvidenceRecord)):
        return list(record.provenance)
    return []


def check_records_against_pages(
    records: Iterable[RecordBase],
    pages: Iterable[PageRecord],
    documents: Optional[Iterable[DocumentRecord]] = None,
    tolerance: float = BBOX_EDGE_TOLERANCE_PT,
) -> list[str]:
    """Check page existence, page_count bounds, document identity and bbox bounds."""
    problems: list[str] = []
    page_index: dict[tuple[str, int], PageRecord] = {}
    for p in pages:
        key = (p.document.doc_id, p.page_num)
        if key in page_index:
            problems.append(f"duplicate PageRecord for {key}")
        page_index[key] = p

    doc_index: dict[str, DocumentRecord] = {}
    if documents is not None:
        for d in documents:
            doc_index[d.document.doc_id] = d
        for (doc_id, page_num), p in page_index.items():
            d = doc_index.get(doc_id)
            if d is None:
                problems.append(f"page {p.page_id} references unregistered document {doc_id}")
                continue
            if d.document != p.document:
                problems.append(f"page {p.page_id} document metadata differs from registry")
            if d.page_count is not None and page_num > d.page_count:
                problems.append(f"page {p.page_id} exceeds page_count={d.page_count}")

    for rec in records:
        rid = rec.record_id
        doc_meta = getattr(rec, "document", None)
        if documents is not None and doc_meta is not None:
            d = doc_index.get(doc_meta.doc_id)
            if d is None:
                problems.append(f"{rid}: document {doc_meta.doc_id} is not registered")
            elif d.document != doc_meta:
                problems.append(f"{rid}: filename/hash differ from the registered document")
        for prov in _provenances(rec):
            assert doc_meta is not None
            page = page_index.get((doc_meta.doc_id, prov.page_num))
            if page is None:
                problems.append(f"{rid}: page {prov.page_num} of {doc_meta.doc_id} has no PageRecord")
                continue
            if prov.bbox is not None and not bbox_within_page(prov.bbox, page.width_pt, page.height_pt, tolerance):
                problems.append(
                    f"{rid}: bbox {list(prov.bbox)} outside page {prov.page_num} "
                    f"({page.width_pt}x{page.height_pt} pt)"
                )
    return problems


def check_unique_ids(records: Iterable[RecordBase]) -> list[str]:
    seen: dict[str, int] = {}
    for r in records:
        key = f"{type(r).__name__}:{r.record_id}"
        seen[key] = seen.get(key, 0) + 1
    return [f"duplicate id {k} (x{n})" for k, n in seen.items() if n > 1]


def assert_consistent(problems: list[str]) -> None:
    if problems:
        raise ProvenanceError(
            f"{len(problems)} provenance consistency problem(s)", details={"problems": problems}
        )
