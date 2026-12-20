"""Citation ground-truth validation (Phase 6).

For every (claim, cited evidence) pair a ``CitationRecord`` is built and validated against the
STORED records, not against the generator's word choice:

* ``evidence_exists``: the evidence ID is among the retrieved evidence of this query;
* ``document_exists``: the document is registered (``extracted_dir/<doc_id>/document.jsonl``);
* ``page_exists``: the cited page is within the document's ``page_count``;
* ``page_matches_evidence``: the cited page is one of the evidence's provenance pages;
* ``region_contains_evidence``: every provenance bbox on that page lies within the stored page
  size, and the evidence text (normalised, Known issue 8) occurs in the stored page text. ``None``
  when no page record is available (nothing is claimed that was not checked);
* ``is_stale``: the evidence failed ``assert_evidence_current`` (other index build or changed chunk);
* ``supports_claim``: decided by the VERIFIER (NLI and/or deterministic numerical proof), never by
  wording. Verbatim overlap alone never makes a citation valid.

Pages are never taken from the model: the cited page is the first provenance page of the evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from trustqa.chunking.normalize import normalize_text
from trustqa.ids import make_citation_id
from trustqa.ingestion.warnings import make_warning
from trustqa.io.jsonl import read_jsonl
from trustqa.schemas.consistency import bbox_within_page
from trustqa.textmatch import locate
from trustqa.schemas.schema import (
    CitationRecord,
    CitationValidation,
    ClaimRecord,
    DocumentRecord,
    EvidenceRecord,
    ExtractionWarning,
    PageRecord,
    Severity,
)


@dataclass
class DocumentPages:
    page_count: int
    pages: dict[int, PageRecord] = field(default_factory=dict)


PageSource = Callable[[str], Optional[DocumentPages]]


def stored_pages(extracted_dir: Path) -> PageSource:
    """Read ``document.jsonl`` and ``pages.jsonl`` written by Phase 2 (cached per document)."""
    cache: dict[str, Optional[DocumentPages]] = {}

    def load(doc_id: str) -> Optional[DocumentPages]:
        if doc_id not in cache:
            d = Path(extracted_dir) / doc_id
            if not (d / "document.jsonl").exists():
                cache[doc_id] = None
            else:
                doc = read_jsonl(d / "document.jsonl", DocumentRecord).records
                pages = read_jsonl(d / "pages.jsonl", PageRecord).records if (d / "pages.jsonl").exists() else []
                cache[doc_id] = DocumentPages(doc[0].page_count if doc else 0,
                                              {p.page_num: p for p in pages})  # type: ignore[attr-defined]
        return cache[doc_id]

    return load


def in_memory_pages(documents: Mapping[str, DocumentPages]) -> PageSource:
    return lambda doc_id: documents.get(doc_id)


def _squash(s: str) -> str:
    return " ".join(normalize_text(s or "").split()).casefold()


def _region_check(ev: EvidenceRecord, page: Optional[PageRecord], page_num: int) -> tuple[Optional[bool], list[str]]:
    if page is None:
        return None, []
    reasons: list[str] = []
    for p in ev.provenance:
        if p.page_num == page_num and p.bbox is not None and not bbox_within_page(p.bbox, page.width_pt,
                                                                                    page.height_pt):
            reasons.append(f"bbox {list(p.bbox)} lies outside page {page_num} ({page.width_pt}x{page.height_pt} pt)")
    if page.text_representation:
        page_text = _squash(page.text_representation)
        text = ev.content.text_representation
        pieces = [text[p.char_start:p.char_end] for p in ev.provenance
                  if p.page_num == page_num and p.char_start is not None and p.char_end is not None]
        if not pieces and ev.content.structured_data is not None:
            pieces = [c.raw_text for c in ev.content.structured_data.cells
                      if (c.page_num in (None, page_num)) and c.raw_text.strip()]
        if not pieces:
            pieces = [text]
        missing = [x for x in pieces if _squash(x) and _squash(x) not in page_text]
        if missing:
            reasons.append(f"{len(missing)} evidence span(s) do not occur in the stored text of page {page_num}")
    return (not reasons), reasons


@dataclass
class SupportDecision:
    """What the verifier decided about one cited evidence item for one claim."""

    supports: bool
    reason: str
    quote: Optional[str] = None     # the passage of the evidence that supports (or best matches) the claim


CITATION_TO_UNKNOWN_EVIDENCE = "CITATION_TO_UNKNOWN_EVIDENCE"


def _focus(ev: EvidenceRecord, quote: Optional[str]):
    """(quote as it appears in the evidence, provenance pieces that hold it). The citation then points at the page
    and region of the supporting sentence, not at the first page of a chunk that spans two pages."""
    if not quote:
        return None, []
    text = ev.content.text_representation
    span = locate(text, quote)
    if span is None:
        return None, []
    s, e = span
    pieces = [p for p in ev.provenance
              if p.char_start is not None and p.char_end is not None and p.char_start < e and s < p.char_end]
    return text[s:e], pieces


class CitationValidator:
    """``pages``: ground-truth page source (``stored_pages(extracted_dir)`` in the pipeline). Without
    one, document and page existence can only be checked against the evidence itself; that is
    recorded as a reason-free ``True`` for existence and ``None`` for the region check."""

    def __init__(self, pages: Optional[PageSource] = None, known_doc_ids: Optional[Iterable[str]] = None) -> None:
        self.pages = pages
        self.known = set(known_doc_ids) if known_doc_ids is not None else None

    def validate(self, claim: ClaimRecord, evidence_by_id: Mapping[str, EvidenceRecord],
                 support: Mapping[str, SupportDecision], stale: Mapping[str, str]
                 ) -> tuple[list[CitationRecord], list[ExtractionWarning]]:
        out: list[CitationRecord] = []
        warnings: list[ExtractionWarning] = []
        for i, eid in enumerate(claim.cited_evidence_ids):
            ev = evidence_by_id.get(eid)
            if ev is None:
                # Phase 5 drops unknown aliases, so only external callers reach this. No citation record is
                # built: its document and page would have to be invented.
                warnings.append(make_warning(CITATION_TO_UNKNOWN_EVIDENCE, f"claim {claim.claim_id} cites {eid}, "
                                             "which is not among the retrieved evidence", Severity.ERROR,
                                             component="verification", claim_id=claim.claim_id, evidence_id=eid))
                continue
            reasons: list[str] = []
            doc_id = ev.document.doc_id
            dec = support.get(eid)
            quote, focus = _focus(ev, dec.quote if dec is not None else None)
            page_num = focus[0].page_num if focus else ev.page_nums[0]
            info = self.pages(doc_id) if self.pages else None
            if self.known is not None:
                doc_ok = doc_id in self.known
            else:
                doc_ok = info is not None if self.pages else True
            if not doc_ok:
                reasons.append(f"document {doc_id} is not registered")
            if info is not None:
                page_ok = 1 <= page_num <= info.page_count
            else:
                page_ok = doc_ok and page_num >= 1
            if not page_ok:
                reasons.append(f"page {page_num} does not exist in {doc_id}")
            page_match = page_num in ev.page_nums
            if not page_match:
                reasons.append(f"page {page_num} is not a provenance page of the evidence")
            region, region_reasons = _region_check(ev, info.pages.get(page_num) if info else None, page_num)
            reasons += region_reasons
            is_stale = eid in stale
            if is_stale:
                reasons.append(f"evidence is stale: {stale[eid]}")
            supports = dec.supports if dec is not None else None
            if supports is not True:
                reasons.append(dec.reason if dec is not None else "support was not assessed")
            valid = doc_ok and page_ok and page_match and not is_stale and region is not False and supports is True
            v = CitationValidation(evidence_exists=True, document_exists=doc_ok, page_exists=page_ok,
                                   page_matches_evidence=page_match, region_contains_evidence=region,
                                   supports_claim=supports, is_stale=is_stale, is_valid=valid,
                                   failure_reasons=[] if valid else reasons)
            bbox = next((p.bbox for p in (focus or ev.provenance) if p.page_num == page_num and p.bbox is not None),
                        None)
            out.append(CitationRecord(citation_id=make_citation_id(claim.claim_id, i), claim_id=claim.claim_id,
                                      evidence_id=eid, doc_id=doc_id, page_num=page_num, bbox=bbox,
                                      quoted_span=quote, validation=v))
        return out, warnings
