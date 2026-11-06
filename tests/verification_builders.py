"""Phase 6 test helpers: a rule-based fake NLI model and GeneratedAnswer builders.

``FakeNLI`` uses a deliberately NON-standard label order (``id2label``) so tests prove the
verifier reads labels from the model config instead of assuming indexes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Optional

from factories import ANSWER_ID, QUERY_ID
from generation_builders import gen_config
from trustqa.generation.answer_generator import DraftStatus, GeneratedAnswer
from trustqa.ids import make_claim_id
from trustqa.ingestion.warnings import make_warning
from trustqa.schemas.schema import (
    ClaimRecord,
    ConflictRecord,
    EvidenceRecord,
    ExtractionWarning,
    GenerationMetadata,
    NLILabel,
    Severity,
)
from trustqa.verification.citation_validator import DocumentPages, in_memory_pages
from trustqa.verification.nli_verifier import label_map_from_config

E, N, C = NLILabel.ENTAILMENT, NLILabel.NEUTRAL, NLILabel.CONTRADICTION
ID2LABEL = {0: "neutral", 1: "CONTRADICTION", 2: "Entailment"}     # odd order and casing on purpose

Rule = Callable[[str, str], Optional[NLILabel]]


def contains_rule(pairs: dict[tuple[str, str], NLILabel]) -> Rule:
    """(premise substring, hypothesis substring) -> label."""
    def rule(premise: str, hypothesis: str) -> Optional[NLILabel]:
        for (ps, hs), lab in pairs.items():
            if ps in premise and hs in hypothesis:
                return lab
        return None
    return rule


class FakeNLI:
    model_id = "fake/nli"

    def __init__(self, rule: Optional[Rule] = None, *, confidence: float = 0.92, max_length: int = 512,
                 id2label: Optional[dict] = None) -> None:
        self.rule = rule or (lambda p, h: None)
        self.confidence = confidence
        self._max = max_length
        self.id2label = dict(id2label or ID2LABEL)
        self._labels = label_map_from_config(self.id2label)
        self.calls: list[list[tuple[str, str]]] = []
        self.unloaded = 0

    @property
    def revision(self) -> str:
        return "fakerev"

    @property
    def labels(self):
        return self._labels

    @property
    def max_length(self) -> int:
        return self._max

    def pair_length(self, premise: str, hypothesis: str) -> int:
        return len(premise.split()) + len(hypothesis.split()) + 3

    def predict(self, pairs: Sequence[tuple[str, str]]):
        self.calls.append(list(pairs))
        out = []
        for p, h in pairs:
            lab = self.rule(p, h) or N
            rest = (1.0 - self.confidence) / 2
            probs_by_label = {x: (self.confidence if x == lab else rest) for x in NLILabel}
            # emulate a model: probabilities arrive in id2label index order, mapped back via labels
            out.append({self._labels[i]: probs_by_label[self._labels[i]] for i in sorted(self._labels)})
        return out

    def unload(self) -> None:
        self.unloaded += 1


def claim(text: str, cited: Sequence[EvidenceRecord] | Sequence[str], i: int = 0, *, numerical: bool = False,
          material: bool = True, answer_id: str = ANSWER_ID) -> ClaimRecord:
    ids = [c if isinstance(c, str) else c.evidence_id for c in cited]
    return ClaimRecord(claim_id=make_claim_id(answer_id, i), answer_id=answer_id, claim_index=i, text=text,
                       cited_evidence_ids=ids, is_numerical=numerical, is_material=material)


def flag(code: str, claim_id: str, token: str, location: str = "claim") -> ExtractionWarning:
    key = "unit" if code == "UNIT_NOT_VERBATIM" else "token"
    return make_warning(code, f"{token!r} not verbatim", Severity.WARNING, component="generation",
                        location=location, claim_id=claim_id, **{key: token})


def generated(question: str, evidence: Sequence[EvidenceRecord], claims: Sequence[ClaimRecord],
              answer_text: Optional[str] = None, warnings: Sequence[ExtractionWarning] = (),
              conflicts: Sequence[ConflictRecord] = (), answer_id: str = ANSWER_ID) -> GeneratedAnswer:
    qid = evidence[0].query_id if evidence else QUERY_ID
    meta = GenerationMetadata(provider="ollama", model_id="qwen3:4b-instruct-2507-q4_K_M", prompt_version="v2",
                              temperature=0.0, max_output_tokens=2048, extra_params={"llm_calls": 1})
    return GeneratedAnswer(
        answer_id=answer_id, query_id=qid, question=question,
        answer_text=answer_text if answer_text is not None else " ".join(c.text for c in claims),
        status=DraftStatus.ANSWERED if claims else DraftStatus.INSUFFICIENT_EVIDENCE, claims=list(claims),
        conflicts=list(conflicts), evidence_ids=[e.evidence_id for e in evidence],
        evidence_aliases={f"E{i + 1}": e.evidence_id for i, e in enumerate(evidence)},
        warnings=list(warnings), index_build_id=evidence[0].index_build_id if evidence else None, generation=meta)


def pages_for(evidence: Sequence[EvidenceRecord], page_count: int = 40, texts: Optional[dict[int, str]] = None):
    """Ground-truth page source built from the evidence itself (page text = evidence text)."""
    from trustqa.ids import make_page_id
    from trustqa.schemas.schema import PageRecord, PageType

    docs: dict[str, DocumentPages] = {}
    for ev in evidence:
        d = docs.setdefault(ev.document.doc_id, DocumentPages(page_count))
        for p in ev.page_nums:
            prev = d.pages.get(p)
            text = (texts or {}).get(p) or ((prev.text_representation + "\n") if prev else "") \
                + ev.content.text_representation
            d.pages[p] = PageRecord(page_id=make_page_id(ev.document.doc_id, p), document=ev.document, page_num=p,
                                    width_pt=612.0, height_pt=792.0, page_type=PageType.DIGITAL,
                                    text_representation=text)
    return in_memory_pages(docs)


def config(tmp=None, **verification):
    cfg = gen_config(tmp)
    if verification:
        cfg.verification = cfg.verification.model_copy(update=verification)
    return cfg


# --------------------------------------------------------------------------- multi-document evidence
import hashlib  # noqa: E402

from trustqa.ids import make_chunk_id, make_doc_id, make_evidence_id, make_table_id  # noqa: E402
from trustqa.ingestion.numbers import parse_number  # noqa: E402
from trustqa.schemas.schema import (  # noqa: E402
    Content,
    ContentType,
    DocumentMeta,
    ExtractionMethod,
    Provenance,
    Relationships,
    RetrievalScores,
    TableCell,
    TableData,
)

BUILD = "IDX_b1"


def doc(tag: str) -> DocumentMeta:
    h = hashlib.sha256(tag.encode()).hexdigest()
    return DocumentMeta(doc_id=make_doc_id(h), filename=f"{tag}.pdf", file_hash=h)


def _prov(page, ocr, warnings, severity=Severity.WARNING, start=None, end=None):
    method = ExtractionMethod.TESSERACT_OCR if ocr is not None else ExtractionMethod.DOCLING
    return Provenance(page_num=page, bbox=(72, 100, 540, 300), extraction_method=method, ocr_confidence=ocr,
                      extraction_warnings=[make_warning(c, f"{c} on this item", severity, page_num=page)
                                           for c in warnings], char_start=start, char_end=end)


def text_ev(text: str, n: int = 0, *, tag: str = "report_a", ocr: Optional[float] = None, warnings=(),
            page: int = 1, query_id: str = QUERY_ID, rank: Optional[int] = None) -> EvidenceRecord:
    meta = doc(tag)
    cid = make_chunk_id(meta.doc_id, page, n)
    return EvidenceRecord(evidence_id=make_evidence_id(query_id, cid), query_id=query_id, chunk_id=cid,
                          document=meta, provenance=[_prov(page, ocr, warnings)],
                          content=Content(type=ContentType.PARAGRAPH, text_representation=text),
                          relationships=Relationships(section_path=["Results"]),
                          scores=RetrievalScores(bm25_rank=n + 1, bm25_score=1.0, final_rank=rank or n + 1),
                          index_build_id=BUILD)


def table_ev(headers: Sequence[str], rows: Sequence[Sequence[Optional[str]]], n: int = 0, *, tag: str = "report_a",
             units: Optional[Sequence[Optional[str]]] = None, header_row: bool = True, warnings=(),
             cell_warnings: Optional[dict[tuple[int, int], str]] = None, page: int = 1, ocr: Optional[float] = None,
             query_id: str = QUERY_ID, rank: Optional[int] = None) -> EvidenceRecord:
    """A table chunk whose Markdown text and structured TableData agree. With header_row=False the
    header text is stored as the first BODY row (what Docling did on the demo table, Known issue 11)."""
    meta = doc(tag)
    cid = make_chunk_id(meta.doc_id, page, n)
    tid = make_table_id(meta.doc_id, page, n)
    body = ([list(headers)] if not header_row else []) + [list(r) for r in rows]
    head = [list(headers)] if header_row else []
    cells = []
    for r, row in enumerate(head + body):
        for c, raw in enumerate(row):
            if raw is None:
                continue
            is_h = header_row and r == 0
            p = parse_number(raw)
            w = (cell_warnings or {}).get((r, c))
            cells.append(TableCell(row=r, col=c, raw_text=raw, is_header=is_h,
                                   parsed_value=None if is_h or w else p.value, unit=None, page_num=page,
                                   warnings=[make_warning(w, f"cell ({r},{c}) raw={raw!r}", Severity.WARNING,
                                                          page_num=page)] if w else []))
    data = TableData(table_id=tid, n_rows=len(body), n_cols=len(headers), header_rows=head,
                     headers=list(headers) if header_row else [""] * len(headers), rows=body, cells=cells,
                     column_units=list(units) if units else [None] * len(headers), page_nums=[page])
    def md(row): return "| " + " | ".join(x or "" for x in row) + " |"
    lines = ([md(headers)] if header_row else [md([""] * len(headers))]) + ["|" + "---|" * len(headers)] \
        + [md(r) for r in body]
    return EvidenceRecord(evidence_id=make_evidence_id(query_id, cid), query_id=query_id, chunk_id=cid,
                          document=meta, provenance=[_prov(page, ocr, warnings)],
                          content=Content(type=ContentType.TABLE, text_representation="\n".join(lines),
                                          structured_data=data),
                          relationships=Relationships(table_ids=[tid], section_path=["Results"]),
                          scores=RetrievalScores(bm25_rank=n + 1, bm25_score=1.0, final_rank=rank or n + 1),
                          index_build_id=BUILD)


def demo_table(n: int = 0, **kw) -> EvidenceRecord:
    """The real demo table as Docling stored it: no header row, unit only in a body-row label."""
    return table_ev(["Region", "Revenue (USD m)", "Staff"],
                    [["North", "1,234.5", "120"], ["South", "(65)", "1O5"], ["East", "12%", None]], n,
                    header_row=False, warnings=("NO_TABLE_HEADER", "MISSING_UNIT"),
                    cell_warnings={(2, 2): "OCR_SUSPECT_NUMBER"}, tag=kw.pop("tag", "table_heavy"), **kw)
