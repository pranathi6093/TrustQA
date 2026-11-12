"""One uniform view of a per-question raw output, whatever variant produced it (Phase 8).

Metrics read ``QuestionView`` only, so every variant is scored by the same code. The view never
looks at gold data; it only re-reads the raw output saved by the runner.

Delivered vs generated: the GENERATED answer is the LLM's text; the DELIVERED answer is what the
system shows: empty when the system abstains (TrustQA: ``FinalAnswer.abstained``; basic RAG: the
model said INSUFFICIENT_EVIDENCE; no-abstention view: only an empty generated answer counts as one).

Delivered citations: TrustQA shows only VALID citations (validated against the stored pages); the
``citations_unvalidated`` and ``no_verification`` views deliver every generated citation unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

SUPPORTED = "SUPPORTED"


@dataclass
class EvidenceView:
    evidence_id: str
    doc_id: str
    filename: str
    pages: list[int]
    bboxes: dict[int, list[list[float]]]
    rank: int

    @property
    def units(self) -> list[tuple[str, int]]:
        return [(self.filename, p) for p in self.pages]


@dataclass
class CitationView:
    claim_id: str
    evidence_id: str
    filename: Optional[str]
    pages: list[int]
    bboxes: list[list[float]]
    valid: Optional[bool]          # None = never validated


@dataclass
class ClaimView:
    claim_id: str
    text: str
    status: Optional[str]          # None = not verified (no verification in this variant)
    material: bool
    cited: list[str]


@dataclass
class QuestionView:
    question_id: str
    variant: str
    ok: bool
    error: Optional[str] = None
    stages: list[str] = field(default_factory=list)
    evidence: list[EvidenceView] = field(default_factory=list)
    answer_generated: Optional[str] = None
    answer_delivered: Optional[str] = None
    abstained: Optional[bool] = None
    claims: list[ClaimView] = field(default_factory=list)
    citations: list[CitationView] = field(default_factory=list)
    verified: bool = False
    conflicts_unresolved: Optional[int] = None
    conflicts_resolved: Optional[int] = None
    answer_score: Optional[float] = None
    numeric_operands: list[dict] = field(default_factory=list)   # operands of MATCHED numerical checks
    conflicts: list[dict] = field(default_factory=list)          # {resolved, resolution, units}
    timings_s: dict[str, float] = field(default_factory=dict)
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    llm_calls: int = 0
    cache_hits: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _evidence(out: dict) -> tuple[list[EvidenceView], dict[str, EvidenceView]]:
    doc_map = out.get("doc_map") or {}
    evs = []
    for i, e in enumerate(out.get("evidence") or [], start=1):
        pages = sorted({p["page_num"] for p in e["provenance"]})
        boxes: dict[int, list[list[float]]] = {}
        for p in e["provenance"]:
            if p.get("bbox"):
                boxes.setdefault(p["page_num"], []).append(list(p["bbox"]))
        did = e["document"]["doc_id"]
        evs.append(EvidenceView(e["evidence_id"], did, doc_map.get(did, e["document"]["filename"]), pages, boxes,
                                (e.get("scores") or {}).get("final_rank") or i))
    evs.sort(key=lambda x: x.rank)
    return evs, {e.evidence_id: e for e in evs}


def _generator_citations(gen: dict, by_id: dict[str, EvidenceView]) -> list[CitationView]:
    out = []
    for c in gen.get("claims", []):
        for eid in c.get("cited_evidence_ids", []):
            ev = by_id.get(eid)
            out.append(CitationView(c["claim_id"], eid, ev.filename if ev else None, ev.pages if ev else [],
                                    [b for bs in (ev.bboxes.values() if ev else []) for b in bs], None))
    return out


def _gen_usage(gen: Optional[dict]) -> tuple[Optional[int], Optional[int], int, int]:
    if not gen:
        return None, None, 0, 0
    meta = gen.get("generation") or {}
    extra = meta.get("extra_params") or {}
    return meta.get("input_tokens"), meta.get("output_tokens"), int(extra.get("llm_calls", 0)), \
        int(extra.get("cache_hits", 0))


def build_view(out: dict, *, derive: Optional[str] = None) -> QuestionView:
    """``derive``: None (as saved) | no_verification | no_abstention | citations_unvalidated."""
    v = QuestionView(out["question_id"], out.get("variant", ""), out.get("status") == "ok",
                     (out.get("error") or {}).get("message"), list(out.get("stages_done") or []))
    v.timings_s = dict(out.get("timings_s") or {})
    v.evidence, by_id = _evidence(out)
    gen = out.get("generated")
    report = out.get("report")
    base = out.get("baseline")
    if base is not None:                                         # basic RAG
        v.answer_generated = base.get("raw_answer", base.get("answer_text"))
        v.answer_delivered = base.get("answer_text", "")
        v.abstained = bool(base.get("abstained"))
        v.input_tokens, v.output_tokens = base.get("input_tokens"), base.get("output_tokens")
        v.llm_calls = int(base.get("llm_calls", 0))
        v.cache_hits = int(bool(base.get("cache_hit")))
        return v
    if gen is None:
        return v
    v.answer_generated = gen.get("answer_text", "")
    v.input_tokens, v.output_tokens, v.llm_calls, v.cache_hits = _gen_usage(gen)
    gen_abstained = gen.get("status") == "INSUFFICIENT_EVIDENCE" or not gen.get("answer_text")

    if report is None or derive == "no_verification":
        v.answer_delivered = "" if gen_abstained else gen.get("answer_text", "")
        v.abstained = gen_abstained
        v.claims = [ClaimView(c["claim_id"], c["text"], None, c.get("is_material", True),
                              list(c.get("cited_evidence_ids", []))) for c in gen.get("claims", [])]
        v.citations = _generator_citations(gen, by_id)
        v.conflicts_unresolved = len(gen.get("conflicts") or [])     # the generator's own conflict reports
        v.conflicts_resolved = 0
        for c in gen.get("conflicts") or []:
            units = sorted({u for eid in c.get("evidence_ids", []) if eid in by_id for u in by_id[eid].units})
            v.conflicts.append({"resolved": False, "resolution": "", "units": units})
        return v

    fa = report["final_answer"]
    v.verified = True
    for ver in fa.get("verifications", []):
        for ch in ver.get("numerical_checks") or []:
            if ch.get("matches") is not True:
                continue
            for op in ch.get("operands") or []:
                ev = by_id.get(op["evidence_id"])
                v.numeric_operands.append({"value": op["value"], "raw_text": op.get("raw_text"),
                                           "unit": op.get("unit"), "filename": ev.filename if ev else None,
                                           "page": op.get("page_num"), "claim_id": ver["claim_id"]})
    for c in fa.get("conflicts") or []:
        units = sorted({u for eid in c.get("evidence_ids", []) if eid in by_id for u in by_id[eid].units})
        v.conflicts.append({"resolved": bool(c.get("is_resolved")), "resolution": c.get("resolution") or "",
                            "units": units})
    v.answer_score = report.get("answer_score")
    status = {x["claim_id"]: x["status"] for x in fa.get("verifications", [])}
    v.claims = [ClaimView(c["claim_id"], c["text"], status.get(c["claim_id"]), c.get("is_material", True),
                          list(c.get("cited_evidence_ids", []))) for c in fa.get("claims", [])]
    conflicts = fa.get("conflicts") or []
    v.conflicts_unresolved = sum(1 for c in conflicts if not c.get("is_resolved"))
    v.conflicts_resolved = sum(1 for c in conflicts if c.get("is_resolved"))
    if derive == "no_abstention":
        v.abstained = not fa.get("answer_text")
        v.answer_delivered = fa.get("answer_text", "")
    else:
        v.abstained = bool(fa.get("abstained"))
        v.answer_delivered = "" if v.abstained else fa.get("answer_text", "")
    if derive == "citations_unvalidated":
        v.citations = _generator_citations(gen, by_id)
    else:
        for c in fa.get("citations", []):
            ev = by_id.get(c["evidence_id"])
            val = c.get("validation") or {}
            v.citations.append(CitationView(c["claim_id"], c["evidence_id"], ev.filename if ev else None,
                                            [c["page_num"]], [list(c["bbox"])] if c.get("bbox") else [],
                                            val.get("is_valid")))
    return v


def delivered_citations(v: QuestionView) -> list[CitationView]:
    """Citations the user sees: none when abstained; for verified answers only valid ones."""
    if v.abstained:
        return []
    return [c for c in v.citations if c.valid is None or c.valid]
