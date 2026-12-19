"""Cross-document contradiction detection (Phase 6). No LLM involved.

For one claim, every retrieved evidence item (``verification.check_uncited_evidence``; only the
cited ones otherwise) is checked independently with:

* NLI: ``P(contradiction) >= verification.contradiction_threshold``. A truncated pair may still
  contradict (only the premise is cut, so a contradiction in the visible part is real) but can
  never support;
* numbers: the claim's quantities against that evidence's bound operands
  (``NumericalValidator``). A different value for the SAME quantity (table: same row/column/period;
  text: same local label or identifier, ``same_quantity``, Known issues 64/65) is a contradiction;
  unrelated numbers in a passage never are;
  the same attribute for a DIFFERENT reporting period, or in a different currency/unit family, is
  not a contradiction but is recorded as a resolved conflict with the evidenced reason.

Before anything is declared a contradiction (spec §8), the two sources are compared for
DETECTABLE differences in reporting period, unit, definition (adjusted / reported / GAAP / organic
...), scope (consolidated / segment / domestic ...), population (full-time / FTE / respondents ...)
and version (restated / preliminary / audited ...). A detected difference is recorded as the
conflict's explanation (resolved conflict) and is not a contradiction. Detection is keyword based
and only reports differences actually written in the evidence; with nothing detectable the
conflict stays UNRESOLVED and both sources are shown (document, page and verbatim text).

When a claim has both supporting and contradicting evidence, an unresolved ``ConflictRecord`` is
created, so the answer can never be VERIFIED. Values in conflict records are verbatim: the
evidence numbers as written, or the evidence sentence for NLI conflicts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Optional

import re

from trustqa.chunking.segmentation import sentence_spans
from trustqa.config import VerificationConfig
from trustqa.ids import make_conflict_id
from trustqa.schemas.schema import ClaimRecord, ConflictRecord, EvidenceRecord, NLILabel
from trustqa.verification.nli_verifier import NLIOutcome
from trustqa.verification.numerical_validator import NumericalValidator, Operand, bound, content_words, periods_in


def best_sentence(text: str, claim: str) -> str:
    words = content_words(claim)
    spans = sentence_spans(text) or [(0, len(text))]
    s, e = max(spans, key=lambda se: len(words & content_words(text[se[0]:se[1]])))
    return text[s:e].strip()[:300]


QUALIFIERS: dict[str, re.Pattern] = {
    "definition": re.compile(r"\b(seasonally adjusted|non-gaap|us gaap|gaap|ifrs|pro forma|like-for-like|constant "
                             r"currency|unadjusted|adjusted|underlying|reported|organic|gross|net|nominal|real)\b",
                             re.IGNORECASE),
    "scope": re.compile(r"\b(consolidated|group|segment|division|subsidiary|parent company|domestic|international|"
                        r"global|worldwide|excluding [a-z]+|including [a-z]+)\b", re.IGNORECASE),
    "population": re.compile(r"\b(full-time equivalents?|full-time|part-time|fte|headcount|permanent|temporary|"
                             r"contractors|adults|children|respondents|households)\b", re.IGNORECASE),
    "version": re.compile(r"\b(restated|revised|preliminary|provisional|final|draft|amended|unaudited|audited|"
                          r"version \d+(?:\.\d+)?|v\d+(?:\.\d+)?)\b", re.IGNORECASE),
}


def qualifiers(text: str) -> dict[str, set[str]]:
    out = {k: {m.group(0).lower() for m in rx.finditer(text or "")} for k, rx in QUALIFIERS.items()}
    out["period"] = periods_in(text or "")
    return out


def explain_difference(a: str, b: str,
                       kinds: tuple[str, ...] = ("period", "definition", "scope", "population", "version"),
                       require_both: bool = False) -> list[str]:
    """Detectable qualifier differences between two contexts (empty = nothing detectable).

    ``require_both`` (Known issue 67): a difference counts only when BOTH contexts state a qualifier of
    that kind and they differ. A qualifier stated on one side only ("WMT 2014" vs a table that names no
    year) is not evidence that the two values are about different periods/definitions/..., so it must
    not resolve a conflict. Used when an explanation would RESOLVE a cross-evidence conflict (and so
    let a support stand); the cited-mismatch path, which can only soften a contradiction to
    INSUFFICIENT_EVIDENCE, keeps the one-sided rule."""
    qa, qb = qualifiers(a), qualifiers(b)
    out = []
    for kind in kinds:
        stated = (qa[kind] and qb[kind]) if require_both else (qa[kind] or qb[kind])
        if qa[kind] != qb[kind] and stated:
            label = "reporting periods" if kind == "period" else f"{kind}s"
            out.append(f"different {label}: {sorted(qa[kind]) or ['not stated']} vs "
                       f"{sorted(qb[kind]) or ['not stated']}")
    return out


def _context(ev: EvidenceRecord, claim: str, op: Optional[Operand] = None) -> str:
    parts = [" > ".join(ev.relationships.section_path or [])]
    data = ev.content.structured_data
    if data is not None and data.caption:
        parts.append(data.caption)
    parts.append(op.context if op is not None else best_sentence(ev.content.text_representation, claim))
    return " | ".join(x for x in parts if x)


def _source(ev: EvidenceRecord, text: str) -> str:
    return f"{ev.document.filename} p.{ev.page_nums[0]} ({ev.evidence_id}): {text!r}"


@dataclass
class ContradictionResult:
    contradicting: dict[str, str] = field(default_factory=dict)      # evidence_id -> reason (unexplained)
    resolved: list[ConflictRecord] = field(default_factory=list)       # explained by a detectable difference
    unresolved: list[ConflictRecord] = field(default_factory=list)     # support AND unexplained contradiction
    explained: dict[str, list[str]] = field(default_factory=dict)      # evidence_id -> explanations
    trace: list[str] = field(default_factory=list)


class ContradictionDetector:
    def __init__(self, cfg: VerificationConfig, numbers: NumericalValidator) -> None:
        self.cfg = cfg
        self.numbers = numbers

    def detect(self, claim: ClaimRecord, evidence: Sequence[EvidenceRecord], nli: Sequence[NLIOutcome],
               operands: Mapping[str, list[Operand]], supporting: Mapping[str, str], answer_id: str,
               conflict_start: int) -> ContradictionResult:
        res = ContradictionResult()
        by_id = {e.evidence_id: e for e in evidence}
        candidates: dict[str, tuple[str, Optional[Operand], str]] = {}   # eid -> (reason, operand, verbatim value)
        support_ops: dict[str, Operand] = {}
        for o in nli:
            if o.job.strategy != "single":
                continue
            eid = o.job.evidence_ids[0]
            p = o.p(NLILabel.CONTRADICTION)
            if p >= self.cfg.contradiction_threshold and eid in by_id and not self.cfg.uncited_nli_conflicts \
                    and eid not in claim.cited_evidence_ids:
                res.trace.append(f"{eid}: NLI P(contradiction)={p:.3f} from evidence the answer did not cite; "
                                 "ignored (verification.uncited_nli_conflicts=false: only numbers can make an "
                                 "uncited passage a conflict)")
                continue
            if p >= self.cfg.contradiction_threshold and eid in by_id:
                candidates[eid] = (f"NLI P(contradiction)={p:.3f} (uncalibrated threshold "
                                   f"{self.cfg.contradiction_threshold})"
                                   + (" on a truncated premise" if o.truncated else ""),
                                   None, best_sentence(by_id[eid].content.text_representation, claim.text))
        for ev in evidence:
            num = self.numbers.check_claim(claim, [ev], operands)
            for out in num.outcomes:
                if out.status == "matched" and out.operands:
                    support_ops.setdefault(ev.evidence_id, out.operands[0])
                elif out.status in ("mismatch", "arithmetic_error", "period_mismatch", "unit_mismatch") \
                        and out.operands:
                    op = out.operands[0]
                    if not bound(claim.text, op):
                        # the differing value sits in a sentence that is not about the claim (e.g. a figure's axis
                        # labels): the same label words alone do not make it a contradiction
                        res.trace.append(f"{ev.evidence_id}: value {op.operand.raw_text!r} differs, but its sentence "
                                         "is not about the claim: not a contradiction")
                        continue
                    reason = f"numbers: claimed {out.quantity.text!r}; evidence states {op.operand.raw_text!r}"
                    candidates[ev.evidence_id] = (reason, op, op.operand.raw_text)
                    if out.status in ("period_mismatch", "unit_mismatch"):
                        kind = "different reporting periods" if out.status == "period_mismatch" else "different units"
                        res.explained.setdefault(ev.evidence_id, []).append(f"{kind}: {'; '.join(out.proof)}")
        n = conflict_start
        for eid, (reason, op, value) in candidates.items():
            if eid in supporting:
                continue
            ev = by_id[eid]
            sup = next((s for s in supporting if s != eid), None)
            ref_text = _context(by_id[sup], claim.text, support_ops.get(sup)) if sup else claim.text
            explanations = res.explained.get(eid, []) + explain_difference(ref_text, _context(ev, claim.text, op),
                                                                           require_both=True)
            explanations = list(dict.fromkeys(explanations))
            sup_val = None
            if sup is not None:
                sup_val = (support_ops[sup].operand.raw_text if sup in support_ops
                           else best_sentence(by_id[sup].content.text_representation, claim.text))
            if explanations:
                res.explained[eid] = explanations
                res.trace.append(f"{eid}: apparent conflict explained, not a contradiction: {'; '.join(explanations)}")
                if sup is not None:
                    values = [sup_val, value] if sup_val != value else [sup_val, value + " [other source]"]
                    sop = support_ops.get(sup)
                    res.resolved.append(ConflictRecord(
                        conflict_id=make_conflict_id(answer_id, n), evidence_ids=[sup, eid], attribute=claim.text,
                        values=values,
                        periods=[sop.operand.period if sop else None, op.operand.period if op else None],
                        units=[(sop.unit.raw or None) if sop else None, (op.unit.raw or None) if op else None],
                        is_resolved=True, resolution="; ".join(explanations)))
                    n += 1
                continue
            res.contradicting[eid] = reason
            if sup is None:
                continue
            values = [sup_val, value] if sup_val != value else [sup_val, value + " [contradicting]"]
            res.unresolved.append(ConflictRecord(
                conflict_id=make_conflict_id(answer_id, n), evidence_ids=[sup, eid], attribute=claim.text,
                values=values, is_resolved=False))
            cross = by_id[sup].document.doc_id != ev.document.doc_id
            res.trace.append(f"UNRESOLVED {'cross-document' if cross else 'same-document'} conflict ({reason}); "
                             "no detectable period/unit/definition/scope/population/version difference. "
                             f"Source A (supports): {_source(by_id[sup], sup_val)}; "
                             f"source B (contradicts): {_source(ev, value)}")
            n += 1
        return res
