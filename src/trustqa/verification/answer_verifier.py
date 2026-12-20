"""Independent answer verification (Phase 6) and the end-to-end ``ask_trustqa`` (library only).

No LLM is called anywhere in this module: the generator never verifies itself. Verification
uses an NLI model (``nli_verifier``), deterministic numbers (``numerical_validator``), stored
ground truth (``citation_validator``) and cross-evidence checks (``contradiction_detector``).

Per claim, in this order (every step is written to ``decision_trace``):

1. Evidence: the claim's cited evidence, plus every retrieved item for contradiction checks.
2. NLI: each (evidence, claim) pair singly; if no cited item entails alone and 2..k items are
   cited, the cited items concatenated (only if the pair fits the NLI limit; otherwise the
   multi-premise attempt is recorded as impossible, never truncated into support).
3. Numbers: every quantity in the claim (years excluded) is checked against bound operands
   of the cited evidence, structured table data first. A failed identity or arithmetic check
   makes the claim CONTRADICTED; an unbound, period-mismatched, OCR-blocked or unverifiable
   quantity leaves it INSUFFICIENT_EVIDENCE.
4. Phase 5 flags (``NUMBER_NOT_VERBATIM`` / ``UNIT_NOT_VERBATIM`` on this claim) are inputs: such
   a claim can be SUPPORTED only when every flagged token is proven equivalent by step 3; the
   proof is in the ``NumericalCheck`` notes.
5. Support: numerical claims need every quantity matched; a match in TEXT evidence also needs
   that evidence not to contradict the claim under NLI; a match in a TABLE is proven by the
   structured cell (row label + column label binding), because NLI over Markdown tables is
   unreliable. Non-numerical claims need NLI entailment from a non-truncated premise.
6. Contradictions from any retrieved evidence, after checking for detectable period, unit,
   definition, scope, population and version differences (spec §8): with support as well ->
   unresolved conflict (INSUFFICIENT_EVIDENCE); without support -> CONTRADICTED.
7. SEMANTIC status: steps 2-6 decide support from NLI + numbers only, never from extraction
   quality (Part V §4: a low-quality page may still hold the evidence; a clean extraction does
   not prove support). A semantic score below ``min_claim_score`` abstains.
8. EXTRACTION QUALITY is always recorded (OCR confidence, warnings, operand flags). With
   ``verification.quality_aware`` (default true) it is then applied and the action is recorded:
   ``abstention`` when every supporting value is an OCR-uncertain/suspect cell or OCR text below
   ``min_ocr_confidence``; otherwise ``score_reduction`` + ``qualification`` when the support has
   extraction warnings, and ``abstention`` if that score falls below ``min_claim_score``. All
   these rules and values are initial and UNCALIBRATED. With ``quality_aware: false`` quality
   never changes a status or score (Phase 8 compares both settings).

Answer status: VERIFIED (all material claims SUPPORTED, every citation valid, no unresolved
conflict, answer score >= ``abstain_below_score``) > PARTIALLY_SUPPORTED (at least one SUPPORTED
claim) > INSUFFICIENT_EVIDENCE (abstained, with a reason).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from trustqa.config import TrustQAConfig, load_config
from trustqa.exceptions import StaleEvidenceError, VerificationError
from trustqa.generation.answer_generator import GeneratedAnswer
from trustqa.ids import make_query_id
from trustqa.ingestion.warnings import make_warning
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import (
    AnswerStatus,
    CitationRecord,
    ClaimRecord,
    ClaimStatus,
    ConflictRecord,
    EvidenceRecord,
    ExtractionWarning,
    FinalAnswer,
    NLILabel,
    Severity,
    VerificationResult,
)
from trustqa.verification.citation_validator import CitationValidator, PageSource, SupportDecision, stored_pages
from trustqa.verification.confidence_calibrator import ClaimFeatures, HeuristicScorer
from trustqa.verification.contradiction_detector import ContradictionDetector, _context, explain_difference
from trustqa.verification.nli_verifier import NLIJob, NLIModel, NLIRun, NLIVerifier, get_nli_model
from trustqa.verification.numerical_validator import NumericalValidator, content_words
from trustqa.chunking.segmentation import sentence_spans

log = get_logger("verification.answer_verifier")

PHASE5_NUMBER_FLAGS = {"NUMBER_NOT_VERBATIM", "UNIT_NOT_VERBATIM"}
NLI_PAIR_TRUNCATED = "NLI_PAIR_TRUNCATED"
CLAIM_QUALIFIED = "CLAIM_QUALIFIED_BY_EXTRACTION_QUALITY"
STALE_EVIDENCE = "STALE_EVIDENCE"


_NUM = re.compile(r"\d+(?:[.,]\d+)?")


_HYPHEN = re.compile(r"\b([A-Za-z]{2,})-\s?([a-z]{2,})\b")


def dehyphenate(text: str, claim: str) -> str:
    """Undo PDF line-break hyphenation ("mask-ing", "impor-tant") where the joined word is the claim's or the
    text's own spelling elsewhere; real compounds ("multi-head", "self-attention") are left alone."""
    known = set(re.findall(r"[a-z]+", (claim + " " + text).lower()))
    keep = (claim or "").lower()

    def join(m: re.Match) -> str:
        whole = m.group(1) + m.group(2)
        if whole.lower() in known and f"{m.group(1)}-{m.group(2)}".lower() not in keep:
            return whole
        return m.group(0)

    return _HYPHEN.sub(join, text or "")


def narrow_quote(window: str, claim: str) -> str:
    """For display: the shortest run of consecutive sentences in ``window`` that holds every number of the claim
    and at least 60% of the claim words the window holds (the window itself when no shorter run does). The NLI
    decision is made on the whole window; this only keeps the highlight to the sentence the answer comes from."""
    units = _units(window)
    if len(units) <= 1:
        return window
    words, nums = content_words(claim), set(_NUM.findall(claim))
    need_w = max(1, -(-3 * len(words & content_words(window)) // 5))      # 60% of the window's claim words
    need_n = nums & set(_NUM.findall(window))
    for size in range(1, len(units)):
        cands = [" ".join(units[i:i + size]) for i in range(len(units) - size + 1)]
        ok = [w for w in cands if need_n <= set(_NUM.findall(w)) and len(words & content_words(w)) >= need_w]
        if ok:
            return max(ok, key=lambda w: (len(words & content_words(w)), -len(w)))
    return window


def _units(text: str) -> list[str]:
    """Sentences of a chunk; blank lines (headings, captions) and Markdown table rows always end a unit."""
    out: list[str] = []
    for block in re.split(r"\n\s*\n|\n(?=\|)", text or ""):          # table rows are units of their own
        block = " ".join(block.split())
        out += [block[s:e].strip() for s, e in (sentence_spans(block) or [(0, len(block))]) if block[s:e].strip()]
    return out


def premise_windows(text: str, claim: str, k: int, max_chars: int = 900) -> list[str]:
    """Short premises for NLI: the ``k`` windows of one to three consecutive sentences that share the most
    content words and numbers with the claim. A cited chunk is ~400 tokens of mixed content; small NLI models
    lose a one-sentence fact inside it (it reads as neutral), but judge the sentence that states it reliably.
    Windows can only ADD entailment: contradiction is still decided on the whole chunk."""
    if k <= 0:
        return []
    units = _units(text)
    if len(units) <= 1:
        return []
    words = content_words(claim)
    nums = set(_NUM.findall(claim))
    if not words and not nums:
        return []
    scored: dict[str, float] = {}
    for size in (1, 2, 3):
        for i in range(len(units) - size + 1):
            w = " ".join(units[i:i + size])
            if len(w) > max_chars:
                continue
            hit = len(words & content_words(w)) + 2 * len(nums & set(_NUM.findall(w)))
            if hit:
                # prefer the shortest window with the most overlap
                scored[w] = max(scored.get(w, 0.0), hit - 0.1 * (size - 1))
    full = " ".join(units)
    ranked = sorted((w for w in scored if w != full), key=lambda w: (-scored[w], len(w)))
    return ranked[:k]


class ClaimReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_id: str
    status: ClaimStatus = Field(description="final status after the quality policy")
    semantic_status: ClaimStatus = Field(description="support from NLI + numbers only, before extraction quality")
    quality_aware: bool
    quality_actions: list[str] = Field(default_factory=list,
                                       description="none | qualification | score_reduction | abstention")
    quality_reasons: list[str] = Field(default_factory=list)
    quality: dict[str, Any] = Field(default_factory=dict, description="recorded extraction-quality signals")
    semantic_score: float = Field(description="UNCALIBRATED support score without quality factors")
    score: float = Field(description="UNCALIBRATED heuristic score in [0, 1]; not a probability")
    score_factors: dict[str, float] = Field(default_factory=dict)
    nli_cpu_seconds: float = 0.0
    truncated_pairs: int = 0


class VerificationReport(BaseModel):
    """Phase 6 output: the contract ``FinalAnswer`` plus the uncalibrated scores and run details."""

    model_config = ConfigDict(extra="forbid")
    final_answer: FinalAnswer
    claims: list[ClaimReport] = Field(default_factory=list)
    answer_score: float = Field(description="UNCALIBRATED: minimum material-claim score; not a probability")
    score_method: str
    thresholds: dict[str, Any] = Field(description="initial, uncalibrated values used for this run")
    nli: dict[str, Any] = Field(default_factory=dict)
    timings_s: dict[str, float] = Field(default_factory=dict)


def _warn(code: str, message: str, severity: Severity = Severity.WARNING, **details) -> ExtractionWarning:
    return make_warning(code, message, severity, component="verification", **details)


def _ev_warnings(ev: EvidenceRecord) -> list[ExtractionWarning]:
    seen, out = set(), []
    for p in ev.provenance:
        for w in p.extraction_warnings:
            k = (w.code, w.page_num or p.page_num, w.message)
            if k not in seen:
                seen.add(k)
                out.append(w)
    return out


def _min_ocr(evs: Iterable[EvidenceRecord]) -> Optional[float]:
    confs = [p.ocr_confidence for e in evs for p in e.provenance
             if p.extraction_method.is_ocr and p.ocr_confidence is not None]
    return min(confs) if confs else None


class AnswerVerifier:
    def __init__(self, config: Optional[TrustQAConfig] = None, nli: Optional[NLIModel] = None, *,
                 pages: Optional[PageSource] = None, release_models: Optional[Callable[[], None]] = None) -> None:
        self.cfg = config or load_config()
        self.vcfg = self.cfg.verification
        self._nli_model = nli
        self.pages = pages if pages is not None else stored_pages(self.cfg.paths.extracted_dir)
        self.release_models = release_models
        self.numbers = NumericalValidator(self.vcfg)
        self.contradictions = ContradictionDetector(self.vcfg, self.numbers)
        self.scorer = HeuristicScorer()

    @property
    def nli_model(self) -> NLIModel:
        if self._nli_model is None:
            self._nli_model = get_nli_model(self.cfg)
        return self._nli_model

    # ------------------------------------------------------------------ NLI jobs
    def _jobs(self, claims: Sequence[ClaimRecord], evidence: Sequence[EvidenceRecord]) -> list[NLIJob]:
        jobs: list[NLIJob] = []
        by_id = {e.evidence_id: e for e in evidence}
        for c in claims:
            targets = evidence if self.vcfg.check_uncited_evidence else [by_id[i] for i in c.cited_evidence_ids
                                                                           if i in by_id]
            for e in targets:
                text = e.content.text_representation
                if self.vcfg.sentence_windows:
                    text = dehyphenate(text, c.text)
                jobs.append(NLIJob(c.claim_id, c.text, [e.evidence_id], text))
                # windows only add support, and support is looked for in what the answer cites
                k = self.vcfg.sentence_windows if e.evidence_id in c.cited_evidence_ids else 0
                for w in premise_windows(text, c.text, k):
                    jobs.append(NLIJob(c.claim_id, c.text, [e.evidence_id], w, "window"))
        return jobs

    def _concat_jobs(self, claims, evidence, run: NLIRun) -> list[NLIJob]:
        if not self.vcfg.concatenate_premises:
            return []
        by_id = {e.evidence_id: e for e in evidence}
        jobs = []
        for c in claims:
            cited = [i for i in c.cited_evidence_ids if i in by_id]
            if not 2 <= len(cited) <= self.vcfg.max_concatenated_premises:
                continue
            single = [o for o in run.for_claim(c.claim_id) if o.job.evidence_ids[0] in cited]
            if any(o.p(NLILabel.ENTAILMENT) >= self.vcfg.entailment_threshold and not o.truncated for o in single):
                continue
            premise = "\n\n".join(by_id[i].content.text_representation for i in cited)
            jobs.append(NLIJob(c.claim_id, c.text, cited, premise, "concatenated"))
        return jobs

    # ------------------------------------------------------------------ main
    def verify(self, generated: GeneratedAnswer, evidence: Sequence[EvidenceRecord],
               stale: Optional[dict[str, str]] = None) -> VerificationReport:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        evidence = list(evidence)
        stale = dict(stale or {})
        by_id = {e.evidence_id: e for e in evidence}
        if generated.query_id and any(e.query_id != generated.query_id for e in evidence):
            raise VerificationError("evidence belongs to another query than the generated answer")
        claims = list(generated.claims)
        warnings: list[ExtractionWarning] = list(generated.warnings)
        if stale:
            warnings.append(_warn(STALE_EVIDENCE, f"{len(stale)} evidence item(s) are stale; their citations are "
                                  "invalid", Severity.ERROR, stale=stale))

        if self.release_models is not None and self.vcfg.unload_retrieval_models:
            self.release_models()          # D-05: free embedder + reranker before the NLI model loads

        run = NLIRun()
        if claims and evidence:
            t = time.perf_counter()
            verifier = NLIVerifier(self.nli_model)
            run = verifier.run(self._jobs(claims, evidence))
            extra = verifier.run(self._concat_jobs(claims, evidence, run))
            run.outcomes += extra.outcomes
            run.cpu_seconds += extra.cpu_seconds
            for k, v in extra.cpu_seconds_by_claim.items():
                run.cpu_seconds_by_claim[k] = run.cpu_seconds_by_claim.get(k, 0.0) + v
            timings["nli"] = round(time.perf_counter() - t, 3)
        operands = self.numbers.operands(evidence)
        flags_by_claim: dict[str, list[ExtractionWarning]] = {}
        for w in generated.warnings:
            cid = w.details.get("claim_id")
            if w.code in PHASE5_NUMBER_FLAGS and cid:
                flags_by_claim.setdefault(cid, []).append(w)
        answer_flags = [w for w in generated.warnings if w.code in PHASE5_NUMBER_FLAGS
                        and w.details.get("location") == "answer"]

        validator = CitationValidator(self.pages)
        verifications: list[VerificationResult] = []
        citations: list[CitationRecord] = []
        conflicts: list[ConflictRecord] = [c for c in generated.conflicts if set(c.evidence_ids) <= set(by_id)]
        reports: list[ClaimReport] = []
        t = time.perf_counter()
        for c in claims:
            ver, cits, new_conflicts, rep, cw = self._verify_claim(
                c, evidence, by_id, run, operands, flags_by_claim.get(c.claim_id, []), stale, validator,
                generated.answer_id, len(conflicts))
            verifications.append(ver)
            citations += cits
            conflicts += new_conflicts
            reports.append(rep)
            warnings += cw
        timings["claims"] = round(time.perf_counter() - t, 3)
        if answer_flags:
            warnings.append(_warn("ANSWER_TEXT_FLAGGED", f"the answer text has {len(answer_flags)} number/unit "
                                  "flag(s) from Phase 5; claims are verified individually, the answer text is shown "
                                  "as generated", Severity.INFO))

        status, reason, ascore = self._aggregate(claims, verifications, citations, conflicts, reports)
        if self.vcfg.unload_nli_after and hasattr(self._nli_model, "unload"):
            self._nli_model.unload()  # type: ignore[union-attr]
        timings["verification_total"] = round(time.perf_counter() - t0, 3)
        stage = dict(generated.timings_s)
        stage.update({f"verify_{k}" if not k.startswith("verif") else k: v for k, v in timings.items()})
        query_id = generated.query_id or (evidence[0].query_id if evidence else make_query_id())
        final = FinalAnswer(
            answer_id=generated.answer_id, query_id=query_id, question=generated.question,
            answer_text=generated.answer_text,
            overall_status=status, abstained=status is AnswerStatus.INSUFFICIENT_EVIDENCE,
            abstention_reason=reason if status is AnswerStatus.INSUFFICIENT_EVIDENCE else None,
            claims=claims, verifications=verifications, citations=citations, evidence=evidence,
            conflicts=conflicts, warnings=warnings, generation=generated.generation,
            confidence=self.scorer.calibrated_confidence(ascore), calibration_method=None,
            index_build_id=generated.index_build_id, stage_timings_s=stage)
        nli_info = {"model_id": run.model_id, "revision": run.revision, "id2label": run.id2label,
                    "max_length": run.max_length, "pairs": len(run.outcomes),
                    "truncated_pairs": sum(o.truncated for o in run.outcomes),
                    "cpu_seconds": round(run.cpu_seconds, 3), "wall_seconds": round(run.wall_seconds, 3),
                    "cpu_seconds_per_claim": round(run.cpu_seconds / len(claims), 3) if claims else 0.0}
        thresholds = {k: getattr(self.vcfg, k) for k in ("quality_aware", "entailment_threshold",
                                                          "contradiction_threshold",
                                                          "min_ocr_confidence", "min_claim_score",
                                                          "abstain_below_score", "numeric_rel_tolerance",
                                                          "numeric_abs_tolerance")}
        thresholds["note"] = "initial values, UNCALIBRATED (Phase 8)"
        log.info("verified %s: %s (%d claims, uncalibrated answer score %.3f)", generated.answer_id, status.value,
                 len(claims), ascore)
        return VerificationReport(final_answer=final, claims=reports, answer_score=ascore,
                                  score_method=self.scorer.method, thresholds=thresholds, nli=nli_info,
                                  timings_s=timings)

    def _quote(self, c: ClaimRecord, ev: Optional[EvidenceRecord], outcomes) -> Optional[str]:
        """The passage of ``ev`` the source viewer should show for claim ``c``: the sentence window with the
        highest entailment when one entails the claim, else the window that shares the most words and numbers
        with the claim."""
        if ev is None:
            return None
        thr = self.vcfg.entailment_threshold
        wins = [o for o in outcomes if o.job.strategy == "window" and o.job.evidence_ids == [ev.evidence_id]
                and o.p(NLILabel.ENTAILMENT) >= thr]
        if wins:
            # the shortest window that entails, narrowed to the sentence(s) the answer comes from
            best = min(wins, key=lambda o: (len(o.job.premise), -o.p(NLILabel.ENTAILMENT))).job.premise
            return narrow_quote(best, c.text)
        text = dehyphenate(ev.content.text_representation, c.text)
        best = premise_windows(text, c.text, 1)
        return narrow_quote(best[0], c.text) if best else None

    @staticmethod
    def _number_contradiction(outcomes, eid: str, raw: str) -> Optional[float]:
        """Highest P(contradiction) among the non-truncated single/window premises of ``eid`` that contain the
        value ``raw``; None when no such premise was scored."""
        ps = [o.p(NLILabel.CONTRADICTION) for o in outcomes
              if o.job.strategy in ("single", "window") and o.job.evidence_ids == [eid] and not o.truncated
              and raw in " ".join(o.job.premise.split())]
        return max(ps) if ps else None

    # ------------------------------------------------------------------ one claim
    def _verify_claim(self, c: ClaimRecord, evidence, by_id, run: NLIRun, operands, flags, stale, validator,
                      answer_id: str, conflict_start: int):
        thr_e = self.vcfg.entailment_threshold
        trace: list[str] = []
        cw: list[ExtractionWarning] = []
        cited = [by_id[i] for i in c.cited_evidence_ids if i in by_id]
        outcomes = run.for_claim(c.claim_id)
        for o in outcomes:
            trace.append(f"NLI {o.job.strategy} {','.join(o.job.evidence_ids)}: "
                         + ", ".join(f"{k.value}={v:.3f}" for k, v in o.result.scores.items())
                         + (f" [TRUNCATED: {o.pair_tokens} > {o.limit} tokens, cannot support]" if o.truncated else ""))
        truncated = [o for o in outcomes if o.truncated]
        if truncated:
            cw.append(_warn(NLI_PAIR_TRUNCATED, f"claim {c.claim_id}: {len(truncated)} NLI pair(s) exceed the model "
                            "limit; they were never used as support", claim_id=c.claim_id,
                            pairs=[{"evidence_ids": o.job.evidence_ids, "tokens": o.pair_tokens, "limit": o.limit}
                                   for o in truncated]))
        entail: dict[str, float] = {}
        for o in outcomes:
            if o.truncated or o.p(NLILabel.ENTAILMENT) < thr_e:
                continue
            for eid in o.job.evidence_ids:
                entail[eid] = max(entail.get(eid, 0.0), o.p(NLILabel.ENTAILMENT))
        cited_ids = {e.evidence_id for e in cited}
        single_contra = {o.job.evidence_ids[0]: o.p(NLILabel.CONTRADICTION) for o in outcomes
                         if o.job.strategy == "single"}

        num = self.numbers.check_claim(c, cited, operands)
        trace += [f"numbers: {t}" for t in num.trace]

        # ---- 1. SEMANTIC SUPPORT (NLI + numbers), decided independently of extraction quality ----
        supporting: dict[str, str] = {}
        status: ClaimStatus
        unit_unverified = any(ch.units_consistent is None and ch.claimed_unit for ch in num.checks if ch.matches)
        explained_mismatch: list[str] = []
        if num.is_numerical:
            if num.failed:
                status = ClaimStatus.CONTRADICTED
                # spec §8: definitions / scope / population / version before declaring a contradiction
                for out in num.outcomes:
                    if out.status == "mismatch" and out.operands:
                        op = out.operands[0]
                        explained_mismatch += explain_difference(
                            c.text, _context(by_id[op.operand.evidence_id], c.text, op),
                            kinds=("definition", "scope", "population", "version"))
                if explained_mismatch:
                    status = ClaimStatus.INSUFFICIENT_EVIDENCE
                    trace.append("value differs from the cited evidence, but the sources differ in a detectable "
                                 f"way, so this is not declared a contradiction: {'; '.join(explained_mismatch)}")
            elif num.all_matched:
                for out in num.outcomes:
                    for op in out.operands:
                        eid = op.operand.evidence_id
                        is_table = op.row_label is not None or op.col_label is not None
                        if is_table:
                            supporting[eid] = f"value {op.operand.raw_text!r} proven from structured table data"
                        elif eid in entail:
                            # text: the number must match AND the (non-truncated) premise must entail the claim
                            supporting[eid] = (f"value {op.operand.raw_text!r} in the evidence text and NLI "
                                               f"P(entailment)={entail[eid]:.3f}")
                        elif self.vcfg.numeric_text_support == "not_contradicted" and eid in cited_ids \
                                and (worst := self._number_contradiction(outcomes, eid, op.operand.raw_text)) \
                                is not None and worst < self.vcfg.contradiction_threshold:
                            # the cited sentence states the claimed value for the same quantity (bound by the
                            # numerical validator) and no premise stating it contradicts the claim
                            supporting[eid] = (f"value {op.operand.raw_text!r} stated in the cited text for the same "
                                               f"quantity; no premise containing it contradicts the claim "
                                               f"(max P(contradiction)={worst:.3f})")
                        else:
                            trace.append(f"{eid}: value {op.operand.raw_text!r} matches, but the text does not "
                                         "entail the claim (or the pair was truncated): not support")
                status = ClaimStatus.SUPPORTED if supporting else ClaimStatus.INSUFFICIENT_EVIDENCE
            else:
                status = ClaimStatus.INSUFFICIENT_EVIDENCE
                bad = [f"{o.quantity.text!r}: {o.status}" for o in num.outcomes if o.status != "matched"]
                trace.append("numbers not all verified: " + "; ".join(bad))
        else:
            for eid, p in entail.items():
                supporting[eid] = f"NLI P(entailment)={p:.3f}"
            status = ClaimStatus.SUPPORTED if supporting else ClaimStatus.INSUFFICIENT_EVIDENCE
            if not supporting:
                trace.append(f"no non-truncated premise reaches P(entailment) >= {thr_e} (uncalibrated)")

        if flags:
            tokens = [w.details.get("token") or w.details.get("unit") for w in flags]
            if status is ClaimStatus.SUPPORTED:
                proofs = [n for ch in num.checks if ch.matches for n in ch.notes]
                trace.append(f"Phase 5 flags {sorted(set(w.code for w in flags))} on {tokens} resolved by "
                             f"deterministic proof: {proofs}")
            elif status is not ClaimStatus.CONTRADICTED:
                trace.append(f"Phase 5 flags on {tokens} not resolved: claim cannot be SUPPORTED")

        cd = self.contradictions.detect(c, evidence if self.vcfg.check_uncited_evidence else cited, outcomes,
                                        operands, supporting, answer_id, conflict_start)
        trace += cd.trace
        new_conflicts = cd.resolved + cd.unresolved
        contradicting = dict(cd.contradicting)
        if status is ClaimStatus.CONTRADICTED:
            for out in num.outcomes:
                if out.check is not None and out.check.matches is False:
                    for op in out.operands:
                        contradicting.setdefault(op.operand.evidence_id, "; ".join(out.proof))
        if status is ClaimStatus.SUPPORTED and cd.unresolved:
            status = ClaimStatus.INSUFFICIENT_EVIDENCE
            trace.append("supporting AND contradicting evidence: unresolved conflict, not SUPPORTED")
        elif status is ClaimStatus.INSUFFICIENT_EVIDENCE and contradicting and not supporting \
                and not explained_mismatch:
            status = ClaimStatus.CONTRADICTED
            trace.append("contradicted by: " + "; ".join(f"{k}: {v}" for k, v in contradicting.items()))

        # semantic score: support strength only (no extraction-quality factor)
        feats = ClaimFeatures(
            supported=status is ClaimStatus.SUPPORTED,
            best_entailment=max((entail[e] for e in supporting if e in entail), default=None),
            numeric_proven=num.is_numerical and num.all_matched,
            unit_unverified=unit_unverified,
            phase5_flag_resolved=bool(flags) and status is ClaimStatus.SUPPORTED, conflict=bool(cd.unresolved))
        semantic_score = self.scorer.claim_score(feats)
        if status is ClaimStatus.SUPPORTED and semantic_score < self.vcfg.min_claim_score:
            status = ClaimStatus.INSUFFICIENT_EVIDENCE
            trace.append(f"semantic score {semantic_score:.3f} below verification.min_claim_score="
                         f"{self.vcfg.min_claim_score} (uncalibrated)")
        semantic_status = status
        trace.append(f"SEMANTIC SUPPORT: {semantic_status.value} (uncalibrated semantic score {semantic_score:.3f}; "
                     "decided without extraction quality)")

        # ---- 2. EXTRACTION QUALITY: always recorded; applied only when verification.quality_aware ----
        used = [by_id[e] for e in supporting] or cited
        q_warn = [w for e in used for w in _ev_warnings(e)]
        ocr = _min_ocr(by_id[e] for e in supporting) if supporting else _min_ocr(cited)
        num_flags = [f for o in num.outcomes for f in o.quality_flags]
        quality = {"ocr_confidence_min": ocr, "warning_codes": sorted({w.code for w in q_warn}),
                   "numeric_operand_flags": num_flags}
        trace.append(f"EXTRACTION QUALITY (recorded): {quality}")
        actions: list[str] = []
        reasons: list[str] = []
        q_feats = ClaimFeatures(supported=status is ClaimStatus.SUPPORTED, best_entailment=feats.best_entailment,
                                numeric_proven=feats.numeric_proven, ocr_confidence=ocr,
                                quality_warning_codes=[w.code for w in q_warn], unit_unverified=unit_unverified,
                                phase5_flag_resolved=feats.phase5_flag_resolved, conflict=feats.conflict)
        quality_score = self.scorer.claim_score(q_feats)
        score = semantic_score
        if not self.vcfg.quality_aware:
            trace.append("QUALITY POLICY: none (verification.quality_aware=false: quality recorded, never changes "
                         "a status or score)")
        elif status is ClaimStatus.SUPPORTED:
            flagged_ids = {f.split(":", 1)[0] for f in num_flags}
            if num.is_numerical and supporting and set(supporting) <= flagged_ids:
                actions.append("abstention")
                reasons.append("every supporting value comes from an OCR-uncertain/suspect cell or OCR text below "
                               f"verification.min_ocr_confidence={self.vcfg.min_ocr_confidence} (initial, "
                               "uncalibrated rule)")
            else:
                if q_warn or (ocr is not None and ocr < 0.90):
                    actions.append("score_reduction")
                    reasons.append(f"extraction-quality factors {dict((k, v) for k, v in q_feats.factors.items() if k in ('ocr', 'quality_warnings'))}"
                                   " applied to the uncalibrated score")
                    score = quality_score
                    actions.append("qualification")
                    reasons.append("supported, but the supporting evidence has extraction-quality warnings: "
                                   + (", ".join(quality["warning_codes"]) or f"OCR confidence {ocr}"))
                if score < self.vcfg.min_claim_score:
                    actions.append("abstention")
                    reasons.append(f"quality-adjusted score {score:.3f} below verification.min_claim_score="
                                   f"{self.vcfg.min_claim_score} (uncalibrated)")
            if "abstention" in actions:
                status = ClaimStatus.INSUFFICIENT_EVIDENCE
            if "qualification" in actions and status is ClaimStatus.SUPPORTED:
                cw.append(_warn(CLAIM_QUALIFIED, f"claim {c.claim_id} is supported, but by evidence with extraction-"
                                "quality warnings", Severity.INFO, claim_id=c.claim_id,
                                codes=quality["warning_codes"], ocr_confidence_min=ocr))
            trace.append(f"QUALITY POLICY (quality_aware): {', '.join(actions) or 'none'}"
                         + (f": {'; '.join(reasons)}" if reasons else ""))
        else:
            trace.append("QUALITY POLICY (quality_aware): none (claim not semantically supported)")
        trace.append(f"FINAL: {status.value} (uncalibrated score {score:.3f})")
        if status is ClaimStatus.SUPPORTED and not (set(supporting) & cited_ids):
            trace.append("supported only by evidence the generator did not cite")

        decisions = {}
        for eid in c.cited_evidence_ids:
            q = self._quote(c, by_id.get(eid), outcomes)
            if eid in supporting and semantic_status is ClaimStatus.SUPPORTED:
                decisions[eid] = SupportDecision(True, supporting[eid], q)
            elif eid in contradicting:
                decisions[eid] = SupportDecision(False, f"contradicts the claim: {contradicting[eid]}", q)
            elif eid in supporting:
                decisions[eid] = SupportDecision(True, supporting[eid], q)
            else:
                decisions[eid] = SupportDecision(False, "does not support the claim (no entailment above the "
                                                        "uncalibrated threshold and no numerical proof)", q)
        cits, cit_warn = validator.validate(c, by_id, decisions, stale)
        cw += cit_warn
        checks = [ch for ch in num.checks if status is not ClaimStatus.SUPPORTED or ch.matches is not False]
        ver = VerificationResult(
            claim_id=c.claim_id, status=status,
            supporting_evidence_ids=list(supporting) if status is not ClaimStatus.CONTRADICTED else [],
            contradicting_evidence_ids=list(contradicting) if status is not ClaimStatus.SUPPORTED else [],
            nli_results=[o.result for o in outcomes], numerical_checks=checks,
            citation_ids=[x.citation_id for x in cits], quality_warnings=q_warn, decision_trace=trace)
        rep = ClaimReport(claim_id=c.claim_id, status=status, semantic_status=semantic_status,
                          quality_aware=self.vcfg.quality_aware, quality_actions=actions, quality_reasons=reasons,
                          quality=quality, score=round(score, 4), semantic_score=round(semantic_score, 4),
                          score_factors=dict(q_feats.factors) if self.vcfg.quality_aware else dict(feats.factors),
                          nli_cpu_seconds=round(run.cpu_seconds_by_claim.get(c.claim_id, 0.0), 3),
                          truncated_pairs=len(truncated))
        return ver, cits, new_conflicts, rep, cw

    # ------------------------------------------------------------------ aggregation
    def _aggregate(self, claims, verifications, citations, conflicts, reports
                   ) -> tuple[AnswerStatus, str, float]:
        if not claims:
            return AnswerStatus.INSUFFICIENT_EVIDENCE, "the generator produced no claims (no answer in the evidence)", 0.0
        by_claim = {v.claim_id: v for v in verifications}
        scores = {r.claim_id: r.score for r in reports}
        material = [c for c in claims if c.is_material]
        ascore = self.scorer.answer_score([scores[c.claim_id] for c in material])
        supported = [c for c in claims if by_claim[c.claim_id].status is ClaimStatus.SUPPORTED]
        all_material = bool(material) and all(by_claim[c.claim_id].status is ClaimStatus.SUPPORTED for c in material)
        cit_ok = bool(citations) and all(x.validation is not None and x.validation.is_valid for x in citations)
        unresolved = [c for c in conflicts if not c.is_resolved]
        if all_material and cit_ok and not unresolved and ascore >= self.vcfg.abstain_below_score:
            return AnswerStatus.VERIFIED, "", ascore
        if supported:
            return AnswerStatus.PARTIALLY_SUPPORTED, "", ascore
        contradicted = [c.claim_id for c in claims if by_claim[c.claim_id].status is ClaimStatus.CONTRADICTED]
        reason = ("no claim is supported by the evidence"
                  + (f"; contradicted: {contradicted}" if contradicted else "")
                  + (f"; {len(unresolved)} unresolved conflict(s)" if unresolved else ""))
        return AnswerStatus.INSUFFICIENT_EVIDENCE, reason, ascore


# --------------------------------------------------------------------------- spec §10 functions
def _stale_map(retriever, evidence) -> dict[str, str]:
    if retriever is None or not evidence:
        return {}
    try:
        retriever.assert_evidence_current(evidence)
    except StaleEvidenceError as e:
        return {s["evidence_id"]: s["reason"] for s in e.details.get("stale", [])}
    return {}


def _release(retriever) -> Optional[Callable[[], None]]:
    if retriever is None:
        return None

    def release() -> None:
        mgr = getattr(retriever, "manager", None)
        for name in ("_embedder", "_reranker"):
            m = getattr(mgr, name, None) if mgr is not None else None
            if m is not None and getattr(m, "is_loaded", False):
                m.unload()
                log.info("unloaded %s before verification (D-05)", getattr(m, "model_id", name))
    return release


def verify_answer_report(generated: GeneratedAnswer, evidence: Sequence[EvidenceRecord],
                         config: Optional[TrustQAConfig] = None, *, retriever=None, nli: Optional[NLIModel] = None,
                         pages: Optional[PageSource] = None) -> VerificationReport:
    cfg = config or (retriever.cfg if retriever is not None else load_config())
    verifier = AnswerVerifier(cfg, nli, pages=pages, release_models=_release(retriever))
    return verifier.verify(generated, evidence, stale=_stale_map(retriever, evidence))


def verify_answer(generated: GeneratedAnswer, evidence: Sequence[EvidenceRecord],
                  config: Optional[TrustQAConfig] = None, *, retriever=None, nli: Optional[NLIModel] = None,
                  pages: Optional[PageSource] = None) -> FinalAnswer:
    """Spec §10: independent verification of a generated answer against its evidence -> FinalAnswer."""
    return verify_answer_report(generated, evidence, config, retriever=retriever, nli=nli, pages=pages).final_answer


def ask_trustqa_report(question: str, config: Optional[TrustQAConfig] = None, *, retriever=None, client=None,
                       nli: Optional[NLIModel] = None, pages: Optional[PageSource] = None) -> VerificationReport:
    """retrieve -> generate -> verify, returning the full report. Library function only (no API/UI)."""
    from trustqa.generation.answer_generator import generate_answer
    from trustqa.retrieval.retriever import Retriever

    cfg = config or (retriever.cfg if retriever is not None else load_config())
    retriever = retriever or Retriever(cfg)
    t = time.perf_counter()
    evidence = retriever.retrieve(question)
    t_retrieve = time.perf_counter() - t
    generated = generate_answer(question, evidence, cfg, client=client, retriever=retriever)
    report = verify_answer_report(generated, evidence, cfg, retriever=retriever, nli=nli, pages=pages)
    report.final_answer.stage_timings_s["retrieval"] = round(t_retrieve, 3)
    return report


def ask_trustqa(question: str, config: Optional[TrustQAConfig] = None, *, retriever=None, client=None,
                nli: Optional[NLIModel] = None, pages: Optional[PageSource] = None) -> FinalAnswer:
    """Spec §10: question -> FinalAnswer (retrieve, generate with the D-01 LLM, verify independently)."""
    return ask_trustqa_report(question, config, retriever=retriever, client=client, nli=nli,
                              pages=pages).final_answer
