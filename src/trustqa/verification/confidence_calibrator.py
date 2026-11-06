"""Confidence scores for claims and answers: UNCALIBRATED in V1 until Phase 8.

``HeuristicScorer`` (method ``uncalibrated-heuristic-v1``) turns the verifier's observable
features into a score in [0, 1]. **The score is not a probability.** Its formula is fixed and
documented so Phase 8 can calibrate it (e.g. isotonic regression on the benchmark). Until then:

* ``FinalAnswer.confidence`` stays ``None`` (the schema refuses a confidence without a
  calibration method, and an uncalibrated heuristic is not one);
* the scores are reported in ``VerificationReport`` and in the decision trace, labelled
  ``uncalibrated``;
* they are used only for the configurable abstention thresholds
  (``verification.min_claim_score``, ``verification.abstain_below_score``), whose values are
  likewise initial and uncalibrated.

Claim score (support strength x quality factors):

* base: the best entailment probability of a non-truncated supporting premise; a claim whose
  numbers are proven from structured table data with no NLI support gets base 0.90; with both,
  the larger of the two;
* x OCR factor ``min(1, min_ocr_confidence / 0.90)`` when the support is OCR text;
* x ``0.95 ** n`` for each distinct extraction warning on the supporting evidence (floor 0.80);
* x 0.85 when a claimed unit could not be verified from the evidence;
* x 0.95 when Phase 5 flagged the claim (``NUMBER_/UNIT_NOT_VERBATIM``) and the proof resolved it;
* x 0.50 when contradicting evidence also exists (unresolved conflict).

Unsupported claims score 0. Answer score: the minimum over material claims (0 without claims).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

METHOD = "uncalibrated-heuristic-v1"


@dataclass
class ClaimFeatures:
    supported: bool
    best_entailment: Optional[float] = None
    numeric_proven: bool = False
    ocr_confidence: Optional[float] = None       # minimum over the supporting OCR evidence
    quality_warning_codes: Sequence[str] = ()
    unit_unverified: bool = False
    phase5_flag_resolved: bool = False
    conflict: bool = False
    factors: dict[str, float] = field(default_factory=dict)


class HeuristicScorer:
    method = METHOD
    calibrated = False

    def claim_score(self, f: ClaimFeatures) -> float:
        f.factors.clear()
        if not f.supported:
            return 0.0
        base = max([x for x in (f.best_entailment, 0.90 if f.numeric_proven else None) if x is not None], default=0.0)
        f.factors["base"] = round(base, 4)
        score = base
        if f.ocr_confidence is not None:
            k = min(1.0, f.ocr_confidence / 0.90)
            f.factors["ocr"] = round(k, 4)
            score *= k
        n = len(set(f.quality_warning_codes))
        if n:
            k = max(0.80, 0.95 ** n)
            f.factors["quality_warnings"] = round(k, 4)
            score *= k
        if f.unit_unverified:
            f.factors["unit_unverified"] = 0.85
            score *= 0.85
        if f.phase5_flag_resolved:
            f.factors["phase5_flag_resolved"] = 0.95
            score *= 0.95
        if f.conflict:
            f.factors["conflict"] = 0.50
            score *= 0.50
        return max(0.0, min(1.0, score))

    @staticmethod
    def answer_score(material_scores: Sequence[float]) -> float:
        return min(material_scores) if material_scores else 0.0

    def calibrated_confidence(self, score: float) -> Optional[float]:
        """A probability for ``FinalAnswer.confidence``: None until Phase 8 fits a calibrator."""
        return None
