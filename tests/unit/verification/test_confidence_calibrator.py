"""The heuristic score is documented, deterministic and explicitly UNCALIBRATED."""

from __future__ import annotations

import pytest

from trustqa.verification.confidence_calibrator import METHOD, ClaimFeatures, HeuristicScorer


def test_formula_and_factors():
    s = HeuristicScorer()
    assert s.method == METHOD == "uncalibrated-heuristic-v1" and s.calibrated is False
    f = ClaimFeatures(supported=True, best_entailment=0.95)
    assert s.claim_score(f) == pytest.approx(0.95) and f.factors == {"base": 0.95}
    f = ClaimFeatures(supported=True, numeric_proven=True, ocr_confidence=0.72,
                      quality_warning_codes=["MISSING_UNIT", "NO_TABLE_HEADER", "MISSING_UNIT"],
                      unit_unverified=True, phase5_flag_resolved=True, conflict=True)
    assert s.claim_score(f) == pytest.approx(0.90 * 0.8 * 0.95 ** 2 * 0.85 * 0.95 * 0.5)
    assert set(f.factors) == {"base", "ocr", "quality_warnings", "unit_unverified", "phase5_flag_resolved", "conflict"}


def test_unsupported_scores_zero_and_answer_is_the_minimum():
    s = HeuristicScorer()
    assert s.claim_score(ClaimFeatures(supported=False, best_entailment=0.99)) == 0.0
    assert s.answer_score([0.9, 0.6, 0.8]) == 0.6 and s.answer_score([]) == 0.0


def test_no_calibrated_confidence_until_phase8():
    assert HeuristicScorer().calibrated_confidence(0.97) is None
