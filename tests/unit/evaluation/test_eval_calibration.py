"""ECE, Brier, PAV isotonic, Platt and cross-validated calibration on hand-computed cases."""

from __future__ import annotations

import numpy as np
import pytest

from trustqa.evaluation.calibration import Isotonic, Platt, brier, cross_validated_calibration, ece, reliability_bins


def test_brier_hand_computed():
    # ((.9-1)^2 + (.2-0)^2 + (.6-0)^2 + (1-1)^2) / 4 = (.01 + .04 + .36 + 0) / 4 = .1025
    assert brier([0.9, 0.2, 0.6, 1.0], [1, 0, 0, 1]) == pytest.approx(0.1025)


def test_ece_hand_computed_with_two_bins():
    # bin [0,.5): scores .1,.3 (mean .2), labels 0,1 (acc .5) -> |.5-.2| = .3, weight 2/4
    # bin [.5,1]: scores .8,1.0 (mean .9), labels 1,1 (acc 1) -> |1-.9| = .1, weight 2/4
    assert ece([0.1, 0.3, 0.8, 1.0], [0, 1, 1, 1], n_bins=2) == pytest.approx(0.5 * 0.3 + 0.5 * 0.1)


def test_reliability_bins_put_1_in_the_last_bin():
    bins = reliability_bins([0.0, 1.0, 0.5], [0, 1, 1], n_bins=2)
    assert [b["count"] for b in bins] == [1, 2]


def test_perfectly_calibrated_ece_is_zero_and_inputs_checked():
    assert ece([1.0, 0.0], [1, 0]) == 0.0
    with pytest.raises(ValueError):
        ece([1.2], [1])
    with pytest.raises(ValueError):
        brier([0.5], [2])


def test_isotonic_pav_pools_violators():
    # y over sorted x: 1, 0, 1, 1 -> first two pooled to .5 -> fitted .5, .5, 1, 1
    m = Isotonic().fit([0.1, 0.2, 0.3, 0.4], [1, 0, 1, 1])
    assert list(m.y_) == [0.5, 1.0, 1.0]          # equal neighbours are not violators, so not pooled
    p = m.predict([0.1, 0.4, 0.0, 0.9])
    assert p[0] == pytest.approx(0.5) and p[1] == pytest.approx(1.0)
    assert np.all(np.diff(m.predict(np.linspace(0, 1, 11))) >= 0)          # monotone


def test_platt_is_monotone_and_fits_separable_trend():
    x = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    y = [0, 0, 1, 0, 1, 1]
    m = Platt().fit(x, y)
    p = m.predict([0.0, 0.5, 1.0])
    assert p[0] < p[1] < p[2] and np.all((p > 0) & (p < 1))


def test_cross_validated_calibration_reports_not_computable_when_too_small_or_one_class():
    assert cross_validated_calibration([0.5] * 4, [1, 0, 1, 0])["computable"] is False
    one = cross_validated_calibration([0.4] * 12, [1] * 12)
    assert one["computable"] is False and "all labels" in one["reason"]


def test_cross_validated_calibration_uses_out_of_fold_predictions():
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 1, 60)
    y = (rng.uniform(0, 1, 60) < s ** 2).astype(float)        # the raw score is over-confident
    r = cross_validated_calibration(s, y, method="isotonic", k=5)
    assert r["computable"] and "out-of-fold" in r["method"] and r["n"] == 60
    assert r["uncalibrated_ece"] == pytest.approx(ece(s, y))
    assert 0 <= r["ece"] <= 1 and 0 <= r["brier"] <= 1
    assert "not applied to FinalAnswer.confidence" in r["warning"]
    again = cross_validated_calibration(s, y, method="isotonic", k=5)
    assert again["ece"] == r["ece"]                             # deterministic folds


def test_document_grouped_folds_never_split_a_document_group():
    from trustqa.evaluation.calibration import group_folds

    groups = ["d1"] * 5 + ["d2"] * 3 + ["d3"] * 3 + ["d4"] * 2 + ["d5"] * 2 + [f"q{i}" for i in range(5)]
    folds = group_folds(groups, 5, 42)
    seen = {}
    for f, idx in enumerate(folds):
        for i in idx:
            assert seen.setdefault(groups[i], f) == f          # each group in exactly one fold
    assert sorted(i for f in folds for i in f) == list(range(len(groups)))


def test_grouped_cross_validation_is_labelled_and_needs_two_groups():
    rng = np.random.default_rng(1)
    s = rng.uniform(0, 1, 40)
    y = (rng.uniform(0, 1, 40) < s).astype(float)
    groups = [f"doc{i % 8}" for i in range(40)]
    r = cross_validated_calibration(s, y, groups=groups)
    assert r["computable"] and r["split"] == "document-grouped" and "document-grouped" in r["method"]
    one = cross_validated_calibration(s, y, groups=["same"] * 40)
    assert one["computable"] is False and "fewer than 2 document groups" in one["reason"]
