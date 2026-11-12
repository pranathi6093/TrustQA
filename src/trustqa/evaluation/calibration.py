"""Calibration metrics and an OPTIONAL cross-validated calibration fit (Phase 8, numpy only).

* ``ece`` (equal-width bins, default 10) and ``brier`` are reported for the score AS IS: the
  verifier's ``uncalibrated-heuristic-v1`` answer score is not a probability, and these numbers
  measure how far it is from being one.
* ``cross_validated_calibration`` fits isotonic regression (pool-adjacent-violators) or Platt
  scaling (1-D logistic regression, Newton steps, small L2) on k-1 folds and predicts the held-out
  fold. The reported ECE/Brier use ONLY out-of-fold predictions, so no question is scored by a
  calibrator that saw its label. With ``groups`` (spec §12.4: split by DOCUMENT to reduce leakage)
  every group lands in exactly one fold; the evaluation passes groups = connected components of
  questions that share a gold document. With ~50 questions this is a pilot estimate, labelled as such.
* Nothing here writes ``FinalAnswer.confidence``. A calibrated confidence may only ever be set
  together with ``calibration_method`` (the schema enforces it); the evaluation report keeps the
  calibrated predictions separate from the system output.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Optional

import numpy as np

from trustqa.evaluation.metrics import not_computable


def _arrays(scores: Sequence[float], labels: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    if s.shape != y.shape:
        raise ValueError("scores and labels differ in length")
    if s.size and (np.any(s < 0) or np.any(s > 1) or not np.all(np.isfinite(s))):
        raise ValueError("scores must lie in [0, 1]")
    if s.size and not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("labels must be 0 or 1")
    return s, y


def reliability_bins(scores: Sequence[float], labels: Sequence[float], n_bins: int = 10) -> list[dict[str, Any]]:
    s, y = _arrays(scores, labels)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1], right=False), 0, n_bins - 1)   # last bin includes 1.0
    out = []
    for b in range(n_bins):
        m = idx == b
        out.append({"bin": b, "lower": float(edges[b]), "upper": float(edges[b + 1]), "count": int(m.sum()),
                    "mean_score": float(s[m].mean()) if m.any() else None,
                    "accuracy": float(y[m].mean()) if m.any() else None})
    return out


def ece(scores: Sequence[float], labels: Sequence[float], n_bins: int = 10) -> Optional[float]:
    s, y = _arrays(scores, labels)
    if s.size == 0:
        return None
    total = 0.0
    for b in reliability_bins(s, y, n_bins):
        if b["count"]:
            total += b["count"] / s.size * abs(b["accuracy"] - b["mean_score"])
    return float(total)


def brier(scores: Sequence[float], labels: Sequence[float]) -> Optional[float]:
    s, y = _arrays(scores, labels)
    return float(np.mean((s - y) ** 2)) if s.size else None


# --------------------------------------------------------------------------- fits
class Isotonic:
    """Non-decreasing step function fitted by pool-adjacent-violators."""

    def fit(self, x: Sequence[float], y: Sequence[float]) -> "Isotonic":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        order = np.argsort(x, kind="mergesort")
        xs, ys = x[order], y[order]
        blocks: list[list[float]] = []       # [sum_y, count, x_min, x_max]
        for xi, yi in zip(xs, ys):
            blocks.append([yi, 1.0, xi, xi])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
                b = blocks.pop()
                blocks[-1][0] += b[0]
                blocks[-1][1] += b[1]
                blocks[-1][3] = b[3]
        self.x_ = np.array([(b[2] + b[3]) / 2 for b in blocks])
        self.y_ = np.array([b[0] / b[1] for b in blocks])
        return self

    def predict(self, x: Sequence[float]) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.x_.size == 1:
            return np.full(x.shape, self.y_[0])
        return np.clip(np.interp(x, self.x_, self.y_), 0.0, 1.0)


class Platt:
    """p = sigmoid(a * score + b), fitted by Newton's method with L2 penalty ``l2`` on a."""

    def __init__(self, l2: float = 1e-3, iters: int = 100) -> None:
        self.l2, self.iters = l2, iters

    def fit(self, x: Sequence[float], y: Sequence[float]) -> "Platt":
        X = np.column_stack([np.asarray(x, dtype=float), np.ones(len(x))])
        t = np.asarray(y, dtype=float)
        w = np.zeros(2)
        reg = np.diag([self.l2, 0.0])
        for _ in range(self.iters):
            p = 1.0 / (1.0 + np.exp(-(X @ w)))
            g = X.T @ (p - t) + reg @ w
            H = X.T @ (X * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(2)
            step = np.linalg.solve(H, g)
            w -= step
            if np.max(np.abs(step)) < 1e-10:
                break
        self.w_ = w
        return self

    def predict(self, x: Sequence[float]) -> np.ndarray:
        z = np.asarray(x, dtype=float) * self.w_[0] + self.w_[1]
        return 1.0 / (1.0 + np.exp(-z))


def _folds(y: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    """Deterministic, label-stratified fold assignment."""
    rng = np.random.default_rng(seed)
    fold = np.empty(y.size, dtype=int)
    for label in (0.0, 1.0):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        fold[idx] = np.arange(idx.size) % k
    return [np.flatnonzero(fold == f) for f in range(k)]


def group_folds(groups: Sequence[Any], k: int, seed: int) -> list[np.ndarray]:
    """Folds that never split a group: groups shuffled (seed), each added to the currently smallest fold."""
    uniq = sorted(set(groups), key=str)
    rng = np.random.default_rng(seed)
    order = [uniq[i] for i in rng.permutation(len(uniq))]
    size = {g: sum(1 for x in groups if x == g) for g in uniq}
    order.sort(key=lambda g: -size[g])          # largest groups first (stable after the shuffle)
    folds: list[list[int]] = [[] for _ in range(k)]
    load = [0] * k
    assign = {}
    for g in order:
        f = int(np.argmin(load))
        assign[g] = f
        load[f] += size[g]
    for i, g in enumerate(groups):
        folds[assign[g]].append(i)
    return [np.asarray(f, dtype=int) for f in folds if f]


def cross_validated_calibration(scores: Sequence[float], labels: Sequence[float], *,
                                method: Literal["isotonic", "platt"] = "isotonic", k: int = 5, seed: int = 42,
                                n_bins: int = 10, groups: Optional[Sequence[Any]] = None) -> dict[str, Any]:
    s, y = _arrays(scores, labels)
    n = s.size
    split = "document-grouped" if groups is not None else "question-level stratified"
    if groups is not None:
        if len(groups) != n:
            raise ValueError("groups and scores differ in length")
        k = min(k, len(set(groups)))
    label = f"cross-validated {method} calibration ({k}-fold {split}, out-of-fold predictions, seed {seed})"
    if groups is not None and k < 2:
        return not_computable(f"{label}: fewer than 2 document groups", n=n, method=label)
    if n < 2 * k:
        return not_computable(f"{label}: needs at least {2 * k} scored questions, have {n}", n=n, method=label)
    if y.min() == y.max():
        return not_computable(f"{label}: all labels are {int(y[0])}; nothing to calibrate", n=n, method=label)
    oof = np.empty(n)
    notes = []
    folds = group_folds(list(groups), k, seed) if groups is not None else _folds(y, k, seed)
    for f, test in enumerate(folds):
        train = np.setdiff1d(np.arange(n), test)
        if y[train].min() == y[train].max():
            oof[test] = y[train].mean()
            notes.append(f"fold {f}: training labels are all {int(y[train][0])}; predicted their mean")
            continue
        model = Isotonic() if method == "isotonic" else Platt()
        oof[test] = model.fit(s[train], y[train]).predict(s[test])
    return {"value": ece(oof, y, n_bins), "n": n, "computable": True, "reason": None, "ci95": None,
            "method": label, "ece": ece(oof, y, n_bins), "brier": brier(oof, y),
            "uncalibrated_ece": ece(s, y, n_bins), "uncalibrated_brier": brier(s, y),
            "reliability": reliability_bins(oof, y, n_bins), "notes": notes, "split": split,
            "folds": len(folds),
            "warning": "pilot estimate on a small set; not applied to FinalAnswer.confidence"}
