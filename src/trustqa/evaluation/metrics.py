"""Evaluation metrics in plain Python + numpy (Phase 8). No new package.

Every aggregate is returned as a ``Metric`` dict:
``{"value": float | None, "n": int, "computable": bool, "reason": str | None, "ci95": [lo, hi] | None}``.
A metric that cannot be measured is reported as ``computable: false`` with the reason, never as 0.

Definitions (also in README "Evaluation"):

* Retrieval relevance is page level: a retrieved evidence item is relevant when one of its provenance
  pages is a gold evidence page (filename -> doc_id via SHA-256) of the question. Each gold page counts
  once (the first retrieved item that hits it), so nDCG <= 1.
  Recall@K = gold pages hit in the top K / gold pages; Precision@K = relevant items in the top K / K;
  MRR = 1 / rank of the first relevant item (0 if none); nDCG@K with graded relevance 1..3 and
  gain = relevance, discount = log2(rank + 1).
* Exact match and token F1 use SQuAD-style normalisation (lower case, no punctuation, no articles,
  collapsed whitespace), maximum over the gold answer and its aliases.
* Numerical accuracy: a number in the answer equals the gold value within the gold tolerance, either
  as written or both scaled to base units (k/m/bn words). Accounting negatives "(65)" = -65. This parser
  is separate from the system's numerical validator on purpose.
* Bootstrap: percentile 95% interval over questions, 2,000 resamples, seed 42.
"""

from __future__ import annotations

import math
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Hashable, Sequence
from typing import Any, Optional

import numpy as np

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42


# --------------------------------------------------------------------------- result helpers
def metric(value: Optional[float], n: int, *, reason: Optional[str] = None,
           per_item: Optional[Sequence[float]] = None, **extra) -> dict[str, Any]:
    if value is None or n == 0:
        return {"value": None, "n": n, "computable": False, "reason": reason or "no applicable items", "ci95": None,
                **extra}
    ci = bootstrap_ci(per_item) if per_item is not None and len(per_item) > 1 else None
    return {"value": float(value), "n": int(n), "computable": True, "reason": reason, "ci95": ci, **extra}


def not_computable(reason: str, n: int = 0, **extra) -> dict[str, Any]:
    return {"value": None, "n": n, "computable": False, "reason": reason, "ci95": None, **extra}


def mean_metric(values: Sequence[Optional[float]], reason_if_empty: str, **extra) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return not_computable(reason_if_empty, **extra)
    return metric(sum(vals) / len(vals), len(vals), per_item=vals, **extra)


def bootstrap_ci(values: Sequence[float], n_resamples: int = BOOTSTRAP_RESAMPLES,
                 seed: int = BOOTSTRAP_SEED) -> Optional[list[float]]:
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if x.size < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_resamples, x.size))
    means = x[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_difference(a: Sequence[float], b: Sequence[float], n_resamples: int = BOOTSTRAP_RESAMPLES,
                      seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Mean of (b - a) over paired items with a paired bootstrap 95% interval."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    if not a:
        return not_computable("no paired items")
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    out = metric(float(d.mean()), int(d.size), per_item=list(d))
    out["ci95"] = bootstrap_ci(list(d), n_resamples, seed) if d.size > 1 else None
    return out


# --------------------------------------------------------------------------- retrieval
def _dedup_gains(retrieved_units: Sequence[Sequence[Hashable]], gold: dict[Hashable, int], k: int) -> list[int]:
    """Gain per rank (top k): relevance of the first NEW gold unit the item hits, else 0."""
    seen: set = set()
    gains = []
    for units in list(retrieved_units)[:k]:
        g = 0
        for u in units:
            if u in gold and u not in seen:
                seen.add(u)
                g = max(g, gold[u])
        gains.append(g)
    return gains


def recall_at_k(retrieved_units: Sequence[Sequence[Hashable]], gold: dict[Hashable, int], k: int) -> Optional[float]:
    if not gold:
        return None
    hit = {u for units in list(retrieved_units)[:k] for u in units if u in gold}
    return len(hit) / len(gold)


def precision_at_k(retrieved_units: Sequence[Sequence[Hashable]], gold: dict[Hashable, int], k: int
                   ) -> Optional[float]:
    if not gold:
        return None
    rel = sum(1 for units in list(retrieved_units)[:k] if any(u in gold for u in units))
    return rel / k


def reciprocal_rank(retrieved_units: Sequence[Sequence[Hashable]], gold: dict[Hashable, int]) -> Optional[float]:
    if not gold:
        return None
    for i, units in enumerate(retrieved_units, start=1):
        if any(u in gold for u in units):
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved_units: Sequence[Sequence[Hashable]], gold: dict[Hashable, int], k: int) -> Optional[float]:
    if not gold:
        return None
    gains = _dedup_gains(retrieved_units, gold, k)
    dcg = sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))
    ideal = sorted(gold.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else None


# --------------------------------------------------------------------------- answers
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(prediction: str, golds: Sequence[str]) -> float:
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(g) for g in golds if g is not None))


def _f1(pred: str, gold: str) -> float:
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p, r = same / len(pt), same / len(gt)
    return 2 * p * r / (p + r)


def token_f1(prediction: str, golds: Sequence[str]) -> float:
    return max((_f1(prediction, g) for g in golds if g is not None), default=0.0)


# independent number reader (NOT the system's numerical validator)
_NUM = re.compile(r"(?<![\w.])(\()?([-+−]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\))?(\s*%)?")
_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6, "mio": 1e6, "billion": 1e9,
           "bn": 1e9, "b": 1e9}
_SCALE_AFTER = re.compile(r"\s*(?:[A-Z]{3}\s*|[$€£]\s*)?(thousand|million|billion|mio|mn|bn|k|m|b)\b", re.I)
_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
          "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def scale_of(unit: Optional[str]) -> float:
    if not unit:
        return 1.0
    for tok in re.findall(r"[A-Za-z]+", unit):
        if tok.lower() in _SCALES and not (tok.isupper() and len(tok) == 3):
            return _SCALES[tok.lower()]
    return 1.0


def read_numbers(text: str) -> list[tuple[float, float]]:
    """[(value as written, scale)] for every number in ``text``; years stay plain numbers."""
    out: list[tuple[float, float]] = []
    for m in _NUM.finditer(text or ""):
        lpar, sign, intpart, frac, rpar, _pct = m.groups()
        v = float(intpart.replace(",", "") + (frac or ""))
        if (lpar and rpar) or sign in ("-", "−"):
            v = -v
        sm = _SCALE_AFTER.match(text, m.end())
        out.append((v, _SCALES[sm.group(1).lower()] if sm else 1.0))
    for m in re.finditer(r"\b(" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")(?:[\s-](one|two|three|four|"
                         r"five|six|seven|eight|nine))?\b", (text or "").lower()):
        out.append((float(_WORDS[m.group(1)] + (_WORDS[m.group(2)] if m.group(2) else 0)), 1.0))
    return out


def numeric_correct(answer: str, value: float, unit: Optional[str] = None, abs_tol: float = 0.0,
                    rel_tol: float = 0.0) -> bool:
    gold_scale = scale_of(unit)
    tol = lambda ref: max(abs_tol, rel_tol * abs(ref), 1e-9 * max(1.0, abs(ref)))  # noqa: E731
    for v, s in read_numbers(answer):
        if abs(v - value) <= tol(value):                       # as written
            return True
        if abs(v * s - value * gold_scale) <= tol(value * gold_scale):   # both in base units
            return True
    return False


# --------------------------------------------------------------------------- classification
def confusion(gold: Sequence[Hashable], pred: Sequence[Hashable], labels: Sequence[Hashable]) -> list[list[int]]:
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred):
        m[idx[g]][idx[p]] += 1
    return m


def classification_report(gold: Sequence[Hashable], pred: Sequence[Hashable],
                          labels: Sequence[Hashable]) -> dict[str, Any]:
    if len(gold) != len(pred):
        raise ValueError("gold and pred differ in length")
    n = len(gold)
    if n == 0:
        return not_computable("no labelled items")
    per = {}
    f1s = []
    for l in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == l and p == l)
        fp = sum(1 for g, p in zip(gold, pred) if g != l and p == l)
        fn = sum(1 for g, p in zip(gold, pred) if g == l and p != l)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = (2 * prec * rec / (prec + rec) if prec is not None and rec is not None and prec + rec > 0
              else (0.0 if prec is not None and rec is not None else None))
        if f1 is not None:
            f1s.append(f1)
        per[str(l)] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    acc = sum(1 for g, p in zip(gold, pred) if g == p) / n
    return {"value": acc, "n": n, "computable": True, "reason": None, "ci95": None, "accuracy": acc,
            "macro_f1": sum(f1s) / len(f1s) if f1s else None, "per_class": per,
            "labels": [str(l) for l in labels], "confusion": confusion(gold, pred, labels),
            "cohen_kappa": cohen_kappa(list(gold), list(pred))["value"]}


def binary_pr(gold: Sequence[bool], pred: Sequence[bool]) -> dict[str, Any]:
    n = len(gold)
    if n == 0:
        return not_computable("no items")
    tp = sum(1 for g, p in zip(gold, pred) if g and p)
    fp = sum(1 for g, p in zip(gold, pred) if not g and p)
    fn = sum(1 for g, p in zip(gold, pred) if g and not p)
    tn = n - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    reasons = []
    if prec is None:
        reasons.append("precision not computable: the system flagged no item")
    if rec is None:
        reasons.append("recall not computable: no positive gold item")
    return {"value": f1, "n": n, "computable": f1 is not None, "reason": "; ".join(reasons) or None, "ci95": None,
            "precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": (tp + tn) / n}


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> dict[str, Any]:
    if len(a) != len(b):
        raise ValueError("ratings differ in length")
    n = len(a)
    if n == 0:
        return not_computable("no items rated by both")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if math.isclose(pe, 1.0):
        return {"value": None, "n": n, "computable": False, "ci95": None, "observed_agreement": po,
                "reason": "kappa undefined: both raters used a single identical category for every item"}
    return {"value": (po - pe) / (1 - pe), "n": n, "computable": True, "reason": None, "ci95": None,
            "observed_agreement": po}


# --------------------------------------------------------------------------- abstention
def abstention_metrics(should_abstain: Sequence[bool], abstained: Sequence[bool],
                       correct_if_answered: Sequence[Optional[bool]]) -> dict[str, Any]:
    """correct_if_answered[i]: correctness of the delivered answer (None when the question was abstained)."""
    n = len(should_abstain)
    if n == 0:
        return {"abstention_accuracy": not_computable("no questions"), "coverage": not_computable("no questions"),
                "selective_accuracy": not_computable("no questions")}
    acc_items = [float(s == a) for s, a in zip(should_abstain, abstained)]
    cov_items = [float(not a) for a in abstained]
    sel = [float(bool(c)) for a, c in zip(abstained, correct_if_answered) if not a]
    return {"abstention_accuracy": metric(sum(acc_items) / n, n, per_item=acc_items),
            "coverage": metric(sum(cov_items) / n, n, per_item=cov_items),
            "selective_accuracy": (metric(sum(sel) / len(sel), len(sel), per_item=sel) if sel
                                   else not_computable("the system abstained on every question", n=0))}


# --------------------------------------------------------------------------- citations / regions
def bbox_overlap(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """(IoU, intersection / smaller area)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    smaller = min(aa, ab)
    return (inter / union if union > 0 else 0.0, inter / smaller if smaller > 0 else 0.0)


# --------------------------------------------------------------------------- document processing
def levenshtein(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def normalize_transcript(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"[­​-‍﻿]", "", s)
    return " ".join(s.split())


def cer(hypothesis: str, reference: str) -> tuple[int, int]:
    """(character edits, reference length) after whitespace normalisation."""
    h, r = normalize_transcript(hypothesis), normalize_transcript(reference)
    return levenshtein(h, r), len(r)


def wer(hypothesis: str, reference: str) -> tuple[int, int]:
    h, r = normalize_transcript(hypothesis).split(), normalize_transcript(reference).split()
    return levenshtein(h, r), len(r)


def _cell(s: Optional[str]) -> str:
    return " ".join(unicodedata.normalize("NFC", s or "").split()).casefold()


def table_structure(system_rows: Optional[Sequence[Sequence[Optional[str]]]],
                    reference_rows: Sequence[Sequence[str]]) -> dict[str, Any]:
    """Shape match and position-wise cell accuracy over the union grid (missing table = 0)."""
    rr, rc = len(reference_rows), max((len(r) for r in reference_rows), default=0)
    if system_rows is None:
        return {"found": False, "shape_match": False, "cell_accuracy": 0.0, "system_shape": None,
                "reference_shape": [rr, rc]}
    sr, sc = len(system_rows), max((len(r) for r in system_rows), default=0)
    R, C = max(rr, sr), max(rc, sc)
    hit = 0
    for i in range(R):
        for j in range(C):
            a = system_rows[i][j] if i < sr and j < len(system_rows[i]) else None
            b = reference_rows[i][j] if i < rr and j < len(reference_rows[i]) else None
            if a is not None and b is not None and _cell(a) == _cell(b):
                hit += 1
            elif a is None and b is not None and _cell(b) == "":
                hit += 1          # an empty reference slot matches a covered/missing system slot
    return {"found": True, "shape_match": (sr, sc) == (rr, rc), "cell_accuracy": hit / (R * C) if R * C else 1.0,
            "system_shape": [sr, sc], "reference_shape": [rr, rc]}


# --------------------------------------------------------------------------- latency
def latency_summary(values: Sequence[Optional[float]], reason_if_empty: str = "not recorded") -> dict[str, Any]:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return not_computable(reason_if_empty)
    return {"value": float(v.mean()), "n": int(v.size), "computable": True, "reason": None, "ci95": None,
            "mean_s": float(v.mean()), "median_s": float(np.median(v)), "p90_s": float(np.percentile(v, 90)),
            "min_s": float(v.min()), "max_s": float(v.max()), "total_s": float(v.sum())}


# --------------------------------------------------------------------------- claim alignment (automatic proxy)
def _number_set(text: str) -> set[float]:
    return {round(v, 9) for v, _ in read_numbers(text)}


def align_claims(system: Sequence[tuple[str, str]], expected: Sequence[tuple[str, str]],
                 threshold: float = 0.5) -> list[tuple[str, str, float]]:
    """One-to-one greedy alignment of system claims to gold expected claims: [(system_id, expected_id, f1)].

    A pair qualifies when token F1 >= ``threshold`` AND, if either text contains a number, both contain the
    same set of numbers as written (so "revenue was 3.9 billion" never inherits the label of the gold claim
    "revenue was 4.2 billion"). Highest F1 first; ties by order. This is an AUTOMATIC PROXY for a human
    matching of claims."""
    cands = []
    for i, (sid, st) in enumerate(system):
        ns = _number_set(st)
        for j, (eid, et) in enumerate(expected):
            ne = _number_set(et)
            if (ns or ne) and ns != ne:
                continue
            f = _f1(st, et)
            if f >= threshold:
                cands.append((-f, i, j, sid, eid, f))
    cands.sort()
    used_s, used_e, out = set(), set(), []
    for _, i, j, sid, eid, f in cands:
        if i in used_s or j in used_e:
            continue
        used_s.add(i)
        used_e.add(j)
        out.append((sid, eid, f))
    return out


_KIND = re.compile(r"different (reporting periods|units|definitions|scopes|populations|versions)")
_KIND_LABEL = {"reporting periods": "different_period", "units": "different_unit", "definitions": "different_definition",
               "scopes": "different_scope", "populations": "different_population", "versions": "different_version"}


def conflict_kind(resolution: str) -> str:
    """Map the verifier's recorded resolution text ("different reporting periods: ...", "different units: ...",
    "different definitions: ...") to an interpretation label; the first stated difference wins."""
    m = _KIND.search((resolution or "").lower())
    return _KIND_LABEL[m.group(1)] if m else "other_resolved"
