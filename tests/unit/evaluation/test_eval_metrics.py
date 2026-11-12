"""Phase 8 metrics on small HAND-COMPUTED cases (expected values worked out by hand in the comments)."""

from __future__ import annotations

import math

import pytest

from trustqa.evaluation import metrics as M

A, B, C, D = ("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1), ("c.pdf", 9)


# ---------------------------------------------------------------- retrieval
def test_recall_precision_mrr_at_k():
    gold = {A: 1, C: 1}
    ranked = [[D], [A], [B], [C]]                # relevant at ranks 2 and 4
    assert M.recall_at_k(ranked, gold, 1) == 0.0
    assert M.recall_at_k(ranked, gold, 2) == 0.5
    assert M.recall_at_k(ranked, gold, 4) == 1.0
    assert M.precision_at_k(ranked, gold, 2) == 0.5            # 1 relevant / 2
    assert M.precision_at_k(ranked, gold, 4) == 0.5            # 2 / 4
    assert M.precision_at_k(ranked[:2], gold, 5) == 0.2        # divides by K, not by the number retrieved
    assert M.reciprocal_rank(ranked, gold) == 0.5
    assert M.reciprocal_rank([[D], [B]], gold) == 0.0
    assert M.recall_at_k(ranked, {}, 3) is None                 # no gold evidence -> not applicable


def test_ndcg_hand_computed_and_each_gold_page_counted_once():
    gold = {A: 3, C: 1}
    # ranks: 1 -> C (gain 1), 2 -> D (0), 3 -> A (3)
    dcg = 1 / math.log2(2) + 0 + 3 / math.log2(4)            # 1 + 1.5 = 2.5
    idcg = 3 / math.log2(2) + 1 / math.log2(3)               # 3 + 0.6309 = 3.6309
    assert M.ndcg_at_k([[C], [D], [A]], gold, 3) == pytest.approx(dcg / idcg)
    # the same gold page retrieved twice gains once: gains 3, 0, 1 -> dcg = 3 + 1/log2(4) = 3.5
    # (without de-duplication the second A would add 3/log2(3) and nDCG would exceed 1)
    assert M.ndcg_at_k([[A], [A], [C]], gold, 3) == pytest.approx(3.5 / idcg)
    assert M.ndcg_at_k([[A], [C]], gold, 3) == pytest.approx(1.0)
    # one evidence item spanning two gold pages earns the larger grade, the other page stays unfound
    assert M.ndcg_at_k([[A, C]], gold, 1) == pytest.approx(1.0)


# ---------------------------------------------------------------- answers
def test_exact_match_and_token_f1():
    assert M.exact_match("The North region.", ["north region"]) == 1.0      # article, case, punctuation
    assert M.exact_match("North", ["South", "north"]) == 1.0                 # alias
    assert M.exact_match("North region", ["north"]) == 0.0
    # pred "north region revenue" vs gold "revenue north": common 2, P 2/3, R 2/2 -> F1 0.8
    assert M.token_f1("north region revenue", ["revenue north"]) == pytest.approx(0.8)
    assert M.token_f1("", ["x"]) == 0.0
    assert M.token_f1("abc", ["zzz", "abc"]) == 1.0


@pytest.mark.parametrize("answer,value,unit,ok", [
    ("Revenue was 1,234.5 USD m.", 1234.5, "USD m", True),
    ("Revenue was 1,234.5 USD million.", 1234.5, "USD m", True),     # same scale, other wording
    ("Revenue was 1.2345 billion USD.", 1234.5, "USD m", True),      # base units: 1.2345e9 = 1234.5e6
    ("The loss was (65).", -65, None, True),                         # accounting negative
    ("The loss was 65.", -65, None, False),
    ("forty two stations", 42, None, True),                          # number words
    ("1,300", 1234.5, "USD m", False),
    ("no number here", 3, None, False),
])
def test_numeric_correct(answer, value, unit, ok):
    assert M.numeric_correct(answer, value, unit) is ok


def test_numeric_tolerance():
    assert M.numeric_correct("12.4%", 12.0, "%", abs_tol=0.5)
    assert not M.numeric_correct("12.6%", 12.0, "%", abs_tol=0.5)
    assert M.numeric_correct("101", 100, None, rel_tol=0.01)


# ---------------------------------------------------------------- classification / kappa / binary
def test_classification_report_hand_computed():
    gold = ["S", "S", "C", "I", "I"]
    pred = ["S", "C", "C", "I", "S"]
    r = M.classification_report(gold, pred, ["S", "C", "I"])
    assert r["accuracy"] == pytest.approx(3 / 5)
    assert r["per_class"]["S"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert r["per_class"]["C"]["precision"] == 0.5 and r["per_class"]["C"]["recall"] == 1.0
    assert r["per_class"]["I"]["precision"] == 1.0 and r["per_class"]["I"]["recall"] == 0.5
    assert r["macro_f1"] == pytest.approx((0.5 + 2 / 3 + 2 / 3) / 3)
    assert r["confusion"] == [[1, 1, 0], [0, 1, 0], [1, 0, 1]]


def test_cohen_kappa_hand_computed():
    # a=[y,y,n,n], b=[y,n,n,n]: po = 3/4; pa(y)=.5, pb(y)=.25 -> pe = .5*.25 + .5*.75 = .5
    # kappa = (.75 - .5) / (1 - .5) = .5
    k = M.cohen_kappa(["y", "y", "n", "n"], ["y", "n", "n", "n"])
    assert k["value"] == pytest.approx(0.5) and k["observed_agreement"] == 0.75
    same = M.cohen_kappa(["y", "y"], ["y", "y"])
    assert same["computable"] is False and "undefined" in same["reason"]


def test_binary_pr_and_not_computable_reasons():
    r = M.binary_pr([True, True, False, False], [True, False, True, False])
    assert (r["precision"], r["recall"], r["f1"], r["accuracy"]) == (0.5, 0.5, 0.5, 0.5)
    none_flagged = M.binary_pr([True, False], [False, False])
    assert none_flagged["precision"] is None and none_flagged["recall"] == 0.0
    assert none_flagged["computable"] is False and "flagged no item" in none_flagged["reason"]
    no_pos = M.binary_pr([False, False], [True, False])
    assert no_pos["recall"] is None and "no positive gold item" in no_pos["reason"]


# ---------------------------------------------------------------- abstention
def test_abstention_coverage_selective_accuracy():
    should = [False, False, False, True]
    did = [False, False, True, True]
    correct = [True, False, None, None]
    r = M.abstention_metrics(should, did, correct)
    assert r["abstention_accuracy"]["value"] == pytest.approx(3 / 4)     # q3 abstained but answerable
    assert r["coverage"]["value"] == pytest.approx(2 / 4)
    assert r["selective_accuracy"]["value"] == pytest.approx(1 / 2)
    allabs = M.abstention_metrics([True], [True], [None])
    assert allabs["selective_accuracy"]["computable"] is False


# ---------------------------------------------------------------- regions, CER/WER, tables
def test_bbox_overlap():
    iou, small = M.bbox_overlap([0, 0, 10, 10], [5, 0, 15, 10])     # inter 50, union 150
    assert iou == pytest.approx(1 / 3) and small == pytest.approx(0.5)
    assert M.bbox_overlap([0, 0, 1, 1], [2, 2, 3, 3]) == (0.0, 0.0)


def test_levenshtein_cer_wer():
    assert M.levenshtein("kitten", "sitting") == 3
    assert M.cer("abcd", "abed") == (1, 4)
    assert M.cer("a  b\n c", "a b c") == (0, 5)                      # whitespace normalised
    assert M.wer("the cat sat", "the cat sat down") == (1, 4)
    assert M.wer("a b c", "x b c") == (1, 3)


def test_table_structure():
    ref = [["Region", "Revenue"], ["North", "1,234.5"], ["South", "(65)"]]
    assert M.table_structure(ref, ref)["cell_accuracy"] == 1.0
    sys_ = [["Region", "Revenue"], ["North", "1,234.5"], ["South", "1O5"]]
    r = M.table_structure(sys_, ref)
    assert r["cell_accuracy"] == pytest.approx(5 / 6) and r["shape_match"]
    r = M.table_structure([["Region", "Revenue"]], ref)               # union grid 3x2, 2 hits
    assert r["cell_accuracy"] == pytest.approx(2 / 6) and not r["shape_match"]
    missing = M.table_structure(None, ref)
    assert missing["found"] is False and missing["cell_accuracy"] == 0.0


# ---------------------------------------------------------------- aggregates
def test_metric_helpers_never_invent_values():
    assert M.mean_metric([], "nothing")["computable"] is False
    m = M.mean_metric([1.0, 0.0, None, 1.0], "x")
    assert m["value"] == pytest.approx(2 / 3) and m["n"] == 3 and m["ci95"] is not None
    lo, hi = m["ci95"]
    assert 0.0 <= lo <= m["value"] <= hi <= 1.0
    assert M.bootstrap_ci([1.0, 1.0, 1.0]) == [1.0, 1.0]
    d = M.paired_difference([0.0, 0.0, 1.0], [1.0, 1.0, 1.0])
    assert d["value"] == pytest.approx(2 / 3) and d["n"] == 3
    assert M.latency_summary([1.0, 3.0])["median_s"] == 2.0
    assert M.latency_summary([None])["computable"] is False


# ---------------------------------------------------------------- claim alignment (automatic proxy)
def test_align_claims_one_to_one_with_number_guard():
    system = [("s1", "Revenue in 2025 was 4.2 billion euros."), ("s2", "Revenue in 2025 was 3.9 billion euros."),
              ("s3", "Three laboratories opened.")]
    expected = [("C1", "Revenue was 4.2 billion euros in 2025"), ("C2", "Three new laboratories opened in Lyon")]
    al = M.align_claims(system, expected)
    assert {(s, e) for s, e, _ in al} == {("s1", "C1"), ("s3", "C2")}
    # s2 has the same words as C1 but a different number -> never inherits C1's label
    assert not M.align_claims([("s2", system[1][1])], [expected[0]])
    # no pair below the F1 threshold
    assert not M.align_claims([("x", "completely unrelated text")], expected)
    # one-to-one: two system paraphrases of one expected claim -> only the better one is matched
    al = M.align_claims([("a", "the audit was clean"), ("b", "the audit was clean overall")],
                        [("C1", "the audit was clean")])
    assert al == [("a", "C1", 1.0)]


def test_conflict_kind_reads_the_verifier_wording():
    assert M.conflict_kind("different reporting periods: ['2024'] vs ['2025']") == "different_period"
    assert M.conflict_kind("different definitions: ['adjusted'] vs ['reported']") == "different_definition"
    assert M.conflict_kind("different units: USD vs EUR; different scopes: ['group']") == "different_unit"
    assert M.conflict_kind("something else") == "other_resolved"
