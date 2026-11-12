"""Score a run against the gold file and the human references (Phase 8).

Reads the run's raw outputs (never re-runs a model), the gold file (by path; its SHA-256 is compared
with the run manifest and a change is REPORTED, not hidden: gold labels may be corrected after a run
because they never reached the pipeline), the optional second-annotator file, processing references
and claim judgements. Writes ``<run>/evaluation/metrics.json``, ``report.md`` and ``per_question.csv``.

Every metric is either measured (value, n, 95% bootstrap interval where per-question values exist)
or ``computable: false`` with the reason. Nothing is filled in.

Correctness of a delivered answer (selective accuracy, calibration labels) is an AUTOMATIC PROXY, labelled
as such in every report: unanswerable / false-premise / contradictory question -> any delivered answer is
incorrect; numeric gold -> ``numeric_correct``; otherwise exact match or token F1 >= ``f1_threshold``
(default 0.5). Ground truth is the human annotation (adjudicated when there are two annotators); no
LLM-as-judge is used anywhere.

Claim labels: a system claim gets its gold label from the question's ``expected_claims`` when the automatic
alignment (token F1 >= 0.5 and equal numbers, ``metrics.align_claims``) matches it; otherwise from a post-run
human claim judgement (fallback); otherwise it is unlabelled and not counted.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

from trustqa.evaluation import metrics as M
from trustqa.evaluation.ablations import ABLATIONS, VARIANTS
from trustqa.evaluation.calibration import brier, cross_validated_calibration, ece, reliability_bins
from trustqa.evaluation.gold import GoldQuestion, scoring_gold
from trustqa.evaluation.views import QuestionView, build_view, delivered_citations
from trustqa.evaluation.workspace import DatasetManifest, atomic_write_json, read_json

KS = (1, 3, 5)
PROXY_NOTE = ("AUTOMATIC PROXY: answer correctness = numeric match for numeric gold, else exact match or token "
              "F1 >= {t}; any answer to an unanswerable/false-premise/contradictory question is incorrect. It is not a "
              "human judgement of the system's answer.")
CLAIM_PROXY_NOTE = ("claim labels come from gold expected_claims via an AUTOMATIC alignment (token F1 >= 0.5 and "
                    "equal numbers); post-run human claim judgements are the fallback")
COST_REASON = ("not computable: the D-01 LLM runs locally in Ollama; there is no per-token price. Token counts "
               "are reported instead")


# --------------------------------------------------------------------------- loading
def _outputs(run_dir: Path, variant: str) -> dict[str, dict]:
    d = run_dir / variant / "questions"
    if not d.exists():
        return {}
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))}


def load_views(run_dir: Path, variant: str) -> dict[str, QuestionView]:
    """Views of one variant. Derived variants are recomputed from their base outputs (single source)."""
    v = VARIANTS.get(variant)
    if v is not None and v.kind == "derived":
        own = _outputs(run_dir, variant)
        out = {}
        for qid, base in _outputs(run_dir, v.base).items():
            if qid in own and base.get("status") == "ok":
                view = build_view(base, derive=v.derive)
                view.variant = variant
                out[qid] = view
        return out
    return {qid: build_view(o) for qid, o in _outputs(run_dir, variant).items()}


def _workspace_docs(manifest: dict, ws_name: Optional[str]) -> Optional[dict]:
    ws = (manifest.get("workspaces") or {}).get(ws_name or "")
    if not ws:
        return None
    return read_json(Path(ws["path"]) / "documents.json")


# --------------------------------------------------------------------------- correctness
def answer_correct(text: Optional[str], g: GoldQuestion, f1_threshold: float) -> Optional[bool]:
    if text is None:
        return None
    if not g.answerable:
        return False
    if g.numeric_answer is not None:
        n = g.numeric_answer
        return M.numeric_correct(text, n.value, n.unit, n.abs_tolerance, n.rel_tolerance)
    golds = [g.gold_answer or "", *g.answer_aliases]
    return bool(M.exact_match(text, golds)) or M.token_f1(text, golds) >= f1_threshold


def not_applicable(g: GoldQuestion, corpus: Optional[set[str]]) -> bool:
    """A contradictory question whose conflicting sources are not all in the corpus (ablation 11)."""
    return g.answer_type.value == "contradictory" and corpus is not None and not g.conflict_filenames() <= corpus


def operand_recall(gold_operands, system_operands: list[dict]) -> float:
    """Share of gold operands found among the system's matched-check operands (same file, page and value as
    printed, or the same numeric value when no raw text is annotated)."""
    from trustqa.evaluation.metrics import normalize_transcript

    hit = 0
    for o in gold_operands:
        for s_ in system_operands:
            if s_.get("filename") != o.filename or s_.get("page") != o.page:
                continue
            if o.raw_text and s_.get("raw_text") and \
                    normalize_transcript(o.raw_text) == normalize_transcript(s_["raw_text"]):
                hit += 1
                break
            if not o.raw_text and abs(float(s_["value"]) - o.value) <= 1e-9 * max(1.0, abs(o.value)):
                hit += 1
                break
    return hit / len(gold_operands)


def document_groups(golds: Sequence[GoldQuestion]) -> list[str]:
    """Group id per question: connected components of questions that share any annotated document (so a
    document never appears on both sides of a cross-validation split). A question without documents is its own
    group."""
    parent: dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in golds:
        docs = sorted(g.documents())
        node = f"q:{g.question_id}"
        find(node)
        for d in docs:
            parent[find(f"d:{d}")] = find(node)
    return [find(f"q:{g.question_id}") for g in golds]


# --------------------------------------------------------------------------- per variant
def _gold_units(g: GoldQuestion, corpus: Optional[set[str]], roles=("answer", "supporting", "conflict")) -> dict:
    u = g.evidence_units(roles)
    return {k: r for k, r in u.items() if corpus is None or k[0] in corpus}


def evaluate_variant(views: dict[str, QuestionView], golds: dict[str, GoldQuestion], *, corpus: Optional[set[str]],
                     f1_threshold: float = 0.5, judgements: Optional[dict[str, str]] = None,
                     calibrate: bool = True) -> tuple[dict[str, Any], list[dict]]:
    run = {q: v for q, v in views.items() if q in golds}
    ok = {q: v for q, v in run.items() if v.ok}
    res: dict[str, Any] = {"coverage_of_run": {"gold_questions": len(golds), "outputs": len(run), "ok": len(ok),
                                               "errors": sorted(q for q, v in run.items() if not v.ok),
                                               "not_run": sorted(set(golds) - set(run))}}
    rows: list[dict] = []

    # ---- retrieval
    ret: dict[str, list] = defaultdict(list)
    for q, v in ok.items():
        g = golds[q]
        units = _gold_units(g, corpus)
        if not g.answerable or not units or "retrieval" not in v.stages:
            continue
        ranked = [e.units for e in v.evidence]
        for k in KS:
            ret[f"recall@{k}"].append(M.recall_at_k(ranked, units, k))
            ret[f"precision@{k}"].append(M.precision_at_k(ranked, units, k))
            ret[f"ndcg@{k}"].append(M.ndcg_at_k(ranked, units, k))
        ret["mrr"].append(M.reciprocal_rank(ranked, units))
    why = "no answerable question with gold evidence in this corpus has a retrieval output"
    res["retrieval"] = {k: M.mean_metric(vals, why) for k, vals in ret.items()} or {
        k: M.not_computable(why) for k in ["mrr", *(f"{m}@{k}" for m in ("recall", "precision", "ndcg") for k in KS)]}

    # ---- answers
    em, f1, emg, f1g, num, op_rec, grounded = [], [], [], [], [], [], []
    for q, v in ok.items():
        g = golds[q]
        if v.answer_delivered is None or not g.answerable:
            continue
        golds_txt = [g.gold_answer or "", *g.answer_aliases]
        em.append(M.exact_match(v.answer_delivered, golds_txt))
        f1.append(M.token_f1(v.answer_delivered, golds_txt))
        emg.append(M.exact_match(v.answer_generated or "", golds_txt))
        f1g.append(M.token_f1(v.answer_generated or "", golds_txt))
        if g.numeric_answer is not None:
            n = g.numeric_answer
            correct = M.numeric_correct(v.answer_delivered, n.value, n.unit, n.abs_tolerance, n.rel_tolerance)
            num.append(float(correct))
            if n.operands:
                rec = operand_recall(n.operands, v.numeric_operands)
                op_rec.append(rec)
                grounded.append(float(correct and rec == 1.0))
    why = "no answerable question has a generated answer"
    res["answer"] = {"exact_match": M.mean_metric(em, why), "token_f1": M.mean_metric(f1, why),
                     "exact_match_generated": M.mean_metric(emg, why), "token_f1_generated": M.mean_metric(f1g, why),
                     "numerical_accuracy": M.mean_metric(num, "no answerable question with a numeric gold answer "
                                                              "has a generated answer"),
                     "numerical_operand_recall": M.mean_metric(op_rec, "no numeric gold with operands has an "
                                                                       "answer", note="gold operands found among the "
                                                                       "operands of the system's MATCHED numerical "
                                                                       "checks (same file and page, same printed "
                                                                       "value)"),
                     "numerical_accuracy_grounded": M.mean_metric(grounded, "no numeric gold with operands has an "
                                                                            "answer", note="expected result within "
                                                                            "tolerance AND every gold operand used"),
                     "note": "delivered answer = empty when the system abstained; *_generated = the LLM text; "
                             "numerical accuracy = the gold expected result within its tolerance"}

    # ---- gold claim labels: expected_claims (aligned) first, post-run judgements as fallback
    gold_label: dict[str, tuple[str, str]] = {}
    exp_recall: list[float] = []
    for q, v in ok.items():
        g = golds[q]
        if g.expected_claims and v.claims:
            al = M.align_claims([(c.claim_id, c.text) for c in v.claims],
                                [(e.claim_id, e.text) for e in g.expected_claims])
            exp = {e.claim_id: e.label for e in g.expected_claims}
            for sid, eid, _ in al:
                gold_label[sid] = (exp[eid], "expected_claims")
            sup = [e.claim_id for e in g.expected_claims if e.label == "SUPPORTED"]
            if sup:
                matched = {eid for _, eid, _ in al}
                exp_recall.append(sum(1 for e in sup if e in matched) / len(sup))
        for c in v.claims:
            if c.claim_id not in gold_label and judgements and c.claim_id in judgements:
                gold_label[c.claim_id] = (judgements[c.claim_id], "judgements")

    # ---- claims, citations
    claims_all = [c for v in ok.values() for c in v.claims]
    verified = [c for c in claims_all if c.status is not None]
    ev: dict[str, Any] = {}
    ev["claim_support_rate_system"] = (M.metric(sum(c.status == "SUPPORTED" for c in verified) / len(verified),
                                                len(verified)) if verified else
                                       M.not_computable("no verified claims (variant without verification or no "
                                                        "claims)"))
    dl_claims = [c for v in ok.values() if not v.abstained for c in v.claims]
    dl_verified = [c for c in dl_claims if c.status is not None]
    ev["unsupported_claim_rate_system"] = (
        M.metric(sum(c.status != "SUPPORTED" for c in dl_verified) / len(dl_verified), len(dl_verified),
                 reason="claims in delivered answers whose verifier status is not SUPPORTED")
        if dl_verified else M.not_computable("no verified claims in delivered answers"))
    judged = [gold_label[c.claim_id][0] for c in dl_claims if c.claim_id in gold_label]
    ev["unsupported_claim_rate_human"] = (
        M.metric(sum(x != "SUPPORTED" for x in judged) / len(judged), len(judged),
                 reason=f"{len(judged)} of {len(dl_claims)} delivered claims have a gold label; {CLAIM_PROXY_NOTE}")
        if judged else M.not_computable("no delivered claim has a gold label (expected_claims or judgements)"))
    prec_items, rec_items, doc_ok, page_ok, region_hit, region_iou = [], [], [], [], [], []
    per_q_cprec: dict[str, Optional[float]] = {}
    for q, v in ok.items():
        g = golds[q]
        units = g.evidence_units()
        cites = delivered_citations(v)
        if not v.claims and not v.citations:
            continue
        hits = []
        for c in cites:
            hit = any((c.filename, p) in units for p in c.pages)
            hits.append(float(hit))
            gold_files = {f for f, _ in units}
            if c.filename in gold_files:
                doc_ok.append(1.0)
                page_ok.append(float(hit))
                if hit:
                    gb = [e.bbox for e in g.evidence if e.filename == c.filename and e.page in c.pages and e.bbox]
                    if gb and c.bboxes:
                        best = max((M.bbox_overlap(a, b) for a in c.bboxes for b in gb), key=lambda t: t[0])
                        region_iou.append(best[0])
                        region_hit.append(float(best[1] >= 0.5))
            else:
                doc_ok.append(0.0)
        prec_items += hits
        per_q_cprec[q] = sum(hits) / len(hits) if hits else None
        ans_units = _gold_units(g, corpus, ("answer",))
        if g.answerable and ans_units and not v.abstained:
            cov = {(c.filename, p) for c in cites for p in c.pages}
            rec_items.append(len(set(ans_units) & cov) / len(ans_units))
    ev["citation_precision"] = M.mean_metric(prec_items, "no delivered citations")
    ev["citation_recall"] = M.mean_metric(rec_items, "no answered, answerable question with gold answer pages")
    ev["citation_document_correctness"] = M.mean_metric(doc_ok, "no delivered citations")
    ev["citation_page_correctness"] = M.mean_metric(page_ok, "no delivered citation to a gold document")
    ev["citation_region_correctness"] = M.mean_metric(region_hit, "no gold evidence bbox matched a correct-page "
                                                                  "citation with a bbox", mean_iou=(
        sum(region_iou) / len(region_iou) if region_iou else None))
    if any(c.valid is not None for v in ok.values() for c in v.citations):
        gold_bad, rejected = [], []
        for q, v in ok.items():
            units = golds[q].evidence_units()
            for c in v.citations:
                if c.valid is None:
                    continue
                gold_bad.append(not any((c.filename, p) in units for p in c.pages))
                rejected.append(not c.valid)
        ev["citation_validation_vs_gold"] = M.binary_pr(gold_bad, rejected) | {
            "note": "positive = the citation's page is not a gold evidence page; predicted = the validator marked "
                    "it invalid. The validator checks existence/region/support, not gold relevance, so this is "
                    "an agreement measure"}
    res["evidence_and_citations"] = ev

    # ---- verification
    ver: dict[str, Any] = {}
    pairs = [(gold_label[c.claim_id][0], c.status) for c in verified if c.claim_id in gold_label]
    sources = {"expected_claims": sum(1 for c in verified if gold_label.get(c.claim_id, ("", ""))[1] ==
                                      "expected_claims"),
               "judgements": sum(1 for c in verified if gold_label.get(c.claim_id, ("", ""))[1] == "judgements"),
               "unlabelled": sum(1 for c in verified if c.claim_id not in gold_label)}
    ver["claim_classification"] = (
        M.classification_report([a for a, _ in pairs], [b for _, b in pairs],
                                ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]) | {
            "label_sources": sources, "note": CLAIM_PROXY_NOTE}
        if pairs else M.not_computable("no verified system claim has a gold label (no expected_claims matched and "
                                       "no claim judgement)", label_sources=sources))
    ver["expected_claim_recall"] = M.mean_metric(
        exp_recall, "no question with SUPPORTED expected claims has generated claims",
        note="share of SUPPORTED expected claims matched by a generated claim (" + CLAIM_PROXY_NOTE + ")")
    interp, interp_fine, src_rec = [], [], []
    for q, v in ok.items():
        g = golds[q]
        if g.conflict is None or (corpus is not None and not g.conflict_filenames() <= corpus):
            continue
        gold_units = {(x.filename, x.page) for x in g.conflict.sources}
        found = {tuple(u) for c in v.conflicts for u in c["units"]}
        src_rec.append(len(gold_units & found) / len(gold_units))
        if not v.conflicts:
            interp.append(0.0)
            interp_fine.append(0.0)
            continue
        sys_resolved = all(c["resolved"] for c in v.conflicts)
        interp.append(float(sys_resolved == g.conflict.resolved))
        kinds = {M.conflict_kind(c["resolution"]) if c["resolved"] else "unresolved" for c in v.conflicts}
        interp_fine.append(float(g.conflict.interpretation in kinds))
    why = "no question with a conflict annotation whose sources are in this corpus has an output"
    ver["conflict_interpretation_accuracy"] = M.mean_metric(
        interp, why, note="resolved vs unresolved matches the gold interpretation (no detected conflict = wrong)")
    ver["conflict_interpretation_accuracy_fine"] = M.mean_metric(
        interp_fine, why, note="the gold interpretation (e.g. different_period) is among the system's recorded "
                               "resolutions (keyword mapping of the verifier's resolution text)")
    ver["conflict_source_recall"] = M.mean_metric(src_rec, why, note="share of gold conflict source pages that "
                                                                      "appear in the system's conflict records")
    gold_c, pred_c, pred_any = [], [], []
    for q, v in ok.items():
        if v.conflicts_unresolved is None:
            continue
        g = golds[q]
        conflict_files = g.conflict_filenames()
        expected = g.expected_conflict and (corpus is None or conflict_files <= corpus)
        gold_c.append(expected)
        pred_c.append(v.conflicts_unresolved > 0)
        pred_any.append(v.conflicts_unresolved + (v.conflicts_resolved or 0) > 0)
    ver["contradiction_detection"] = M.binary_pr(gold_c, pred_c) | {
        "definition": "question level; predicted = at least one UNRESOLVED conflict; gold = expected_conflict "
                      "with every conflict-role document in this corpus"}
    ver["conflict_any_detection"] = M.binary_pr(gold_c, pred_any) | {
        "definition": "as above, counting resolved (explained) conflicts too"}
    res["verification"] = ver

    # ---- abstention + calibration
    should, did, corr = [], [], []
    for q, v in ok.items():
        if v.abstained is None:
            continue
        g = golds[q]
        if not_applicable(g, corpus):
            continue
        should.append(not g.answerable)
        did.append(bool(v.abstained))
        corr.append(None if v.abstained else answer_correct(v.answer_delivered, g, f1_threshold))
    ab = M.abstention_metrics(should, did, corr)
    excluded = sorted(q for q in ok if not_applicable(golds[q], corpus))
    if excluded:
        ab["excluded_questions"] = {"questions": excluded, "reason": "contradictory in the full corpus, but a "
                                    "conflicting source is not in this corpus: the gold answer type does not apply"}
    scored = [(v.answer_score, answer_correct(v.answer_generated, golds[q], f1_threshold))
              for q, v in ok.items() if v.verified and v.answer_score is not None and v.claims]
    scored = [(s, float(c)) for s, c in scored if c is not None]
    if scored:
        s, y = [a for a, _ in scored], [b for _, b in scored]
        ab["ece_uncalibrated_score"] = M.metric(ece(s, y), len(s), reason="uncalibrated-heuristic-v1 answer score "
                                                "vs correctness of the generated answer (questions with claims)")
        ab["brier_uncalibrated_score"] = M.metric(brier(s, y), len(s))
        ab["reliability_uncalibrated"] = reliability_bins(s, y)
        if calibrate:
            qids = [q for q, v in ok.items() if v.verified and v.answer_score is not None and v.claims
                    and answer_correct(v.answer_generated, golds[q], f1_threshold) is not None]
            groups = document_groups([golds[q] for q in qids])
            ab["calibration_cv_isotonic"] = cross_validated_calibration(s, y, method="isotonic", groups=groups)
            ab["calibration_cv_platt"] = cross_validated_calibration(s, y, method="platt", groups=groups)
    else:
        why = "no verified answer with claims and a score (basic RAG / no verification have no score)"
        ab["ece_uncalibrated_score"] = M.not_computable(why)
        ab["brier_uncalibrated_score"] = M.not_computable(why)
    ab["correctness_rule"] = PROXY_NOTE.format(t=f1_threshold)
    res["abstention"] = ab

    # ---- performance
    def tvals(key):
        return [v.timings_s.get(key) for v in ok.values() if v.timings_s.get(key) is not None]
    perf = {k: M.latency_summary(tvals(k), f"stage '{k}' not run or not recorded")
            for k in ("retrieval", "generation", "verification")}
    perf["generation_uncached"] = M.latency_summary(
        [v.timings_s.get("generation") for v in ok.values() if v.llm_calls and not v.cache_hits],
        "every generation was a cache replay or not run")
    perf["total"] = M.latency_summary([sum(x for x in (v.timings_s.get(k) for k in ("retrieval", "generation",
                                                                                   "verification")) if x)
                                       for v in ok.values()])
    perf["input_tokens"] = M.mean_metric([v.input_tokens for v in ok.values()], "no token counts")
    perf["output_tokens"] = M.mean_metric([v.output_tokens for v in ok.values()], "no token counts")
    perf["llm_calls_total"] = sum(v.llm_calls for v in ok.values())
    perf["llm_cache_hits_total"] = sum(v.cache_hits for v in ok.values())
    perf["api_cost"] = M.not_computable(COST_REASON)
    res["performance"] = perf

    # ---- per category + rows
    by_cat: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    by_type: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    by_tag: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for q, v in run.items():
        g = golds[q]
        units = _gold_units(g, corpus)
        row = {"question_id": q, "category": g.category.value, "answer_type": g.answer_type.value,
               "tags": ";".join(g.tags), "answerable": g.answerable, "ok": v.ok,
               "error": v.error, "abstained": v.abstained, "answer_score": v.answer_score,
               "n_claims": len(v.claims), "n_supported": sum(c.status == "SUPPORTED" for c in v.claims),
               "unresolved_conflicts": v.conflicts_unresolved, "citation_precision": per_q_cprec.get(q),
               "t_retrieval": v.timings_s.get("retrieval"), "t_generation": v.timings_s.get("generation"),
               "t_verification": v.timings_s.get("verification"), "llm_cache_hits": v.cache_hits}
        if v.ok and g.answerable and v.answer_delivered is not None:
            gt = [g.gold_answer or "", *g.answer_aliases]
            row["exact_match"] = M.exact_match(v.answer_delivered, gt)
            row["token_f1"] = round(M.token_f1(v.answer_delivered, gt), 4)
            if g.numeric_answer is not None:
                n = g.numeric_answer
                row["numeric_correct"] = M.numeric_correct(v.answer_delivered, n.value, n.unit, n.abs_tolerance,
                                                           n.rel_tolerance)
        if v.ok and units and g.answerable and "retrieval" in v.stages:
            ranked = [e.units for e in v.evidence]
            row["recall@5"] = M.recall_at_k(ranked, units, 5)
            row["rr"] = M.reciprocal_rank(ranked, units)
        if v.ok and v.abstained is not None and not not_applicable(g, corpus):
            row["abstention_correct"] = bool(v.abstained) == (not g.answerable)
            row["correct_delivered"] = None if v.abstained else answer_correct(v.answer_delivered, g, f1_threshold)
        rows.append(row)
        for k in ("exact_match", "token_f1", "numeric_correct", "abstention_correct", "recall@5"):
            if row.get(k) is not None:
                by_cat[g.category.value][k].append(float(row[k]))
                by_type[g.answer_type.value][k].append(float(row[k]))
                for t in g.tags:
                    by_tag[t][k].append(float(row[k]))
    res["by_category"] = {c: {k: M.mean_metric(vals, "n/a") for k, vals in d.items()} for c, d in by_cat.items()}
    res["by_answer_type"] = {c: {k: M.mean_metric(vals, "n/a") for k, vals in d.items()} for c, d in by_type.items()}
    res["by_tag"] = {c: {k: M.mean_metric(vals, "n/a") for k, vals in d.items()} for c, d in by_tag.items()}
    return res, rows


# --------------------------------------------------------------------------- processing metrics
def _page_plain_text(doc_dir: Path, page: int) -> Optional[str]:
    from trustqa.chunking.chunker import order_items
    from trustqa.evaluation.transforms import _table_lines
    from trustqa.io.jsonl import read_jsonl
    from trustqa.schemas.schema import ElementRecord, TableRecord

    if not (doc_dir / "elements.jsonl").exists():
        return None
    els = [e for e in read_jsonl(doc_dir / "elements.jsonl", model=ElementRecord).records
           if e.provenance.page_num == page]
    tabs = [t for t in read_jsonl(doc_dir / "tables.jsonl", model=TableRecord).records
            if page in t.content.structured_data.page_nums]
    parts = []
    for it in order_items(els, [t for t in tabs if t.content.structured_data.page_nums[0] == page]):
        if isinstance(it, TableRecord):
            parts += _table_lines(it, page, it.content.structured_data.page_nums[0])
        else:
            parts.append(it.content.text_representation)
    for t in tabs:          # continuation pages of multipage tables
        if t.content.structured_data.page_nums[0] != page:
            parts += _table_lines(t, page, t.content.structured_data.page_nums[0])
    return "\n".join(parts)


def _system_tables(doc_dir: Path, page: int) -> list[list[list[Optional[str]]]]:
    from trustqa.io.jsonl import read_jsonl
    from trustqa.schemas.schema import TableRecord

    p = doc_dir / "tables.jsonl"
    if not p.exists():
        return []
    found = []
    for t in read_jsonl(p, model=TableRecord).records:
        d = t.content.structured_data
        if page not in d.page_nums:
            continue
        prov = [x for x in t.provenance if x.page_num == page]
        y = prov[0].bbox[1] if prov and prov[0].bbox else 0.0
        first = d.page_nums[0]
        cells = [c for c in d.cells if (c.page_num or first) == page or (c.is_header and page == first)]
        if cells:
            rows = sorted({c.row for c in cells})
            grid = [[None] * d.n_cols for _ in rows]
            for c in cells:
                if c.col < d.n_cols:
                    grid[rows.index(c.row)][c.col] = c.raw_text
        else:
            grid = [list(r) for r in [*d.header_rows, *d.rows]]
        found.append((y, grid))
    return [g for _, g in sorted(found, key=lambda x: x[0])]


def evaluate_processing(references, documents: Optional[dict], extracted_dir: Optional[Path]) -> dict[str, Any]:
    from trustqa.evaluation.references import ExtractionFailureReference, TableReference, TranscriptionReference

    out: dict[str, Any] = {}
    if not references:
        why = "no processing references supplied (references in the dataset manifest; Part V §4 manually checked)"
        return {k: M.not_computable(why) for k in ("cer", "wer", "table_structure", "extraction_failure_detection")}
    if documents is None or extracted_dir is None:
        return {"error": "workspace documents not available"}

    def doc_dir(fn):
        d = (documents.get(fn) or {}).get("doc_id")
        return Path(extracted_dir) / d if d else None

    ce = [0, 0]
    we = [0, 0]
    per_page_cer, missing = [], []
    for r in [r for r in references if isinstance(r, TranscriptionReference)]:
        dd = doc_dir(r.filename)
        hyp = _page_plain_text(dd, r.page) if dd else None
        if hyp is None:
            missing.append(f"{r.filename} p.{r.page}")
            hyp = ""
        e, n = M.cer(hyp, r.reference_text)
        ce[0] += e
        ce[1] += n
        per_page_cer.append(e / n if n else 0.0)
        e, n = M.wer(hyp, r.reference_text)
        we[0] += e
        we[1] += n
    out["cer"] = (M.metric(ce[0] / ce[1], len(per_page_cer), per_item=per_page_cer,
                           reason="micro CER = total edits / total reference characters; ci over per-page CER",
                           missing_pages=missing) if ce[1] else M.not_computable("no transcription references"))
    out["wer"] = (M.metric(we[0] / we[1], len(per_page_cer), reason="micro WER") if we[1]
                  else M.not_computable("no transcription references"))
    tabs = [r for r in references if isinstance(r, TableReference)]
    if tabs:
        acc, shape = [], []
        for r in tabs:
            dd = doc_dir(r.filename)
            sys_t = _system_tables(dd, r.page) if dd else []
            res = M.table_structure(sys_t[r.table_index] if r.table_index < len(sys_t) else None, r.rows)
            acc.append(res["cell_accuracy"])
            shape.append(float(res["shape_match"]))
        out["table_structure"] = M.metric(sum(acc) / len(acc), len(acc), per_item=acc,
                                          reason="mean position-wise cell accuracy (missing table = 0)",
                                          shape_match_rate=sum(shape) / len(shape))
    else:
        out["table_structure"] = M.not_computable("no table references")
    fails = [r for r in references if isinstance(r, ExtractionFailureReference)]
    if fails:
        from trustqa.io.jsonl import read_jsonl
        from trustqa.schemas.schema import ElementRecord, PageRecord, TableRecord

        gold, pred = [], []
        for r in fails:
            dd = doc_dir(r.filename)
            flagged = False
            if dd and (dd / "pages.jsonl").exists():
                ws = [w for p in read_jsonl(dd / "pages.jsonl", model=PageRecord).records if p.page_num == r.page
                      for w in p.warnings]
                ws += [w for e in read_jsonl(dd / "elements.jsonl", model=ElementRecord).records
                       if e.provenance.page_num == r.page for w in e.provenance.extraction_warnings]
                ws += [w for t in read_jsonl(dd / "tables.jsonl", model=TableRecord).records for p in t.provenance
                       if p.page_num == r.page for w in p.extraction_warnings]
                flagged = any(w.severity.value in ("warning", "error") for w in ws)
            else:
                flagged = True        # the document failed outright: that is detected
            gold.append(r.failed)
            pred.append(flagged)
        out["extraction_failure_detection"] = M.binary_pr(gold, pred) | {
            "definition": "system flag = any warning/error-severity extraction warning on the page"}
    else:
        out["extraction_failure_detection"] = M.not_computable("no extraction_failure references")
    return out


def ingestion_timings(documents: Optional[dict]) -> dict[str, Any]:
    if not documents:
        return M.not_computable("workspace documents not available")
    stages: dict[str, list[float]] = defaultdict(list)
    for d in documents.values():
        if d.get("copied_from"):
            continue
        for k, v in (d.get("timings_s") or {}).items():
            stages[k].append(v)
        if d.get("wall_s") is not None:
            stages["document_wall"].append(d["wall_s"])
    out = {k: M.latency_summary(v) for k, v in stages.items()}
    out["ocr_note"] = ("'ocr' = TrustQA's own Tesseract stage; OCR done INSIDE Docling (docling_ocr) is part of "
                       "'docling_parse' and cannot be separated")
    return out


# --------------------------------------------------------------------------- comparisons
_PAIRED = ("exact_match", "token_f1", "numeric_correct", "abstention_correct", "recall@5", "rr", "citation_precision")


def compare(rows_by_variant: dict[str, list[dict]]) -> list[dict]:
    out = []
    for ab in ABLATIONS:
        present = [v for v in ab.variants if v in rows_by_variant]
        entry = {"ablation": ab.number, "title": ab.title, "variants": list(ab.variants), "changes": ab.changes,
                 "note": ab.note}
        if len(present) < len(ab.variants):
            entry["status"] = f"not computable: variants not run: {sorted(set(ab.variants) - set(present))}"
            out.append(entry)
            continue
        ref = ab.variants[-1]
        rref = {r["question_id"]: r for r in rows_by_variant[ref] if r["ok"]}
        entry["reference"] = ref
        entry["differences"] = {}
        for other in ab.variants[:-1]:
            ro = {r["question_id"]: r for r in rows_by_variant[other] if r["ok"]}
            d = {}
            for k in _PAIRED:
                qs = [q for q in sorted(set(ro) & set(rref)) if ro[q].get(k) is not None and rref[q].get(k) is not None]
                d[k] = M.paired_difference([float(ro[q][k]) for q in qs], [float(rref[q][k]) for q in qs]) \
                    if qs else M.not_computable("no paired questions")
            entry["differences"][f"{ref} - {other}"] = d
        out.append(entry)
    return out


# --------------------------------------------------------------------------- main
def evaluate_run(run_dir: Path, dataset: DatasetManifest, *, variants: Optional[Sequence[str]] = None,
                 f1_threshold: float = 0.5, calibrate: bool = True, write: bool = True) -> dict[str, Any]:
    run_dir = Path(run_dir)
    manifest = read_json(run_dir / "manifest.json")
    if manifest is None:
        raise FileNotFoundError(f"no run manifest in {run_dir}")
    golds_list, gold_info = scoring_gold(dataset)       # adjudicated when there is a second annotator
    golds = {g.question_id: g for g in golds_list}
    from trustqa.ids import sha256_file

    gold_hash = sha256_file(dataset.gold)
    result: dict[str, Any] = {
        "run_id": manifest["run_id"], "git": manifest.get("git"), "environment": manifest.get("environment"),
        "dataset": {"gold_sha256_now": gold_hash, "gold_sha256_at_run": manifest["dataset"]["gold_sha256"],
                    "gold_changed_since_run": gold_hash != manifest["dataset"]["gold_sha256"],
                    "synthetic": manifest["dataset"].get("synthetic"), "questions": len(golds)},
        "f1_threshold": f1_threshold, "correctness_rule": PROXY_NOTE.format(t=f1_threshold),
        "ground_truth": "human annotation (primary"
                        + (", adjudicated" if gold_info["annotators"] == 2 else ", single annotator") + "); no "
                        "LLM-as-judge is used; automatic proxies are labelled",
        "limitation": f"pilot of {len(golds)} questions on the user's documents: report sample sizes; results do not "
                      "support broad generalisation",
        "answer_types": dict(sorted(Counter(g.answer_type.value for g in golds_list)
                                    .items())),
        "variants": {}}
    result["annotator_agreement"] = gold_info["agreement"]
    result["adjudication"] = gold_info["adjudication"]

    judgements_by_source: dict[str, dict[str, str]] = {}
    jcount = 0
    if dataset.claim_judgements:
        from trustqa.evaluation.references import load_judgements

        per_claim: dict[tuple, list[str]] = defaultdict(list)
        for p in dataset.claim_judgements:
            js, _ = load_judgements(p)
            for j in js:
                if j.run_id == manifest["run_id"]:
                    per_claim[(j.variant, j.claim_id)].append(j.label)
                    jcount += 1
        for (var, cid), labels in per_claim.items():
            judgements_by_source.setdefault(var, {})[cid] = labels[0]
        multi = [(a, b) for labels in per_claim.values() if len(labels) >= 2 for a, b in [labels[:2]]]
        result["claim_judgement_agreement"] = (M.cohen_kappa([a for a, _ in multi], [b for _, b in multi])
                                               if multi else M.not_computable("each claim judged by one annotator"))
    result["claim_judgements"] = jcount

    names = list(variants or manifest["variants"].keys())
    rows_by_variant = {}
    for name in names:
        info = manifest["variants"].get(name)
        if info is None:
            result["variants"][name] = {"status": "not run"}
            continue
        docs = _workspace_docs(manifest, info["workspace"])
        corpus = set(docs) if docs is not None else None
        v = VARIANTS[name]
        source = v.base if v.kind in ("verify_replay", "derived") else name
        views = load_views(run_dir, name)
        res, rows = evaluate_variant(views, golds, corpus=corpus, f1_threshold=f1_threshold,
                                     judgements=judgements_by_source.get(source), calibrate=calibrate)
        res["kind"] = info["kind"]
        res["workspace"] = info["workspace"]
        res["observed_models"] = _observed_models(run_dir, name)
        result["variants"][name] = res
        rows_by_variant[name] = rows
    result["ablations"] = compare(rows_by_variant)

    refs = None
    if dataset.references:
        from trustqa.evaluation.references import load_references

        refs, _ = load_references(dataset.references)
    result["processing"] = {}
    for ws_name, ws in (manifest.get("workspaces") or {}).items():
        docs = read_json(Path(ws["path"]) / "documents.json")
        result["processing"][ws_name] = {
            "metrics": evaluate_processing(refs, docs, Path(ws["path"]) / "extracted"),
            "ingestion_timings": ingestion_timings(docs),
            "failed_documents": sorted(f for f, d in (docs or {}).items()
                                       if d.get("status") == "failed" or d.get("index_error"))}
    if write:
        out = run_dir / "evaluation"
        atomic_write_json(out / "metrics.json", result)
        with open(out / "per_question.csv", "w", newline="", encoding="utf-8") as fh:
            keys = sorted({k for rows in rows_by_variant.values() for r in rows for k in r})
            w = csv.DictWriter(fh, fieldnames=["variant", *keys])
            w.writeheader()
            for name, rows in rows_by_variant.items():
                for r in rows:
                    w.writerow({"variant": name, **r})
        from trustqa.evaluation.report import render_markdown

        (out / "report.md").write_text(render_markdown(result), encoding="utf-8")
    return result


def _observed_models(run_dir: Path, variant: str) -> dict[str, list]:
    seen: dict[str, set] = defaultdict(set)
    for o in _outputs(run_dir, variant).values():
        gen = o.get("generated") or {}
        extra = (gen.get("generation") or {}).get("extra_params") or {}
        if extra.get("model_digest"):
            seen["llm_digest"].add(str(extra["model_digest"]))
        if extra.get("ollama_version"):
            seen["ollama_version"].add(str(extra["ollama_version"]))
        if o.get("baseline", {}).get("model_digest"):
            seen["llm_digest"].add(o["baseline"]["model_digest"])
        for k, m in ((o.get("retrieval") or {}).get("models") or {}).items():
            seen[f"{k}_revision"].add(str(m.get("revision")))
        nli = (o.get("report") or {}).get("nli") or {}
        if nli.get("revision"):
            seen["nli_revision"].add(str(nli["revision"]))
    return {k: sorted(v) for k, v in seen.items()}
