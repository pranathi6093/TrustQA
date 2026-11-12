"""Markdown report for one evaluated run (Phase 8). Reports only what ``evaluate_run`` measured."""

from __future__ import annotations

from typing import Any


def _fmt(m: Any) -> str:
    if not isinstance(m, dict) or "computable" not in m:
        return "" if m is None else str(m)
    if not m.get("computable"):
        return f"not computable ({m.get('reason')})"
    v = m.get("value")
    s = f"{v:.3f}" if isinstance(v, float) else str(v)
    if m.get("ci95"):
        s += f" [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"
    return s + f" (n={m.get('n')})"


def _table(title: str, metrics: dict) -> list[str]:
    lines = [f"#### {title}", "", "| Metric | Value [95% CI] (n) |", "| --- | --- |"]
    for k, m in metrics.items():
        if isinstance(m, dict) and "computable" in m:
            extra = ""
            for key in ("precision", "recall", "f1", "macro_f1", "mean_iou", "shape_match_rate", "median_s",
                        "p90_s"):
                if m.get(key) is not None:
                    extra += f"; {key} {m[key]:.3f}"
            lines.append(f"| {k} | {_fmt(m)}{extra} |")
        elif isinstance(m, (int, float, str)) and k not in ("note",):
            lines.append(f"| {k} | {m} |")
    if metrics.get("note"):
        lines += ["", f"_{metrics['note']}_"]
    return lines + [""]


def render_markdown(r: dict) -> str:
    env = r.get("environment") or {}
    git = r.get("git") or {}
    ds = r["dataset"]
    L = [f"# TrustQA evaluation report — run `{r['run_id']}`", ""]
    if ds.get("synthetic"):
        L += ["> **SYNTHETIC DATA.** This run uses synthetic test documents and synthetic gold labels. Its numbers "
              "say nothing about TrustQA's quality on real documents.", ""]
    L += ["## Setup", "",
          f"- Questions in gold file: {ds['questions']}; gold SHA-256 at run `{ds['gold_sha256_at_run'][:16]}…`"
          + (" — **the gold file changed after the run** (labels corrected; the pipeline never saw them)"
             if ds.get("gold_changed_since_run") else ""),
          f"- Git commit `{git.get('commit')}`" + (" (working tree had uncommitted changes)" if git.get("dirty") else ""),
          f"- Python {env.get('python')}, {env.get('platform')}, Tesseract {env.get('tesseract')}",
          f"- Ground truth: {r.get('ground_truth')}.",
          f"- **{r.get('correctness_rule')}**",
          f"- Limitation: {r.get('limitation')}.",
          f"- Answer types in the gold: {r.get('answer_types')}",
          "- Scores are `uncalibrated-heuristic-v1` (not probabilities); thresholds are initial, uncalibrated values.",
          "- 95% intervals: percentile bootstrap over questions (2,000 resamples, seed 42). With ~50 questions they "
          "are wide; differences inside them are not evidence of an effect.", ""]
    ag = r.get("annotator_agreement", {})
    L += ["## Annotation", ""]
    if not ag.get("computable"):
        L += [f"- Annotators: {ag.get('annotators')} ({', '.join(ag.get('primary_annotators', []))}). "
              f"Agreement: {ag.get('reason')}", ""]
    else:
        L += [f"- Two annotators, {ag['overlap']} questions in common.",
              f"- Cohen's kappa: answerable {_fmt(ag['answerable_kappa'])}; category {_fmt(ag['category_kappa'])}; "
              f"expected conflict {_fmt(ag['expected_conflict_kappa'])}",
              f"- Evidence page Jaccard (mean): {ag['evidence_page_jaccard_mean']}", ""]
    adj = r.get("adjudication") or {}
    if ag.get("annotators") == 2:
        L += [f"- Disagreements: {len(adj.get('disagreements', {}))}; adjudicated before scoring: "
              f"{len(adj.get('decisions', {}))} ({adj.get('decisions')})"]
    L += [f"- Post-run claim judgements for this run: {r.get('claim_judgements', 0)} (fallback labels; gold "
          "expected_claims are matched by an automatic alignment)", ""]
    for name, v in r["variants"].items():
        L += [f"## Variant `{name}`", ""]
        if "coverage_of_run" not in v:
            L += [f"{v.get('status')}", ""]
            continue
        c = v["coverage_of_run"]
        L += [f"kind `{v['kind']}`, workspace `{v['workspace']}`; outputs {c['outputs']}/{c['gold_questions']}, "
              f"ok {c['ok']}, errors {len(c['errors'])} {c['errors'] or ''}; observed models {v.get('observed_models')}",
              ""]
        L += _table("Retrieval (page-level relevance)", v["retrieval"])
        L += _table("Answer quality", v["answer"])
        L += _table("Evidence and citations", v["evidence_and_citations"])
        L += _table("Verification", v["verification"])
        ab = {k: x for k, x in v["abstention"].items() if k != "reliability_uncalibrated"}
        for k in ("calibration_cv_isotonic", "calibration_cv_platt"):
            if isinstance(ab.get(k), dict) and ab[k].get("computable"):
                ab[k] = ab[k] | {"reason": f"{ab[k]['method']}; Brier {ab[k]['brier']:.3f}; LABELLED PILOT, not "
                                           "applied to FinalAnswer.confidence"}
        L += _table("Abstention and calibration", ab)
        L += [f"_Correctness rule: {v['abstention'].get('correctness_rule')}_", ""]
        L += _table("Performance (seconds per question)", v["performance"])
        for key, title in (("by_answer_type", "By answer type"), ("by_tag", "By tag"), ("by_category", "By category")):
            for grp, ms in (v.get(key) or {}).items():
                L += _table(f"{title}: {grp}", ms)
    L += ["## Ablations (paired, reference minus other)", ""]
    for a in r.get("ablations", []):
        L += [f"### {a['ablation']}. {a['title']}", "", f"**Changes:** {a.get('changes', '')}", ""]
        if a.get("status"):
            L += [a["status"], ""]
            continue
        for pair, d in a["differences"].items():
            L += _table(pair, d)
        if a.get("note"):
            L += [f"_{a['note']}_", ""]
    L += ["## Document processing", ""]
    for ws, p in r.get("processing", {}).items():
        L += _table(f"Workspace `{ws}`", p["metrics"]) if isinstance(p.get("metrics"), dict) else []
        L += _table(f"Workspace `{ws}` ingestion timings", {k: x for k, x in (p["ingestion_timings"] or {}).items()
                                                            if isinstance(x, dict)})
        if p.get("failed_documents"):
            L += [f"Failed documents: {p['failed_documents']}", ""]
    return "\n".join(L) + "\n"
