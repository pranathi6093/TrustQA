"""Plain-language summary of an evaluated run (after ``run_eval.py evaluate``), as Markdown.

    python scripts/eval_summary.py data/eval/runs/live1 [--answers answers.md]

Each question lands in one bucket:
  * answerable questions: answered correctly / answered wrongly / declined (a missed answer)
  * questions that should be declined (unanswerable, false premise): correctly declined / answered anyway
  * contradictory questions: the sources disagree, so the right behaviour is to answer AND flag the conflict:
    flagged / not flagged
"Correct" is the framework's automatic proxy (numeric match for numeric gold, else exact match or token F1
>= 0.5), not a human judgement; ``--answers`` writes every answer next to the gold answer for a hand check.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustqa.evaluation.evaluate import load_views  # noqa: E402
from trustqa.evaluation.gold import load_gold  # noqa: E402
from trustqa.evaluation.views import delivered_citations  # noqa: E402

VARIANTS = ("live_demo", "live_demo_no_verification")


def _b(v: str) -> bool | None:
    return {"True": True, "False": False}.get(v)


def buckets(rows: list[dict]) -> Counter:
    c: Counter = Counter()
    for r in rows:
        if _b(r["ok"]) is not True:
            c["error"] += 1
            continue
        t, abst = r["answer_type"], _b(r["abstained"])
        if t == "answerable":
            c["declined (missed)" if abst else
              ("correct" if _b(r.get("correct_delivered", "")) else "wrong")] += 1
        elif t == "contradictory":
            flagged = int(float(r.get("unresolved_conflicts") or 0)) > 0
            c["conflict flagged" if flagged else "conflict not flagged"] += 1
        else:
            c["correctly declined" if abst else "answered anyway"] += 1
    return c


def _m(d: dict, *path: str) -> str:
    for p in path:
        d = (d or {}).get(p) or {}
    if not d.get("computable"):
        return "n/a"
    ci = d.get("ci95")
    return f"{d['value']:.2f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "") + f" (n = {d['n']})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--gold", type=Path, default=ROOT / "data" / "eval" / "gold" / "questions.jsonl")
    a = ap.parse_args(argv)
    ev = a.run_dir / "evaluation"
    metrics = json.loads((ev / "metrics.json").read_text(encoding="utf-8"))
    with open(ev / "per_question.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    print(f"## Live evaluation `{metrics['run_id']}` (commit {(metrics.get('git') or {}).get('commit', '?')[:7]})\n")
    print(metrics["correctness_rule"] + "\n")
    order = ["correct", "wrong", "declined (missed)", "correctly declined", "answered anyway", "conflict flagged",
             "conflict not flagged", "error"]
    print("| Bucket | " + " | ".join(VARIANTS) + " |\n| --- |" + " --- |" * len(VARIANTS))
    counts = {v: buckets([r for r in rows if r["variant"] == v]) for v in VARIANTS}
    for k in order:
        if any(counts[v][k] for v in VARIANTS):
            print(f"| {k} | " + " | ".join(str(counts[v][k]) for v in VARIANTS) + " |")
    print("\n| Metric | " + " | ".join(VARIANTS) + " |\n| --- |" + " --- |" * len(VARIANTS))
    for label, path in [("retrieval recall@5", ("retrieval", "recall@5")), ("retrieval MRR", ("retrieval", "mrr")),
                        ("numerical accuracy", ("answer", "numerical_accuracy")),
                        ("abstention accuracy", ("abstention", "abstention_accuracy")),
                        ("coverage (answered)", ("abstention", "coverage")),
                        ("selective accuracy", ("abstention", "selective_accuracy")),
                        ("citation precision", ("evidence_and_citations", "citation_precision")),
                        ("citation page correctness", ("evidence_and_citations", "citation_page_correctness")),
                        ("citation recall", ("evidence_and_citations", "citation_recall"))]:
        print(f"| {label} | " + " | ".join(_m(metrics["variants"].get(v, {}), *path) for v in VARIANTS) + " |")
    perf = (metrics["variants"].get("live_demo") or {}).get("performance") or {}
    print("\nseconds per question:", {k: round((perf.get(k) or {}).get("mean_s") or 0, 1) for k in
                                     ("retrieval", "generation", "verification", "total")},
          "| LLM calls:", perf.get("llm_calls_total"))

    if a.answers:
        golds, _ = load_gold(a.gold)
        g = {q.question_id: q for q in golds}
        by_q = {(r["variant"], r["question_id"]): r for r in rows}
        lines = [f"# Answers in run {metrics['run_id']}\n"]
        views = {v: load_views(a.run_dir, v) for v in VARIANTS}
        for qid in sorted(g):
            q = g[qid]
            lines.append(f"## {qid} ({q.answer_type.value}, {q.category.value})\n\n**Q:** {q.question}\n\n"
                         f"**Gold:** {q.gold_answer}  \n**Gold pages:** "
                         + ", ".join(f"{e.filename} p{e.page}" for e in q.evidence) + "\n")
            for v in VARIANTS:
                view, r = views[v].get(qid), by_q.get((v, qid), {})
                if view is None:
                    lines.append(f"- **{v}:** not run\n")
                    continue
                cites = ", ".join(f"{c.filename} p{'/'.join(map(str, c.pages))}" for c in delivered_citations(view))
                lines.append(f"- **{v}:** abstained={view.abstained}, proxy_correct={r.get('correct_delivered')}, "
                             f"conflicts={view.conflicts_unresolved}, cites: {cites or '-'}\n\n  > "
                             + (view.answer_delivered or "(no answer)").replace("\n", "\n  > ") + "\n")
        a.answers.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
