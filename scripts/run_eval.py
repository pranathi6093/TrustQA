"""Phase 8 evaluation CLI (a script over the library pipeline; the API is not involved).

  python scripts/run_eval.py variants                                   # list ablations and variants
  python scripts/run_eval.py plan   --manifest data/eval/dataset.yaml [--variants ...] [--default-subsets]
  python scripts/run_eval.py run    --manifest data/eval/dataset.yaml --run-id RUN [--variants trustqa_full]
                                    [--questions Q001 Q002] [--categories scanned] [--default-subsets]
                                    [--limit N] [--until retrieval|generation|verification] [--retry-errors]
  python scripts/run_eval.py status   --run-id RUN
  python scripts/run_eval.py evaluate --manifest data/eval/dataset.yaml --run-id RUN [--f1-threshold 0.5]
  python scripts/run_eval.py export-claims --run-id RUN --variant trustqa_full --out FILE

``plan`` loads no model and estimates runtimes. ``run`` is resumable: re-running the same command skips
finished questions and continues interrupted ones. Runs live in ``data/eval/runs/<run_id>/``; processed
document workspaces in ``data/eval/workspaces/`` (both git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustqa.evaluation.ablations import (  # noqa: E402
    ABLATIONS,
    BASE,
    PROPOSED_SCHEDULE,
    VARIANTS,
    estimate_plan,
    required_variants,
)

RUNS = ROOT / "data" / "eval" / "runs"
WORKSPACES = ROOT / "data" / "eval" / "workspaces"


def _hms(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def cmd_variants(a) -> int:
    for ab in ABLATIONS:
        print(f"{ab.number:>3}. {ab.title}: {' vs '.join(ab.variants)}")
    print()
    for v in VARIANTS.values():
        print(f"{v.name:24} {v.kind:14} workspace={v.workspace:22} {v.title}"
              + (f" (base {v.base})" if v.base else "") + (f" subset={v.default_categories}"
                                                             if v.default_categories else ""))
    return 0


def _pages(documents_dir: Path) -> tuple[int, int]:
    """(pages, pages without a text layer) — a cheap pre-ingestion proxy for scanned pages."""
    import pymupdf

    total = scanned = 0
    for p in sorted(Path(documents_dir).glob("*.pdf")):
        with pymupdf.open(p) as d:
            for pg in d:
                total += 1
                scanned += not pg.get_text().strip()
    return total, scanned


def cmd_plan(a) -> int:
    from trustqa.evaluation.runner import load_run_questions
    from trustqa.evaluation.workspace import load_manifest

    m = load_manifest(a.manifest)
    qs = load_run_questions(m.gold)
    names = required_variants(a.variants or [v.name for v in VARIANTS.values()])
    counts = {}
    for n in names:
        v = VARIANTS[n]
        cats = a.categories or (v.default_categories if a.default_subsets else None)
        sel = [q for q in qs if not cats or q.category in cats]
        counts[n] = min(len(sel), a.limit) if a.limit else len(sel)
    pages, scanned = _pages(m.documents_dir)
    plan = estimate_plan(names, counts, pages=pages, scanned_pages=scanned)
    if a.json:
        print(json.dumps(plan | {"pages": pages, "pages_without_text_layer": scanned,
                                 "schedule": PROPOSED_SCHEDULE}, indent=2))
        return 0
    print(f"questions {len(qs)}; documents {m.documents_dir}: {pages} pages, {scanned} without a text layer")
    print(f"{'variant':24} {'kind':14} {'q':>3} {'LLM':>4} {'estimate':>20}")
    for r in plan["rows"]:
        print(f"{r['variant']:24} {r['kind']:14} {r['questions']:>3} {r['llm_calls']:>4} "
              f"{_hms(r['total']['low_s']):>9} - {_hms(r['total']['high_s']):>8}")
    print(f"TOTAL {_hms(plan['total']['low_s'])} - {_hms(plan['total']['high_s'])}, {plan['llm_calls']} LLM calls")
    print(plan["note"])
    print("\nProposed schedule:")
    for sid, text, vs in PROPOSED_SCHEDULE:
        print(f"  {sid}: {text}  [{', '.join(vs)}]")
    print("\nSources of the per-stage costs:")
    for k, s in plan["sources"].items():
        print(f"  {k}: {s}")
    return 0


def _runner(a):
    from trustqa.evaluation.runner import EvalRunner
    from trustqa.evaluation.workspace import load_manifest
    from trustqa.logging_utils import setup_logging

    setup_logging("INFO")
    m = load_manifest(a.manifest)
    return EvalRunner(RUNS / a.run_id, m, workspace_root=a.workspace_root)


def cmd_run(a) -> int:
    r = _runner(a)
    summary = r.run(a.variants or [BASE], question_ids=a.questions, categories=a.categories,
                    default_subsets=a.default_subsets, limit=a.limit, until=a.until, retry_errors=a.retry_errors,
                    argv=sys.argv)
    print(json.dumps(summary, indent=2))
    return 1 if any(s["errors"] for s in summary.values()) else 0


def cmd_status(a) -> int:
    d = RUNS / a.run_id
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    print(f"run {a.run_id}: git {m['git'].get('commit')} dirty={m['git'].get('dirty')}, "
          f"{m['dataset']['questions']} gold questions")
    for name in m["variants"]:
        files = list((d / name / "questions").glob("*.json"))
        st: dict[str, int] = {}
        for p in files:
            s = json.loads(p.read_text(encoding="utf-8")).get("status")
            st[s] = st.get(s, 0) + 1
        print(f"  {name:24} {st}")
    return 0


def cmd_evaluate(a) -> int:
    from trustqa.evaluation.evaluate import evaluate_run
    from trustqa.evaluation.workspace import load_manifest

    m = load_manifest(a.manifest)
    res = evaluate_run(RUNS / a.run_id, m, variants=a.variants, f1_threshold=a.f1_threshold,
                       calibrate=not a.no_calibration)
    print(f"wrote {RUNS / a.run_id / 'evaluation'}/metrics.json, report.md, per_question.csv")
    for name, v in res["variants"].items():
        c = v.get("coverage_of_run", {})
        print(f"  {name}: ok {c.get('ok')}/{c.get('gold_questions')}, errors {len(c.get('errors', []))}")
    return 0


def cmd_export(a) -> int:
    from trustqa.evaluation.references import export_claims_for_judgement

    d = RUNS / a.run_id / a.variant / "questions"
    outs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))]
    n = export_claims_for_judgement([o for o in outs if o.get("status") == "ok"], a.run_id, a.variant, a.out)
    print(f"wrote {n} claims to {a.out} (fill in 'label' and 'annotator'; the system status is not included)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TrustQA Phase 8 evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("variants")
    for name in ("plan", "run", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", type=Path, default=ROOT / "data" / "eval" / "dataset.yaml")
        p.add_argument("--variants", nargs="*")
        if name != "evaluate":
            p.add_argument("--categories", nargs="*")
            p.add_argument("--default-subsets", action="store_true",
                           help="use each variant's suggested category subset (e.g. scanned for ablation 10)")
            p.add_argument("--limit", type=int)
            p.add_argument("--json", action="store_true")
        if name != "plan":
            p.add_argument("--run-id", required=True)
    run = sub.choices["run"]
    run.add_argument("--questions", nargs="*")
    run.add_argument("--until", default="verification", choices=["retrieval", "generation", "verification"])
    run.add_argument("--retry-errors", action="store_true")
    run.add_argument("--workspace-root", type=Path, default=WORKSPACES)
    ev = sub.choices["evaluate"]
    ev.add_argument("--f1-threshold", type=float, default=0.5)
    ev.add_argument("--no-calibration", action="store_true")
    st = sub.add_parser("status")
    st.add_argument("--run-id", required=True)
    ex = sub.add_parser("export-claims")
    ex.add_argument("--run-id", required=True)
    ex.add_argument("--variant", default=BASE)
    ex.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"variants": cmd_variants, "plan": cmd_plan, "run": cmd_run, "status": cmd_status,
            "evaluate": cmd_evaluate, "export-claims": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
