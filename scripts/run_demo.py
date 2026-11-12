"""Phase 8: run one of the six mandatory demonstrations on your own PDFs and question.

  python scripts/run_demo.py DEMO --pdf A.pdf [B.pdf ...] --question "..." [--workdir DIR] [--parser docling|pymupdf]
  python scripts/run_demo.py DEMO --pdf ... --question "..." --check     # validate inputs only, load no model
  python scripts/run_demo.py DEMO --synthetic DIR                         # SYNTHETIC test PDFs (mechanics only)
  python scripts/run_demo.py --list

DEMO: digital | scanned | table | multi_document | insufficient | conflicting.
Real models are used (Docling, embedder, reranker, the D-01 LLM via Ollama, the NLI model): a demo takes a
few minutes on the target laptop and several GB of RAM (close other applications, Known issue 22).
Results: <workdir>/demo_<name>.json; the default workdir is data/eval/demos/<name>/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustqa.evaluation.demos import DEMOS, format_summary, run_demo  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TrustQA demonstrations")
    ap.add_argument("demo", nargs="?", choices=sorted(DEMOS))
    ap.add_argument("--pdf", type=Path, nargs="*", default=[])
    ap.add_argument("--question")
    ap.add_argument("--workdir", type=Path)
    ap.add_argument("--parser", choices=["docling", "pymupdf"])
    ap.add_argument("--synthetic", type=Path, metavar="DIR", help="write SYNTHETIC test PDFs to DIR and use them")
    ap.add_argument("--check", action="store_true", help="validate the inputs only; load no model")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)

    if a.list or not a.demo:
        for d in DEMOS.values():
            print(f"{d.number}. {d.name:15} {d.title}\n   shows: {d.shows}\n   needs real documents: "
                  f"{d.needs_real_documents}\n   synthetic dry run: {list(d.synthetic_files)} / {d.synthetic_question!r}")
        return 0
    demo = DEMOS[a.demo]
    if a.synthetic:
        sys.path.insert(0, str(ROOT / "tests"))
        from eval_builders import synthetic_documents  # test helper: SYNTHETIC PDFs only

        files = synthetic_documents(a.synthetic)
        a.pdf = [files[f] for f in demo.synthetic_files]
        a.question = a.question or demo.synthetic_question
        print("SYNTHETIC PDFs: this run shows the mechanics only, not TrustQA's quality on real documents")
    if not a.question or len(a.pdf) < demo.min_pdfs:
        ap.error(f"demo {a.demo} needs --question and at least {demo.min_pdfs} --pdf")

    from trustqa.ingestion.validation import validate_pdf
    from trustqa.config import load_config

    cfg = load_config()
    problems = []
    for p in a.pdf:
        try:
            insp = validate_pdf(p, cfg.limits)
            print(f"ok: {p.name} ({insp.page_count} pages)")
        except Exception as e:  # reported, never hidden
            problems.append(f"{p}: {type(e).__name__}: {e}")
    for msg in problems:
        print(f"INVALID {msg}")
    if problems:
        return 1
    if a.check:
        print(f"check only: demo {demo.number} ({demo.title}) inputs are valid; no model was loaded")
        return 0

    from trustqa.logging_utils import setup_logging

    setup_logging("INFO")
    workdir = a.workdir or ROOT / "data" / "eval" / "demos" / a.demo
    s = run_demo(a.demo, list(a.pdf), a.question, workdir, parser=a.parser)
    print(json.dumps(s, indent=2, ensure_ascii=False) if a.json else format_summary(s))
    print(f"saved {workdir / f'demo_{a.demo}.json'}")
    return 0 if s["expectation_met"] else 2


if __name__ == "__main__":
    sys.exit(main())
