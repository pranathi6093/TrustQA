"""Sample processing script: ingest one or more PDFs and print what was extracted.

Usage:
    python scripts/process_pdf.py report.pdf scan.pdf
    python scripts/process_pdf.py report.pdf --parser pymupdf      # basic-extraction baseline
    python scripts/process_pdf.py report.pdf --force --json        # re-process, machine-readable
    python scripts/process_pdf.py --demo out_dir/                  # generate + process sample PDFs

Records are written to <paths.extracted_dir>/<doc_id>/{document,pages,elements,tables}.jsonl.
Exit code: 0 if every file was processed, 1 if any file failed (each failure is reported).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from trustqa.config import load_config
from trustqa.exceptions import TrustQAError
from trustqa.ingestion.pipeline import IngestionPipeline, ProcessingResult
from trustqa.logging_utils import setup_logging


def summarise(r: ProcessingResult) -> dict:
    doc = r.document
    return {
        "file": doc.document.filename,
        "doc_id": doc.document.doc_id,
        "label": doc.display_label,
        "status": doc.status.value,
        "parser_used": r.parser_used,
        "duplicate": r.is_duplicate,
        "output_dir": str(r.output_dir) if r.output_dir else None,
        "document_warnings": [f"{w.code}: {w.message[:120]}" for w in doc.warnings],
        "pages": [{
            "page": p.page_num,
            "type": p.page_type.value,
            "rotation": p.rotation,
            "methods": [m.value for m in p.extraction_methods],
            "ocr_by": p.ocr_applied_by.value if p.ocr_applied_by else None,
            "ocr_mean_conf": p.classification_signals.ocr_mean_confidence,
            "elements": len(p.element_ids),
            "tables": len(p.table_ids),
            "warnings": sorted({w.code for w in p.warnings}),
        } for p in r.pages],
        "element_types": dict(Counter(e.content.type.value for e in r.elements)),
        "tables": [{
            "table_id": t.table_id,
            "pages": t.content.structured_data.page_nums,  # type: ignore[union-attr]
            "shape": [t.content.structured_data.n_rows, t.content.structured_data.n_cols],  # type: ignore[union-attr]
            "headers": t.content.structured_data.headers,  # type: ignore[union-attr]
            "units": t.content.structured_data.column_units,  # type: ignore[union-attr]
        } for t in r.tables],
        "timings_s": {k: round(v, 3) for k, v in r.timings_s.items()},
    }


def print_human(s: dict) -> None:
    print(f"\n=== {s['file']}  [{s['label']} / {s['doc_id']}]")
    print(f"status={s['status']}  parser={s['parser_used']}  duplicate={s['duplicate']}")
    for w in s["document_warnings"]:
        print(f"  ! {w}")
    for p in s["pages"]:
        ocr = f" ocr={p['ocr_by']}({p['ocr_mean_conf']})" if p["ocr_by"] else ""
        warn = f"  warnings={','.join(p['warnings'])}" if p["warnings"] else ""
        print(f"  p{p['page']:<3} {p['type']:<8} rot={p['rotation']:<3} methods={','.join(p['methods']) or '-'}"
              f"{ocr} elements={p['elements']} tables={p['tables']}{warn}")
    print(f"  element types: {s['element_types']}")
    for t in s["tables"]:
        print(f"  table {t['table_id']} pages={t['pages']} rows x cols={t['shape']} headers={t['headers']}"
              f" units={t['units']}")
    print(f"  output: {s['output_dir']}")


def make_demo(out: Path) -> list[Path]:
    """Generate one PDF per category (requires the tests/ factory)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    import pdf_factory as PF  # noqa: E402

    out.mkdir(parents=True, exist_ok=True)
    makers = {"digital": PF.digital, "scanned": PF.scanned, "mixed": PF.mixed, "table_heavy": PF.table_heavy,
              "multipage_table": PF.multipage_table, "rotated": PF.rotated, "garbage_layer": PF.garbage_layer_scan}
    return [fn(out / f"{name}.pdf") for name, fn in makers.items()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdfs", nargs="*", type=Path)
    ap.add_argument("--parser", choices=["docling", "pymupdf"], help="override ingestion.parser")
    ap.add_argument("--force", action="store_true", help="re-process even if already processed")
    ap.add_argument("--config", type=Path, help="override YAML layered over configs/default.yaml")
    ap.add_argument("--json", action="store_true", help="print JSON summaries")
    ap.add_argument("--demo", type=Path, metavar="DIR", help="generate sample PDFs into DIR and process them")
    args = ap.parse_args()

    cfg = load_config(path=args.config)
    setup_logging("WARNING", cfg.paths.logs_dir if cfg.logging.to_file else None, cfg.logging.json_format)
    pdfs = list(args.pdfs) + (make_demo(args.demo) if args.demo else [])
    if not pdfs:
        ap.error("give at least one PDF or --demo DIR")

    pipe = IngestionPipeline(cfg)
    failures, summaries = 0, []
    for pdf in pdfs:
        try:
            s = summarise(pipe.process_pdf(pdf, force=args.force, parser=args.parser))
        except TrustQAError as e:
            failures += 1
            s = {"file": str(pdf), "error": e.to_dict()}
            if not args.json:
                print(f"\n=== {pdf}\n  FAILED [{e.code}] {e.message}")
        else:
            if not args.json:
                print_human(s)
        summaries.append(s)
    if args.json:
        print(json.dumps(summaries, indent=2, default=str))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
