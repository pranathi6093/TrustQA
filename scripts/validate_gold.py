"""Phase 8: validate the gold annotation file (and optional second annotator, references, judgements).

  python scripts/validate_gold.py --manifest data/eval/dataset.yaml [--json]
  python scripts/validate_gold.py --gold FILE --documents DIR [--second FILE] [--references FILE]
  python scripts/validate_gold.py --write-template FILE [--n 50] [--annotator NAME]
  python scripts/validate_gold.py --manifest M --write-adjudication-template FILE   # one empty decision per disagreement

Two annotators (Part V §5): every disagreement must have a decision in the adjudication file (manifest key
``adjudication``) before scoring; this script reports undecided disagreements as errors.

Checks: schema of every line (errors carry line numbers), unique ids, every evidence filename exists in
the documents folder, page within the page count, bbox within the displayed page, quote present in the
PDF text layer (warning only), category coverage, the 50-question pilot size (warning). Prints the
filename -> doc_id (SHA-256) map. Never modifies any input. Exit code 1 on any error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustqa.evaluation.gold import (  # noqa: E402
    PILOT_SIZE,
    adjudication_template,
    agreement_report,
    apply_adjudication,
    load_adjudication,
    load_gold,
    template_record,
    validate_gold,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate TrustQA gold annotations")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--gold", type=Path)
    ap.add_argument("--documents", type=Path)
    ap.add_argument("--second", type=Path, help="second annotator's gold file (same schema)")
    ap.add_argument("--references", type=Path, help="processing references JSONL")
    ap.add_argument("--adjudication", type=Path, help="adjudication decisions JSONL")
    ap.add_argument("--write-adjudication-template", type=Path, metavar="FILE")
    ap.add_argument("--judgements", type=Path, nargs="*", default=[])
    ap.add_argument("--expected-size", type=int, default=PILOT_SIZE)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write-template", type=Path, help="write an EMPTY template and exit")
    ap.add_argument("--n", type=int, default=PILOT_SIZE)
    ap.add_argument("--annotator", default="")
    a = ap.parse_args(argv)

    if a.write_template:
        if a.write_template.exists():
            print(f"refusing to overwrite {a.write_template}", file=sys.stderr)
            return 1
        a.write_template.parent.mkdir(parents=True, exist_ok=True)
        with open(a.write_template, "w", encoding="utf-8") as fh:
            for i in range(1, a.n + 1):
                fh.write(json.dumps(template_record(f"Q{i:03d}", a.annotator), ensure_ascii=False) + "\n")
        print(f"wrote {a.n} empty records to {a.write_template} (they fail validation until filled in)")
        return 0

    if a.manifest:
        from trustqa.evaluation.workspace import load_manifest

        m = load_manifest(a.manifest)
        a.gold, a.documents = m.gold, m.documents_dir
        a.second = a.second or m.second_annotator
        a.adjudication = a.adjudication or m.adjudication
        a.references = a.references or m.references
        a.judgements = a.judgements or m.claim_judgements
    if not a.gold or not a.documents:
        ap.error("give --manifest, or --gold and --documents")

    rep = validate_gold(a.gold, a.documents, expected_size=a.expected_size)
    out = {"gold": rep.to_dict()}
    ok = rep.ok
    if a.second:
        rep2 = validate_gold(a.second, a.documents, expected_size=a.expected_size)
        out["second_annotator"] = rep2.to_dict()
        ok = ok and rep2.ok
        if rep.ok and rep2.ok:
            prim, sec = load_gold(a.gold)[0], load_gold(a.second)[0]
            out["agreement"] = agreement_report(prim, sec)
            if a.write_adjudication_template:
                if a.write_adjudication_template.exists():
                    print(f"refusing to overwrite {a.write_adjudication_template}", file=sys.stderr)
                    return 1
                rows = adjudication_template(prim, sec)
                a.write_adjudication_template.write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                         encoding="utf-8")
                print(f"wrote {len(rows)} empty adjudication decision(s) to {a.write_adjudication_template}")
            decisions, adj_issues = load_adjudication(a.adjudication) if a.adjudication else ([], [])
            res = apply_adjudication(prim, sec, decisions)
            out["adjudication"] = res.to_dict() | {"file_errors": [str(i) for i in adj_issues]}
            ok = ok and res.ok and not adj_issues
    else:
        out["agreement"] = agreement_report(load_gold(a.gold)[0], None) if rep.ok else None
    if a.references:
        from trustqa.evaluation.references import load_references

        refs, issues = load_references(a.references)
        missing = sorted({r.filename for r in refs} - set(rep.documents))
        out["references"] = {"records": len(refs), "errors": [str(i) for i in issues],
                             "unknown_files": missing,
                             "by_type": {t: sum(r.record_type == t for r in refs)
                                         for t in ("transcription", "table", "extraction_failure")}}
        ok = ok and not issues and not missing
    for j in a.judgements or []:
        from trustqa.evaluation.references import load_judgements

        js, issues = load_judgements(j)
        out.setdefault("judgements", {})[str(j)] = {"records": len(js), "errors": [str(i) for i in issues]}
        ok = ok and not issues

    if a.json:
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    else:
        g = out["gold"]
        print(f"gold: {g['gold_path']}  sha256 {g['gold_sha256']}")
        print(f"questions {g['questions']}: answerable {g['answerable']}, unanswerable {g['unanswerable']}, "
              f"expected conflicts {g['expected_conflicts']}, numeric {g['numeric']}")
        print(f"categories: {g['categories']}")
        print(f"answer types: {g['answer_types']}; tags: {g['tags']}; expected claims: {g['expected_claims']}; "
              f"schema versions: {g['schema_versions']}")
        print("documents (filename -> doc_id, pages):")
        for f, d in g["documents"].items():
            print(f"  {f} -> {d['doc_id']} ({d['page_count']} pages)")
        if g["unreferenced_documents"]:
            print(f"documents not referenced by any question: {g['unreferenced_documents']}")
        for e in g["errors"]:
            print(e)
        for w in g["warnings"]:
            print(w)
        ag = out.get("agreement")
        if ag:
            print("agreement:", ag.get("reason") if not ag.get("computable") else json.dumps(ag, default=str))
        for k in ("second_annotator", "adjudication", "references", "judgements"):
            if k in out:
                print(f"{k}: {json.dumps(out[k], default=str)[:2000]}")
        print("OK" if ok else "ERRORS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
