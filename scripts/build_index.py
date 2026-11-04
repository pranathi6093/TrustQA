"""Phase 4 index CLI: build / status / delete / rebuild / query.

  python scripts/build_index.py build [DOC_ID ...] [--rebuild]   # gate + refresh (all) or add the given docs
  python scripts/build_index.py status                            # staleness report
  python scripts/build_index.py delete DOC_ID [DOC_ID ...]
  python scripts/build_index.py rebuild-doc DOC_ID [--rechunk]
  python scripts/build_index.py query "question" [--json]

Paths and models come from the configuration (configs/default.yaml + TRUSTQA__* env vars).
Exit code 1 if any document failed or the index is stale (status).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustqa.config import load_config  # noqa: E402
from trustqa.logging_utils import setup_logging  # noqa: E402
from trustqa.retrieval.lifecycle import IndexManager  # noqa: E402
from trustqa.retrieval.retriever import Retriever  # noqa: E402


def _print(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    else:
        for k, v in obj.items():
            print(f"{k}: {v}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TrustQA index lifecycle and retrieval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("doc_ids", nargs="*")
    b.add_argument("--rebuild", action="store_true", help="full rebuild from scratch")
    sub.add_parser("status")
    d = sub.add_parser("delete")
    d.add_argument("doc_ids", nargs="+")
    r = sub.add_parser("rebuild-doc")
    r.add_argument("doc_id")
    r.add_argument("--rechunk", action="store_true")
    q = sub.add_parser("query")
    q.add_argument("query")
    for p in (b, d, r, q, sub.choices["status"]):
        p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config()
    setup_logging(cfg.logging.level)
    mgr = IndexManager(cfg)
    if a.cmd == "build":
        rep = mgr.rebuild() if a.rebuild else (mgr.add_documents(a.doc_ids) if a.doc_ids else mgr.refresh())
        _print(rep.to_dict(), a.json)
        return 1 if rep.failed else 0
    if a.cmd == "status":
        st = mgr.status()
        _print(st.to_dict(), a.json)
        return 1 if st.is_stale else 0
    if a.cmd == "delete":
        _print(mgr.delete_documents(a.doc_ids).to_dict(), a.json)
        return 0
    if a.cmd == "rebuild-doc":
        rep = mgr.rebuild_document(a.doc_id, rechunk=a.rechunk)
        _print(rep.to_dict(), a.json)
        return 1 if rep.failed else 0
    res = Retriever(cfg, manager=mgr).search(a.query)
    if a.json:
        print(json.dumps({"query_id": res.query_id, "index_build_id": res.index_build_id,
                          "warnings": [w.model_dump(mode="json") for w in res.warnings], "timings_s": res.timings_s,
                          "models": res.models, "evidence": [e.model_dump(mode="json") for e in res.evidence]},
                         indent=2, ensure_ascii=False))
    else:
        print(f"query {res.query_id} on {res.index_build_id}; timings {res.timings_s}")
        for w in res.warnings:
            print(f"  WARNING {w.code}: {w.message}")
        for e in res.evidence:
            s = e.scores
            text = e.content.text_representation.replace("\n", " ")
            print(f"  #{s.final_rank} {e.chunk_id} pages {e.page_nums} rerank={s.rerank_score} rrf={s.rrf_score:.4f} "
                  f"dense={s.dense_rank} bm25={s.bm25_rank}\n      {text[:160]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
