"""Chunk processed documents (Phase 3) and print a summary.

Usage:
    python scripts/chunk_documents.py                 # every document under paths.extracted_dir
    python scripts/chunk_documents.py DOC_ab12...     # specific doc_ids
    python scripts/chunk_documents.py --json

Writes <extracted_dir>/<doc_id>/chunks.jsonl and chunks_manifest.json.
Exit code 1 if any document failed (each failure is reported).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from trustqa.chunking.pipeline import ChunkingResult, chunk_all, chunk_document
from trustqa.config import load_config
from trustqa.exceptions import TrustQAError
from trustqa.logging_utils import setup_logging


def summarise(r: ChunkingResult) -> dict:
    return {
        "doc_id": r.doc_id,
        "parents": len(r.parents),
        "children": len(r.children),
        "child_tokens_max": max((c.token_count for c in r.children), default=0),
        "parent_tokens_max": max((c.token_count for c in r.parents), default=0),
        "content_types": dict(Counter(c.content.type.value for c in r.parents)),
        "excluded": [f"{x.element_id} ({x.reason})" for x in r.exclusions],
        "tokenizer": r.tokenizer_id,
        "tokenizer_exact": r.tokenizer_exact,
        "warnings": [w.code for w in r.warnings],
        "output_dir": str(r.output_dir) if r.output_dir else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("doc_ids", nargs="*")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    setup_logging("WARNING", cfg.paths.logs_dir if cfg.logging.to_file else None, cfg.logging.json_format)
    results = [_safe(d, cfg) for d in args.doc_ids] if args.doc_ids else chunk_all(cfg)
    out, failures = [], 0
    for r in results:
        if isinstance(r, Exception):
            failures += 1
            out.append({"error": r.to_dict() if isinstance(r, TrustQAError) else repr(r)})
        else:
            out.append(summarise(r))
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        for s in out:
            if "error" in s:
                print(f"FAILED: {s['error']}")
                continue
            print(f"{s['doc_id']}: parents={s['parents']} children={s['children']} "
                  f"max_tokens(parent/child)={s['parent_tokens_max']}/{s['child_tokens_max']} "
                  f"types={s['content_types']} excluded={len(s['excluded'])} "
                  f"tokenizer={'exact' if s['tokenizer_exact'] else 'ESTIMATE'} warnings={s['warnings']}")
    return 1 if failures else 0


def _safe(doc_id, cfg):
    try:
        return chunk_document(doc_id, cfg)
    except Exception as e:  # reported, not hidden
        return e


if __name__ == "__main__":
    sys.exit(main())
