"""Run one question through the hosted demo's real retrieval + verification models with a SCRIPTED answer
(no LLM key needed) and print why each claim was or wasn't supported. Used from .github/workflows/diagnose.yml.

    python scripts/diagnose_verification.py "<question>" "<claim>" [more claims...]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
os.environ.setdefault("TRUSTQA_CONFIG", str(ROOT / "configs" / "cloud.yaml"))

from trustqa.cloud import restore_demo_library  # noqa: E402

meta = restore_demo_library(ROOT / "deploy" / "demo_library.tar.gz", ROOT / "data")
if meta:
    os.environ["TRUSTQA__MODELS__EMBEDDING__REVISION"] = meta["embedding_revision"]

from generation_builders import FakeLLM, answer_json  # noqa: E402
from trustqa.config import load_config  # noqa: E402
from trustqa.generation.answer_generator import generate_answer  # noqa: E402
from trustqa.retrieval.retriever import Retriever  # noqa: E402
from trustqa.verification.answer_verifier import verify_answer_report  # noqa: E402


def main(question: str, claims: list[str]) -> None:
    cfg = load_config(load_dotenv_file=False)
    retriever = Retriever(cfg)
    res = retriever.search(question)
    print("=== evidence")
    for i, ev in enumerate(res.evidence, 1):
        print(f"E{i} {ev.document.filename} p.{[p.page_num for p in ev.provenance]} :: {ev.text[:400]!r}\n")
    llm = FakeLLM(answer_json(" ".join(claims), claims=tuple((c, ["E1"], False) for c in claims)))
    gen = generate_answer(question, res.evidence, cfg, client=llm, retriever=retriever)
    print("=== generated claims", [(c.text, c.evidence_ids) for c in gen.claims])
    rep = verify_answer_report(gen, res.evidence, cfg, retriever=retriever)
    print("=== report")
    print(json.dumps(json.loads(rep.model_dump_json()), indent=1)[:20000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
