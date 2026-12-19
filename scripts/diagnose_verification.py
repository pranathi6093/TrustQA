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


CASES = [
    ("How many identical layers make up the Transformer's encoder stack?",
     ["The encoder is composed of a stack of N = 6 identical layers.",
      "The Transformer's encoder stack is composed of six identical layers."]),
    ("What attention variants do Gemma 2B and Mistral 7B use instead of standard multi-head attention?",
     ["Gemma 2B uses multi-query attention.", "Mistral 7B uses grouped-query attention."]),
    ("What BLEU score does Transformer (big) achieve on WMT 2014 English-to-French?",
     ["The Transformer (big) model achieves a BLEU score of 41.8 on the WMT 2014 English-to-French task."]),
]


def run(cfg, retriever, nli, question: str, claims: list[str], cite: int = 3) -> None:
    print("\n\n################", question)
    res = retriever.search(question)
    for i, ev in enumerate(res.evidence, 1):
        print(f"E{i} {ev.document.filename} p.{ev.page_nums} ({len(ev.content.text_representation)} chars) :: "
              f"{ev.content.text_representation[:300]!r}")
    ids = [f"E{i}" for i in range(1, min(cite, len(res.evidence)) + 1)]
    llm = FakeLLM(answer_json(" ".join(claims), claims=tuple((c, ids, any(ch.isdigit() for ch in c)) for c in claims)))
    gen = generate_answer(question, res.evidence, cfg, client=llm, retriever=retriever)
    rep = verify_answer_report(gen, res.evidence, cfg, retriever=retriever)
    fa = rep.final_answer
    print("=== answer status:", fa.status, "| answer score", rep.answer_score)
    for c, cr in zip(fa.claims, rep.claims):
        print(f"--- claim: {c.text!r}\n    status={cr.status} semantic={cr.semantic_status} score={cr.score} "
              f"semantic_score={cr.semantic_score} factors={cr.score_factors} truncated_pairs={cr.truncated_pairs}")
        print("    quality:", cr.quality_actions, cr.quality_reasons)
        for cit in fa.citations:
            if cit.claim_id == c.claim_id:
                v = cit.validation
                print("    citation", cit.evidence_id[-6:], "valid" if v and v.is_valid else "INVALID",
                      v.failure_reasons if v else None)
    print("=== nli run:", json.dumps(rep.nli, default=str)[:3000])
    print("=== direct NLI probes (premise = cited evidence text):")
    for i, ev in enumerate(res.evidence[:cite], 1):
        text = ev.content.text_representation
        for c in claims:
            p = nli.predict([(text, c)])[0]
            print(f"    E{i} len={nli.pair_length(text, c)}/{nli.max_length} {c[:60]!r} -> "
                  + ", ".join(f"{k.value}={v:.3f}" for k, v in p.items()))


def main() -> None:
    from trustqa.verification.nli_verifier import get_nli_model

    cfg = load_config(load_dotenv_file=False)
    retriever = Retriever(cfg)
    nli = get_nli_model(cfg)
    print("NLI", nli.model_id, "labels", nli.id2label, "max_length", nli.max_length)
    print("sanity:", nli.predict([("The encoder is composed of a stack of N = 6 identical layers.",
                                   "The encoder has six identical layers.")]))
    for q, claims in CASES:
        run(cfg, retriever, nli, q, claims)


if __name__ == "__main__":
    main()
