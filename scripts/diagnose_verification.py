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


def windows(text: str, k: int = 2) -> list[str]:
    import re
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if x.strip()]
    return [" ".join(sents[i:i + k]) for i in range(max(1, len(sents) - k + 1))] or [text]


def probe(models, text: str, claim: str, tag: str) -> None:
    for name, m in models:
        full = m.predict([(text, claim)])[0]
        wins = windows(text)
        wp = m.predict([(w, claim) for w in wins])
        best = max(range(len(wins)), key=lambda i: wp[i][list(wp[i])[0].__class__.ENTAILMENT])
        b = wp[best]
        E, C = list(b)[0].__class__.ENTAILMENT, list(b)[0].__class__.CONTRADICTION
        print(f"    {tag} [{name}] full: ent={full[E]:.3f} con={full[C]:.3f} | best window: ent={b[E]:.3f} "
              f"con={b[C]:.3f} max-con-any-window={max(w[C] for w in wp):.3f} :: {wins[best][:160]!r}")


def run(cfg, retriever, nli, question: str, claims: list[str], cite: int = 3) -> None:
    print("\n\n################", question)
    res = retriever.search(question)
    for i, ev in enumerate(res.evidence, 1):
        print(f"E{i} {ev.document.filename} p.{ev.page_nums} ({len(ev.content.text_representation)} chars) :: "
              f"{ev.content.text_representation[:300]!r}")
    ids = [f"E{i}" for i in range(1, min(cite, len(res.evidence)) + 1)]
    llm = FakeLLM(answer_json(" ".join(claims), claims=tuple((c, ids, any(ch.isdigit() for ch in c)) for c in claims)))
    gen = generate_answer(question, res.evidence, cfg, client=llm, retriever=retriever)
    rep = verify_answer_report(gen, res.evidence, cfg, retriever=retriever, nli=nli[0][1])
    fa = rep.final_answer
    print("=== answer status:", fa.overall_status, "abstained", fa.abstained, "| answer score", rep.answer_score)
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
    print("=== direct NLI probes (premise = cited evidence text, and best 2-sentence window):")
    for i, ev in enumerate(res.evidence[:cite], 1):
        for c in claims:
            probe(nli, ev.content.text_representation, c, f"E{i} {c[:50]!r}")


def main() -> None:
    from trustqa.verification.nli_verifier import get_nli_model

    cfg = load_config(load_dotenv_file=False)
    retriever = Retriever(cfg)
    small = get_nli_model(cfg)
    import copy
    cfg_base = copy.deepcopy(cfg)
    cfg_base.models.nli = cfg.models.nli.model_copy(update={"model_id": "cross-encoder/nli-deberta-v3-base",
                                                            "revision": None})
    base = get_nli_model(cfg_base)
    nli = [("small", small), ("base", base)]
    for name, m in nli:
        print("NLI", name, m.model_id, m.id2label, "max_length", m.max_length, "sanity:",
              m.predict([("The encoder is composed of a stack of N = 6 identical layers.",
                          "The encoder has six identical layers.")]))
    for q, claims in CASES:
        run(cfg, retriever, nli, q, claims)


if __name__ == "__main__":
    main()
