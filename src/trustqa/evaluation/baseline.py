"""Basic RAG baseline for ablation 1 (Phase 8).

Fairness rules (spec §12.4 as restated for Phase 8): the SAME LLM (D-01 model, digest checked by the
same ``OllamaClient``), the SAME decoding settings (temperature, seed, ``num_ctx``, ``num_predict``)
and the SAME retrieval budget (the final evidence count ``retrieval.reranker_top_k`` and the same
context budget ``num_ctx - num_predict``). No verification, no claims, no citation checks, no
quality warnings in the prompt. Retrieval is dense only (the variant switches BM25 and the reranker
off), which is what "basic RAG" means here.

The prompt asks for JSON ``{"answer": str}`` (same structured-output mechanism as TrustQA, so the
parsing cost is identical) and lets the model say ``INSUFFICIENT_EVIDENCE`` when the passages do not
contain the answer; that is the baseline's only abstention mechanism.

Responses are cached like every other LLM call, under the prompt version ``baseline-rag-v1`` so they
can never be confused with TrustQA's ``v2`` entries (D-29).
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import Any

from trustqa.config import TrustQAConfig
from trustqa.exceptions import LLMOutputError
from trustqa.generation.llm_client import LLMClient, LLMRequest, estimate_tokens
from trustqa.schemas.schema import EvidenceRecord

BASELINE_PROMPT_VERSION = "baseline-rag-v1"
ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"
SYSTEM = ("You answer questions using only the numbered context passages. If the passages do not contain the "
          f"answer, set answer to exactly {ABSTAIN_TOKEN}. Reply with JSON only.")
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
          "additionalProperties": False}


def baseline_config(cfg: TrustQAConfig) -> TrustQAConfig:
    """Same model and decoding settings; only the cache namespace (prompt version) differs."""
    out = cfg.model_copy(deep=True)
    out.generation = out.generation.model_copy(update={"prompt_version": BASELINE_PROMPT_VERSION})
    return out


def build_request(question: str, evidence: Sequence[EvidenceRecord], cfg: TrustQAConfig) -> tuple[LLMRequest, list]:
    g = cfg.generation
    budget = g.num_ctx - g.max_output_tokens - estimate_tokens(SYSTEM) - estimate_tokens(question) - 128
    parts, used, omitted = [], 0, []
    for i, ev in enumerate(evidence, start=1):
        block = f"[{i}] {ev.content.text_representation}"
        t = estimate_tokens(block)
        if used + t > budget:
            omitted.append(ev.evidence_id)          # left out whole, never cut (same rule as TrustQA)
            continue
        parts.append(block)
        used += t
    user = "Context passages:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}"
    return LLMRequest("baseline_answer", SYSTEM, user, SCHEMA), omitted


def answer(question: str, evidence: Sequence[EvidenceRecord], cfg: TrustQAConfig, client: LLMClient
           ) -> dict[str, Any]:
    """One LLM call. Returns the raw answer, the abstention flag and the call's usage."""
    t0 = time.perf_counter()
    if not evidence:
        return {"answer_text": "", "abstained": True, "reason": "no evidence retrieved; the model was not called",
                "llm_calls": 0, "usage": [], "omitted_evidence_ids": [], "timings_s": {"generation": 0.0}}
    req, omitted = build_request(question, evidence, cfg)
    try:
        resp = client.complete(req)
    finally:
        if cfg.generation.unload_after_generation:
            client.unload()
    try:
        text = str(json.loads(resp.content)["answer"]).strip()
    except (ValueError, KeyError, TypeError) as e:
        raise LLMOutputError(f"baseline output is not the expected JSON: {e}",
                             details={"purpose": resp.purpose, "content": resp.content[:500]}) from e
    abstained = text == "" or text.upper().strip(" .") == ABSTAIN_TOKEN
    return {"answer_text": "" if abstained else text, "raw_answer": text, "abstained": abstained,
            "llm_calls": 1, "usage": [resp.usage()], "cache_hit": resp.cache_hit,
            "input_tokens": resp.prompt_tokens, "output_tokens": resp.output_tokens,
            "omitted_evidence_ids": omitted, "prompt_version": BASELINE_PROMPT_VERSION,
            "model_id": resp.model_id, "model_digest": resp.model_digest,
            "timings_s": {"generation": round(time.perf_counter() - t0, 3)}}
