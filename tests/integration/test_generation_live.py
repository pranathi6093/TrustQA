"""ONE live test against the real local Ollama model (D-01). Opt-in only.

Runs only when ``TRUSTQA_RUN_OLLAMA_TESTS=1`` is set AND the Ollama server answers AND the
configured model with the configured digest is installed; otherwise it is skipped, so the
full suite never calls the model by accident. It uses a temporary response cache, so the
call really reaches the model, and unloads the model afterwards."""

from __future__ import annotations

import os

import httpx
import pytest

from generation_builders import gen_config, survey_evidence, table_evidence
from trustqa.generation.answer_generator import AnswerGenerator, DraftStatus
from trustqa.generation.claim_decomposer import NUMBER_NOT_VERBATIM
from trustqa.generation.llm_client import OllamaClient

pytestmark = [pytest.mark.integration, pytest.mark.requires_ollama, pytest.mark.slow]


def _skip_reason(cfg) -> str | None:
    if os.environ.get("TRUSTQA_RUN_OLLAMA_TESTS") != "1":
        return "live LLM test is opt-in: set TRUSTQA_RUN_OLLAMA_TESTS=1"
    g = cfg.generation
    try:
        models = httpx.get(f"{g.base_url}/api/tags", timeout=5).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return f"Ollama is not running at {g.base_url}"
    if not any(m.get("name") == g.model_id and m.get("digest") == g.model_digest for m in models):
        return f"{g.model_id} with digest {g.model_digest} is not installed"
    return None


def test_live_grounded_answer_keeps_numbers_verbatim(tmp_path):
    cfg = gen_config(tmp_path)
    reason = _skip_reason(cfg)
    if reason:
        pytest.skip(reason)
    client = OllamaClient(cfg)
    out = AnswerGenerator(cfg, client, assert_current=lambda ev: None).generate(
        "What was the revenue of the North and South regions?", [table_evidence(), survey_evidence()])
    print(out.model_dump_json(indent=1))
    assert out.status is DraftStatus.ANSWERED and out.claims
    table_id = table_evidence().evidence_id
    assert all(c.cited_evidence_ids == [table_id] for c in out.claims)
    text = " ".join(c.text for c in out.claims)
    assert "1,234.5" in text and "(65)" in text
    assert NUMBER_NOT_VERBATIM not in [w.code for w in out.warnings]
    x = out.generation.extra_params
    assert x["llm_calls"] == 1 and x["cache_hits"] == 0 and x["model_digest"] == cfg.generation.model_digest
    assert out.generation.input_tokens and out.generation.output_tokens
