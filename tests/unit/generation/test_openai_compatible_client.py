"""OpenAICompatibleClient (hosted demo LLM, e.g. Groq) against a mocked /chat/completions API (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from generation_builders import answer_json, gen_config
from trustqa.exceptions import ConfigError, LLMOutputError, LLMUnavailableError, ModelLoadError
from trustqa.generation.answer_generator import AnswerGenerator
from trustqa.generation.llm_client import (
    OUTPUT_TRUNCATED,
    LLMRequest,
    OllamaClient,
    OpenAICompatibleClient,
    make_llm_client,
)
from trustqa.generation.prompts import ANSWER_SCHEMA

MODEL = "openai/gpt-oss-20b"
KEY = "gsk_test_secret"
ENV = {"GROQ_API_KEY": KEY}
REQ = LLMRequest("answer", "system rules", "Question: q\n\nEvidence: ...", ANSWER_SCHEMA)


def hosted(tmp_path, **gen):
    return gen_config(tmp_path, provider="openai_compatible", model_id=MODEL, model_digest=None,
                      base_url="https://api.groq.com/openai/v1", api_key_env="GROQ_API_KEY", **gen)


class Mock:
    def __init__(self, content: str = '{"answer": "x"}', finish: str = "stop", status: int = 200,
                 models=(MODEL,)) -> None:
        self.content, self.finish, self.status, self.models = content, finish, status, list(models)
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in self.models]})
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "nope"}})
        return httpx.Response(200, json={
            "choices": [{"index": 0, "message": {"role": "assistant", "content": self.content},
                         "finish_reason": self.finish}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_time": 0.4}})


def client(cfg, mock, env=ENV, **kw):
    return OpenAICompatibleClient(cfg, http=httpx.Client(base_url=cfg.generation.base_url,
                                                         transport=httpx.MockTransport(mock)), env=env, **kw)


def test_factory_picks_the_client_for_the_provider(tmp_path):
    assert type(make_llm_client(gen_config(tmp_path), env={})) is OllamaClient
    c = make_llm_client(hosted(tmp_path), env=ENV)
    assert type(c) is OpenAICompatibleClient
    assert KEY not in repr(c) and KEY not in json.dumps(c.describe())


def test_a_key_is_required(tmp_path):
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        client(hosted(tmp_path), Mock(), env={})


def test_request_body_and_bearer_header(tmp_path):
    mock = Mock()
    resp = client(hosted(tmp_path, extra_body={"reasoning_effort": "low"}), mock).complete(REQ)
    chat = mock.calls[-1]
    assert chat.url.path == "/openai/v1/chat/completions"
    assert chat.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(chat.content)
    assert body["model"] == MODEL and body["stream"] is False and body["reasoning_effort"] == "low"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == ANSWER_SCHEMA
    assert body["max_completion_tokens"] == 2048 and "keep_alive" not in body
    assert (resp.content, resp.prompt_tokens, resp.output_tokens, resp.done_reason) == ('{"answer": "x"}', 120, 30, "stop")
    assert resp.model_digest is None and not resp.cache_hit


def test_json_object_mode_puts_the_schema_in_the_system_prompt(tmp_path):
    mock = Mock()
    client(hosted(tmp_path, response_format="json_object"), mock).complete(REQ)
    body = json.loads(mock.calls[-1].content)
    assert body["response_format"] == {"type": "json_object"}
    assert "JSON schema" in body["messages"][0]["content"]


def test_cache_replays_without_a_call(tmp_path):
    cfg = hosted(tmp_path)
    mock = Mock()
    client(cfg, mock).complete(REQ)
    n = len(mock.calls)
    again = client(cfg, mock).complete(REQ)
    assert again.cache_hit and len(mock.calls) == n
    cached = next(Path(cfg.paths.llm_cache_dir).rglob("*.json")).read_text()
    assert KEY not in cached


def test_truncation_bad_body_unknown_model_and_auth(tmp_path):
    assert client(hosted(tmp_path), Mock(finish="length")).complete(REQ).warnings[0].code == OUTPUT_TRUNCATED

    class NoContent(Mock):
        def __call__(self, request):
            if request.url.path.endswith("/models"):
                return super().__call__(request)
            return httpx.Response(200, json={"choices": []})

    with pytest.raises(LLMOutputError):
        client(hosted(tmp_path, use_cache=False), NoContent()).complete(REQ)
    with pytest.raises(ModelLoadError):
        client(hosted(tmp_path, use_cache=False), Mock(models=("other",))).complete(REQ)

    def unauthorized(request):
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    with pytest.raises(LLMUnavailableError, match="API key"):
        client(hosted(tmp_path, use_cache=False), unauthorized).complete(REQ)


def test_generator_records_the_hosted_provider(tmp_path):
    from generation_builders import make_evidence

    ev = [make_evidence("Revenue was 12.5 million EUR in 2025.", 0)]
    content = answer_json("Revenue was 12.5 million EUR.", claims=(("Revenue was 12.5 million EUR.", [ev[0].evidence_id], True),))
    cfg = hosted(tmp_path)
    gen = AnswerGenerator(cfg, client=client(cfg, Mock(content=content)))
    out = gen.generate("What was revenue?", ev)
    meta = out.generation
    assert meta.provider == "openai_compatible" and meta.model_id == MODEL
