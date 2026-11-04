"""OllamaClient against a mocked Ollama HTTP API (no network, no key)."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from generation_builders import (
    DIGEST,
    MODEL,
    OLLAMA_VERSION,
    OllamaMock,
    answer_json,
    chat_body,
    gen_config,
    mock_client,
)
from trustqa.config import load_config
from trustqa.exceptions import (
    ConfigError,
    LLMError,
    LLMOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
    ModelLoadError,
    ResourceLimitExceeded,
)
from trustqa.generation.llm_client import (
    LLM_RETRIED,
    LOW_AVAILABLE_RAM,
    OUTPUT_TRUNCATED,
    PROMPT_POSSIBLY_TRUNCATED,
    LLMRequest,
    OllamaClient,
    ResponseCache,
    estimate_tokens,
)
from trustqa.generation.prompts import ANSWER_SCHEMA

REQ = LLMRequest("answer", "system rules", "Question: q\n\nEvidence: ...", ANSWER_SCHEMA)


@pytest.fixture
def cfg(tmp_path):
    return gen_config(tmp_path)


def test_d01_defaults_are_configured_without_any_key():
    cfg = load_config(env={})
    g = cfg.generation
    assert (g.provider, g.model_id, g.model_digest) == ("ollama", MODEL, DIGEST)
    assert (g.temperature, g.seed, g.num_ctx, g.max_output_tokens) == (0.0, 42, 8192, 2048)
    assert g.api_key_env is None and g.unload_after_generation is True and g.claim_decomposition == "inline"
    assert cfg.limits.llm_timeout_s == 420
    OllamaClient(cfg, http=httpx.Client(transport=httpx.MockTransport(OllamaMock())), env={})   # no key needed


def test_config_rejects_other_providers_and_oversized_output():
    with pytest.raises(ConfigError):
        load_config(env={}, overrides={"generation": {"provider": "gemini"}})
    with pytest.raises(ConfigError):
        load_config(env={}, overrides={"generation": {"num_ctx": 2048, "max_output_tokens": 2048}})
    with pytest.raises(ConfigError, match="model_id"):
        OllamaClient(load_config(env={}, overrides={"generation": {"model_id": None}}))


def test_request_body_carries_every_setting(cfg):
    mock = OllamaMock()
    resp = mock_client(cfg, mock).complete(REQ)
    body = json.loads(mock.path_calls("/api/chat")[0].content)
    assert body["model"] == MODEL and body["stream"] is False and body["keep_alive"] == "5m"
    assert body["options"] == {"temperature": 0.0, "seed": 42, "num_ctx": 8192, "num_predict": 2048}
    assert body["format"] == ANSWER_SCHEMA
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][0]["content"] == "system rules"
    assert resp.options == body["options"]


def test_usage_durations_version_and_digest_recorded(cfg):
    resp = mock_client(cfg, OllamaMock([chat_body(answer_json("x"), prompt_tokens=782, cached=10,
                                                  output_tokens=168)])).complete(REQ)
    assert (resp.prompt_tokens, resp.prompt_cached_tokens, resp.output_tokens) == (782, 10, 168)
    assert resp.durations_s == {"load": 12.53, "prompt_eval": 15.1, "eval": 18.84, "total": 48.56}
    assert (resp.server_version, resp.model_digest, resp.done_reason) == (OLLAMA_VERSION, DIGEST, "stop")
    assert resp.cache_hit is False and resp.attempts == 1 and resp.warnings == []
    u = resp.usage()
    assert u["prompt_tokens"] == 782 and u["output_tokens"] == 168 and u["cache_key"] == resp.cache_key


def test_cache_replays_raw_response_without_calling_the_model(cfg):
    mock = OllamaMock([chat_body(answer_json("cached answer"))])
    first = mock_client(cfg, mock).complete(REQ)
    path = ResponseCache(cfg.paths.llm_cache_dir).path(MODEL, "v2", first.cache_key)
    entry = json.loads(path.read_text(encoding="utf-8"))
    assert entry["response"] == chat_body(answer_json("cached answer"))           # raw body preserved verbatim
    assert entry["request"]["options"]["seed"] == 42 and "keep_alive" not in entry["request"]
    assert (entry["model_id"], entry["prompt_version"], entry["model_digest"]) == (MODEL, "v2", DIGEST)
    assert entry["server_version"] == OLLAMA_VERSION

    down = OllamaMock(down=True)                                                  # server gone: still replayable
    second = mock_client(cfg, down).complete(REQ)
    assert second.cache_hit is True and second.content == first.content and down.calls == []
    assert (second.prompt_tokens, second.output_tokens, second.model_digest) == (782, 168, DIGEST)


def test_cache_key_depends_on_model_prompt_version_and_request_not_keep_alive(tmp_path):
    keys = {}
    for name, overrides in {"base": {}, "keep_alive": {"keep_alive": 0}, "prompt": {"prompt_version": "v1"},
                            "seed": {"seed": 7}, "model": {"model_id": "other:tag", "model_digest": None}}.items():
        c = mock_client(gen_config(tmp_path, **overrides), OllamaMock())
        keys[name] = c.cache_key(c.request_body(REQ))
    assert keys["keep_alive"] == keys["base"]
    assert len({keys[k] for k in ("base", "prompt", "seed", "model")}) == 4
    c = mock_client(gen_config(tmp_path), OllamaMock())
    other = LLMRequest("answer", "system rules", "Question: different", ANSWER_SCHEMA)
    assert c.cache_key(c.request_body(other)) != keys["base"]


def test_corrupt_cache_entry_is_ignored_and_rewritten(cfg):
    mock = OllamaMock()
    client = mock_client(cfg, mock)
    key = client.cache_key(client.request_body(REQ))
    p = ResponseCache(cfg.paths.llm_cache_dir).path(MODEL, "v2", key)
    p.parent.mkdir(parents=True)
    p.write_text("{not json", encoding="utf-8")
    assert client.complete(REQ).cache_hit is False and len(mock.path_calls("/api/chat")) == 1
    assert json.loads(p.read_text(encoding="utf-8"))["key"] == key


def test_cache_disabled(tmp_path):
    mock = OllamaMock()
    client = mock_client(gen_config(tmp_path, use_cache=False), mock)
    client.complete(REQ)
    client.complete(REQ)
    assert len(mock.path_calls("/api/chat")) == 2 and not (tmp_path / "llm_cache_dir").exists()


def test_429_is_retried_with_backoff_and_retry_after(cfg):
    sleeps: list = []
    mock = OllamaMock([(429, {"Retry-After": "3"}), 503, chat_body(answer_json("ok"))])
    resp = mock_client(cfg, mock, sleeps=sleeps).complete(REQ)
    assert sleeps == [3.0, 4.0] and resp.attempts == 3
    assert LLM_RETRIED in [w.code for w in resp.warnings]


def test_retries_exhausted_raise_unavailable(cfg):
    sleeps: list = []
    mock = OllamaMock([503])
    with pytest.raises(LLMUnavailableError) as e:
        mock_client(cfg, mock, sleeps=sleeps).complete(REQ)
    assert len(mock.path_calls("/api/chat")) == cfg.limits.llm_max_retries + 1 == 3
    assert sleeps == [2.0, 4.0] and e.value.details["attempts"] == 3


def test_connection_error_retried_then_unavailable(cfg):
    mock = OllamaMock([httpx.ConnectError("refused")])
    client = mock_client(cfg, mock)
    client._info = {"server_version": OLLAMA_VERSION, "model_digest": DIGEST}       # tags already checked
    with pytest.raises(LLMUnavailableError):
        client.complete(REQ)
    assert len(mock.path_calls("/api/chat")) == 3


def test_server_down_is_a_clear_error(cfg):
    with pytest.raises(LLMUnavailableError, match="cannot reach Ollama"):
        mock_client(cfg, OllamaMock(down=True)).complete(REQ)


def test_timeout_is_not_retried(cfg):
    sleeps: list = []
    mock = OllamaMock([httpx.ReadTimeout("slow")])
    with pytest.raises(LLMTimeoutError) as e:
        mock_client(cfg, mock, sleeps=sleeps).complete(REQ)
    assert len(mock.path_calls("/api/chat")) == 1 and sleeps == [] and e.value.details["timeout_s"] == 420


def test_http_errors_not_retried(cfg):
    mock = OllamaMock([400])
    with pytest.raises(LLMError, match="HTTP 400"):
        mock_client(cfg, mock).complete(REQ)
    assert len(mock.path_calls("/api/chat")) == 1
    with pytest.raises(ModelLoadError):
        mock_client(cfg, OllamaMock([404])).complete(REQ)


@pytest.mark.parametrize("body", ["<html>proxy error</html>", {"done": True}, {"message": {"role": "assistant"}}])
def test_unreadable_response_body_is_an_output_error(cfg, body):
    with pytest.raises(LLMOutputError):
        mock_client(cfg, OllamaMock([body])).complete(REQ)


def test_error_object_in_body(cfg):
    with pytest.raises(LLMError, match="error object"):
        mock_client(cfg, OllamaMock([{"error": "model runner crashed"}])).complete(REQ)


def test_missing_model_and_digest_mismatch(cfg):
    with pytest.raises(ModelLoadError, match="ollama pull"):
        mock_client(cfg, OllamaMock(models=[])).complete(REQ)
    other = [{"name": MODEL, "model": MODEL, "digest": "1" * 64}]
    with pytest.raises(ModelLoadError, match="digest"):
        mock_client(cfg, OllamaMock(models=other)).complete(REQ)


def test_oversized_prompt_refused_before_any_call(cfg):
    mock = OllamaMock()
    big = LLMRequest("answer", "s", "x" * 3 * 7000, ANSWER_SCHEMA)
    with pytest.raises(ResourceLimitExceeded) as e:
        mock_client(cfg, mock).complete(big)
    assert mock.calls == [] and e.value.details["num_ctx"] == 8192


def test_estimate_is_conservative():
    assert estimate_tokens("") == 0 and estimate_tokens("abc") == 1 and estimate_tokens("abcd") == 2


def test_output_truncation_and_possible_prompt_truncation_flagged(cfg):
    resp = mock_client(cfg, OllamaMock([chat_body('{"answer": "cut', done_reason="length")])).complete(REQ)
    assert resp.truncated and OUTPUT_TRUNCATED in [w.code for w in resp.warnings]
    budget = 8192 - 2048
    near = mock_client(cfg, OllamaMock([chat_body(answer_json("x"), prompt_tokens=budget - 10)])).complete(
        LLMRequest("answer", "s", "near budget", ANSWER_SCHEMA))
    assert PROMPT_POSSIBLY_TRUNCATED in [w.code for w in near.warnings]
    fine = mock_client(cfg, OllamaMock([chat_body(answer_json("x"), prompt_tokens=budget - 65)])).complete(
        LLMRequest("answer", "s", "below margin", ANSWER_SCHEMA))
    assert fine.warnings == []


def test_optional_bearer_token_never_stored(tmp_path):
    secret = "sk-local-proxy-123456"
    cfg = gen_config(tmp_path, api_key_env="PROXY_API_KEY")
    mock = OllamaMock()
    client = mock_client(cfg, mock, env={"PROXY_API_KEY": secret})
    resp = client.complete(REQ)
    assert mock.path_calls("/api/chat")[0].headers["authorization"] == f"Bearer {secret}"
    stored = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "llm_cache_dir").rglob("*.json"))
    assert secret not in stored and secret not in repr(client) and secret not in json.dumps(resp.usage())
    assert secret not in json.dumps(client.describe())
    plain = OllamaMock()
    mock_client(gen_config(tmp_path, use_cache=False), plain).complete(REQ)       # default: no header
    assert "authorization" not in plain.path_calls("/api/chat")[0].headers


def test_low_ram_is_a_logged_warning_not_an_error(cfg, caplog):
    caplog.set_level(logging.WARNING, logger="trustqa")
    resp = mock_client(cfg, OllamaMock(), ram=lambda: 1_000_000_000).complete(REQ)
    assert LOW_AVAILABLE_RAM in [w.code for w in resp.warnings]
    assert any("available system RAM" in r.getMessage() for r in caplog.records)
    loaded = mock_client(gen_config(cfg.paths.llm_cache_dir.parent / "b"), OllamaMock(loaded=[MODEL]),
                         ram=lambda: 1_000_000_000).complete(REQ)
    assert loaded.warnings == []                                                   # already resident
    plenty = mock_client(gen_config(cfg.paths.llm_cache_dir.parent / "c"), OllamaMock(),
                         ram=lambda: 8_000_000_000).complete(REQ)
    assert plenty.warnings == []


def test_unload_sends_keep_alive_zero_and_never_raises(cfg):
    mock = OllamaMock()
    assert mock_client(cfg, mock).unload() is True
    assert json.loads(mock.path_calls("/api/generate")[0].content) == {"model": MODEL, "keep_alive": 0}
    assert mock_client(cfg, OllamaMock(down=True)).unload() is False
