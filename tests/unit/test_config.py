"""Central configuration: agreed defaults, layering, validation, secrets."""

from __future__ import annotations

import pytest

from trustqa.config import REPO_ROOT, get_secret, load_config
from trustqa.exceptions import ConfigError


def cfg(**kw):
    kw.setdefault("env", {})
    return load_config(**kw)


def test_agreed_initial_defaults():
    c = cfg()
    assert (c.retrieval.dense_top_k, c.retrieval.bm25_top_k, c.retrieval.rrf_top_k, c.retrieval.reranker_top_k) == (20, 20, 20, 5)
    assert (c.chunking.min_chunk_tokens, c.chunking.max_chunk_tokens, c.chunking.overlap_tokens) == (300, 800, 80)
    assert c.models.embedding.model_id == "BAAI/bge-small-en-v1.5"
    assert c.models.reranker.model_id == "BAAI/bge-reranker-base"
    assert c.models.nli.model_id == "cross-encoder/nli-deberta-v3-large"
    assert c.models.device == "cpu"   # D-05: CPU-only target laptop
    assert c.limits.max_concurrent_jobs == 1


def test_llm_configured_by_d01_and_needs_no_key():
    # D-01 (2026-11-04): local Ollama model; no API key and no .env needed for generation
    g = cfg().generation
    assert g.is_configured is True and g.provider == "ollama" and g.api_key_env is None


def test_paths_resolved_against_repo_root():
    c = cfg()
    assert c.paths.uploads_dir == REPO_ROOT / "data" / "uploads"
    assert c.paths.model_cache_dir is None


def test_overrides_dict():
    assert cfg(overrides={"retrieval": {"reranker_top_k": 3}}).retrieval.reranker_top_k == 3


def test_override_yaml_file(tmp_path):
    p = tmp_path / "local.yaml"
    p.write_text("chunking:\n  overlap_tokens: 40\n")
    c = cfg(path=p)
    assert c.chunking.overlap_tokens == 40
    assert c.chunking.max_chunk_tokens == 800   # untouched keys keep defaults


def test_env_overrides_win():
    c = cfg(env={"TRUSTQA__RETRIEVAL__DENSE_TOP_K": "30", "TRUSTQA__MODELS__DEVICE": "cpu"},
            overrides={"retrieval": {"dense_top_k": 25}})
    assert c.retrieval.dense_top_k == 30
    assert c.models.device == "cpu"


def test_env_config_path(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("api:\n  port: 9000\n")
    assert cfg(env={"TRUSTQA_CONFIG": str(p)}).api.port == 9000


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunking": {"min_chunk_tokens": 900}},           # min > max
        {"chunking": {"overlap_tokens": 300}},             # overlap >= min
        {"retrieval": {"reranker_top_k": 50}},             # > rrf_top_k
        {"retrieval": {"rrf_top_k": 100}},                 # > dense + bm25
        {"retrieval": {"dense_top_k": 0}},
        {"models": {"device": "tpu"}},
        {"limits": {"max_upload_mb": -1}},
        {"retrieval": {"unknown_key": 1}},                 # typos are errors
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ConfigError):
        cfg(overrides=overrides)


def test_bad_env_override_shape():
    with pytest.raises(ConfigError):
        cfg(env={"TRUSTQA__RETRIEVAL": "1"})


def test_missing_and_invalid_yaml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        cfg(path=tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("retrieval: [unclosed\n")
    with pytest.raises(ConfigError, match="invalid YAML"):
        cfg(path=bad)


def test_secrets_only_from_env():
    assert get_secret("MY_KEY", env={"MY_KEY": "abc"}) == "abc"
    with pytest.raises(ConfigError, match="MY_KEY"):
        get_secret("MY_KEY", env={})


def test_default_yaml_contains_no_secret_values():
    text = (REPO_ROOT / "configs" / "default.yaml").read_text()
    assert "sk-" not in text and "api_key:" not in text
