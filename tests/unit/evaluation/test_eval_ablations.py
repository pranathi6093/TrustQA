"""The 11 ablations as named variants: each differs from the complete system in exactly the intended factor."""

from __future__ import annotations

import pytest

from trustqa.config import load_config
from trustqa.evaluation.ablations import (
    ABLATIONS,
    BASE,
    COSTS,
    PROPOSED_SCHEDULE,
    VARIANTS,
    WORKSPACES,
    estimate_plan,
    estimate_variant,
    required_variants,
    required_workspaces,
)
from trustqa.evaluation.baseline import BASELINE_PROMPT_VERSION, baseline_config, build_request


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out.update(_flat(v, key + ".") if isinstance(v, dict) else {key: v})
    return out


def _diff(name):
    base = _flat(load_config(env={}, load_dotenv_file=False).model_dump(mode="json"))
    cfg = _flat(load_config(env={}, load_dotenv_file=False,
                            overrides=VARIANTS[name].config_overrides()).model_dump(mode="json"))
    return {k: (base[k], cfg[k]) for k in base if base[k] != cfg[k]}


def test_all_eleven_ablations_are_defined_with_known_variants():
    numbers = [a.number for a in ABLATIONS if a.number <= 11]
    assert numbers == list(range(1, 12))
    for a in ABLATIONS:
        assert len(a.variants) >= 2 and all(v in VARIANTS for v in a.variants)


@pytest.mark.parametrize("name,expected", [
    (BASE, {}),
    ("basic_rag", {"retrieval.use_bm25": (True, False), "retrieval.use_reranker": (True, False)}),
    ("retrieval_dense", {"retrieval.use_bm25": (True, False)}),
    ("retrieval_bm25", {"retrieval.use_dense": (True, False)}),
    ("retrieval_no_rerank", {"retrieval.use_reranker": (True, False)}),
    ("quality_aware_off", {"verification.quality_aware": (True, False)}),
    ("index_section_path", {"retrieval.index_section_path": (False, True)}),
    ("parsing_basic", {}), ("tables_flattened", {}), ("ocr_degraded", {}), ("corpus_consistent", {}),
    ("verify_nli_only", {}), ("no_verification", {}), ("no_abstention", {}), ("citations_unvalidated", {}),
])
def test_query_time_config_differs_only_in_the_ablated_factor(name, expected):
    assert _diff(name) == expected


def test_parsing_and_corpus_ablations_change_only_the_workspace():
    assert WORKSPACES[VARIANTS["parsing_basic"].workspace].parser == "pymupdf"
    assert WORKSPACES[VARIANTS["tables_flattened"].workspace].transform == "flatten_tables"
    assert WORKSPACES[VARIANTS["ocr_degraded"].workspace].transform == "degrade_ocr"
    assert WORKSPACES[VARIANTS["corpus_consistent"].workspace].transform == "exclude_documents"
    for v in VARIANTS.values():
        if v.kind in ("verify_replay", "derived"):
            assert v.llm_calls_per_question == 0
            assert (v.base, v.workspace) == (("live_demo", "docling") if v.name.startswith("live_demo")
                                             else (BASE, "docling"))


def test_verification_only_ablations_reuse_cached_generation():
    for n in ("verify_nli_only", "no_verification", "citations_unvalidated", "no_abstention", "quality_aware_off"):
        assert VARIANTS[n].kind in ("verify_replay", "derived")
    assert VARIANTS["verify_nli_only"].numbers is False and VARIANTS[BASE].numbers is True
    assert required_variants(["verify_nli_only"]) == [BASE, "verify_nli_only"]
    assert required_workspaces(["verify_nli_only", "no_abstention"]) == []
    assert required_workspaces(["ocr_degraded"]) == ["docling", "docling_degraded_ocr"]
    assert required_workspaces(["tables_flattened"]) == ["docling", "docling_flat_tables"]
    with pytest.raises(KeyError):
        required_variants(["nope"])


def test_basic_rag_is_fair(tmp_path):
    from generation_builders import make_evidence

    cfg = load_config(env={}, load_dotenv_file=False, overrides=VARIANTS["basic_rag"].config_overrides())
    full = load_config(env={}, load_dotenv_file=False)
    b = baseline_config(cfg)
    # same LLM and decoding settings; only the cache namespace differs
    for k in ("provider", "model_id", "model_digest", "temperature", "seed", "num_ctx", "max_output_tokens"):
        assert getattr(b.generation, k) == getattr(full.generation, k)
    assert b.generation.prompt_version == BASELINE_PROMPT_VERSION != full.generation.prompt_version
    assert b.retrieval.reranker_top_k == full.retrieval.reranker_top_k          # same final evidence count
    req, omitted = build_request("What was revenue?", [make_evidence("Revenue rose.", i) for i in range(3)], b)
    assert "[3] Revenue rose." in req.user and not omitted
    assert "quality" not in req.user                                            # no TrustQA quality notes


def test_estimates_are_ranges_with_sources():
    est = estimate_variant(BASE, 50, pages=100, scanned_pages=10)
    assert est["total"]["low_s"] < est["total"]["high_s"]
    assert est["parts"]["per_question"]["low_s"] >= 90.0           # never below the user's 1.5 min guidance
    assert estimate_variant("no_abstention", 50)["llm_calls"] == 0
    assert estimate_variant("verify_nli_only", 50)["total"]["high_s"] < est["total"]["low_s"]
    plan = estimate_plan(["verify_nli_only", "basic_rag"], {BASE: 50, "verify_nli_only": 50, "basic_rag": 50},
                         pages=100, scanned_pages=10)
    assert [r["variant"] for r in plan["rows"]] == [BASE, "verify_nli_only", "basic_rag"]
    # the docling workspace is built once: basic_rag reuses it
    assert "ingestion_and_index" not in plan["rows"][2]["parts"]
    assert "ESTIMATES" in plan["note"] and all(s for s in plan["sources"].values())
    assert any("ASSUMPTION" in s for _, _, s in COSTS.values())
    assert {v for _, _, vs in PROPOSED_SCHEDULE for v in vs if v in VARIANTS} == set(VARIANTS)
