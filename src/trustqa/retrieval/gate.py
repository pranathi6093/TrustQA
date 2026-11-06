"""Tokenizer gate: only exact, current chunks may be indexed (D-07, D-15, Known issue 1/2).

``chunk_status`` compares a document's ``chunks_manifest.json`` with the current
configuration and extraction files. Reasons (any one forces a re-chunk):

* ``CHUNKS_MISSING`` — no ``chunks.jsonl`` or no manifest;
* ``TOKENIZER_APPROXIMATE`` — counts were estimates (``tokenizer_exact: false``);
* ``TOKENIZER_CHANGED`` — the parent tokenizer id differs from ``chunking.tokenizer_id``, or the
  child tokenizer id differs from the max over ``chunking.child_tokenizer_ids`` (D-22; manifests
  written before D-22 have no child tokenizer id and are re-chunked);
* ``CHUNKING_CONFIG_CHANGED`` / ``CHUNKER_VERSION_CHANGED`` / ``SCHEMA_VERSION_CHANGED``;
* ``EXTRACTION_CHANGED`` — an input JSONL's SHA-256 differs from the manifest (re-ingested).

``ensure_chunks_current`` re-chunks such documents with the REAL tokenizer (an
approximate counter is refused) and re-checks them afterwards. ``verify_model_limits``
reads ``model_max_length`` from the embedder's and reranker's own tokenizers and fails
loudly if either is below ``chunking.model_max_input_tokens`` (512). ``check_budget_coverage``
refuses a configuration whose embedder or reranker is not among the child-budget tokenizers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from trustqa.chunking.chunker import CHUNKER_VERSION
from trustqa.chunking.pipeline import CHUNKS_FILE, INPUT_FILES, MANIFEST_FILE, chunk_document
from trustqa.chunking.tokenization import (
    TokenCounter,
    child_tokenizer_id_for,
    get_child_token_counter,
    get_token_counter,
)
from trustqa.config import TrustQAConfig
from trustqa.exceptions import ConfigError, IndexConsistencyError, ModelLoadError
from trustqa.ids import sha256_file
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import SCHEMA_VERSION

log = get_logger("retrieval.gate")

CHUNKS_MISSING = "CHUNKS_MISSING"
TOKENIZER_APPROXIMATE = "TOKENIZER_APPROXIMATE"
TOKENIZER_CHANGED = "TOKENIZER_CHANGED"
CHUNKING_CONFIG_CHANGED = "CHUNKING_CONFIG_CHANGED"
CHUNKER_VERSION_CHANGED = "CHUNKER_VERSION_CHANGED"
SCHEMA_VERSION_CHANGED = "SCHEMA_VERSION_CHANGED"
EXTRACTION_CHANGED = "EXTRACTION_CHANGED"


@dataclass
class ChunkStatus:
    doc_id: str
    reasons: list[str] = field(default_factory=list)
    manifest: Optional[dict] = None

    @property
    def is_current(self) -> bool:
        return not self.reasons


@dataclass
class GateResult:
    doc_id: str
    rechunked: bool
    reasons: list[str]
    error: Optional[Exception] = None

    @property
    def ok(self) -> bool:
        return self.error is None


def chunking_config_json(cfg: TrustQAConfig) -> dict:
    """The chunking config exactly as a manifest stores it (JSON round trip)."""
    return json.loads(json.dumps(cfg.chunking.model_dump(), sort_keys=True, default=str))


def processed_doc_ids(cfg: TrustQAConfig) -> list[str]:
    root = cfg.paths.extracted_dir
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "document.jsonl").exists())


def read_chunk_manifest(cfg: TrustQAConfig, doc_id: str) -> Optional[dict]:
    path = cfg.paths.extracted_dir / doc_id / MANIFEST_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def chunk_status(cfg: TrustQAConfig, doc_id: str, check_inputs: bool = True) -> ChunkStatus:
    d = cfg.paths.extracted_dir / doc_id
    m = read_chunk_manifest(cfg, doc_id)
    st = ChunkStatus(doc_id, manifest=m)
    if m is None or not (d / CHUNKS_FILE).exists():
        st.reasons.append(CHUNKS_MISSING)
        return st
    if m.get("tokenizer_exact") is not True or str(m.get("tokenizer_id", "")).startswith("approx-"):
        st.reasons.append(TOKENIZER_APPROXIMATE)
    if (m.get("tokenizer_id") != cfg.chunking.tokenizer_id
            or m.get("child_tokenizer_id") != child_tokenizer_id_for(cfg.chunking)):
        st.reasons.append(TOKENIZER_CHANGED)
    if m.get("chunking_config") != chunking_config_json(cfg):
        st.reasons.append(CHUNKING_CONFIG_CHANGED)
    if m.get("chunker_version") != CHUNKER_VERSION:
        st.reasons.append(CHUNKER_VERSION_CHANGED)
    if m.get("schema_version") != SCHEMA_VERSION:
        st.reasons.append(SCHEMA_VERSION_CHANGED)
    if check_inputs:
        recorded = m.get("input_sha256") or {}
        for f in INPUT_FILES:
            if not (d / f).exists() or recorded.get(f) != sha256_file(d / f):
                st.reasons.append(EXTRACTION_CHANGED)
                break
    return st


def exact_counters(cfg: TrustQAConfig, counter: Optional[TokenCounter] = None,
                   child_counter: Optional[TokenCounter] = None) -> tuple[TokenCounter, TokenCounter]:
    """(parent counter, child counter), both exact and matching the configuration."""
    cache_dir = str(cfg.paths.model_cache_dir) if cfg.paths.model_cache_dir else None
    counter = counter or get_token_counter(cfg.chunking, cache_dir=cache_dir)
    child_counter = child_counter or get_child_token_counter(cfg.chunking, cache_dir=cache_dir)
    for c, want in ((counter, cfg.chunking.tokenizer_id), (child_counter, child_tokenizer_id_for(cfg.chunking))):
        if not c.is_exact:
            raise ModelLoadError(
                f"tokenizer gate: a real tokenizer is unavailable (got {c.tokenizer_id}); "
                "indexing approximate token counts is refused", details={"tokenizer_id": c.tokenizer_id})
        if c.tokenizer_id != want:
            raise ModelLoadError(f"tokenizer gate: counter {c.tokenizer_id} is not the configured {want}")
    return counter, child_counter


def check_budget_coverage(cfg: TrustQAConfig) -> None:
    """D-22: every model that consumes child chunks must be one of the child-budget tokenizers:
    the embedder, the reranker (when enabled) and, since Phase 6, the NLI model (evidence premises)."""
    ids = cfg.chunking.child_tokenizer_ids
    consumers = {"embedder": cfg.models.embedding.model_id}
    if cfg.retrieval.use_reranker:
        consumers["reranker"] = cfg.models.reranker.model_id
    consumers["nli"] = cfg.models.nli.model_id
    missing = {role: mid for role, mid in consumers.items() if mid not in ids}
    if missing:
        raise ConfigError(f"child chunks are budgeted with {ids}, which does not cover {missing}; add them to "
                          "chunking.child_budget_tokenizers (D-22)", details={"missing": missing})


def ensure_chunks_current(cfg: TrustQAConfig, doc_ids: Optional[list[str]] = None,
                          counter: Optional[TokenCounter] = None, force: bool = False) -> list[GateResult]:
    """Re-chunk every document whose chunks are approximate or stale. Per-document failures
    are returned in place (never hidden); a missing real tokenizer raises immediately."""
    ids = processed_doc_ids(cfg) if doc_ids is None else list(doc_ids)
    check_budget_coverage(cfg)
    counters: Optional[tuple[TokenCounter, TokenCounter]] = None
    out: list[GateResult] = []
    for doc_id in ids:
        try:
            st = chunk_status(cfg, doc_id)
            if st.is_current and not force:
                out.append(GateResult(doc_id, False, []))
                continue
            counters = counters or exact_counters(cfg, counter)
            log.info("re-chunking %s (%s)", doc_id, ", ".join(st.reasons) or "forced")
            chunk_document(doc_id, cfg, counters[0], child_counter=counters[1])
            after = chunk_status(cfg, doc_id)
            if not after.is_current:
                raise IndexConsistencyError(f"{doc_id}: still not current after re-chunking: {after.reasons}")
            out.append(GateResult(doc_id, True, st.reasons or ["FORCED"]))
        except ModelLoadError:
            raise
        except Exception as e:
            log.error("tokenizer gate failed for %s: %s", doc_id, e)
            out.append(GateResult(doc_id, False, [], e))
    return out


def verify_model_limits(cfg: TrustQAConfig, embedder, reranker=None) -> dict:
    """model_max_length of each model tokenizer must be >= chunking.model_max_input_tokens."""
    need = cfg.chunking.model_max_input_tokens
    found: dict[str, dict] = {}
    for role, model in (("embedder", embedder), ("reranker", reranker)):
        if model is None:
            continue
        mml = int(model.tokenizer_max_length)
        found[role] = {"model_id": model.model_id, "tokenizer_model_max_length": mml}
        if mml < need:
            raise ModelLoadError(
                f"{role} {model.model_id}: tokenizer model_max_length {mml} < model_max_input_tokens {need}; "
                "child chunks (D-07) would be truncated", details=found[role])
    return {"required_min": need, **found}
