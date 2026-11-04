"""Chunking stage: persisted extraction records -> verified chunk records.

``create_chunks`` is pure (records in, records out; spec §10). ``chunk_document``
loads ``extracted_dir/<doc_id>/{document,pages,elements,tables}.jsonl`` with strict
validation, chunks, runs the independent traceability verification, and writes:

* ``chunks.jsonl`` — ChunkRecords (parents then their children, document order);
* ``chunks_manifest.json`` — chunker version, schema version, tokenizer id and whether
  counts are exact, the chunking config, SHA-256 of every input JSONL, counts and the
  list of excluded elements with reasons. Phase 4 uses it to detect stale chunks.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from trustqa.chunking.chunker import (
    CHUNKER_VERSION,
    NO_CHUNKABLE_CONTENT,
    QualityContext,
    build_drafts,
    build_units,
    drafts_to_records,
    order_items,
)
from trustqa.chunking.normalize import Exclusion, find_exclusions
from trustqa.chunking.tokenization import TokenCounter, get_child_token_counter, get_token_counter
from trustqa.chunking.traceability import assert_traceable, verify_chunks
from trustqa.config import TrustQAConfig, load_config
from trustqa.exceptions import JSONLError
from trustqa.ids import sha256_file
from trustqa.ingestion import warnings as W
from trustqa.io.jsonl import read_jsonl, write_jsonl
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import (
    SCHEMA_VERSION,
    ChunkLevel,
    ChunkRecord,
    DocumentRecord,
    ElementRecord,
    ExtractionWarning,
    PageRecord,
    Severity,
    TableRecord,
)

log = get_logger("chunking.pipeline")
APPROXIMATE_TOKEN_COUNTS = "APPROXIMATE_TOKEN_COUNTS"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "chunks_manifest.json"
INPUT_FILES = ("document.jsonl", "pages.jsonl", "elements.jsonl", "tables.jsonl")


@dataclass
class ChunkingResult:
    doc_id: str
    chunks: list[ChunkRecord]
    exclusions: list[Exclusion]
    tokenizer_id: str
    tokenizer_exact: bool
    warnings: list[ExtractionWarning] = field(default_factory=list)
    output_dir: Optional[Path] = None
    manifest: Optional[dict] = None
    child_tokenizer_id: Optional[str] = None      # D-22: id of the child-budget (max) counter
    child_tokenizer_exact: Optional[bool] = None
    tokenizers: list[dict] = field(default_factory=list)   # every tokenizer used: id, exact, role

    @property
    def parents(self) -> list[ChunkRecord]:
        return [c for c in self.chunks if c.chunk_level is ChunkLevel.PARENT]

    @property
    def children(self) -> list[ChunkRecord]:
        return [c for c in self.chunks if c.chunk_level is ChunkLevel.CHILD]


def create_chunks(
    document: DocumentRecord,
    pages: list[PageRecord],
    elements: list[ElementRecord],
    tables: list[TableRecord],
    config: Optional[TrustQAConfig] = None,
    counter: Optional[TokenCounter] = None,
    child_counter: Optional[TokenCounter] = None,
) -> ChunkingResult:
    """Spec §10: page/element/table records -> verified chunk records (no I/O).

    ``counter`` sizes parents, ``child_counter`` the child budget (D-22: max over every
    consuming model's tokenizer). An injected ``counter`` without ``child_counter`` governs
    both levels; with neither, both come from the configuration."""
    cfg = (config or load_config()).chunking
    if counter is None:
        counter = get_token_counter(cfg)
        child_counter = child_counter or get_child_token_counter(cfg)
    child_counter = child_counter or counter
    exclusions = find_exclusions(elements, len(pages), cfg)
    excluded = {x.element_id for x in exclusions}
    quality = QualityContext({p.page_num: p.warnings for p in pages}, document.warnings)
    units = build_units(order_items(elements, tables), excluded, quality)
    drafts = build_drafts(units, counter, cfg, child_counter)
    chunks = drafts_to_records(drafts, document.document, counter, cfg, child_counter)

    assert_traceable(verify_chunks(chunks, document, pages, elements, tables, excluded, cfg.child_max_tokens))

    warnings: list[ExtractionWarning] = []
    if not chunks:
        warnings.append(W.make_warning(NO_CHUNKABLE_CONTENT, "document produced no chunkable content "
                                       f"({len(elements)} elements, {len(tables)} tables, {len(exclusions)} excluded)",
                                       Severity.WARNING, component="chunker"))
    if not (counter.is_exact and child_counter.is_exact):
        approx = [c.tokenizer_id for c in _members(counter, child_counter) if not c.is_exact]
        warnings.append(W.make_warning(
            APPROXIMATE_TOKEN_COUNTS,
            f"token counts are estimates ({', '.join(approx)}); a configured tokenizer was unavailable. "
            "Re-chunk with the real tokenizers before indexing.", Severity.WARNING, component="chunker"))
    roles = {}
    for c in getattr(child_counter, "members", [child_counter]):
        roles[c.tokenizer_id] = (c.is_exact, "child")
    exact_p = counter.is_exact
    roles[counter.tokenizer_id] = (exact_p, "parent+child" if counter.tokenizer_id in roles else "parent")
    return ChunkingResult(document.document.doc_id, chunks, exclusions, counter.tokenizer_id,
                          counter.is_exact and child_counter.is_exact, warnings,
                          child_tokenizer_id=child_counter.tokenizer_id, child_tokenizer_exact=child_counter.is_exact,
                          tokenizers=[{"tokenizer_id": k, "exact": e, "role": r} for k, (e, r) in roles.items()])


def _members(*counters: TokenCounter) -> list[TokenCounter]:
    out: dict[str, TokenCounter] = {}
    for c in counters:
        for m in getattr(c, "members", [c]):
            out.setdefault(m.tokenizer_id, m)
    return list(out.values())


def _load(extracted: Path, doc_id: str):
    d = extracted / doc_id
    missing = [f for f in INPUT_FILES if not (d / f).exists()]
    if missing:
        raise JSONLError(f"{doc_id}: extraction outputs missing {missing}; run ingestion first",
                         details={"dir": str(d)})
    doc = read_jsonl(d / "document.jsonl", model=DocumentRecord).records
    if len(doc) != 1:
        raise JSONLError(f"{doc_id}: document.jsonl must hold exactly one record")
    return (d, doc[0], read_jsonl(d / "pages.jsonl", model=PageRecord).records,
            read_jsonl(d / "elements.jsonl", model=ElementRecord).records,
            read_jsonl(d / "tables.jsonl", model=TableRecord).records)


def _write_json_atomic(path: Path, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=True, default=str)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def chunk_document(
    doc_id: str,
    config: Optional[TrustQAConfig] = None,
    counter: Optional[TokenCounter] = None,
    write: bool = True,
    child_counter: Optional[TokenCounter] = None,
) -> ChunkingResult:
    cfg = config or load_config()
    d, document, pages, elements, tables = _load(cfg.paths.extracted_dir, doc_id)
    if document.document.doc_id != doc_id:
        raise JSONLError(f"document.jsonl in {d} belongs to {document.document.doc_id}, not {doc_id}")
    result = create_chunks(document, pages, elements, tables, cfg, counter, child_counter)  # type: ignore[arg-type]
    result.output_dir = d
    result.manifest = {
        "chunker_version": CHUNKER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "doc_id": doc_id,
        "file_hash": document.document.file_hash,
        "tokenizer_id": result.tokenizer_id,
        "tokenizer_exact": result.tokenizer_exact,          # true only if EVERY tokenizer below is exact
        "child_tokenizer_id": result.child_tokenizer_id,    # D-22: child budget = max over these tokenizers
        "tokenizers": result.tokenizers,
        "chunking_config": cfg.chunking.model_dump(),
        "child_max_tokens": cfg.chunking.child_max_tokens,
        "input_sha256": {f: sha256_file(d / f) for f in INPUT_FILES},
        "counts": {"parents": len(result.parents), "children": len(result.children),
                   "elements": len(elements), "tables": len(tables), "excluded": len(result.exclusions)},
        "exclusions": [x.__dict__ for x in result.exclusions],
        "warnings": [w.model_dump() for w in result.warnings],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if write:
        write_jsonl(d / CHUNKS_FILE, result.chunks)
        _write_json_atomic(d / MANIFEST_FILE, result.manifest)
    log.info("chunked %s: %d parents, %d children, %d excluded, tokenizer=%s", doc_id, len(result.parents),
             len(result.children), len(result.exclusions), result.tokenizer_id)
    return result


def chunk_all(config: Optional[TrustQAConfig] = None, counter: Optional[TokenCounter] = None) -> list:
    """Chunk every processed document; failures are returned in place, not hidden."""
    cfg = config or load_config()
    out: list = []
    root = cfg.paths.extracted_dir
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "document.jsonl").exists()):
        try:
            out.append(chunk_document(d.name, cfg, counter))
        except Exception as e:
            log.error("chunking failed for %s: %s", d.name, e)
            out.append(e)
    return out


def load_chunks(doc_id: str, config: Optional[TrustQAConfig] = None) -> list[ChunkRecord]:
    cfg = config or load_config()
    return read_jsonl(cfg.paths.extracted_dir / doc_id / CHUNKS_FILE, model=ChunkRecord).records  # type: ignore[return-value]
