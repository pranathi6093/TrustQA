"""Hierarchical, section-aware, table-aware chunking (spec §6.1, D-07).

Order: elements in reading order, tables inserted by vertical position with the
SAME rule the ingestion pipeline used to build ``PageRecord.text_representation``
(tested), so chunk order matches extraction order.

Structure
* A *section* is a run of units sharing one ``section_path``. Chunks never cross a
  section boundary. A section holding only headings is carried into the next text of
  the same or a descendant section (skipping tables of that section), so "2 Results"
  is not a lone chunk; if no such text follows, it stays a (short) chunk of its own.
* Tables are always their own chunks; a table also ends the current text chunk.
* PARENT chunks: units packed whole up to ``max_chunk_tokens`` (800). A unit longer
  than that is cut into sentence windows with ``overlap_tokens`` (80) overlap.
  Short sections are NOT merged with neighbours: boundaries win over the 300 target.
* CHILD chunks (indexed units): each parent is split to fit ``child_max_tokens``
  (= model_max_input_tokens - reserved_query_tokens = 448). A parent that already
  fits has exactly one child with identical text (uniform downstream handling).
* Table children are row groups that repeat the caption and header rows (so units
  and column meaning stay visible), never cut a row or a vertical row span, and
  record the exact body-row range in ``Relationships.table_row_range``.

Provenance: text chunks get one ``Provenance`` per piece (source element, page,
bbox, method, OCR confidence, engine) with ``char_start/char_end`` locating the
piece in the chunk text; table chunks get the table's per-page provenance limited to
the pages their rows come from. Warnings are propagated, never dropped: element/table
warnings unchanged, plus page and document warnings of severity >= warning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from trustqa.chunking.normalize import normalize_text
from trustqa.chunking.segmentation import windows
from trustqa.chunking.tokenization import TokenCounter
from trustqa.config import ChunkingConfig
from trustqa.ids import make_chunk_id
from trustqa.ingestion import warnings as W
from trustqa.ingestion.tables import render_markdown
from trustqa.schemas.schema import (
    ChunkLevel,
    ChunkRecord,
    Content,
    ContentType,
    DocumentMeta,
    ElementRecord,
    ExtractionWarning,
    Provenance,
    Relationships,
    Severity,
    TableCell,
    TableData,
    TableRecord,
)

CHUNKER_VERSION = "trustqa-chunker-2"  # 2: child budget = max over all consuming-model tokenizers (D-22)
SEP = "\n\n"
CHUNK_EXCEEDS_MODEL_INPUT = "CHUNK_EXCEEDS_MODEL_INPUT"
FORCED_SPLIT = "FORCED_SPLIT"
NO_CHUNKABLE_CONTENT = "NO_CHUNKABLE_CONTENT"
_PROPAGATED = (Severity.WARNING, Severity.ERROR)


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------
@dataclass
class Unit:
    kind: str                      # "text" | "table"
    text: str                      # normalized
    section_path: tuple[str, ...]
    content_type: ContentType
    provenance: list[Provenance]   # quality-augmented
    element: Optional[ElementRecord] = None
    table: Optional[TableRecord] = None

    @property
    def is_heading(self) -> bool:
        return self.content_type is ContentType.HEADING


@dataclass
class Piece:
    unit: Unit
    start: int
    end: int
    forced: bool = False

    @property
    def text(self) -> str:
        return self.unit.text[self.start:self.end]


@dataclass
class Draft:
    level: ChunkLevel
    section_path: tuple[str, ...]
    pieces: list[Piece] = field(default_factory=list)          # text chunks
    table_unit: Optional[Unit] = None                           # table chunks
    row_range: Optional[tuple[int, int]] = None
    table_text: Optional[str] = None
    table_data: Optional[TableData] = None
    children: list["Draft"] = field(default_factory=list)
    extra_warnings: list[ExtractionWarning] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.table_text if self.table_unit is not None else SEP.join(p.text for p in self.pieces)  # type: ignore[return-value]


def _table_y(t: TableRecord) -> float:
    first = t.content.structured_data.page_nums[0]  # type: ignore[union-attr]
    for p in t.provenance:
        if p.page_num == first and p.bbox is not None:
            return p.bbox[1]
    return 0.0


def order_items(elements: list[ElementRecord], tables: list[TableRecord]) -> list[object]:
    """Document order. Mirrors ingestion.pipeline._build_records: on each page, a table
    is emitted before the first element (with a bbox) whose top lies below the table
    top; remaining tables follow the page's last element."""
    by_page: dict[int, list[ElementRecord]] = {}
    for e in sorted(elements, key=lambda e: e.reading_order):
        by_page.setdefault(e.provenance.page_num, []).append(e)
    t_by_page: dict[int, list[TableRecord]] = {}
    for t in tables:
        t_by_page.setdefault(t.content.structured_data.page_nums[0], []).append(t)  # type: ignore[union-attr]
    out: list[object] = []
    for p in sorted(set(by_page) | set(t_by_page)):
        pending = sorted(t_by_page.get(p, []), key=_table_y)
        for el in by_page.get(p, []):
            ey = el.provenance.bbox[1] if el.provenance.bbox else None
            while pending and ey is not None and _table_y(pending[0]) < ey:
                out.append(pending.pop(0))
            out.append(el)
        out.extend(pending)
    return out


def _dedupe(ws: list[ExtractionWarning]) -> list[ExtractionWarning]:
    seen, out = set(), []
    for w in ws:
        k = (w.code, w.message, w.page_num)
        if k not in seen:
            seen.add(k)
            out.append(w)
    return out


class QualityContext:
    """Page- and document-level warnings to propagate into chunk provenance."""

    def __init__(self, page_warnings: dict[int, list[ExtractionWarning]], doc_warnings: list[ExtractionWarning]):
        self.page = {p: [w for w in ws if w.severity in _PROPAGATED] for p, ws in page_warnings.items()}
        self.doc = [w.model_copy(update={"page_num": None}) for w in doc_warnings if w.severity in _PROPAGATED]

    def augment(self, prov: Provenance, **update) -> Provenance:
        data = prov.model_dump()
        data.update(update)
        data["extraction_warnings"] = [w.model_dump() for w in _dedupe(
            [*prov.extraction_warnings, *self.page.get(prov.page_num, []), *self.doc])]
        return Provenance.model_validate(data)


def build_units(items: list[object], excluded: set[str], quality: QualityContext) -> list[Unit]:
    units: list[Unit] = []
    for it in items:
        if isinstance(it, ElementRecord):
            if it.element_id in excluded:
                continue
            units.append(Unit("text", normalize_text(it.content.text_representation),
                              tuple(it.relationships.section_path), it.content.type,
                              [quality.augment(it.provenance)], element=it))
        else:
            t: TableRecord = it  # type: ignore[assignment]
            units.append(Unit("table", normalize_text(t.content.text_representation),
                              tuple(t.relationships.section_path), ContentType.TABLE,
                              [quality.augment(p) for p in t.provenance], table=t))
    return units


# ---------------------------------------------------------------------------
# Sections and text chunks
# ---------------------------------------------------------------------------
def _group(units: list[Unit]) -> list[tuple[str, tuple[str, ...], list[Unit]]]:
    groups: list[tuple[str, tuple[str, ...], list[Unit]]] = []
    for u in units:
        if u.kind == "table":
            groups.append(("table", u.section_path, [u]))
        elif groups and groups[-1][0] == "text" and groups[-1][1] == u.section_path:
            groups[-1][2].append(u)
        else:
            groups.append(("text", u.section_path, [u]))
    # Heading-only text groups are carried into the next text group of the same or a
    # descendant section, skipping over tables that belong to that section.
    merged: list[tuple[str, tuple[str, ...], list[Unit]]] = []
    carry: dict[int, list[Unit]] = {}
    for i, (kind, path, us) in enumerate(groups):
        if i in carry:
            us = carry.pop(i) + us
        if kind == "text" and all(u.is_heading for u in us):
            j = i + 1
            while j < len(groups) and groups[j][0] == "table" and groups[j][1][: len(path)] == path:
                j += 1
            if j < len(groups) and groups[j][0] == "text" and groups[j][1][: len(path)] == path:
                carry[j] = carry.get(j, []) + us
                continue
        merged.append((kind, path, us))
    return merged


def _pack(items: list[list[Piece]], counter: TokenCounter, budget: int) -> list[list[Piece]]:
    """Greedy packing of item lists (each item = pieces that must stay together)."""
    out: list[list[Piece]] = []
    cur: list[Piece] = []
    for it in items:
        cand = cur + it
        if not cur or counter.count(SEP.join(p.text for p in cand)) <= budget:
            cur = cand
        else:
            out.append(cur)
            cur = list(it)
    if cur:
        out.append(cur)
    return out


def _split_piece(p: Piece, counter: TokenCounter, budget: int, overlap: int) -> list[Piece]:
    if counter.count(p.text) <= budget:
        return [p]
    return [Piece(p.unit, p.start + w.start, p.start + w.end, p.forced or w.forced)
            for w in windows(p.text, counter, budget, overlap)]


def _layout(pieces: list[Piece], counter: TokenCounter, budget: int, overlap: int) -> list[list[Piece]]:
    """Group pieces into chunks of <= budget tokens.

    * Whole pieces that fit are packed greedily (paragraph boundaries need no overlap).
    * A piece that does not fit is cut into overlapping sentence windows; each window
      is its own chunk.
    * Heading pieces are glued to whatever follows them; when that must be cut, the
      windows are sized with the heading's cost reserved, so a heading never ends up
      alone in front of long text.
    """
    out: list[list[Piece]] = []
    packable: list[list[Piece]] = []
    prefix: list[Piece] = []

    def flush():
        nonlocal packable
        out.extend(_pack(packable, counter, budget))
        packable = []

    for p in pieces:
        if p.unit.is_heading and p.start == 0 and p.end == len(p.unit.text):
            prefix.append(p)
            continue
        cost = counter.count(SEP.join(x.text for x in prefix) + SEP + "x") - 1 if prefix else 0
        inner = budget - cost if budget - cost > overlap else budget
        parts = _split_piece(p, counter, inner if counter.count(p.text) > budget - cost else budget, overlap)
        if len(parts) == 1:
            packable.append(prefix + parts)
        else:
            flush()
            out.append(prefix + [parts[0]])
            out.extend([x] for x in parts[1:])
        prefix = []
    if prefix:
        packable.append(prefix)
    flush()
    return out


def _text_drafts(path: tuple[str, ...], units: list[Unit], counter: TokenCounter, cfg: ChunkingConfig,
                 child_counter: TokenCounter) -> list[Draft]:
    pieces = [Piece(u, 0, len(u.text)) for u in units if u.text]
    drafts = []
    for group in _layout(pieces, counter, cfg.max_chunk_tokens, cfg.overlap_tokens):
        parent = Draft(ChunkLevel.PARENT, path, pieces=group)
        if child_counter.count(parent.text) <= cfg.child_max_tokens:
            parent.children = [Draft(ChunkLevel.CHILD, path, pieces=list(group))]
        else:
            parent.children = [Draft(ChunkLevel.CHILD, path, pieces=g)
                               for g in _layout(group, child_counter, cfg.child_max_tokens, cfg.overlap_tokens)]
        drafts.append(parent)
    return drafts


# ---------------------------------------------------------------------------
# Table chunks
# ---------------------------------------------------------------------------
def _valid_row_boundaries(data: TableData) -> set[int]:
    """Body-row boundaries b (between rows b-1 and b) not inside a vertical span."""
    n_hdr = len(data.header_rows)
    bad: set[int] = set()
    for c in data.cells:
        if c.row >= n_hdr and c.row_span > 1:
            r = c.row - n_hdr
            bad.update(range(r + 1, r + c.row_span))
    return {b for b in range(1, data.n_rows) if b not in bad}


def table_slice(data: TableData, start: int, end: int, fallback_page: int) -> TableData:
    """Sub-table of body rows [start, end) with headers, units and caption kept.
    Body cells are re-indexed; original positions are recoverable via table_row_range."""
    n_hdr = len(data.header_rows)
    cells: list[TableCell] = []
    for c in data.cells:
        if c.row < n_hdr:
            cells.append(c)
        elif n_hdr + start <= c.row < n_hdr + end:
            span = min(c.row_span, n_hdr + end - c.row)
            cells.append(c.model_copy(update={"row": c.row - start, "row_span": span}))
    pages = sorted({c.page_num for c in cells if c.page_num is not None and c.row >= n_hdr}) or [fallback_page]
    return TableData.model_validate({
        **data.model_dump(), "n_rows": end - start, "rows": data.rows[start:end],
        "cells": [c.model_dump() for c in cells], "page_nums": pages, "is_multipage": len(pages) > 1,
        "continuation_of": None,
    })


def _table_text(t: TableRecord, data: TableData, start: Optional[int], end: Optional[int]) -> str:
    md = render_markdown(data.headers, data.rows, data.caption)
    if start is None:
        return normalize_text(md)
    total = t.content.structured_data.n_rows  # type: ignore[union-attr]
    return normalize_text(f"[{t.table_id} rows {start + 1}-{end} of {total}]\n{md}")


def _table_drafts(unit: Unit, counter: TokenCounter, cfg: ChunkingConfig) -> list[Draft]:
    t = unit.table
    assert t is not None and t.content.structured_data is not None
    data = t.content.structured_data
    parent = Draft(ChunkLevel.PARENT, unit.section_path, table_unit=unit, table_text=unit.text, table_data=data)
    budget = cfg.child_max_tokens
    if counter.count(unit.text) <= budget or data.n_rows <= 1:
        child = Draft(ChunkLevel.CHILD, unit.section_path, table_unit=unit, table_text=unit.text, table_data=data)
        if counter.count(unit.text) > budget:
            child.extra_warnings.append(_exceeds(unit.provenance[0].page_num, counter.count(unit.text), budget))
        parent.children = [child]
        return [parent]
    valid = _valid_row_boundaries(data) | {data.n_rows}
    first_page = data.page_nums[0]
    i = 0
    while i < data.n_rows:
        best: Optional[int] = None
        for j in sorted(b for b in valid if b > i):
            sl = table_slice(data, i, j, first_page)
            if counter.count(_table_text(t, sl, i, j)) <= budget:
                best = j
            else:
                break
        over = best is None
        j = best if best is not None else min(b for b in valid if b > i)
        sl = table_slice(data, i, j, first_page)
        text = _table_text(t, sl, i, j)
        child = Draft(ChunkLevel.CHILD, unit.section_path, table_unit=unit, row_range=(i, j),
                      table_text=text, table_data=sl)
        if over:
            child.extra_warnings.append(_exceeds(sl.page_nums[0], counter.count(text), budget))
        parent.children.append(child)
        i = j
    return [parent]


def _exceeds(page: int, n: int, budget: int) -> ExtractionWarning:
    return W.make_warning(
        CHUNK_EXCEEDS_MODEL_INPUT,
        f"chunk has {n} tokens > child budget {budget}; it cannot be split without breaking a structural "
        "unit (row/word) and will be truncated by models with a fixed input length",
        Severity.WARNING, component="chunker", page_num=page, tokens=n, budget=budget)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
def build_drafts(units: list[Unit], counter: TokenCounter, cfg: ChunkingConfig,
                 child_counter: Optional[TokenCounter] = None) -> list[Draft]:
    """``counter`` sizes parents; ``child_counter`` (default: ``counter``) sizes children (D-22)."""
    child_counter = child_counter or counter
    drafts: list[Draft] = []
    for kind, path, us in _group(units):
        if kind == "table":
            drafts.extend(_table_drafts(us[0], child_counter, cfg))   # every table budget is a child budget
        else:
            drafts.extend(_text_drafts(path, us, counter, cfg, child_counter))
    return drafts


def _text_provenance(d: Draft) -> list[Provenance]:
    out, pos = [], 0
    for i, p in enumerate(d.pieces):
        if i:
            pos += len(SEP)
        base = p.unit.provenance[0]
        warns = list(base.extraction_warnings)
        if p.forced:
            warns.append(W.make_warning(FORCED_SPLIT, "a sentence longer than the token budget was cut at a word "
                                        "boundary", Severity.INFO, component="chunker", page_num=base.page_num))
        out.append(Provenance.model_validate({
            **base.model_dump(), "source_element_id": p.unit.element.element_id if p.unit.element else None,
            "char_start": pos, "char_end": pos + len(p.text), "extraction_warnings": [w.model_dump() for w in warns],
        }))
        pos += len(p.text)
    return out


def _table_provenance(d: Draft) -> list[Provenance]:
    pages = set(d.table_data.page_nums)  # type: ignore[union-attr]
    return [p for p in d.table_unit.provenance if p.page_num in pages]  # type: ignore[union-attr]


def _attach(prov: list[Provenance], warnings: list[ExtractionWarning]) -> list[Provenance]:
    if not warnings:
        return prov
    out = list(prov)
    for w in warnings:
        idx = next((i for i, p in enumerate(out) if p.page_num == w.page_num), 0)
        p = out[idx]
        out[idx] = Provenance.model_validate({**p.model_dump(), "extraction_warnings": [
            *[x.model_dump() for x in p.extraction_warnings], w.model_copy(update={"page_num": p.page_num}).model_dump()]})
    return out


def _content_type(d: Draft) -> ContentType:
    if d.table_unit is not None:
        return ContentType.TABLE
    types = {p.unit.content_type for p in d.pieces}
    return types.pop() if len(types) == 1 else ContentType.MIXED


def drafts_to_records(drafts: list[Draft], meta: DocumentMeta, counter: TokenCounter,
                      cfg: ChunkingConfig, child_counter: Optional[TokenCounter] = None) -> list[ChunkRecord]:
    """Assign stable IDs (document order: parent, then its children) and build records.
    Parents carry ``counter``'s count and id, children ``child_counter``'s (default: ``counter``)."""
    child_counter = child_counter or counter
    flat: list[tuple[Draft, Optional[Draft]]] = []
    for parent in drafts:
        flat.append((parent, None))
        flat.extend((c, parent) for c in parent.children)

    prepared = []
    for ordinal, (d, parent) in enumerate(flat):
        prov = _table_provenance(d) if d.table_unit is not None else _text_provenance(d)
        n = (child_counter if d.level is ChunkLevel.CHILD else counter).count(d.text)
        extra = list(d.extra_warnings)
        if d.level is ChunkLevel.CHILD and d.table_unit is None and n > cfg.child_max_tokens:
            extra.append(_exceeds(prov[0].page_num, n, cfg.child_max_tokens))
        prov = _attach(prov, extra)
        first_page = min(p.page_num for p in prov)
        prepared.append((d, parent, prov, n, make_chunk_id(meta.doc_id, first_page, ordinal)))

    ids = {id(d): cid for d, _, _, _, cid in prepared}
    child_ids_in_order = [cid for d, parent, _, _, cid in prepared if parent is not None]
    records: list[ChunkRecord] = []
    for d, parent, prov, n, cid in prepared:
        if d.table_unit is not None:
            t = d.table_unit.table
            rel = Relationships(
                parent_section=d.section_path[-1] if d.section_path else None, section_path=list(d.section_path),
                table_ids=[t.table_id], table_row_range=d.row_range)  # type: ignore[union-attr]
            content = Content(type=ContentType.TABLE, text_representation=d.text, structured_data=d.table_data)
        else:
            elem_ids = list(dict.fromkeys(p.unit.element.element_id for p in d.pieces if p.unit.element))
            rel = Relationships(parent_section=d.section_path[-1] if d.section_path else None,
                                section_path=list(d.section_path), source_element_ids=elem_ids)
            content = Content(type=_content_type(d), text_representation=d.text)
        if parent is not None:
            rel.parent_chunk_id = ids[id(parent)]
            k = child_ids_in_order.index(cid)
            rel.related_chunks = [x for x in (child_ids_in_order[k - 1] if k else None,
                                              child_ids_in_order[k + 1] if k + 1 < len(child_ids_in_order) else None) if x]
        else:
            rel.child_chunk_ids = [ids[id(c)] for c in d.children]
        records.append(ChunkRecord(
            chunk_id=cid, document=meta, chunk_level=d.level, provenance=prov, content=content,
            relationships=rel, token_count=n,
            tokenizer_id=(child_counter if d.level is ChunkLevel.CHILD else counter).tokenizer_id,
        ))
    return records
