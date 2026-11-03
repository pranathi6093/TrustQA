"""Independent verification that every chunk traces back to its PDF sources.

Run before chunks are persisted; any problem raises ``TraceabilityError``. Checks:

1. provenance pages exist, bboxes lie on the page, document identity matches;
2. chunk IDs unique; ID first-page encoding (schema-validated);
3. text chunks: provenance spans tile the chunk text exactly
   (``text == SEP.join(text[s:e] ...)``), each span is a verbatim substring of the
   normalized text of its ``source_element_id``, and that element is listed in
   ``source_element_ids`` and lies on the same page;
4. table chunks: ``table_ids`` resolve; headers, header rows, caption and the body
   rows equal the source TableRecord rows for ``table_row_range`` (or all rows);
   every body cell's raw text equals the source cell at its original position;
5. parent/child links are symmetric; text children are substrings of their parent;
   table children cover the parent table's rows in order, without gaps;
6. coverage: every non-excluded element and every table appears in a parent chunk;
7. children over the token budget carry CHUNK_EXCEEDS_MODEL_INPUT.
"""

from __future__ import annotations

from trustqa.chunking.chunker import CHUNK_EXCEEDS_MODEL_INPUT, SEP
from trustqa.chunking.normalize import normalize_text
from trustqa.exceptions import ProvenanceError
from trustqa.schemas.consistency import check_records_against_pages, check_unique_ids
from trustqa.schemas.schema import (
    ChunkLevel,
    ChunkRecord,
    ContentType,
    DocumentRecord,
    ElementRecord,
    PageRecord,
    TableRecord,
)


class TraceabilityError(ProvenanceError):
    code = "CHUNK_TRACEABILITY_ERROR"


def verify_chunks(
    chunks: list[ChunkRecord],
    document: DocumentRecord,
    pages: list[PageRecord],
    elements: list[ElementRecord],
    tables: list[TableRecord],
    excluded_element_ids: set[str],
    child_budget: int,
) -> list[str]:
    problems: list[str] = []
    problems += check_records_against_pages(chunks, pages, [document])
    problems += check_unique_ids(chunks)
    el = {e.element_id: e for e in elements}
    tb = {t.table_id: t for t in tables}
    by_id = {c.chunk_id: c for c in chunks}
    norm_cache: dict[str, str] = {}

    def norm(eid: str) -> str:
        if eid not in norm_cache:
            norm_cache[eid] = normalize_text(el[eid].content.text_representation)
        return norm_cache[eid]

    covered_elements: set[str] = set()
    covered_tables: set[str] = set()
    for c in chunks:
        cid, text, rel = c.chunk_id, c.content.text_representation, c.relationships
        if c.content.type is ContentType.TABLE:
            problems += _check_table_chunk(c, tb)
            if c.chunk_level is ChunkLevel.PARENT:
                covered_tables.update(rel.table_ids)
        else:
            spans = [(p.char_start, p.char_end, p) for p in c.provenance]
            if any(s is None for s, _, _ in spans):
                problems.append(f"{cid}: text provenance without char span")
                continue
            if SEP.join(text[s:e] for s, e, _ in spans) != text:
                problems.append(f"{cid}: provenance spans do not tile the chunk text")
            for s, e, p in spans:
                eid = p.source_element_id
                if eid is None or eid not in el:
                    problems.append(f"{cid}: span {s}-{e} has unknown source element {eid}")
                    continue
                if eid not in rel.source_element_ids:
                    problems.append(f"{cid}: {eid} missing from source_element_ids")
                if text[s:e] not in norm(eid):
                    problems.append(f"{cid}: span {s}-{e} is not verbatim text of {eid}")
                if el[eid].provenance.page_num != p.page_num:
                    problems.append(f"{cid}: span page {p.page_num} != element page of {eid}")
                if c.chunk_level is ChunkLevel.PARENT:
                    covered_elements.add(eid)
        if c.chunk_level is ChunkLevel.CHILD:
            parent = by_id.get(rel.parent_chunk_id or "")
            if parent is None or cid not in parent.relationships.child_chunk_ids:
                problems.append(f"{cid}: parent link not symmetric")
            elif c.content.type is not ContentType.TABLE and text not in parent.content.text_representation:
                problems.append(f"{cid}: child text is not contained in its parent")
            if c.token_count > child_budget and not any(
                    w.code == CHUNK_EXCEEDS_MODEL_INPUT for p in c.provenance for w in p.extraction_warnings):
                problems.append(f"{cid}: {c.token_count} tokens > budget {child_budget} without warning")
        else:
            if not rel.child_chunk_ids:
                problems.append(f"{cid}: parent without children")
            for ch in rel.child_chunk_ids:
                if ch not in by_id or by_id[ch].relationships.parent_chunk_id != cid:
                    problems.append(f"{cid}: child {ch} does not point back")
            if c.content.type is ContentType.TABLE:
                problems += _check_row_cover(c, [by_id[x] for x in rel.child_chunk_ids if x in by_id])

    for eid, e in el.items():
        if eid not in excluded_element_ids and normalize_text(e.content.text_representation) and eid not in covered_elements:
            problems.append(f"element {eid} is not covered by any parent chunk")
    for tid in tb:
        if tid not in covered_tables:
            problems.append(f"table {tid} is not covered by any parent chunk")
    return problems


def _check_table_chunk(c: ChunkRecord, tb: dict[str, TableRecord]) -> list[str]:
    out: list[str] = []
    rel, data = c.relationships, c.content.structured_data
    if len(rel.table_ids) != 1 or rel.table_ids[0] not in tb or data is None:
        return [f"{c.chunk_id}: table chunk does not resolve to exactly one table"]
    src = tb[rel.table_ids[0]].content.structured_data
    assert src is not None
    if data.table_id != src.table_id or data.headers != src.headers or data.header_rows != src.header_rows \
            or data.caption != src.caption or data.column_units != src.column_units:
        out.append(f"{c.chunk_id}: header/units/caption context differs from source table")
    start, end = rel.table_row_range or (0, src.n_rows)
    if data.rows != src.rows[start:end]:
        out.append(f"{c.chunk_id}: rows differ from source rows [{start}:{end}]")
    n_hdr = len(src.header_rows)
    src_cells = {(x.row, x.col): x.raw_text for x in src.cells}
    for cell in data.cells:
        orig_row = cell.row if cell.row < n_hdr else cell.row + start
        if src_cells.get((orig_row, cell.col)) != cell.raw_text:
            out.append(f"{c.chunk_id}: cell ({cell.row},{cell.col}) differs from source ({orig_row},{cell.col})")
            break
    prov_pages = {p.page_num for p in c.provenance}
    if not set(data.page_nums) <= prov_pages:
        out.append(f"{c.chunk_id}: table pages {data.page_nums} missing from provenance")
    return out


def _check_row_cover(parent: ChunkRecord, children: list[ChunkRecord]) -> list[str]:
    n = parent.content.structured_data.n_rows  # type: ignore[union-attr]
    ranges = [ch.relationships.table_row_range or (0, n) for ch in children]
    pos = 0
    for s, e in ranges:
        if s != pos:
            return [f"{parent.chunk_id}: child row ranges leave a gap or overlap at row {pos}"]
        pos = e
    return [] if pos == n else [f"{parent.chunk_id}: child row ranges stop at {pos} of {n}"]


def assert_traceable(problems: list[str]) -> None:
    if problems:
        raise TraceabilityError(f"{len(problems)} chunk traceability problem(s)", details={"problems": problems[:100]})
