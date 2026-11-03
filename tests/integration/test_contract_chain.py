"""Integration: a document -> page -> table -> chunk -> evidence -> claim ->
citation -> verification -> answer chain survives JSONL persistence with every
provenance field (doc_id, page, bbox, method, table_id, evidence_id) intact."""

from __future__ import annotations

import pytest

from trustqa.io.jsonl import read_jsonl, write_jsonl
from trustqa.schemas import schema as S
from trustqa.schemas.consistency import assert_consistent, check_records_against_pages, check_unique_ids

pytestmark = pytest.mark.integration


def test_full_chain_round_trip(tmp_path, all_valid_records):
    path = tmp_path / "chain.jsonl"
    write_jsonl(path, all_valid_records)
    records = read_jsonl(path).records
    by_type = {type(r): r for r in records}

    doc = by_type[S.DocumentRecord]
    page = by_type[S.PageRecord]
    table = by_type[S.TableRecord]
    chunk = by_type[S.ChunkRecord]
    evidence = by_type[S.EvidenceRecord]
    answer = by_type[S.FinalAnswer]

    # identity flows unchanged from registry to final answer
    for rec in (page, table, chunk, evidence, *answer.evidence):
        assert rec.document == doc.document

    # provenance identical at every stage
    assert chunk.provenance == table.provenance == evidence.provenance == answer.evidence[0].provenance
    prov = evidence.provenance[0]
    assert prov.page_num == page.page_num == 12
    assert prov.bbox == (120.0, 250.0, 480.0, 390.0)
    assert prov.extraction_method is S.ExtractionMethod.DOCLING

    # table provenance reaches evidence and the numerical trace
    assert table.table_id in chunk.relationships.table_ids
    assert evidence.content.structured_data.table_id == table.table_id
    operand = answer.verifications[0].numerical_checks[0].operands[0]
    assert (operand.table_id, operand.page_num, operand.evidence_id) == (table.table_id, 12, evidence.evidence_id)

    # evidence id links claim, citation and verification
    assert answer.claims[0].cited_evidence_ids == [evidence.evidence_id]
    assert answer.citations[0].evidence_id == evidence.evidence_id
    assert answer.verifications[0].supporting_evidence_ids == [evidence.evidence_id]
    assert answer.citations[0].page_num in evidence.page_nums

    # cross-record checks pass for the whole set
    source = [r for r in records if isinstance(r, (S.ElementRecord, S.TableRecord, S.ChunkRecord, S.EvidenceRecord))]
    assert_consistent(check_records_against_pages(source, [page], [doc]))
    assert check_unique_ids(records) == []


def test_jsonl_files_per_stage(tmp_path, all_valid_records):
    """Phases persist one record type per file; typed reads enforce that."""
    for rec in all_valid_records:
        write_jsonl(tmp_path / f"{rec.record_type}.jsonl", [rec])
    for name, model in S.RECORD_TYPES.items():
        loaded = read_jsonl(tmp_path / f"{name}.jsonl", model=model).records
        assert len(loaded) == 1 and isinstance(loaded[0], model)
