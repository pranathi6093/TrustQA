"""JSONL writing, reading, validation and malformed-record handling."""

from __future__ import annotations

import json

import pytest

import factories as F
from trustqa.exceptions import JSONLError, MalformedRecordError
from trustqa.io.jsonl import iter_jsonl, read_jsonl, write_jsonl
from trustqa.schemas import schema as S


def test_round_trip_mixed_records(tmp_path, all_valid_records):
    path = tmp_path / "records.jsonl"
    assert write_jsonl(path, all_valid_records) == len(all_valid_records)
    result = read_jsonl(path)
    assert result.ok
    assert result.records == all_valid_records
    assert [type(r) for r in result.records] == [type(r) for r in all_valid_records]


def test_one_json_object_per_line_utf8(tmp_path):
    rec = F.build(S.ElementRecord, F.element_record())
    rec.content.text_representation = "Umsatz €1.234,5 — naïve café"
    path = tmp_path / "e.jsonl"
    write_jsonl(path, [rec])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and "€1.234,5" in lines[0]
    assert read_jsonl(path).records[0].content.text_representation == "Umsatz €1.234,5 — naïve café"


def test_typed_read(tmp_path):
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, [F.build(S.ChunkRecord)])
    assert isinstance(read_jsonl(path, model=S.ChunkRecord).records[0], S.ChunkRecord)


def test_typed_read_rejects_other_record_type(tmp_path):
    path = tmp_path / "mixed.jsonl"
    write_jsonl(path, [F.build(S.ChunkRecord), F.build(S.PageRecord)])
    with pytest.raises(MalformedRecordError, match=r":2: record_type"):
        read_jsonl(path, model=S.ChunkRecord)


def test_append_mode(tmp_path):
    path = tmp_path / "a.jsonl"
    write_jsonl(path, [F.build(S.DocumentRecord)])
    write_jsonl(path, [F.build(S.PageRecord)], mode="a")
    assert [type(r) for r in read_jsonl(path).records] == [S.DocumentRecord, S.PageRecord]


def test_atomic_write_leaves_no_temp_files(tmp_path, all_valid_records):
    path = tmp_path / "x.jsonl"
    write_jsonl(path, all_valid_records)
    assert [p.name for p in tmp_path.iterdir()] == ["x.jsonl"]


def test_invalid_record_is_not_written(tmp_path):
    """In-place mutation of a nested list bypasses assignment validation; the
    writer must re-validate and write nothing."""
    path = tmp_path / "x.jsonl"
    write_jsonl(path, [F.build(S.DocumentRecord)])
    before = path.read_text()
    chunk = F.build(S.ChunkRecord)
    chunk.provenance.clear()  # now violates min_length=1
    with pytest.raises(MalformedRecordError, match="failed validation before write"):
        write_jsonl(path, [F.build(S.PageRecord), chunk])
    assert path.read_text() == before


def test_non_record_rejected(tmp_path):
    with pytest.raises(JSONLError):
        write_jsonl(tmp_path / "x.jsonl", [{"record_type": "chunk"}])  # type: ignore[list-item]


def _write_lines(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bad_file(tmp_path):
    good = F.build(S.DocumentRecord).model_dump_json()
    wrong_version = json.loads(F.build(S.PageRecord).model_dump_json())
    wrong_version["schema_version"] = "2.0"
    missing_field = json.loads(F.build(S.ChunkRecord).model_dump_json())
    del missing_field["provenance"]
    lines = [
        good,                                   # 1 ok
        "{not json",                            # 2 json
        "",                                     # (blank, skipped)
        "[1, 2, 3]",                            # 4 not_object
        json.dumps(wrong_version),              # 5 version
        json.dumps({"schema_version": "1.0", "record_type": "banana"}),  # 6 record_type
        json.dumps(missing_field),              # 7 schema
        good,                                   # 8 duplicate id
    ]
    path = tmp_path / "bad.jsonl"
    _write_lines(path, lines)
    return path


def test_malformed_raise_mode_stops_at_first_bad_line(tmp_path):
    path = _bad_file(tmp_path)
    with pytest.raises(MalformedRecordError) as ei:
        read_jsonl(path)
    assert ei.value.details["line_number"] == 2
    assert ei.value.details["kind"] == "json"


def test_malformed_collect_mode_reports_every_problem(tmp_path):
    path = _bad_file(tmp_path)
    result = read_jsonl(path, on_error="collect")
    assert len(result.records) == 1
    assert [(e.line_number, e.kind) for e in result.errors] == [
        (2, "json"), (4, "not_object"), (5, "version"), (6, "record_type"), (7, "schema"), (8, "schema"),
    ]
    assert "provenance" in result.errors[4].message
    assert "duplicate id" in result.errors[5].message
    assert not result.ok


def test_duplicate_check_can_be_disabled(tmp_path):
    rec = F.build(S.DocumentRecord)
    path = tmp_path / "d.jsonl"
    write_jsonl(path, [rec, rec])
    assert len(read_jsonl(path, check_unique_ids=False).records) == 2


def test_iter_jsonl_streams_and_raises(tmp_path):
    path = _bad_file(tmp_path)
    it = iter_jsonl(path)
    assert isinstance(next(it), S.DocumentRecord)
    with pytest.raises(MalformedRecordError):
        next(it)


def test_empty_file_and_bom(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert read_jsonl(empty).records == []
    bom = tmp_path / "bom.jsonl"
    bom.write_text(F.build(S.DocumentRecord).model_dump_json() + "\n", encoding="utf-8-sig")
    assert len(read_jsonl(bom).records) == 1


def test_missing_file(tmp_path):
    with pytest.raises(JSONLError, match="not found"):
        read_jsonl(tmp_path / "nope.jsonl")
    with pytest.raises(JSONLError):
        list(iter_jsonl(tmp_path / "nope.jsonl"))


def test_bad_on_error_value(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text("")
    with pytest.raises(JSONLError):
        read_jsonl(p, on_error="ignore")  # type: ignore[arg-type]
