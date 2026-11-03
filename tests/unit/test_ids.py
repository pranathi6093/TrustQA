"""ID generators produce IDs that the schema accepts, deterministically."""

from __future__ import annotations

import re

import pytest

from trustqa import ids
from trustqa.schemas import schema as S

H = "0123456789abcdef" * 4


def test_sha256(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"hello")
    assert ids.sha256_file(p) == ids.sha256_bytes(b"hello")
    assert len(ids.sha256_file(p)) == 64


def test_doc_id_is_content_derived():
    assert ids.make_doc_id(H) == "DOC_0123456789abcdef"
    assert ids.make_doc_id(H) == ids.make_doc_id(H)
    with pytest.raises(ValueError):
        ids.make_doc_id("ABC")


@pytest.mark.parametrize(
    "value,pattern",
    [
        (ids.make_doc_id(H), S.DOC_ID_PATTERN),
        (ids.make_page_id(ids.make_doc_id(H), 1), S.PAGE_ID_PATTERN),
        (ids.make_element_id(ids.make_doc_id(H), 2, 0), S.ELEMENT_ID_PATTERN),
        (ids.make_table_id(ids.make_doc_id(H), 2, 1), S.TABLE_ID_PATTERN),
        (ids.make_chunk_id(ids.make_doc_id(H), 5, 12), S.CHUNK_ID_PATTERN),
        (ids.make_query_id(), S.QUERY_ID_PATTERN),
        (ids.make_answer_id("abc"), S.ANSWER_ID_PATTERN),
        (ids.make_index_build_id(), S.INDEX_BUILD_ID_PATTERN),
        (ids.make_evidence_id("Q_abc", "DOC_x_P1_C0"), S.EVIDENCE_ID_PATTERN),
        (ids.make_claim_id("ANS_abc", 2), S.CLAIM_ID_PATTERN),
        (ids.make_citation_id("ANS_abc_CL2", 0), S.CITATION_ID_PATTERN),
        (ids.make_conflict_id("ANS_abc", 0), S.CONFLICT_ID_PATTERN),
        (ids.make_display_label(1), S.DOC_ID_PATTERN),
    ],
)
def test_generated_ids_match_schema_patterns(value, pattern):
    assert re.match(pattern, value), (value, pattern)


def test_evidence_id_deterministic_per_query_and_chunk():
    a = ids.make_evidence_id("Q_x", "DOC_a_P1_C0")
    assert a == ids.make_evidence_id("Q_x", "DOC_a_P1_C0")
    assert a != ids.make_evidence_id("Q_y", "DOC_a_P1_C0")
    assert a != ids.make_evidence_id("Q_x", "DOC_a_P1_C1")


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_page_numbers_are_one_based(bad):
    with pytest.raises(ValueError):
        ids.make_page_id("DOC_a", bad)


def test_tokens_must_be_alphanumeric():
    with pytest.raises(ValueError):
        ids.make_query_id("bad token")
    with pytest.raises(ValueError):
        ids.make_evidence_id("X_abc", "DOC_a_P1_C0")
