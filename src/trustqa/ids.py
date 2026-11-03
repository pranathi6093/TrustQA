"""Canonical identifier generation. All modules must use these helpers.

ID scheme (PROVISIONAL — decision D-03 in PROJECT_STATE.md, awaiting approval):

* ``doc_id = "DOC_" + sha256(file_bytes)[:16]`` — content-derived, so the same
  file always gets the same ID across re-ingestion and index rebuilds. The full
  hash is stored separately in ``file_hash`` and is used for duplicate checks.
  A sequential, human-friendly ``display_label`` (``DOC_001``) may be stored on
  the DocumentRecord but is never used as a key.
* Page/element/table/chunk IDs are hierarchical: ``{doc_id}_P{page}_{E|T|C}{n}``
  where ``page`` is the 1-based (first) page of the item.
* Query/answer/index-build IDs: ``Q_<token>``, ``ANS_<token>``, ``IDX_<token>``.
* Evidence IDs are scoped to a query: ``EV_<query token>_<12-hex digest of chunk_id>``,
  so the same chunk retrieved for the same query always has the same ID.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Optional, Union

_HASH_CHUNK = 1024 * 1024
DOC_ID_HASH_CHARS = 16
_TOKEN_RE = re.compile(r"^[A-Za-z0-9]+$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Union[str, Path]) -> str:
    """Stream a file through SHA-256 (constant memory)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_HASH_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _require_token(token: str, what: str) -> str:
    if not _TOKEN_RE.match(token):
        raise ValueError(f"{what} token must be alphanumeric (got {token!r})")
    return token


def _require_positive(n: int, what: str) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"{what} must be a positive int (got {n!r})")
    return n


def _require_non_negative(n: int, what: str) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"{what} must be a non-negative int (got {n!r})")
    return n


def make_doc_id(file_hash: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", file_hash):
        raise ValueError("file_hash must be a lower-case 64-char SHA-256 hex digest")
    return f"DOC_{file_hash[:DOC_ID_HASH_CHARS]}"


def make_display_label(ordinal: int) -> str:
    return f"DOC_{_require_positive(ordinal, 'ordinal'):03d}"


def make_page_id(doc_id: str, page_num: int) -> str:
    return f"{doc_id}_P{_require_positive(page_num, 'page_num')}"


def make_element_id(doc_id: str, page_num: int, ordinal: int) -> str:
    return f"{make_page_id(doc_id, page_num)}_E{_require_non_negative(ordinal, 'ordinal')}"


def make_table_id(doc_id: str, page_num: int, ordinal: int) -> str:
    return f"{make_page_id(doc_id, page_num)}_T{_require_non_negative(ordinal, 'ordinal')}"


def make_chunk_id(doc_id: str, first_page_num: int, ordinal: int) -> str:
    return f"{make_page_id(doc_id, first_page_num)}_C{_require_non_negative(ordinal, 'ordinal')}"


def new_token(n_hex: int = 16) -> str:
    return uuid.uuid4().hex[:n_hex]


def make_query_id(token: Optional[str] = None) -> str:
    return f"Q_{_require_token(token, 'query') if token else new_token()}"


def make_answer_id(token: Optional[str] = None) -> str:
    return f"ANS_{_require_token(token, 'answer') if token else new_token()}"


def make_index_build_id(token: Optional[str] = None) -> str:
    return f"IDX_{_require_token(token, 'index build') if token else new_token()}"


def make_evidence_id(query_id: str, chunk_id: str) -> str:
    if not query_id.startswith("Q_"):
        raise ValueError("query_id must start with 'Q_'")
    q_token = _require_token(query_id[2:], "query")
    digest = hashlib.sha256(chunk_id.encode("utf-8")).hexdigest()[:12]
    return f"EV_{q_token}_{digest}"


def make_claim_id(answer_id: str, claim_index: int) -> str:
    return f"{answer_id}_CL{_require_non_negative(claim_index, 'claim_index')}"


def make_citation_id(claim_id: str, ordinal: int) -> str:
    return f"{claim_id}_CIT{_require_non_negative(ordinal, 'ordinal')}"


def make_conflict_id(answer_id: str, ordinal: int) -> str:
    return f"{answer_id}_CF{_require_non_negative(ordinal, 'ordinal')}"
