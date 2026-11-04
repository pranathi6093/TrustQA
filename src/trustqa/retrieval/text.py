"""Deterministic text handling shared by both retrievers.

* ``index_text`` — the exact string that is embedded, BM25-indexed and reranked for a
  child chunk. By default it is the chunk text itself; with ``index_section_path`` the
  section path (``relationships.section_path``, never part of the stored chunk text) is
  prefixed. Evidence always carries the unmodified chunk content.
* ``bm25_tokenize`` — pure function, no locale or model state: Phase 3 ``normalize_text``
  (NFC, ligatures, invisible characters) -> ``casefold`` -> regex tokens. A token is a
  single CJK character, a number with internal separators kept whole (``1,234.5``), or a
  run of letters/digits (``2024``, ``q3``, ``1o5``, ``revenue``). Punctuation is dropped.
  No stop words and no stemming (language-neutral; recorded as ``BM25_TOKENIZER_VERSION``
  in the index manifest so any change forces a rebuild).
"""

from __future__ import annotations

import re

from trustqa.chunking.normalize import normalize_text
from trustqa.schemas.schema import ChunkRecord

BM25_TOKENIZER_VERSION = "trustqa-bm25-tok-1"
INDEX_TEXT_VERSION = "trustqa-index-text-1"
SECTION_SEPARATOR = " > "

_CJK = r"぀-ヿ㐀-䶿一-鿿가-힯豈-﫿"
# A formatted number needs at least one separator and must not run into a letter/digit,
# so OCR-suspect tokens such as "1O5" stay whole instead of splitting into "1" + "o5".
_TOKEN = re.compile(rf"[{_CJK}]|\d+(?:[.,]\d+)+(?![^\W_{_CJK}])|[^\W_{_CJK}]+", re.UNICODE)


def bm25_tokenize(text: str) -> list[str]:
    if not text:
        return []
    return _TOKEN.findall(normalize_text(text).casefold())


def index_text(chunk: ChunkRecord, with_section_path: bool = False) -> str:
    text = chunk.content.text_representation
    path = chunk.relationships.section_path
    if with_section_path and path:
        return SECTION_SEPARATOR.join(path) + "\n\n" + text
    return text
