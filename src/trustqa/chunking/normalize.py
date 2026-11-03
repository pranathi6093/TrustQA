"""Text normalization and exclusion policy for chunking.

``normalize_text`` is deterministic and idempotent. It deliberately does NOT use
NFKC (that would turn "x²" into "x2" and "½" into "1/2", changing meaning):
* Unicode NFC;
* typographic ligatures (ﬁ ﬂ ﬀ ﬃ ﬄ ﬅ ﬆ) expanded explicitly;
* soft hyphens (U+00AD) and zero-width characters removed;
* control characters removed (newline and tab kept);
* line-break hyphenation "infor- mation" / "well- known" -> "infor-mation" /
  "well-known": the space is removed, the hyphen is KEPT, because a compound
  hyphen cannot be told apart from a split word without a dictionary;
* whitespace collapsed within lines; at most one blank line between paragraphs.

Source records are never modified: chunk text is built from normalized element
text, and traceability checks compare against ``normalize_text(source)``.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from trustqa.config import ChunkingConfig
from trustqa.schemas.schema import ContentType, ElementRecord

_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
              "\ufb05": "st", "\ufb06": "st"}
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"), None)
_HYPHEN_BREAK = re.compile(r"(?<=\w)-[ \t]+(?=[a-z])")
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_BLANKS = re.compile(r"\n\s*\n+")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    for k, v in _LIGATURES.items():
        s = s.replace(k, v)
    s = s.translate(_INVISIBLE)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = "".join(ch for ch in s if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    s = _HYPHEN_BREAK.sub("-", s)
    s = "\n".join(_SPACES.sub(" ", line).strip() for line in s.split("\n"))
    s = _BLANKS.sub("\n\n", s)
    return s.strip()


@dataclass(frozen=True)
class Exclusion:
    element_id: str
    page_num: int
    reason: str  # "furniture" | "repeated_boilerplate" | "empty_after_normalization"
    text: str


def _boilerplate_key(text: str) -> str:
    return re.sub(r"\d+", "#", normalize_text(text).lower())


def find_exclusions(elements: list[ElementRecord], page_count: int, cfg: ChunkingConfig) -> list[Exclusion]:
    out: list[Exclusion] = []
    excluded: set[str] = set()
    for e in elements:
        if not normalize_text(e.content.text_representation):
            out.append(Exclusion(e.element_id, e.provenance.page_num, "empty_after_normalization", ""))
            excluded.add(e.element_id)
        elif cfg.exclude_furniture and e.content.type in (ContentType.PAGE_HEADER, ContentType.PAGE_FOOTER):
            out.append(Exclusion(e.element_id, e.provenance.page_num, "furniture", e.content.text_representation))
            excluded.add(e.element_id)
    if cfg.drop_repeated_boilerplate and page_count >= cfg.boilerplate_min_pages:
        pages_by_key: dict[str, set[int]] = defaultdict(set)
        members: dict[str, list[ElementRecord]] = defaultdict(list)
        for e in elements:
            if e.element_id in excluded or len(e.content.text_representation) > cfg.boilerplate_max_chars:
                continue
            k = _boilerplate_key(e.content.text_representation)
            pages_by_key[k].add(e.provenance.page_num)
            members[k].append(e)
        for k, pages in pages_by_key.items():
            if len(pages) >= 2 and len(pages) / page_count >= cfg.boilerplate_min_page_fraction:
                for e in members[k]:
                    out.append(Exclusion(e.element_id, e.provenance.page_num, "repeated_boilerplate",
                                         e.content.text_representation))
    return sorted(out, key=lambda x: (x.page_num, x.element_id))
