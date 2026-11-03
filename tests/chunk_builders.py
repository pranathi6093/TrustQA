"""Schema-valid synthetic extraction records for chunking tests.

Tables are produced by the real Phase 2 ``normalize_table`` so their structure
(headers, cells, spans, warnings) is what ingestion actually emits."""

from __future__ import annotations

from typing import Optional

from trustqa.config import TablesConfig
from trustqa.ids import make_doc_id, make_element_id, make_page_id, make_table_id
from trustqa.ingestion.tables import normalize_table
from trustqa.ingestion.types import RawCell, RawTable
from trustqa.schemas.schema import (
    Content,
    ContentType,
    DocumentMeta,
    DocumentRecord,
    ElementRecord,
    ExtractionMethod,
    ExtractionWarning,
    PageRecord,
    PageType,
    Provenance,
    Relationships,
    Severity,
    TableRecord,
)

FILE_HASH = "c" * 64
DOC_ID = make_doc_id(FILE_HASH)
META = DocumentMeta(doc_id=DOC_ID, filename="synthetic.pdf", file_hash=FILE_HASH)

SENTENCE = ("The institute expanded its laboratory network across three regions and reported the results "
            "to the audit committee for independent review.")


def words(n_sentences: int, tag: str = "") -> str:
    return " ".join(f"{SENTENCE[:-1]} {tag}{i}." for i in range(n_sentences))


def warning(code: str, page: Optional[int], severity=Severity.WARNING) -> ExtractionWarning:
    return ExtractionWarning(code=code, message=f"{code} test", severity=severity, page_num=page)


class DocBuilder:
    def __init__(self, n_pages: int = 1, doc_warnings: Optional[list[ExtractionWarning]] = None) -> None:
        self.n_pages = n_pages
        self.doc_warnings = doc_warnings or []
        self.page_warnings: dict[int, list[ExtractionWarning]] = {}
        self.elements: list[ElementRecord] = []
        self.tables: list[TableRecord] = []
        self._order = 0
        self._ord: dict[int, int] = {}
        self._tord: dict[int, int] = {}
        self._y: dict[int, float] = {}
        self._section: list[str] = []

    def _next_y(self, page: int, h: float = 20.0) -> float:
        y = self._y.get(page, 40.0)
        self._y[page] = y + h + 4
        return y

    def element(self, text: str, page: int = 1, ctype: ContentType = ContentType.PARAGRAPH,
                level: Optional[int] = None, method: ExtractionMethod = ExtractionMethod.DOCLING,
                ocr_conf: Optional[float] = None, warnings: Optional[list[ExtractionWarning]] = None,
                section: Optional[list[str]] = None) -> ElementRecord:
        n = self._ord.get(page, 0)
        self._ord[page] = n + 1
        if ctype is ContentType.HEADING:
            lvl = level or 1
            self._section = self._section[: lvl - 1] + [text]
            path = list(self._section)
        else:
            path = list(self._section) if section is None else section
        y = self._next_y(page)
        e = ElementRecord(
            element_id=make_element_id(DOC_ID, page, n), document=META,
            provenance=Provenance(page_num=page, bbox=(72, y, 540, min(y + 20, 790)), extraction_method=method,
                                  ocr_confidence=ocr_conf, extraction_warnings=warnings or []),
            content=Content(type=ctype, text_representation=text),
            relationships=Relationships(parent_section=(path[-2] if ctype is ContentType.HEADING and len(path) > 1
                                                        else (path[-1] if path and ctype is not ContentType.HEADING else None)),
                                        section_path=path),
            reading_order=self._order, heading_level=(level or 1) if ctype is ContentType.HEADING else None)
        self._order += 1
        self.elements.append(e)
        return e

    def heading(self, text: str, level: int = 1, page: int = 1) -> ElementRecord:
        return self.element(text, page, ContentType.HEADING, level)

    def table(self, header: list[list[Optional[str]]], body: list[list[str]], pages_rows: Optional[list[int]] = None,
              caption: Optional[str] = None, spans=(), page: int = 1) -> TableRecord:
        """pages_rows: page number for each body row (multipage tables)."""
        n_hdr = len(header)
        rows = header + body
        span_map = {(r, c): (rs, cs) for r, c, rs, cs in spans}
        row_pages = [page] * n_hdr + (pages_rows or [page] * len(body))
        cells = []
        for r, row in enumerate(rows):
            for c, t in enumerate(row):
                if t is None:
                    continue
                rs, cs = span_map.get((r, c), (1, 1))
                cells.append(RawCell(r, c, t, row_pages[r], rs, cs, is_header=r < n_hdr))
        pages = sorted(set(row_pages))
        y = self._next_y(page, 60)
        raw = RawTable(page_num=pages[0], n_rows=len(rows), n_cols=max(len(r) for r in rows), cells=cells,
                       method=ExtractionMethod.DOCLING, bbox_by_page={p: (72, y if p == page else 40, 540, 700)
                                                                       for p in pages},
                       n_header_rows=n_hdr, caption=caption)
        n = self._tord.get(pages[0], 0)
        self._tord[pages[0]] = n + 1
        tid = make_table_id(DOC_ID, pages[0], n)
        norm = normalize_table(raw, tid, TablesConfig())
        t = TableRecord(
            table_id=tid, document=META,
            provenance=[Provenance(page_num=p, bbox=raw.bbox_by_page[p], extraction_method=ExtractionMethod.DOCLING,
                                   extraction_warnings=norm.warnings_by_page.get(p, [])) for p in norm.data.page_nums],
            content=Content(type=ContentType.TABLE, text_representation=norm.markdown, structured_data=norm.data),
            relationships=Relationships(parent_section=self._section[-1] if self._section else None,
                                        section_path=list(self._section)))
        self.tables.append(t)
        return t

    def build(self):
        doc = DocumentRecord(document=META, file_size_bytes=1000, page_count=self.n_pages,
                             warnings=self.doc_warnings)
        pages = [PageRecord(page_id=make_page_id(DOC_ID, p), document=META, page_num=p, width_pt=612.0,
                            height_pt=792.0, page_type=PageType.DIGITAL,
                            element_ids=[e.element_id for e in self.elements if e.provenance.page_num == p],
                            table_ids=[t.table_id for t in self.tables if p in t.content.structured_data.page_nums],
                            warnings=self.page_warnings.get(p, []))
                 for p in range(1, self.n_pages + 1)]
        return doc, pages, self.elements, self.tables
