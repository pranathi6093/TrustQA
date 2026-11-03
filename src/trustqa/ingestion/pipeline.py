"""End-to-end ingestion: ``process_pdf(file) -> validated page/table records`` (spec §10).

Stages: validate -> register (hash, doc_id, duplicates) -> per-page native read and
multi-signal classification -> Docling layout parse (or the PyMuPDF baseline, or an
explicit warned fallback) -> OCR only where needed and not already done by Docling
-> table normalization and multipage merging -> quality assessment -> contract
records (IDs, reading order, section paths) -> cross-record consistency checks ->
JSONL persistence under ``extracted_dir/<doc_id>/``.

Nothing is silently dropped: failures raise typed errors, and degraded results
carry warnings at document, page, element, table or cell level.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from trustqa.config import TrustQAConfig, load_config
from trustqa.exceptions import ExtractionError
from trustqa.ids import make_element_id, make_page_id, make_table_id
from trustqa.ingestion import warnings as W
from trustqa.ingestion.classifier import classify_page
from trustqa.ingestion.coordinates import overlap_fraction
from trustqa.ingestion.docling_parser import DoclingParser, MappedDocling, map_docling_document
from trustqa.ingestion.ocr import TesseractOCR
from trustqa.ingestion.pymupdf_extractor import extract_blocks, extract_tables, read_page_native
from trustqa.ingestion.quality import assess_document, assess_page
from trustqa.ingestion.registry import DocumentRegistry
from trustqa.ingestion.tables import merge_multipage, normalize_table
from trustqa.ingestion.types import ClassificationResult, DraftElement, PageNative, RawTable
from trustqa.ingestion.validation import open_pdf, validate_pdf
from trustqa.io.jsonl import read_jsonl, write_jsonl
from trustqa.logging_utils import get_logger, stage_timer
from trustqa.schemas.consistency import assert_consistent, check_records_against_pages, check_unique_ids
from trustqa.schemas.schema import (
    Content,
    ContentType,
    DocumentRecord,
    DocumentStatus,
    ElementRecord,
    ExtractionMethod,
    ExtractionWarning,
    PageRecord,
    PageSignals,
    PageType,
    Provenance,
    Relationships,
    Severity,
    TableRecord,
)

log = get_logger("ingestion.pipeline")
OUTPUT_FILES = {"document": "document.jsonl", "page": "pages.jsonl", "element": "elements.jsonl",
                "table": "tables.jsonl"}
REGION_COVERED_FRACTION = 0.3


@dataclass
class ProcessingResult:
    document: DocumentRecord
    pages: list[PageRecord]
    elements: list[ElementRecord]
    tables: list[TableRecord]
    parser_used: str
    is_duplicate: bool = False
    output_dir: Optional[Path] = None
    timings_s: dict[str, float] = field(default_factory=dict)

    def records(self) -> list:
        return [self.document, *self.pages, *self.elements, *self.tables]

    @property
    def page_warnings(self) -> list[ExtractionWarning]:
        return [w for p in self.pages for w in p.warnings]

    def warning_codes(self) -> set[str]:
        codes = {w.code for w in self.document.warnings} | {w.code for w in self.page_warnings}
        for e in self.elements:
            codes |= {w.code for w in e.provenance.extraction_warnings}
        for t in self.tables:
            for p in t.provenance:
                codes |= {w.code for w in p.extraction_warnings}
            for c in t.content.structured_data.cells:  # type: ignore[union-attr]
                codes |= {w.code for w in c.warnings}
        return codes


@dataclass
class _PageWork:
    native: PageNative
    cls: ClassificationResult
    signals: PageSignals
    elements: list[DraftElement] = field(default_factory=list)
    tables: list[RawTable] = field(default_factory=list)
    warnings: list[ExtractionWarning] = field(default_factory=list)
    ocr_by: list[ExtractionMethod] = field(default_factory=list)
    ocr_mean: Optional[float] = None


class IngestionPipeline:
    def __init__(
        self,
        config: Optional[TrustQAConfig] = None,
        registry: Optional[DocumentRegistry] = None,
        docling: Optional[DoclingParser] = None,
        ocr: Optional[TesseractOCR] = None,
    ) -> None:
        self.cfg = config or load_config()
        self.cfg.paths.ensure_dirs()
        self.registry = registry or DocumentRegistry(self.cfg.paths.extracted_dir / "registry.jsonl",
                                                     self.cfg.paths.uploads_dir)
        self.docling = docling or DoclingParser(self.cfg.ingestion, self.cfg.ocr, self.cfg.limits, self.cfg.models)
        self.ocr = ocr or TesseractOCR(self.cfg.ocr, self.cfg.limits.ocr_page_timeout_s)

    # ------------------------------------------------------------------ public
    def output_dir(self, doc_id: str) -> Path:
        return self.cfg.paths.extracted_dir / doc_id

    def load_processed(self, doc_id: str) -> Optional[ProcessingResult]:
        d = self.output_dir(doc_id)
        if not all((d / f).exists() for f in OUTPUT_FILES.values()):
            return None
        doc = read_jsonl(d / OUTPUT_FILES["document"], model=DocumentRecord).records[0]
        return ProcessingResult(
            document=doc,  # type: ignore[arg-type]
            pages=read_jsonl(d / OUTPUT_FILES["page"], model=PageRecord).records,  # type: ignore[arg-type]
            elements=read_jsonl(d / OUTPUT_FILES["element"], model=ElementRecord).records,  # type: ignore[arg-type]
            tables=read_jsonl(d / OUTPUT_FILES["table"], model=TableRecord).records,  # type: ignore[arg-type]
            parser_used="(loaded)", is_duplicate=True, output_dir=d,
        )

    def process_many(self, paths: list[Union[str, Path]]) -> list[Union[ProcessingResult, Exception]]:
        """Sequential by design (limits.max_concurrent_jobs defaults to 1). Each failure
        is returned in place so one bad file never hides the others' results."""
        out: list[Union[ProcessingResult, Exception]] = []
        for p in paths:
            try:
                out.append(self.process_pdf(p))
            except Exception as e:  # reported to the caller, not swallowed
                log.error("failed to process %s: %s", p, e)
                out.append(e)
        return out

    def process_pdf(self, path: Union[str, Path], force: bool = False, parser: Optional[str] = None) -> ProcessingResult:
        timings: dict[str, float] = {}
        path = Path(path)
        with stage_timer("validation", log, timings):
            inspection = validate_pdf(path, self.cfg.limits)
        with stage_timer("registration", log, timings):
            reg = self.registry.register(inspection, copy_upload=self.cfg.ingestion.copy_uploads)
        doc_id = reg.record.document.doc_id
        if not reg.is_new and not force:
            existing = self.load_processed(doc_id)
            if existing is not None:
                log.info("%s already processed as %s; returning stored records", path.name, doc_id)
                existing.timings_s = timings
                return existing
        self.registry.update(doc_id, DocumentStatus.PROCESSING)
        try:
            return self._process(Path(reg.record.source_path or path), reg.record, parser, timings)
        except Exception as e:
            code = getattr(e, "code", "EXTRACTION_ERROR")
            self.registry.update(doc_id, DocumentStatus.FAILED, [W.make_warning(
                code, f"processing failed: {e}", Severity.ERROR, component="pipeline")])
            raise

    # ----------------------------------------------------------------- stages
    def _process(self, path: Path, doc_rec: DocumentRecord, parser: Optional[str],
                 timings: dict[str, float]) -> ProcessingResult:
        cfg = self.cfg
        parser_used = parser or cfg.ingestion.parser
        doc_warnings: list[ExtractionWarning] = []
        work: dict[int, _PageWork] = {}

        with open_pdf(path) as pdf:
            with stage_timer("classification", log, timings):
                for i in range(pdf.page_count):
                    p = i + 1
                    try:
                        native = read_page_native(pdf[i], p)
                    except Exception as e:
                        raise ExtractionError(f"page {p} could not be read: {e}", details={"page": p}) from e
                    signals, cls = classify_page(native, cfg.ingestion.classification)
                    work[p] = _PageWork(native, cls, signals, warnings=list(cls.warnings))

            mapped: Optional[MappedDocling] = None
            if parser_used == "docling":
                with stage_timer("docling_parse", log, timings):
                    try:
                        parse = self.docling.convert(path)
                        usable = {p for p, w in work.items()
                                  if w.cls.page_type in (PageType.DIGITAL, PageType.MIXED) and not w.cls.discard_text_layer}
                        mapped = map_docling_document(parse.document, {p: w.native for p, w in work.items()},
                                                      parse.version, cfg.ingestion.docling.do_ocr, usable)
                        if parse.status == "partial_success":
                            doc_warnings.append(W.make_warning(
                                W.DOCLING_PARTIAL_SUCCESS, f"Docling partial success: {parse.errors[:3]}",
                                component="docling"))
                        for p, sc in parse.ocr_scores.items():
                            if p in work:
                                work[p].signals.extra["docling_ocr_score"] = sc
                    except ExtractionError as e:
                        if not cfg.ingestion.fallback_to_pymupdf:
                            raise
                        doc_warnings.append(W.make_warning(
                            W.PARSER_FALLBACK,
                            f"Docling failed ({e.message[:300]}); PyMuPDF basic extraction used instead. "
                            "Layout roles and table spans are reduced.", Severity.WARNING, component="pipeline"))
                        parser_used = "pymupdf"

            with stage_timer("layout_extraction", log, timings):
                self._assign_layout(pdf, work, mapped, parser_used)
            with stage_timer("ocr", log, timings):
                self._run_ocr(pdf, work, mapped, parser_used)

        with stage_timer("tables", log, timings):
            raw_tables = [t for p in sorted(work) for t in work[p].tables]
            merged = merge_multipage(raw_tables, {p: w.native.height_pt for p, w in work.items()}, cfg.ingestion.tables)
        with stage_timer("records", log, timings):
            result = self._build_records(doc_rec, work, merged, doc_warnings, parser_used)
        with stage_timer("persist", log, timings):
            out_dir = self.output_dir(doc_rec.document.doc_id)
            write_jsonl(out_dir / OUTPUT_FILES["page"], result.pages)
            write_jsonl(out_dir / OUTPUT_FILES["element"], result.elements)
            write_jsonl(out_dir / OUTPUT_FILES["table"], result.tables)
            write_jsonl(out_dir / OUTPUT_FILES["document"], [result.document])
        result.output_dir = out_dir
        result.timings_s = timings
        return result

    def _assign_layout(self, pdf, work: dict[int, _PageWork], mapped: Optional[MappedDocling], parser_used: str) -> None:
        pymupdf_pages: list[int] = []
        for p, w in work.items():
            if w.cls.discard_text_layer:
                if mapped and (mapped.elements.get(p) or mapped.tables.get(p)):
                    w.warnings.append(W.make_warning(
                        W.GARBAGE_TEXT_LAYER, "Docling output for this page discarded with the broken text layer",
                        component="pipeline", page_num=p))
                continue
            if mapped is not None:
                w.elements = list(mapped.elements.get(p, []))
                w.tables = list(mapped.tables.get(p, []))
                w.warnings.extend(mapped.warnings.get(p, []))
                has_native = bool(w.native.text.strip()) and w.cls.page_type in (PageType.DIGITAL, PageType.MIXED)
                if has_native and not w.elements and not w.tables:
                    w.warnings.append(W.make_warning(
                        W.DOCLING_PAGE_EMPTY, "Docling returned no content for a page with native text; "
                        "PyMuPDF basic extraction used for this page", component="pipeline", page_num=p))
                    pymupdf_pages.append(p)
            elif w.native.text.strip():
                pymupdf_pages.append(p)
        if pymupdf_pages:
            tables = {p: extract_tables(pdf[p - 1], p) for p in pymupdf_pages}
            blocks = extract_blocks(pdf, pymupdf_pages,
                                    {p: [b for t in ts for b in t.bbox_by_page.values() if b] for p, ts in tables.items()})
            for p in pymupdf_pages:
                work[p].tables = tables[p]
                work[p].elements = blocks[p]

    def _run_ocr(self, pdf, work: dict[int, _PageWork], mapped: Optional[MappedDocling], parser_used: str) -> None:
        docling_ocr_on = parser_used == "docling" and self.cfg.ingestion.docling.do_ocr
        for p, w in work.items():
            if not w.cls.needs_ocr:
                continue
            docling_did = mapped is not None and p in mapped.ocr_pages and not w.cls.discard_text_layer
            if docling_did:
                w.ocr_by.append(ExtractionMethod.DOCLING_OCR)
            regions: Optional[list] = None
            if w.cls.ocr_scope == "full_page":
                if docling_did:
                    continue  # D-06: never OCR a page twice
                if docling_ocr_on and not w.cls.discard_text_layer:
                    w.warnings.append(W.make_warning(
                        W.DOCLING_OCR_EMPTY, "page needed OCR but Docling produced no OCR text; Tesseract fallback used",
                        Severity.INFO, component="pipeline", page_num=p))
            else:
                done = mapped.ocr_boxes.get(p, []) if (mapped and docling_did) else []
                regions = [r for r in w.cls.ocr_regions
                           if not any(overlap_fraction(b, r) >= REGION_COVERED_FRACTION for b in done)]
                if not regions:
                    continue
            res = self.ocr.ocr_page(pdf[p - 1], p, regions)
            w.warnings.extend(res.warnings)
            if res.elements:
                w.ocr_by.append(ExtractionMethod.TESSERACT_OCR)
                w.ocr_mean = res.mean_confidence
                w.elements = _insert_by_position(w.elements, res.elements)

    def _build_records(self, doc_rec: DocumentRecord, work: dict[int, _PageWork], tables: list[RawTable],
                       doc_warnings: list[ExtractionWarning], parser_used: str) -> ProcessingResult:
        cfg = self.cfg
        meta = doc_rec.document
        doc_id = meta.doc_id
        # tables: ids by first page ordinal, normalized
        table_recs: list[TableRecord] = []
        tables_on_page: dict[int, list[tuple[float, TableRecord]]] = {}
        per_page_ordinal: dict[int, int] = {}
        norm_by_page: dict[int, list] = {}
        for raw in tables:
            ordinal = per_page_ordinal.get(raw.page_num, 0)
            per_page_ordinal[raw.page_num] = ordinal + 1
            tid = make_table_id(doc_id, raw.page_num, ordinal)
            norm = normalize_table(raw, tid, cfg.ingestion.tables)
            prov = [Provenance(
                page_num=pp, bbox=raw.bbox_by_page.get(pp), extraction_method=raw.method,
                ocr_confidence=raw.ocr_confidence if raw.method.is_ocr else None, engine_version=raw.engine_version,
                extraction_warnings=norm.warnings_by_page.get(pp, []),
            ) for pp in norm.data.page_nums]
            rec_args = dict(table_id=tid, document=meta, provenance=prov,
                            content=Content(type=ContentType.TABLE, text_representation=norm.markdown,
                                            structured_data=norm.data))
            for pp in norm.data.page_nums:
                norm_by_page.setdefault(pp, []).append(norm.data)
            y = (raw.bbox_by_page.get(raw.page_num) or (0, 0, 0, 0))[1]
            tables_on_page.setdefault(raw.page_num, []).append((y, rec_args))  # type: ignore[arg-type]

        pages: list[PageRecord] = []
        elements: list[ElementRecord] = []
        section: list[tuple[int, str]] = []
        order = 0
        page_warning_lists = []
        for p in sorted(work):
            w = work[p]
            seq: list[tuple[str, object]] = []
            pending = sorted(tables_on_page.get(p, []), key=lambda t: t[0])
            for el in w.elements:
                ey = el.bbox[1] if el.bbox else None
                while pending and ey is not None and pending[0][0] < ey:
                    seq.append(("table", pending.pop(0)[1]))
                seq.append(("element", el))
            seq.extend(("table", t[1]) for t in pending)

            el_ids, page_texts, e_ord = [], [], 0
            for kind, obj in seq:
                if kind == "element":
                    el: DraftElement = obj  # type: ignore[assignment]
                    if not el.text.strip():
                        continue
                    if el.content_type is ContentType.HEADING:
                        lvl = el.heading_level or 1
                        while section and section[-1][0] >= lvl:
                            section.pop()
                        path = [t for _, t in section]
                        section.append((lvl, el.text.strip()))
                    else:
                        path = [t for _, t in section]
                    eid = make_element_id(doc_id, p, e_ord)
                    e_ord += 1
                    elements.append(ElementRecord(
                        element_id=eid, document=meta,
                        provenance=Provenance(
                            page_num=p, bbox=el.bbox, extraction_method=el.method,
                            ocr_confidence=el.ocr_confidence if el.method.is_ocr else None,
                            engine_version=el.engine_version, extraction_warnings=el.warnings),
                        content=Content(type=el.content_type, text_representation=el.text.strip()),
                        relationships=Relationships(
                            parent_section=path[-1] if path else None,
                            section_path=path if el.content_type is not ContentType.HEADING else [*path, el.text.strip()]),
                        reading_order=order,
                        heading_level=(el.heading_level or 1) if el.content_type is ContentType.HEADING else None,
                    ))
                    order += 1
                    el_ids.append(eid)
                    page_texts.append(el.text.strip())
                else:
                    args = dict(obj)  # type: ignore[call-overload]
                    path = [t for _, t in section]
                    args["relationships"] = Relationships(parent_section=path[-1] if path else None, section_path=path)
                    tr = TableRecord(**args)
                    table_recs.append(tr)
                    page_texts.append(tr.content.text_representation)

            q = assess_page(w.native, w.cls, w.elements, norm_by_page.get(p, []), parser_used,
                            cfg.ingestion.quality.min_parser_text_overlap)
            all_w = _dedupe([*w.warnings, *q])
            page_warning_lists.append(all_w)
            signals = w.signals
            if w.ocr_mean is not None:
                signals.ocr_mean_confidence = w.ocr_mean
            signals.extra["ocr_engines"] = [m.value for m in w.ocr_by]
            methods = sorted({e.method for e in w.elements} | {t.method for t in w.tables}, key=lambda m: m.value)
            pages.append(PageRecord(
                page_id=make_page_id(doc_id, p), document=meta, page_num=p,
                width_pt=w.native.width_pt, height_pt=w.native.height_pt, rotation=w.native.rotation,
                page_type=w.cls.page_type, classification_signals=signals, classification_reasons=w.cls.reasons,
                extraction_methods=methods,
                ocr_applied_by=(ExtractionMethod.DOCLING_OCR if ExtractionMethod.DOCLING_OCR in w.ocr_by
                                else ExtractionMethod.TESSERACT_OCR if w.ocr_by else None),
                text_representation="\n\n".join(page_texts) or None,
                element_ids=el_ids, table_ids=[],
                warnings=all_w,
            ))
        # page -> table ids (a multipage table is listed on every page it spans)
        page_index = {pg.page_num: pg for pg in pages}
        for t in table_recs:
            for pp in t.content.structured_data.page_nums:  # type: ignore[union-attr]
                page_index[pp].table_ids.append(t.table_id)

        doc_warnings = [*doc_warnings, *assess_document([pg.page_type for pg in pages], page_warning_lists)]
        all_warnings = (doc_warnings + [w for pg in pages for w in pg.warnings]
                        + [w for e in elements for w in e.provenance.extraction_warnings]
                        + [w for t in table_recs for pr in t.provenance for w in pr.extraction_warnings])
        status = (DocumentStatus.PROCESSED_WITH_WARNINGS if W.has_blocking_severity(all_warnings)
                  or W.has_blocking_severity(doc_rec.warnings) else DocumentStatus.PROCESSED)
        document = self.registry.update(doc_id, status, doc_warnings)

        problems = check_records_against_pages([*elements, *table_recs], pages, [document])
        problems += check_unique_ids([*pages, *elements, *table_recs])
        assert_consistent(problems)
        return ProcessingResult(document, pages, elements, table_recs, parser_used)


def _insert_by_position(existing: list[DraftElement], new: list[DraftElement]) -> list[DraftElement]:
    """Insert OCR'd elements into the page's reading order by vertical position."""
    out = list(existing)
    for n in new:
        if n.bbox is None:
            out.append(n)
            continue
        idx = next((i for i, e in enumerate(out) if e.bbox is not None and e.bbox[1] > n.bbox[1]), len(out))
        out.insert(idx, n)
    return out


def _dedupe(ws: list[ExtractionWarning]) -> list[ExtractionWarning]:
    seen, out = set(), []
    for w in ws:
        k = (w.code, w.message)
        if k not in seen:
            seen.add(k)
            out.append(w)
    return out


def process_pdf(path: Union[str, Path], config: Optional[TrustQAConfig] = None, **kwargs) -> ProcessingResult:
    """Spec §10 functional contract: uploaded PDF -> validated page/table records."""
    return IngestionPipeline(config).process_pdf(path, **kwargs)
