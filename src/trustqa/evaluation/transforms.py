"""Workspace transforms for the parsing/corpus ablations (Phase 8). They never touch the base workspace.

* ``flatten_tables(extracted_doc_dir)`` (ablation 5): every ``TableRecord`` of a processed document is
  replaced by plain ``ElementRecord`` paragraphs (one per page the table spans) holding the table's
  text linearised row by row: cells joined by a space, rows by a newline, caption first. No grid, no
  header flags, no parsed values, no units, no ``table_ids``. Provenance (page, bbox, method, OCR
  confidence, extraction warnings) is kept, and each page's ``text_representation`` gets the
  flattened text in place of the table's Markdown, so citation region checks stay comparable.
  The chunk outputs are removed so the tokenizer gate re-chunks the document.
* ``degrade_pdf(src, dst, ...)`` (ablation 10): every page rasterised at a lower DPI, converted to
  grayscale, blurred, given Gaussian noise and saved as a low-quality JPEG inside an image-only PDF
  (no text layer). Deterministic for a given seed. The output has a different SHA-256, so the
  workspace records which original filename it stands for.
"""

from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from trustqa.chunking.chunker import order_items
from trustqa.ids import make_element_id
from trustqa.ingestion.warnings import make_warning
from trustqa.io.jsonl import read_jsonl, write_jsonl
from trustqa.schemas.schema import (
    Content,
    ContentType,
    ElementRecord,
    PageRecord,
    Relationships,
    Severity,
    TableRecord,
)

FLATTENED_TABLE = "FLATTENED_TABLE"


def _table_lines(t: TableRecord, page: int, first_page: int) -> list[str]:
    data = t.content.structured_data
    assert data is not None
    lines: list[str] = []
    if page == first_page and data.caption:
        lines.append(data.caption.strip())
    by_row: dict[int, list[tuple[int, str]]] = {}
    for c in data.cells:
        cell_page = c.page_num or first_page
        if cell_page != page:
            continue
        if c.raw_text.strip():
            by_row.setdefault(c.row, []).append((c.col, c.raw_text.strip()))
    if not data.cells:          # no cell list: fall back to the raw grid (all on the first page)
        if page == first_page:
            for row in [*data.header_rows, *data.rows]:
                vals = [x.strip() for x in row if x and x.strip()]
                if vals:
                    lines.append(" ".join(vals))
        return lines
    for r in sorted(by_row):
        lines.append(" ".join(text for _, text in sorted(by_row[r])))
    if page == data.page_nums[-1]:
        lines += [f.strip() for f in data.footnotes if f.strip()]
    return lines


def flatten_tables(doc_dir: Path) -> dict:
    """Rewrite one processed document's extraction records in place (workspace copy only)."""
    doc_dir = Path(doc_dir)
    elements = read_jsonl(doc_dir / "elements.jsonl", model=ElementRecord).records
    tables = read_jsonl(doc_dir / "tables.jsonl", model=TableRecord).records
    pages = read_jsonl(doc_dir / "pages.jsonl", model=PageRecord).records
    if not tables:
        return {"tables": 0, "elements_added": 0}
    next_ord: dict[int, int] = {}
    for e in elements:
        n = int(e.element_id.rsplit("_E", 1)[1])
        next_ord[e.provenance.page_num] = max(next_ord.get(e.provenance.page_num, 0), n + 1)

    replacement: dict[str, list[ElementRecord]] = {}
    for t in tables:
        data = t.content.structured_data
        assert data is not None
        new: list[ElementRecord] = []
        for prov in sorted(t.provenance, key=lambda p: p.page_num):
            text = "\n".join(_table_lines(t, prov.page_num, data.page_nums[0]))
            if not text.strip():
                continue
            p = prov.page_num
            eid = make_element_id(t.document.doc_id, p, next_ord.get(p, 0))
            next_ord[p] = next_ord.get(p, 0) + 1
            warn = make_warning(FLATTENED_TABLE, f"table {t.table_id} flattened to text for the ablation "
                                "(no structured cells)", Severity.INFO, component="evaluation", page_num=p)
            new.append(ElementRecord(
                element_id=eid, document=t.document,
                provenance=prov.model_copy(update={"extraction_warnings": [*prov.extraction_warnings, warn],
                                                   "source_element_id": None, "char_start": None,
                                                   "char_end": None}),
                content=Content(type=ContentType.PARAGRAPH, text_representation=text),
                relationships=Relationships(parent_section=t.relationships.parent_section,
                                            section_path=list(t.relationships.section_path)),
                reading_order=0))
        replacement[t.table_id] = new

    ordered: list[ElementRecord] = []
    for item in order_items(elements, tables):
        if isinstance(item, TableRecord):
            ordered.extend(replacement[item.table_id])
        else:
            ordered.append(item)
    ordered = [e.model_copy(update={"reading_order": i}) for i, e in enumerate(ordered)]
    # re-validate (model_copy skips validation)
    ordered = [ElementRecord.model_validate(e.model_dump()) for e in ordered]

    new_pages = []
    for pg in pages:
        text = pg.text_representation or ""
        for t in tables:
            for e in replacement[t.table_id]:
                if e.provenance.page_num != pg.page_num:
                    continue
                md = t.content.text_representation
                text = text.replace(md, e.content.text_representation, 1) if md and md in text \
                    else (text + "\n\n" + e.content.text_representation).strip()
        new_pages.append(PageRecord.model_validate({
            **pg.model_dump(), "text_representation": text or None, "table_ids": [],
            "element_ids": [e.element_id for e in ordered if e.provenance.page_num == pg.page_num]}))

    write_jsonl(doc_dir / "elements.jsonl", ordered)
    write_jsonl(doc_dir / "tables.jsonl", [])
    write_jsonl(doc_dir / "pages.jsonl", new_pages)
    for f in ("chunks.jsonl", "chunks_manifest.json"):
        (doc_dir / f).unlink(missing_ok=True)
    return {"tables": len(tables), "elements_added": sum(len(v) for v in replacement.values())}


def degrade_pdf(src: Path, dst: Path, *, dpi: int = 110, blur_radius: float = 0.8, noise_sigma: float = 12.0,
                jpeg_quality: int = 35, seed: int = 42) -> dict:
    """Image-only, degraded copy of ``src`` (deterministic for a seed)."""
    import pymupdf
    from PIL import Image, ImageFilter

    rng = np.random.default_rng(seed)
    out = pymupdf.open()
    with pymupdf.open(src) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            if blur_radius > 0:
                img = img.filter(ImageFilter.GaussianBlur(blur_radius))
            arr = np.asarray(img, dtype=np.float32)
            arr = np.clip(arr + rng.normal(0.0, noise_sigma, arr.shape), 0, 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr, mode="L").save(buf, format="JPEG", quality=jpeg_quality)
            new = out.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, stream=buf.getvalue())
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)
    out.close()
    return {"dpi": dpi, "blur_radius": blur_radius, "noise_sigma": noise_sigma, "jpeg_quality": jpeg_quality,
            "seed": seed}


def copy_documents(src_extracted: Path, dst_extracted: Path, doc_ids: list[str],
                   src_uploads: Optional[Path] = None, dst_uploads: Optional[Path] = None) -> None:
    """Copy processed documents (extraction outputs, registry lines, canonical uploads) to another workspace."""
    from trustqa.schemas.schema import DocumentRecord

    dst_extracted.mkdir(parents=True, exist_ok=True)
    for d in doc_ids:
        target = dst_extracted / d
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src_extracted / d, target)
        if src_uploads and dst_uploads and (src_uploads / f"{d}.pdf").exists():
            dst_uploads.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_uploads / f"{d}.pdf", dst_uploads / f"{d}.pdf")
    reg_src = src_extracted / "registry.jsonl"
    if reg_src.exists():
        keep = set(doc_ids)
        recs = [r for r in read_jsonl(reg_src, model=DocumentRecord).records if r.document.doc_id in keep]
        existing = []
        reg_dst = dst_extracted / "registry.jsonl"
        if reg_dst.exists():
            existing = [r for r in read_jsonl(reg_dst, model=DocumentRecord).records
                        if r.document.doc_id not in keep]
        write_jsonl(reg_dst, [*existing, *recs])
