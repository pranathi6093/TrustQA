"""PDF -> ingestion -> chunking, persisted, reloaded and traced back to the PDF itself."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

import pdf_factory as PF
from conftest import make_test_config, requires_tesseract
from trustqa.chunking.chunker import order_items
from trustqa.chunking.normalize import normalize_text
from trustqa.chunking.pipeline import CHUNKS_FILE, MANIFEST_FILE, chunk_all, chunk_document, load_chunks
from trustqa.chunking.tokenization import ApproxTokenCounter
from trustqa.chunking.traceability import verify_chunks
from trustqa.exceptions import JSONLError
from trustqa.ids import sha256_file
from trustqa.ingestion.pipeline import IngestionPipeline
from trustqa.schemas import schema as S

pytestmark = pytest.mark.integration
_WS = re.compile(r"\s+")


def ingest_and_chunk(tmp_path, maker, name="doc.pdf"):
    cfg = make_test_config(tmp_path / "data")
    pdf = maker(tmp_path / name)
    ing = IngestionPipeline(cfg).process_pdf(pdf)
    res = chunk_document(ing.document.document.doc_id, cfg)
    return cfg, pdf, ing, res


def assert_traceable_to_pdf(pdf: Path, ing, chunks):
    """Every chunk's provenance resolves; digital text spans literally occur on their PDF page."""
    excluded = set()
    assert verify_chunks(chunks, ing.document, ing.pages, ing.elements, ing.tables, excluded,
                         make_test_config(Path("/tmp")).chunking.child_max_tokens) == []
    doc = pymupdf.open(pdf)
    for c in chunks:
        if c.content.type is S.ContentType.TABLE:
            continue
        for p in c.provenance:
            if p.extraction_method is S.ExtractionMethod.PYMUPDF_NATIVE:
                page_text = _WS.sub("", normalize_text(doc[p.page_num - 1].get_text()))
                span = _WS.sub("", c.content.text_representation[p.char_start:p.char_end])
                assert span in page_text, (c.chunk_id, p.page_num)


def test_digital_pdf_chunks_trace_to_pdf_text(tmp_path):
    cfg, pdf, ing, res = ingest_and_chunk(tmp_path, PF.digital)
    reloaded = load_chunks(res.doc_id, cfg)
    assert reloaded == res.chunks and reloaded
    assert_traceable_to_pdf(pdf, ing, reloaded)
    assert {c.schema_version for c in reloaded} == {"1.1"}
    p2 = [c for c in res.parents if 2 in c.page_nums][0]
    assert p2.relationships.section_path == ["Annual Report 2025", "Financial Performance"]


def test_manifest_records_config_tokenizer_and_inputs(tmp_path):
    # The labelled estimate is FORCED by injecting the counter, so the expectations below hold on any
    # machine, whether or not the real tokenizer is cached.
    cfg = make_test_config(tmp_path / "data")
    ing = IngestionPipeline(cfg).process_pdf(PF.digital(tmp_path / "doc.pdf"))
    res = chunk_document(ing.document.document.doc_id, cfg, ApproxTokenCounter(cfg.chunking.tokenizer_id))
    d = cfg.paths.extracted_dir / res.doc_id
    m = json.loads((d / MANIFEST_FILE).read_text())
    assert m["schema_version"] == "1.1" and m["chunker_version"] == "trustqa-chunker-2"
    assert m["chunking_config"]["min_chunk_tokens"] == 300 and m["chunking_config"]["max_chunk_tokens"] == 800
    assert m["chunking_config"]["overlap_tokens"] == 80 and m["child_max_tokens"] == 448
    assert m["tokenizer_exact"] is False and m["tokenizer_id"].startswith("approx-")
    assert m["child_tokenizer_id"] == m["tokenizer_id"]          # one injected counter governs both levels
    assert m["tokenizers"] == [{"tokenizer_id": m["tokenizer_id"], "exact": False, "role": "parent+child"}]
    assert "APPROXIMATE_TOKEN_COUNTS" in [w["code"] for w in m["warnings"]]
    assert m["input_sha256"]["elements.jsonl"] == sha256_file(d / "elements.jsonl")
    assert m["file_hash"] == ing.document.document.file_hash


def test_rechunking_is_byte_identical(tmp_path):
    cfg, _, _, res = ingest_and_chunk(tmp_path, PF.table_heavy)
    f = cfg.paths.extracted_dir / res.doc_id / CHUNKS_FILE
    first = f.read_bytes()
    chunk_document(res.doc_id, cfg)
    assert f.read_bytes() == first


@requires_tesseract
def test_scanned_pdf_ocr_provenance_reaches_chunks(tmp_path):
    _, pdf, ing, res = ingest_and_chunk(tmp_path, PF.scanned)
    assert res.chunks
    for c in res.chunks:
        for p in c.provenance:
            assert p.extraction_method is S.ExtractionMethod.TESSERACT_OCR
            assert p.ocr_confidence is not None and p.bbox is not None
    assert_traceable_to_pdf(pdf, ing, res.chunks)


@requires_tesseract
def test_garbage_layer_warning_propagates(tmp_path):
    _, _, _, res = ingest_and_chunk(tmp_path, PF.garbage_layer_scan)
    codes = {w.code for c in res.chunks for p in c.provenance for w in p.extraction_warnings}
    assert "GARBAGE_TEXT_LAYER" in codes


def test_table_heavy_pdf(tmp_path):
    _, pdf, ing, res = ingest_and_chunk(tmp_path, PF.table_heavy)
    assert_traceable_to_pdf(pdf, ing, res.chunks)
    tp = next(c for c in res.parents if c.content.type is S.ContentType.TABLE)
    assert tp.relationships.section_path == ["Regional Results"]
    assert tp.relationships.table_ids == [ing.tables[0].table_id]
    texts = [c.content.text_representation for c in res.parents]
    assert "Regional Results" not in texts                               # heading not a lone chunk
    cell = next(x for x in tp.content.structured_data.cells if x.raw_text == "1O5")
    assert cell.warnings[0].code == "OCR_SUSPECT_NUMBER"


def test_large_multipage_table_pdf(tmp_path):
    _, pdf, ing, res = ingest_and_chunk(tmp_path, PF.large_multipage_table)
    (table,) = ing.tables
    assert table.content.structured_data.page_nums == [1, 2, 3]
    tp = next(c for c in res.parents if c.content.type is S.ContentType.TABLE)
    assert [p.page_num for p in tp.provenance] == [1, 2, 3]
    kids = [c for c in res.children if c.relationships.parent_chunk_id == tp.chunk_id]
    assert len(kids) > 1
    n = table.content.structured_data.n_rows
    ranges = [k.relationships.table_row_range for k in kids]
    assert ranges[0][0] == 0 and ranges[-1][1] == n and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    for k in kids:
        d = k.content.structured_data
        assert d.headers == ["Programme", "Budget (EUR)", "Region", "Status"] and d.column_units[1] == "EUR"
        assert set(k.page_nums) <= {1, 2, 3} and k.token_count <= 448
    assert_traceable_to_pdf(pdf, ing, res.chunks)


def test_blank_pdf_empty_extraction(tmp_path):
    cfg, _, _, res = ingest_and_chunk(tmp_path, PF.blank)
    assert res.chunks == [] and [w.code for w in res.warnings][0] == "NO_CHUNKABLE_CONTENT"
    f = cfg.paths.extracted_dir / res.doc_id / CHUNKS_FILE
    assert f.exists() and f.read_text() == ""


def test_chunk_order_matches_ingestion_page_order(tmp_path):
    """order_items must reproduce the order ingestion used for PageRecord.text_representation."""
    for maker in (PF.table_heavy, PF.digital, PF.multipage_table):
        cfg = make_test_config(tmp_path / maker.__name__)
        ing = IngestionPipeline(cfg).process_pdf(maker(tmp_path / f"{maker.__name__}.pdf"))
        seq = order_items(ing.elements, ing.tables)
        for page in ing.pages:
            texts = [x.content.text_representation for x in seq
                     if (x.provenance.page_num if isinstance(x, S.ElementRecord)
                         else x.content.structured_data.page_nums[0]) == page.page_num]
            assert "\n\n".join(texts) == (page.text_representation or "")


def test_schema_1_0_extraction_records_still_chunk(tmp_path):
    cfg = make_test_config(tmp_path / "data")
    ing = IngestionPipeline(cfg).process_pdf(PF.digital(tmp_path / "d.pdf"))
    d = cfg.paths.extracted_dir / ing.document.document.doc_id
    for f in ("document.jsonl", "pages.jsonl", "elements.jsonl", "tables.jsonl"):
        p = d / f
        p.write_text(p.read_text().replace('"schema_version":"1.1"', '"schema_version":"1.0"'))
    assert '"1.0"' in (d / "elements.jsonl").read_text()
    res = chunk_document(ing.document.document.doc_id, cfg)
    assert res.chunks


def test_chunk_all_reports_failures_in_place(tmp_path):
    cfg = make_test_config(tmp_path / "data")
    pipe = IngestionPipeline(cfg)
    a = pipe.process_pdf(PF.digital(tmp_path / "a.pdf")).document.document.doc_id
    b = pipe.process_pdf(PF.table_heavy(tmp_path / "b.pdf")).document.document.doc_id
    (cfg.paths.extracted_dir / b / "elements.jsonl").write_text("{not json\n")
    out = {getattr(r, "doc_id", None): r for r in chunk_all(cfg)}
    assert a in out and sum(isinstance(r, Exception) for r in out.values()) == 1
    with pytest.raises(JSONLError, match="extraction outputs missing"):
        chunk_document("DOC_doesnotexist0000", cfg)


def test_chunk_script(tmp_path):
    cfg = make_test_config(tmp_path / "data")
    IngestionPipeline(cfg).process_pdf(PF.table_heavy(tmp_path / "t.pdf"))
    env = dict(os.environ)
    for k in ("uploads_dir", "extracted_dir", "indexes_dir", "logs_dir", "eval_dir"):
        env[f"TRUSTQA__PATHS__{k.upper()}"] = str(tmp_path / "data" / k)
    env["TRUSTQA__CHUNKING__ALLOW_TOKENIZER_DOWNLOAD"] = "false"
    # FORCE the labelled estimate on any machine: point the tokenizer at a path that does not exist and
    # budget children with it alone (a cached real tokenizer must not change this test's outcome)
    env["TRUSTQA__CHUNKING__TOKENIZER_ID"] = str(tmp_path / "no-tokenizer-here")
    env["TRUSTQA__CHUNKING__CHILD_BUDGET_TOKENIZERS"] = "[]"
    script = Path(__file__).resolve().parents[2] / "scripts" / "chunk_documents.py"
    proc = subprocess.run([sys.executable, str(script), "--json"], capture_output=True, text=True, env=env, timeout=300)
    assert proc.returncode == 0, proc.stderr
    (s,) = json.loads(proc.stdout)
    assert s["parents"] >= 2 and s["tokenizer_exact"] is False and "table" in s["content_types"]
