"""PDF ingestion and extraction (Phase 2).

Entry points: ``trustqa.ingestion.pipeline.process_pdf`` (spec §10 functional
contract) and ``IngestionPipeline`` (reusable, holds the registry and lazily
loaded Docling converter). Submodules: validation, registry, pymupdf_extractor,
classifier, docling_parser, ocr, tables, numbers, quality, coordinates.
Heavy dependencies (Docling, PyMuPDF, pytesseract) are imported by the
submodules, not here, so ``import trustqa.ingestion`` stays cheap.
"""
