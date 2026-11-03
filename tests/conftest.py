"""Pytest fixtures. Record builders live in tests/factories.py."""

from __future__ import annotations

import pytest

from factories import BUILDERS, build
from trustqa.schemas import schema as S


@pytest.fixture
def all_valid_records() -> list[S.RecordBase]:
    return [build(m) for m in BUILDERS]


# ---------------------------------------------------------------- Phase 2 fixtures
import shutil  # noqa: E402

from trustqa.config import TrustQAConfig, load_config  # noqa: E402

requires_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract executable not installed")


def make_test_config(base, **ingestion) -> TrustQAConfig:
    paths = {k: str(base / k) for k in ("uploads_dir", "extracted_dir", "indexes_dir", "logs_dir", "eval_dir")}
    ing = {"parser": "pymupdf", **ingestion}
    # no tokenizer download attempts in tests: one failed attempt costs ~50 s of retries offline
    return load_config(env={}, overrides={"paths": paths, "ingestion": ing,
                                          "chunking": {"allow_tokenizer_download": False}})


@pytest.fixture
def ingest_config(tmp_path) -> TrustQAConfig:
    """PyMuPDF-baseline config with isolated paths (avoids a Docling model download per test)."""
    return make_test_config(tmp_path / "data")
