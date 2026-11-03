"""Logging setup, secret redaction, stage timing and exception structure."""

from __future__ import annotations

import json
import logging

import pytest

from trustqa import exceptions as E
from trustqa.logging_utils import JSONFormatter, get_logger, setup_logging, stage_timer


def test_setup_logging_writes_file_and_redacts_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTQA_LLM_API_KEY", "sk-super-secret-value")
    setup_logging("INFO", log_dir=tmp_path, json_format=False)
    get_logger("test").info("calling API with key sk-super-secret-value")
    for h in logging.getLogger("trustqa").handlers:
        h.flush()
    text = (tmp_path / "trustqa.log").read_text()
    assert "sk-super-secret-value" not in text and "REDACTED" in text


def test_setup_logging_is_idempotent(tmp_path):
    setup_logging(log_dir=tmp_path)
    setup_logging(log_dir=tmp_path)
    assert len(logging.getLogger("trustqa").handlers) == 2  # console + file


def test_invalid_level():
    with pytest.raises(ValueError):
        setup_logging("LOUD")


def test_json_formatter_includes_extras():
    rec = logging.LogRecord("trustqa.x", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    rec.stage = "retrieval"
    payload = json.loads(JSONFormatter().format(rec))
    assert payload["message"] == "hello world" and payload["stage"] == "retrieval"


def test_stage_timer_accumulates_and_reraises():
    sink: dict[str, float] = {}
    with stage_timer("parse", sink=sink):
        pass
    with stage_timer("parse", sink=sink):
        pass
    assert sink["parse"] >= 0
    with pytest.raises(RuntimeError):
        with stage_timer("ocr", sink=sink):
            raise RuntimeError("boom")
    assert "ocr" in sink  # failed stages are still timed


def test_get_logger_namespacing():
    assert get_logger("ingestion").name == "trustqa.ingestion"
    assert get_logger("trustqa.x").name == "trustqa.x"


def test_exception_hierarchy_and_payload():
    err = E.EncryptedPDFError("password protected", details={"doc": "a.pdf"})
    assert isinstance(err, E.PDFValidationError) and isinstance(err, E.TrustQAError)
    assert err.to_dict() == {"code": "PDF_ENCRYPTED", "message": "password protected", "details": {"doc": "a.pdf"}}
    assert str(err).startswith("[PDF_ENCRYPTED]")
    assert issubclass(E.ProvenanceError, E.SchemaValidationError)
    assert issubclass(E.StaleEvidenceError, E.IndexError_)
