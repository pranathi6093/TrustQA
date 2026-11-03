"""The sample script runs as a real subprocess and reports success and failure honestly."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import pdf_factory as PF

pytestmark = pytest.mark.integration
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "process_pdf.py"


def _env(tmp_path):
    env = dict(os.environ)
    for k in ("uploads_dir", "extracted_dir", "indexes_dir", "logs_dir", "eval_dir"):
        env[f"TRUSTQA__PATHS__{k.upper()}"] = str(tmp_path / "data" / k)
    return env


def test_script_json_output_and_exit_codes(tmp_path):
    good = PF.table_heavy(tmp_path / "t.pdf")
    bad = PF.encrypted(tmp_path / "e.pdf")
    proc = subprocess.run([sys.executable, str(SCRIPT), str(good), str(bad), "--parser", "pymupdf", "--json"],
                          capture_output=True, text=True, env=_env(tmp_path), timeout=300)
    assert proc.returncode == 1, proc.stderr                       # one failure -> non-zero
    out = json.loads(proc.stdout)
    assert out[0]["status"] == "PROCESSED_WITH_WARNINGS" and out[0]["tables"][0]["units"] == [None, "USD m", None]
    assert out[1]["error"]["code"] == "PDF_ENCRYPTED"
    assert (Path(out[0]["output_dir"]) / "tables.jsonl").exists()


def test_script_human_output(tmp_path):
    proc = subprocess.run([sys.executable, str(SCRIPT), str(PF.digital(tmp_path / "d.pdf")), "--parser", "pymupdf"],
                          capture_output=True, text=True, env=_env(tmp_path), timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert "status=PROCESSED" in proc.stdout and "p1   DIGITAL" in proc.stdout
