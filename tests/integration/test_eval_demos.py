"""Dry runs of the six demonstrations on SYNTHETIC PDFs with fake models (mechanics only; the real
demonstrations need the user's documents)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_tesseract
from eval_builders import eval_models, eval_overrides, synthetic_documents
from trustqa.evaluation.demos import DEMOS, format_summary, run_demo

pytestmark = [pytest.mark.integration, requires_tesseract]
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def pdfs(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo_pdfs")
    synthetic_documents(d)
    return d


def test_six_demos_are_defined():
    assert [d.number for d in DEMOS.values()] == [1, 2, 3, 4, 5, 6]
    assert all(d.needs_real_documents.startswith("yes") for d in DEMOS.values())


SYNTH = {"digital": (["digital.pdf"], "Why did research spending rise in 2025?"),
         "scanned": (["survey_scan.pdf"], "How many stations did the field survey record?"),
         "table": (["table_heavy.pdf"], "What was the revenue of the North region?"),
         "multi_document": (["finance_2025.pdf", "research_2025.pdf"],
                            "How much did revenue rise in 2025, and how many laboratories opened?"),
         "insufficient": (["digital.pdf"], "What was the institute's net profit in 2025?"),
         "conflicting": (["finance_2025.pdf", "press_release_2025.pdf"], "What was the revenue in 2025?")}


@pytest.mark.parametrize("name", list(SYNTH))
def test_demo_dry_run_on_synthetic_pdfs(name, pdfs, tmp_path):
    files, question = SYNTH[name]
    models, llm, _ = eval_models()
    s = run_demo(name, [pdfs / f for f in files], question, tmp_path / "work", models=models,
                 base_overrides=eval_overrides(tmp_path), env={}, progress=lambda m: None)
    assert s["expectation_met"], s["expectation_detail"]
    saved = json.loads((tmp_path / "work" / f"demo_{name}.json").read_text(encoding="utf-8"))
    assert saved["report"]["final_answer"]["question"] == question
    assert "expectation met: yes" in format_summary(s)
    if name == "insufficient":
        assert s["overall_status"] == "INSUFFICIENT_EVIDENCE" and s["abstention_reason"]
    if name == "conflicting":
        assert s["conflicts"] and s["overall_status"] != "VERIFIED"


def test_demo_needs_enough_pdfs(pdfs, tmp_path):
    with pytest.raises(ValueError, match="at least 2"):
        run_demo("conflicting", [pdfs / "finance_2025.pdf"], "q", tmp_path)


def test_run_demo_check_mode_loads_no_model(pdfs):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_demo.py"), "conflicting", "--pdf",
                        str(pdfs / "finance_2025.pdf"), str(pdfs / "press_release_2025.pdf"), "--question",
                        "What was the revenue in 2025?", "--check"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "check only" in r.stdout and "torch" not in r.stdout


def test_run_eval_plan_and_variants_scripts(tmp_path):
    from eval_builders import synthetic_dataset

    ds = synthetic_dataset(tmp_path)
    man = tmp_path / "dataset.yaml"
    man.write_text(f"documents_dir: {ds.documents_dir.as_posix()}\ngold: {ds.gold.as_posix()}\n"
                   "conflicting_documents: [press_release_2025.pdf]\nsynthetic: true\n", encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_eval.py"), "plan", "--manifest", str(man),
                        "--json"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    plan = json.loads(r.stdout)
    assert plan["pages"] == 7 and plan["pages_without_text_layer"] == 1 and plan["schedule"]
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_eval.py"), "variants"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "11. Consistent vs conflicting documents" in r.stdout
