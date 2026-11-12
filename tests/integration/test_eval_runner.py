"""Phase 8 runner end to end on SYNTHETIC data: real PyMuPDF ingestion (Tesseract for the scanned page),
real chunking/index with fake retrieval models, real generation and verification code with a routed fake
LLM and FakeNLI. Covers resume, crash safety, gold separation, every ablation variant and the evaluation."""

from __future__ import annotations

import json
import re
import shutil

import pytest

from conftest import requires_tesseract
from eval_builders import eval_models, eval_overrides, synthetic_dataset, synthetic_gold
from trustqa.evaluation.ablations import VARIANTS
from trustqa.evaluation.evaluate import evaluate_run
from trustqa.evaluation.runner import EvalRunner
from trustqa.evaluation.transforms import degrade_pdf, flatten_tables
from trustqa.exceptions import TrustQAError
from trustqa.io.jsonl import read_jsonl
from trustqa.schemas.schema import ElementRecord, FinalAnswer, PageRecord, TableRecord

pytestmark = [pytest.mark.integration, requires_tesseract]


def make_runner(base, run_id="R1", llm=None, models=None):
    ds = synthetic_dataset(base) if not (base / "gold").exists() else _ds(base)
    m, llm, nli = eval_models(llm) if models is None else models
    return EvalRunner(base / "runs" / run_id, ds, workspace_root=base / "ws", models=m,
                      base_overrides=eval_overrides(base), env={}, progress=lambda s: None), llm, nli


def _ds(base):
    from trustqa.evaluation.workspace import DatasetManifest

    return DatasetManifest(documents_dir=base / "documents", gold=base / "gold" / "questions.jsonl",
                           conflicting_documents=["press_release_2025.pdf"], synthetic=True)


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("eval")
    r, llm, nli = make_runner(base)
    summary = r.run(list(VARIANTS))
    return base, r, llm, nli, summary


def test_every_variant_runs_without_errors(full_run):
    _, _, _, _, summary = full_run
    assert set(summary) == set(VARIANTS)
    for name, s in summary.items():
        assert s["errors"] == 0 and s["done"] == s["questions"] == 6, (name, s)


def test_raw_outputs_are_complete_and_valid(full_run):
    base, r, *_ = full_run
    out = r.load_output("trustqa_full", "S03")
    assert out["stages_done"] == ["retrieval", "generation", "verification"] and out["status"] == "ok"
    fa = FinalAnswer.model_validate(out["report"]["final_answer"])
    assert fa.confidence is None and fa.calibration_method is None         # never set without calibration
    checks = [c for v in fa.verifications for c in v.numerical_checks]
    assert any(c.matches for c in checks)                                   # numerical checks preserved
    assert fa.citations and all(c.validation is not None for c in fa.citations)
    assert out["retrieval"]["dense"] and out["retrieval"]["bm25"] and out["retrieval"]["reranked"]
    assert out["generated"]["generation"]["extra_params"]["llm_calls"] == 1
    assert {"retrieval", "generation", "verification"} <= set(out["timings_s"])
    assert out["doc_map"] and out["workspace"] == "docling"


def test_manifest_records_git_config_models_and_gold_hash_only(full_run):
    base, r, *_ = full_run
    m = json.loads((r.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m["git"]["commit"] and "dirty" in m["git"]
    assert m["dataset"]["gold_sha256"] and m["dataset"]["synthetic"] is True
    v = m["variants"]["trustqa_full"]
    assert v["models"]["llm"]["configured_digest"] and v["config_sha256"]
    assert m["environment"]["packages"]["numpy"]
    assert (r.run_dir / "trustqa_full" / "config.json").exists()


def test_gold_fields_never_reach_retrieval_prompts_or_outputs(full_run):
    """Canary strings exist only in the gold file (aliases, notes, annotator); none may appear in any
    LLM request, any retrieval query or any saved output. (An extractive gold answer also occurs in the
    PDF text itself, so the canaries, not the answers, prove separation.)"""
    base, r, llm, nli, _ = full_run
    gold_text = r.dataset.gold.read_text(encoding="utf-8")
    canaries = sorted(set(re.findall(r"GOLD(?:ALIAS|NOTE)-CANARY-S\d+", gold_text))) + ["SYNTHETIC-TEST"]
    assert len(canaries) == 11          # 6 notes + 4 answerable aliases + annotator
    prompts = " ".join(q.system + q.user for q in llm.requests)
    run_text = " ".join(p.read_text(encoding="utf-8") for p in r.run_dir.rglob("*.json"))
    queries = []
    for v in VARIANTS:
        for q in [x.question_id for x in r.questions]:
            o = r.load_output(v, q)
            if o and o.get("evidence") is not None:
                queries.append(o["question"])
    for c in canaries:
        assert c not in prompts and c not in run_text and c not in " ".join(queries)
    assert '"gold_answer"' not in run_text and '"answer_aliases"' not in run_text
    for g in synthetic_gold():
        assert r.load_output("trustqa_full", g["question_id"])["question"] == g["question"]


def test_verification_only_ablations_made_no_llm_calls(full_run):
    base, r, llm, *_ = full_run
    n_answer = sum(1 for q in llm.requests if q.purpose == "answer")
    full_kinds = [v for v in VARIANTS.values() if v.kind == "full"]
    assert n_answer == 6 * len(full_kinds)              # replay / derived variants added none
    assert sum(1 for q in llm.requests if q.purpose == "baseline_answer") == 6
    rep = r.load_output("verify_nli_only", "S03")
    assert rep["replayed_from"]["variant"] == "trustqa_full"
    assert rep["generated"] == r.load_output("trustqa_full", "S03")["generated"]


def test_ablation_effects_are_visible_on_synthetic_data(full_run):
    base, r, *_ = full_run

    def status(v, q, claim=0):
        o = r.load_output(v, q)
        return o["report"]["final_answer"]["verifications"][claim]["status"]
    assert status("trustqa_full", "S03") == "SUPPORTED"
    assert status("verify_nli_only", "S03") != "SUPPORTED"     # the table number needs numerical verification
    assert status("tables_flattened", "S03") != "SUPPORTED"    # no structured cell -> no structural proof
    full = r.load_output("trustqa_full", "S06")["report"]["final_answer"]
    assert any(not c["is_resolved"] for c in full["conflicts"]) and full["abstained"]
    cons = r.load_output("corpus_consistent", "S06")["report"]["final_answer"]
    assert not cons["conflicts"] and cons["overall_status"] == "VERIFIED"
    assert r.load_output("basic_rag", "S05")["baseline"]["abstained"] is True
    flat = list((base / "ws").glob("docling_flat_tables-*"))[0]
    assert json.loads((flat / "documents.json").read_text())["table_heavy.pdf"]["flatten"]["tables"] == 1
    deg = json.loads(next((base / "ws").glob("docling_degraded_ocr-*")).joinpath("workspace.json").read_text())
    assert deg["extra"]["degrade"] == ["survey_scan.pdf"]       # chosen from page types, not from gold


def test_evaluation_reports_metrics_and_not_computable_reasons(full_run):
    base, r, *_ = full_run
    res = evaluate_run(r.run_dir, r.dataset)
    full = res["variants"]["trustqa_full"]
    assert full["coverage_of_run"]["ok"] == 6
    assert full["retrieval"]["mrr"]["value"] == 1.0
    assert full["answer"]["numerical_accuracy"]["value"] == 1.0
    assert full["verification"]["contradiction_detection"]["recall"] == 1.0
    assert full["performance"]["api_cost"]["computable"] is False
    assert res["variants"]["basic_rag"]["abstention"]["ece_uncalibrated_score"]["computable"] is False
    assert res["variants"]["basic_rag"]["evidence_and_citations"]["claim_support_rate_system"]["computable"] is False
    # derived views: no abstention delivers the conflicting answer; no verification has no system statuses
    assert res["variants"]["no_abstention"]["abstention"]["coverage"]["value"] > full["abstention"]["coverage"]["value"]
    # schema 1.1 gold: claim labels from expected_claims (automatic alignment), grounded numbers, conflicts
    cc = full["verification"]["claim_classification"]
    assert cc["computable"] and cc["label_sources"]["expected_claims"] == 6 and cc["label_sources"]["judgements"] == 0
    assert cc["accuracy"] == 1.0 and "AUTOMATIC" in cc["note"]
    assert full["verification"]["expected_claim_recall"]["value"] == 1.0
    assert full["answer"]["numerical_operand_recall"]["value"] == 1.0          # S03 cell 1,234.5 used
    assert full["answer"]["numerical_accuracy_grounded"]["value"] == 1.0
    assert full["verification"]["conflict_interpretation_accuracy"]["value"] == 1.0      # unresolved = unresolved
    assert full["verification"]["conflict_source_recall"]["value"] == 1.0
    assert full["abstention"]["abstention_accuracy"]["value"] == 1.0          # S05, S06 abstained correctly
    assert "AUTOMATIC PROXY" in full["abstention"]["correctness_rule"]
    assert set(full["by_answer_type"]) == {"answerable", "unanswerable", "contradictory"}
    assert set(full["by_tag"]) == {"scanned_ocr", "table_heavy", "multi_document", "conflicting_evidence"}
    nli = res["variants"]["verify_nli_only"]["answer"]
    assert nli["numerical_accuracy_grounded"]["value"] == 0.0                 # the table claim is not supported
    cons = res["variants"]["corpus_consistent"]["abstention"]
    assert cons["excluded_questions"]["questions"] == ["S06"]                 # contradictory only with the press file
    assert res["variants"]["corpus_consistent"]["verification"]["conflict_interpretation_accuracy"]["computable"] is False
    assert res["adjudication"]["disagreements"] == {} and res["annotator_agreement"]["annotators"] == 1
    proc = res["processing"]["docling"]["metrics"]
    assert proc["cer"]["computable"] is False and "references" in proc["cer"]["reason"]
    assert res["annotator_agreement"]["computable"] is False
    by_no = {a["ablation"]: a for a in res["ablations"]}
    assert set(range(1, 12)) <= set(by_no) and all("differences" in by_no[n] for n in range(1, 12))
    md = (r.run_dir / "evaluation" / "report.md").read_text(encoding="utf-8")
    assert "SYNTHETIC DATA" in md and "not computable" in md and "AUTOMATIC PROXY" in md
    assert "basic_rag changes FIVE components" in md and "single annotator" in md and "pilot of 6 questions" in md
    assert (r.run_dir / "evaluation" / "per_question.csv").exists()


def test_resume_skips_finished_questions_and_reruns_missing_ones(full_run, tmp_path):
    base, r, llm, *_ = full_run
    before = len(llm.requests)
    again = r.run(["trustqa_full", "verify_nli_only"])
    assert again["trustqa_full"] == {"questions": 6, "done": 0, "skipped": 6, "errors": 0}
    assert len(llm.requests) == before
    r.out_path("trustqa_full", "S02").unlink()
    again = r.run(["trustqa_full"])
    assert again["trustqa_full"]["done"] == 1 and len(llm.requests) == before + 1


def test_resume_continues_from_the_last_saved_stage(full_run):
    base, r, llm, *_ = full_run
    out = r.load_output("retrieval_dense", "S01")
    for k in ("generated", "report"):
        out.pop(k)
    out["stages_done"] = ["retrieval"]
    out["status"] = "error"
    evidence_before = out["evidence"]
    r.out_path("retrieval_dense", "S01").write_text(json.dumps(out), encoding="utf-8")
    assert r.run(["retrieval_dense"], question_ids=["S01"])["retrieval_dense"]["skipped"] == 1   # error kept
    s = r.run(["retrieval_dense"], question_ids=["S01"], retry_errors=True)["retrieval_dense"]
    assert s["done"] == 1
    new = r.load_output("retrieval_dense", "S01")
    assert new["evidence"] == evidence_before and new["attempts"] == 2      # retrieval not redone


def test_crash_is_recorded_and_retried(tmp_path):
    from eval_builders import RoutedLLM

    r, llm, _ = make_runner(tmp_path, llm=RoutedLLM(fail_once_on="How many stations"))
    s = r.run(["trustqa_full"], question_ids=["S01", "S02"])
    assert s["trustqa_full"] == {"questions": 2, "done": 1, "skipped": 0, "errors": 1}
    err = r.load_output("trustqa_full", "S02")
    assert err["status"] == "error" and err["error"]["stage"] == "generation"
    assert err["stages_done"] == ["retrieval"] and "simulated crash" in err["error"]["message"]
    s = r.run(["trustqa_full"], question_ids=["S01", "S02"], retry_errors=True)
    assert s["trustqa_full"] == {"questions": 2, "done": 1, "skipped": 1, "errors": 0}


def test_until_retrieval_runs_no_llm(tmp_path):
    r, llm, _ = make_runner(tmp_path)
    r.run(["retrieval_bm25"], until="retrieval")
    assert not llm.requests
    assert r.load_output("retrieval_bm25", "S01")["stages_done"] == ["retrieval"]
    res = evaluate_run(r.run_dir, r.dataset, variants=["retrieval_bm25"])
    v = res["variants"]["retrieval_bm25"]
    assert v["retrieval"]["recall@5"]["computable"] and v["answer"]["exact_match"]["computable"] is False


def test_changed_config_or_gold_is_refused_for_an_existing_run(tmp_path):
    r, *_ = make_runner(tmp_path)
    r.run(["trustqa_full"], question_ids=["S05"])
    r2, *_ = make_runner(tmp_path)
    r2.builder.base_overrides["verification"] = {"entailment_threshold": 0.9}
    with pytest.raises(TrustQAError, match="configuration differs"):
        r2.run(["trustqa_full"], question_ids=["S05"])
    gold = tmp_path / "gold" / "questions.jsonl"
    gold.write_text(gold.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    r3, *_ = make_runner(tmp_path)
    with pytest.raises(TrustQAError, match="gold file changed"):
        r3.run(["trustqa_full"], question_ids=["S05"])


def test_replay_needs_its_base(tmp_path):
    r, *_ = make_runner(tmp_path)
    r.run(["trustqa_full"], question_ids=["S01"], until="retrieval")
    shutil.rmtree(r.run_dir / "trustqa_full")
    out = r.run(["verify_nli_only"], question_ids=["S01"], until="retrieval")
    # the base is re-run up to retrieval only, so the replay reports an error instead of guessing
    assert out["verify_nli_only"]["errors"] == 1
    assert "no completed 'generation' output" in r.load_output("verify_nli_only", "S01")["error"]["message"]


# ---------------------------------------------------------------- transforms
def test_flatten_tables_rewrites_records_consistently(tmp_path):
    import pdf_factory as F
    from conftest import make_test_config
    from trustqa.chunking.pipeline import chunk_document
    from trustqa.chunking.tokenization import ApproxTokenCounter
    from trustqa.ingestion.pipeline import process_pdf
    from trustqa.schemas.consistency import check_records_against_pages

    cfg = make_test_config(tmp_path / "data")
    res = process_pdf(F.table_heavy(tmp_path / "t.pdf"), cfg)
    d = cfg.paths.extracted_dir / res.document.document.doc_id
    info = flatten_tables(d)
    assert info == {"tables": 1, "elements_added": 1}
    els = read_jsonl(d / "elements.jsonl", model=ElementRecord).records
    pages = read_jsonl(d / "pages.jsonl", model=PageRecord).records
    assert not read_jsonl(d / "tables.jsonl", model=TableRecord).records
    flat = [e for e in els if any(w.code == "FLATTENED_TABLE" for w in e.provenance.extraction_warnings)]
    assert len(flat) == 1 and "North 1,234.5 120" in flat[0].content.text_representation
    assert "|" not in flat[0].content.text_representation
    assert [e.reading_order for e in els] == list(range(len(els)))
    assert flat[0].content.text_representation in pages[0].text_representation
    assert not check_records_against_pages(els, pages)
    ch = chunk_document(res.document.document.doc_id, cfg, ApproxTokenCounter(cfg.chunking.tokenizer_id))
    assert ch.chunks and all(c.content.structured_data is None for c in ch.chunks)


def test_degrade_pdf_is_image_only_and_deterministic(tmp_path):
    import pymupdf

    import pdf_factory as F

    src = F.digital(tmp_path / "d.pdf")
    a = degrade_pdf(src, tmp_path / "a.pdf")
    degrade_pdf(src, tmp_path / "b.pdf")
    with pymupdf.open(tmp_path / "a.pdf") as d, pymupdf.open(src) as s:
        assert len(d) == len(s) and d[0].rect == s[0].rect
        assert not d[0].get_text().strip() and d[0].get_images()
    # same seed -> identical page images (the PDF bytes differ only in the per-save trailer /ID)
    with pymupdf.open(tmp_path / "a.pdf") as x, pymupdf.open(tmp_path / "b.pdf") as y:
        assert all(x[i].get_pixmap(dpi=50).samples == y[i].get_pixmap(dpi=50).samples for i in range(len(x)))
    assert a["seed"] == 42
