"""Gold schema 1.1 (+ 1.0 compatibility), validator, agreement, adjudication and reference files. SYNTHETIC data."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from eval_builders import SYNTHETIC_ANNOTATOR, synthetic_documents, synthetic_gold, write_gold
from trustqa.evaluation.gold import (
    AdjudicationDecision,
    AnswerType,
    GoldQuestion,
    adjudication_template,
    agreement_report,
    apply_adjudication,
    disagreements,
    eval_formula,
    load_gold,
    run_questions,
    scoring_gold,
    template_record,
    validate_gold,
)
from trustqa.evaluation.references import export_claims_for_judgement, load_judgements, load_references
from trustqa.evaluation.workspace import DatasetManifest
from trustqa.ids import make_doc_id, sha256_file

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def docs(tmp_path_factory):
    d = tmp_path_factory.mktemp("docs")
    synthetic_documents(d)
    return d


def gq(i: int, **upd) -> GoldQuestion:
    r = copy.deepcopy(synthetic_gold()[i])
    r.update(upd)
    return GoldQuestion.model_validate(r)


def test_synthetic_gold_validates_and_maps_filenames_to_doc_ids(docs, tmp_path):
    gold = write_gold(tmp_path / "g.jsonl", synthetic_gold())
    rep = validate_gold(gold, docs, expected_size=6)
    assert rep.ok, [str(i) for i in rep.errors]
    assert rep.questions == 6 and rep.answerable == 4 and rep.unanswerable == 2 and rep.expected_conflicts == 1
    assert rep.answer_types == {"answerable": 4, "contradictory": 1, "unanswerable": 1}
    assert rep.expected_claims == 6 and rep.schema_versions == {"trustqa-gold-1.1": 6}
    assert rep.tags["scanned_ocr"] == 1
    for name, info in rep.documents.items():
        assert info["doc_id"] == make_doc_id(sha256_file(docs / name))        # same rule as ingestion (D-03)


def test_schema_1_0_records_stay_valid_and_derive_answer_type():
    old = {"schema_version": "trustqa-gold-1.0", "question_id": "Q1", "question": "q?", "category": "scanned",
           "answerable": True, "gold_answer": "x", "numeric_answer": {"value": 4},
           "evidence": [{"filename": "a.pdf", "page": 1}], "annotator": "A"}
    g = GoldQuestion.model_validate(old)
    assert g.answer_type is AnswerType.ANSWERABLE and g.numeric_answer.expected_result == 4
    un = GoldQuestion.model_validate({**old, "answerable": False, "gold_answer": None, "numeric_answer": None})
    assert un.answer_type is AnswerType.UNANSWERABLE and not un.answerable
    with pytest.raises(ValueError, match="need schema_version trustqa-gold-1.1"):
        GoldQuestion.model_validate({**old, "answer_type": "answerable"})
    with pytest.raises(ValueError, match="need schema_version trustqa-gold-1.1"):
        GoldQuestion.model_validate({**old, "evidence": [{"filename": "a.pdf", "page": 1, "table_index": 0}]})


def test_answer_types():
    fp = gq(4, question_id="F1", answer_type="false_premise", category="insufficient_evidence",
            notes="the documents report no profit figure")
    assert fp.answerable is False
    with pytest.raises(ValueError, match="contradicts answer_type"):
        gq(4, answerable=True)
    with pytest.raises(ValueError, match="answer_type"):
        gq(4, answer_type=None)
    with pytest.raises(ValueError, match="contradictory questions need a conflict"):
        gq(5, conflict=None)
    resolved = copy.deepcopy(synthetic_gold()[5]["conflict"])
    resolved["interpretation"] = "different_period"
    with pytest.raises(ValueError, match="interpretation 'unresolved'"):
        gq(5, conflict=resolved)
    with pytest.raises(ValueError, match="must not have gold_answer"):
        gq(5, gold_answer="4.2 billion euros")
    # a resolved conflict on an answerable question is fine, and implies expected_conflict
    ok = gq(0, conflict=resolved)
    assert ok.expected_conflict and ok.conflict.resolved


def test_numeric_operands_and_formula():
    n = synthetic_gold()[2]["numeric_answer"]
    with pytest.raises(ValueError, match="without an operand"):
        gq(2, numeric_answer={**n, "formula": "north - south"})
    with pytest.raises(ValueError, match="differ"):
        gq(2, numeric_answer={**n, "value": 1})
    with pytest.raises(ValueError, match="unique"):
        gq(2, numeric_answer={**n, "operands": n["operands"] * 2})
    assert eval_formula("(a - b) / b * 100", {"a": 110, "b": 100}) == pytest.approx(10.0)
    assert eval_formula("abs(a - b)", {"a": 1, "b": 3}) == 2
    for bad in ("__import__('os')", "a ** 2", "a if a else b", "x.y"):
        with pytest.raises(ValueError):
            eval_formula(bad, {"a": 1, "b": 2})


def test_evidence_cells_need_a_table_reference():
    e = copy.deepcopy(synthetic_gold()[2]["evidence"])
    e[0].pop("table_index")
    with pytest.raises(ValueError, match="table_id or table_index"):
        gq(2, evidence=e)


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r[0].update(gold_answer=None), "gold_answer"),
    (lambda r: r[0].update(evidence=[]), "role 'answer'"),
    (lambda r: r[4].update(gold_answer="x"), "must not have gold_answer"),
    (lambda r: r[4].update(answer_type="answerable", gold_answer="x",
                           evidence=[{"filename": "digital.pdf", "page": 1}]), "insufficient_evidence"),
    (lambda r: r[2].update(numeric_answer=None), "numeric_answer"),
    (lambda r: r[5]["conflict"]["sources"].pop(), "sources"),
    (lambda r: r[3]["evidence"].pop(), "multi_document"),
    (lambda r: r[3]["expected_claims"][1].update(claim_id="C1"), "unique"),
    (lambda r: r[3]["expected_claims"][1].update(label="TRUE"), "label"),
    (lambda r: r[0]["evidence"][0].update(filename="../x.pdf"), "basename"),
    (lambda r: r[0]["evidence"][0].update(page=0), "page"),
    (lambda r: r[0].update(category="poetry"), "category"),
    (lambda r: r[0].update(extra_field=1), "extra"),
    (lambda r: r[0].update(question_id="bad id!"), "question_id"),
])
def test_schema_rejections_carry_line_numbers(docs, tmp_path, mutate, needle):
    recs = copy.deepcopy(synthetic_gold())
    mutate(recs)
    rep = validate_gold(write_gold(tmp_path / "g.jsonl", recs), docs, expected_size=6)
    assert not rep.ok
    assert any(needle.lower() in str(e).lower() and e.line for e in rep.errors), [str(e) for e in rep.errors]


def test_cross_checks_against_the_pdfs(docs, tmp_path):
    recs = copy.deepcopy(synthetic_gold())
    recs[0]["evidence"][0]["page"] = 7                                    # digital.pdf has 2 pages
    recs[1]["evidence"][0]["filename"] = "missing.pdf"
    recs[2]["evidence"][0]["bbox"] = [0, 0, 900, 900]                     # outside 612 x 792
    recs[2]["numeric_answer"]["operands"][0]["page"] = 3                  # operand page check
    recs[2]["numeric_answer"]["expected_result"] = 1300.0                 # formula 'north' gives 1234.5
    recs[2]["gold_answer"] = "1,300 USD m"
    recs[2]["numeric_answer"]["raw_text"] = "1,300"
    recs[5]["conflict"]["sources"][1]["value"] = "7.7 billion"            # not on the page
    recs[3]["evidence"][0]["quote"] = "this sentence is not on the page"
    recs[3]["tags"] = ["handwritten"]
    recs.append(dict(recs[0]))                                            # duplicate id
    rep = validate_gold(write_gold(tmp_path / "g.jsonl", recs), docs, expected_size=50)
    msgs = " | ".join(str(i) for i in rep.issues)
    assert "page 7 > page count 2" in msgs
    assert "missing.pdf not found" in msgs
    assert "outside the displayed page" in msgs
    assert "numeric_answer.operands[0]: page 3 > page count 1" in msgs
    assert "formula gives 1234.5 but expected_result is 1300" in msgs
    assert "conflict.sources[1].value not found" in msgs
    assert "quote not found" in msgs and "WARNING" in msgs               # a quote mismatch is only a warning
    assert "'handwritten' is not one of the recommended" in msgs
    assert "used 2 times" in msgs
    assert "the pilot dataset expects 50" in msgs


def test_malformed_json_line_is_an_error_not_dropped(tmp_path, docs):
    p = tmp_path / "g.jsonl"
    p.write_text(json.dumps(synthetic_gold()[0]) + "\n{not json\n", encoding="utf-8")
    golds, issues = load_gold(p)
    assert len(golds) == 1 and issues[0].line == 2 and "not valid JSON" in issues[0].message


def test_template_records_are_empty_and_fail_until_filled(docs, tmp_path):
    p = write_gold(tmp_path / "t.jsonl", [template_record(f"Q{i:03d}") for i in range(1, 4)])
    rep = validate_gold(p, docs, expected_size=3)
    assert not rep.ok and rep.questions == 0          # nothing in a template counts as a gold label
    assert template_record("Q1")["schema_version"] == "trustqa-gold-1.1"


def test_run_questions_expose_no_gold_fields():
    golds = [GoldQuestion.model_validate(r) for r in synthetic_gold()]
    rq = run_questions(golds)
    assert set(rq[0].__dataclass_fields__) == {"question_id", "question", "category", "tags"}
    blob = json.dumps([r.__dict__ for r in rq])
    for g in golds:
        for text in [g.gold_answer, *(c.text for c in g.expected_claims)]:
            if text:
                assert text not in blob


def test_agreement_single_annotator_is_stated():
    golds = [GoldQuestion.model_validate(r) for r in synthetic_gold()]
    r = agreement_report(golds, None)
    assert r["computable"] is False and r["annotators"] == 1 and "only one annotator" in r["reason"]


def _second():
    recs = copy.deepcopy(synthetic_gold())
    for r in recs:
        r["annotator"] = "SYNTHETIC-SECOND"
    recs[0]["evidence"] = [recs[0]["evidence"][0]]                        # S01: {p1} vs {p1, p2} -> Jaccard .5
    recs[3]["expected_claims"][1]["label"] = "INSUFFICIENT_EVIDENCE"      # S04 claim label differs
    return [GoldQuestion.model_validate(r) for r in recs]


def test_agreement_two_annotators_hand_checked():
    a = [GoldQuestion.model_validate(r) for r in synthetic_gold()]
    b = _second()
    r = agreement_report(a, b)
    assert r["computable"] and r["overlap"] == 6
    assert r["answer_type_kappa"]["value"] == pytest.approx(1.0)
    # Jaccard: S01 .5, S02-S04 and S06 1.0 (S05 has no evidence) -> 4.5 / 5
    assert r["evidence_page_jaccard_mean"]["value"] == pytest.approx(4.5 / 5)
    # expected claim labels on 6 shared claim ids: 5 agree; a=[S,S,S,S,S,I], b=[S,S,S,S,I,I]
    # po = 5/6, pe = (5/6)(4/6) + (1/6)(2/6) = 22/36 -> kappa = (30/36 - 22/36) / (14/36) = 8/14
    assert r["expected_claim_label_kappa"]["value"] == pytest.approx(8 / 14)
    assert r["disagreements"] == {"S01": ["evidence pages"], "S04": ["expected_claims"]}


def test_adjudication_is_required_and_applied_before_scoring(tmp_path):
    a = [GoldQuestion.model_validate(r) for r in synthetic_gold()]
    b = _second()
    assert set(disagreements(a, b)) == {"S01", "S04"}
    tpl = adjudication_template(a, b)
    assert [t["question_id"] for t in tpl] == ["S01", "S04"] and tpl[0]["decision"] is None
    missing = apply_adjudication(a, b, [])
    assert not missing.ok and "has no adjudication decision" in str(missing.issues[0])
    custom = copy.deepcopy(synthetic_gold()[3])
    custom["expected_claims"][1]["label"] = "SUPPORTED"
    custom["notes"] = "adjudicated"
    dec = [AdjudicationDecision(question_id="S01", decision="secondary", adjudicator="SYN", rationale="p2 is context"),
           AdjudicationDecision(question_id="S04", decision="custom", record=custom, adjudicator="SYN",
                                rationale="both claims are stated")]
    res = apply_adjudication(a, b, dec)
    assert res.ok and res.decisions == {"S01": "secondary", "S04": "custom"}
    by = {g.question_id: g for g in res.golds}
    assert set(by["S01"].evidence_units()) == {("digital.pdf", 1)} and by["S04"].notes == "adjudicated"
    changed = copy.deepcopy(custom)
    changed["question"] = "another question?"
    bad = apply_adjudication(a, b, [dec[0], AdjudicationDecision(question_id="S04", decision="custom",
                                                                  record=changed, adjudicator="SYN", rationale="x")])
    assert not bad.ok and "changes the question text" in " ".join(map(str, bad.issues))
    with pytest.raises(ValueError, match="needs record"):
        AdjudicationDecision(question_id="S04", decision="custom", adjudicator="SYN", rationale="x")

    # scoring_gold refuses until every disagreement is decided
    g1 = write_gold(tmp_path / "g1.jsonl", synthetic_gold())
    g2 = write_gold(tmp_path / "g2.jsonl", [b_.model_dump(mode="json", exclude_none=True) for b_ in b])
    ds = DatasetManifest(documents_dir=tmp_path, gold=g1, second_annotator=g2)
    with pytest.raises(ValueError, match="adjudicate every disagreement"):
        scoring_gold(ds)
    adj = tmp_path / "adj.jsonl"
    adj.write_text("".join(d.model_dump_json() + "\n" for d in dec), encoding="utf-8")
    golds, info = scoring_gold(ds.model_copy(update={"adjudication": adj}))
    assert info["annotators"] == 2 and info["adjudication"]["decisions"] == {"S01": "secondary", "S04": "custom"}


def test_references_and_judgements(tmp_path):
    p = tmp_path / "refs.jsonl"
    lines = [
        {"record_type": "transcription", "filename": "a.pdf", "page": 1, "reference_text": "Hello", "checked": True,
         "checked_by": SYNTHETIC_ANNOTATOR},
        {"record_type": "transcription", "filename": "a.pdf", "page": 2, "reference_text": "x", "checked": False,
         "checked_by": SYNTHETIC_ANNOTATOR},
        {"record_type": "table", "filename": "a.pdf", "page": 1, "table_index": 0, "header_rows": 1,
         "rows": [["a", "b"], ["c"]], "checked_by": SYNTHETIC_ANNOTATOR},
        {"record_type": "extraction_failure", "filename": "a.pdf", "page": 1, "failed": True,
         "checked_by": SYNTHETIC_ANNOTATOR},
    ]
    p.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    refs, issues = load_references(p)
    msgs = " | ".join(str(i) for i in issues)
    assert "checked" in msgs                       # an unchecked transcription is not a reference
    assert "different lengths" in msgs
    assert len(refs) == 3

    out = {"question_id": "S01", "question": "q", "evidence": [], "generated": {"claims": [
        {"claim_id": "ANS_x_CL0", "text": "claim", "cited_evidence_ids": []}]}}
    exp = tmp_path / "claims.jsonl"
    assert export_claims_for_judgement([out], "R1", "trustqa_full", exp) == 1
    row = json.loads(exp.read_text(encoding="utf-8"))
    assert row["label"] is None and "status" not in json.dumps(row)            # no anchoring on the system
    js, issues = load_judgements(exp)
    assert not js and issues                                                     # unlabelled -> not a judgement
    row.update(label="SUPPORTED", annotator=SYNTHETIC_ANNOTATOR)
    exp.write_text(json.dumps(row) + "\n", encoding="utf-8")
    js, issues = load_judgements(exp)
    assert not issues and js[0].label == "SUPPORTED"


@pytest.mark.integration
def test_validate_gold_script(docs, tmp_path):
    gold = write_gold(tmp_path / "g.jsonl", synthetic_gold())
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_gold.py"), "--gold", str(gold),
                        "--documents", str(docs), "--expected-size", "6", "--json"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["gold"]["ok"] and out["agreement"]["computable"] is False
    # second annotator with disagreements: errors until adjudicated; the template lists them
    g2 = write_gold(tmp_path / "g2.jsonl", [b.model_dump(mode="json", exclude_none=True) for b in _second()])
    tpl = tmp_path / "adj.jsonl"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_gold.py"), "--gold", str(gold),
                        "--documents", str(docs), "--expected-size", "6", "--second", str(g2),
                        "--write-adjudication-template", str(tpl)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and "has no adjudication decision" in r.stdout
    assert len(tpl.read_text(encoding="utf-8").splitlines()) == 2
    bad = write_gold(tmp_path / "b.jsonl", [template_record("Q001")])
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_gold.py"), "--gold", str(bad),
                        "--documents", str(docs)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and "ERRORS FOUND" in r.stdout
    t = tmp_path / "tmpl.jsonl"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_gold.py"), "--write-template", str(t)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and len(t.read_text(encoding="utf-8").splitlines()) == 50
