"""The six mandatory demonstrations (Phase 8), each runnable on any PDFs and question.

Each demo processes the given PDFs into its OWN work directory (never the repository's ``data/``),
builds an index and asks the question through the same library calls as the API
(``Retriever.search`` -> ``generate_answer`` -> ``verify_answer_report``). The result is saved as
``<workdir>/demo_<name>.json`` and summarised. Each demo also states what it is meant to show and
checks that observable outcome; the check is reported as met / NOT met, never adjusted.

Synthetic PDFs (``--synthetic``) only show that the mechanics run; the demonstrations for the
report need the user's real documents (all six).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from trustqa.evaluation.workspace import Models, atomic_write_json, deep_merge
from trustqa.config import load_config


@dataclass(frozen=True)
class Demo:
    number: int
    name: str
    title: str
    shows: str
    min_pdfs: int
    synthetic_files: tuple[str, ...]
    synthetic_question: str
    needs_real_documents: str


DEMOS: dict[str, Demo] = {d.name: d for d in [
    Demo(1, "digital", "Digital PDF factual question",
         "a verified answer from a born-digital PDF, with page citations validated against the stored page",
         1, ("digital.pdf",), "Why did research spending rise in 2025?",
         "yes: a real born-digital report"),
    Demo(2, "scanned", "Scanned PDF question",
         "an answer whose evidence was produced by OCR, with its OCR method/confidence shown",
         1, ("scanned.pdf",), "What did the audit committee confirm about the reported figures?",
         "yes: a real scanned document (image-only pages)"),
    Demo(3, "table", "Table / numerical question",
         "a number verified deterministically against a structured table cell (NumericalCheck with operands)",
         1, ("table_heavy.pdf",), "What was the revenue of the North region in USD m?",
         "yes: a real report with a numeric table"),
    Demo(4, "multi_document", "Multi-document question",
         "one answer citing evidence from two different documents",
         2, ("finance_2025.pdf", "research_2025.pdf"),
         "How much did revenue rise in 2025, and how many new laboratories opened?",
         "yes: two real documents that each hold part of the answer"),
    Demo(5, "insufficient", "Insufficient-evidence question",
         "abstention (INSUFFICIENT_EVIDENCE with a reason) when the documents do not contain the answer",
         1, ("digital.pdf",), "What was the institute's net profit in 2025?",
         "yes: a real document and a question it does not answer"),
    Demo(6, "conflicting", "Conflicting-document question",
         "a conflict between two sources surfaced with both values (resolved with an explanation, or unresolved "
         "and not presented as verified)",
         2, ("finance_2025.pdf", "press_release_2025.pdf"), "What was the revenue in 2025?",
         "yes: two real documents that state different values for the same quantity"),
]}


def check_expectation(name: str, report: dict, evidence: list[dict]) -> tuple[bool, str]:
    fa = report["final_answer"]
    status = fa["overall_status"]
    if name == "insufficient":
        return status == "INSUFFICIENT_EVIDENCE", f"overall status {status} (expected INSUFFICIENT_EVIDENCE)"
    if name == "conflicting":
        cs = fa.get("conflicts") or []
        ok = bool(cs) and (status != "VERIFIED" or all(c.get("is_resolved") for c in cs))
        return ok, f"{len(cs)} conflict record(s); overall status {status}"
    answered = status in ("VERIFIED", "PARTIALLY_SUPPORTED")
    if name == "scanned":
        cited = {c["evidence_id"] for c in fa.get("citations") or [] if (c.get("validation") or {}).get("is_valid")}
        ocr = any(p["extraction_method"] in ("docling_ocr", "tesseract_ocr") for e in evidence
                  if e["evidence_id"] in cited for p in e["provenance"])
        return answered and ocr, f"overall status {status}; valid citation to OCR evidence: {ocr}"
    if name == "table":
        checks = [ch for v in fa.get("verifications") or [] for ch in v.get("numerical_checks") or []
                  if ch.get("matches") is True]
        return answered and bool(checks), f"overall status {status}; matched numerical checks: {len(checks)}"
    if name == "multi_document":
        docs = {c["doc_id"] for c in fa.get("citations") or [] if (c.get("validation") or {}).get("is_valid")}
        return answered and len(docs) >= 2, f"overall status {status}; documents with valid citations: {len(docs)}"
    return status == "VERIFIED", f"overall status {status} (expected VERIFIED)"


def run_demo(name: str, pdfs: list[Path], question: str, workdir: Path, *, models: Optional[Models] = None,
             base_overrides: Optional[dict] = None, env: Optional[dict] = None, parser: Optional[str] = None,
             progress: Callable[[str], None] = print) -> dict[str, Any]:
    demo = DEMOS[name]
    if len(pdfs) < demo.min_pdfs:
        raise ValueError(f"demo {name} needs at least {demo.min_pdfs} PDF(s)")
    models = models or Models()
    workdir = Path(workdir)
    paths = {k: str(workdir / k) for k in ("uploads", "extracted", "indexes", "logs")}
    ov = deep_merge(base_overrides or {}, {"paths": {"uploads_dir": paths["uploads"],
                                                     "extracted_dir": paths["extracted"],
                                                     "indexes_dir": paths["indexes"], "logs_dir": paths["logs"]}})
    cfg = load_config(overrides=ov, env=env, load_dotenv_file=env is None)
    cfg.paths.ensure_dirs()
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    docs = []
    pipe = models.pipeline(cfg)
    for p in pdfs:
        t = time.perf_counter()
        res = pipe.process_pdf(Path(p), parser=parser)
        docs.append({"filename": Path(p).name, "doc_id": res.document.document.doc_id,
                     "status": res.document.status.value, "parser_used": res.parser_used,
                     "page_types": [pg.page_type.value for pg in res.pages],
                     "warning_codes": sorted(res.warning_codes()), "seconds": round(time.perf_counter() - t, 2)})
        progress(f"processed {Path(p).name}: {docs[-1]['status']} ({docs[-1]['seconds']} s)")
    timings["ingestion"] = round(time.perf_counter() - t0, 2)

    from trustqa.generation.answer_generator import generate_answer
    from trustqa.retrieval.lifecycle import IndexManager
    from trustqa.retrieval.retriever import Retriever
    from trustqa.verification.answer_verifier import verify_answer_report

    t = time.perf_counter()
    mgr = IndexManager(cfg, embedder=models.embedder, reranker=models.reranker)
    rep = mgr.refresh()
    timings["indexing"] = round(time.perf_counter() - t, 2)
    retriever = Retriever(cfg, manager=mgr)
    t = time.perf_counter()
    res = retriever.search(question)
    timings["retrieval"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    gen = generate_answer(question, res.evidence, cfg, client=models.llm_client(cfg), retriever=retriever)
    timings["generation"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    report = verify_answer_report(gen, res.evidence, cfg, retriever=retriever, nli=models.nli)
    timings["verification"] = round(time.perf_counter() - t, 2)
    timings["total"] = round(time.perf_counter() - t0, 2)
    rd = report.model_dump(mode="json")
    ev = [e.model_dump(mode="json") for e in res.evidence]
    met, detail = check_expectation(name, rd, ev)
    fa = rd["final_answer"]
    by_ev = {e["evidence_id"]: e for e in ev}
    summary = {
        "demo": demo.number, "name": name, "title": demo.title, "shows": demo.shows, "question": question,
        "documents": docs, "index_failed": rep.failed, "overall_status": fa["overall_status"],
        "answer_text": fa["answer_text"], "abstention_reason": fa.get("abstention_reason"),
        "answer_score_uncalibrated": rd["answer_score"],
        "claims": [{"text": c["text"], "status": v["status"]} for c, v in zip(fa["claims"], fa["verifications"])],
        "citations": [{"file": by_ev.get(c["evidence_id"], {}).get("document", {}).get("filename"),
                       "page": c["page_num"], "valid": (c.get("validation") or {}).get("is_valid")}
                      for c in fa["citations"]],
        "conflicts": [{"values": c["values"], "resolved": c["is_resolved"], "resolution": c.get("resolution")}
                      for c in fa.get("conflicts") or []],
        "expectation_met": met, "expectation_detail": detail, "timings_s": timings,
        "llm_calls": gen.llm_calls, "llm_cache_hits": gen.generation.extra_params.get("cache_hits")}
    atomic_write_json(workdir / f"demo_{name}.json", {"summary": summary, "report": rd, "evidence": ev,
                                                      "generated": gen.model_dump(mode="json")})
    return summary


def format_summary(s: dict) -> str:
    lines = [f"Demo {s['demo']}: {s['title']}", f"  shows: {s['shows']}", f"  question: {s['question']}",
             f"  status: {s['overall_status']}  (uncalibrated answer score {s['answer_score_uncalibrated']:.3f})",
             f"  answer: {s['answer_text'] or '(none)'}"]
    if s.get("abstention_reason"):
        lines.append(f"  abstention reason: {s['abstention_reason']}")
    lines += [f"  claim [{c['status']}]: {c['text']}" for c in s["claims"]]
    lines += [f"  citation: {c['file']} p.{c['page']} valid={c['valid']}" for c in s["citations"]]
    lines += [f"  conflict: {c['values']} resolved={c['resolved']} {c['resolution'] or ''}" for c in s["conflicts"]]
    lines.append(f"  expectation met: {'yes' if s['expectation_met'] else 'NO'} ({s['expectation_detail']})")
    lines.append(f"  timings: {json.dumps(s['timings_s'])}")
    return "\n".join(lines)
