"""Phase 7 UI test helpers: a mocked TrustQA API (httpx.MockTransport) serving REAL response models.

``ask_result()`` runs the real Phase 6 verifier (FakeNLI, no model) on a mixed scenario, so the UI is
tested against genuine ``VerificationReport`` JSON:

* c0: table claim (demo table, NO_TABLE_HEADER / MISSING_UNIT) -> SUPPORTED, qualified + score reduction;
* c1: number from OCR text below min_ocr_confidence -> semantic SUPPORTED, final INSUFFICIENT_EVIDENCE;
  this evidence has NO bounding box (the viewer must say the region is unavailable);
* c2: "12 percent" while another document says "9 percent" -> unresolved conflict.
"""

from __future__ import annotations

import io

import re
from typing import Optional

import httpx
from PIL import Image

from verification_builders import C, E, FakeNLI, claim, config, contains_rule, demo_table, generated, pages_for, \
    text_ev
from trustqa.api.models import (
    AskResult,
    GenerationSummary,
    IngestItem,
    IngestResult,
    IndexSummary,
    RetrievalDiagnostics,
    StageHit,
)
from trustqa.ui.client import TrustQAClient
from trustqa.verification.answer_verifier import AnswerVerifier

SURVEY = "The field survey recorded 42 stations in total."


def scenario():
    t = demo_table(0)
    s = text_ev(SURVEY, 1, tag="survey", ocr=0.55)
    s = s.model_copy(update={"provenance": [s.provenance[0].model_copy(update={"bbox": None})]})
    a = text_ev("Revenue rose 12 percent in 2025 to 4.2 billion euros.", 2, tag="report_a")
    p = text_ev("Revenue rose 9 percent in 2025 to 3.9 billion euros.", 3, tag="press")
    ev = [t, s, a, p]
    claims = [claim("North revenue was 1,234.5 USD m.", [t], 0, numerical=True),
              claim("The field survey recorded 42 stations.", [s], 1, numerical=True),
              claim("Revenue rose 12 percent in 2025.", [a], 2, numerical=True)]
    rules = {("field survey recorded 42", "field survey recorded 42"): E,
             ("Revenue rose 12 percent", "Revenue rose 12 percent"): E,
             ("Revenue rose 9 percent", "Revenue rose 12 percent"): C}
    return ev, claims, rules


def ask_result() -> dict:
    ev, claims, rules = scenario()
    g = generated("What do the reports say?", ev, claims)
    rep = AnswerVerifier(config(), FakeNLI(contains_rule(rules)), pages=pages_for(ev)).verify(g, ev)
    diag = RetrievalDiagnostics(query_id=ev[0].query_id, index_build_id=ev[0].index_build_id,
                                bm25=[StageHit(chunk_id=e.chunk_id, rank=i, score=1.0) for i, e in enumerate(ev, 1)],
                                timings_s={"total": 0.1})
    gen = GenerationSummary(draft_status="ANSWERED", model_reported_status="answered",
                            uncertainty_notes=["The staff value 1O5 may be an OCR error."],
                            evidence_aliases=dict(g.evidence_aliases), llm_calls=1)
    return AskResult(report=rep, retrieval=diag, generation=gen).model_dump(mode="json")


def tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


HEALTH = {
    "status": "degraded",
    "ollama": {"ok": True, "detail": {"reachable": True, "model_present": True, "digest_matches": True,
                                      "model_id": "qwen3:4b-instruct-2507-q4_K_M"}, "message": None},
    "models": {"embedder": {"ok": True, "detail": {"revision": "5c38ec7c405ec4b4"}, "message": None},
               "reranker": {"ok": True, "detail": {"revision": "2cfc18c9415c912f"}, "message": None},
               "nli": {"ok": False, "detail": {"revision": None}, "message": "weights not in the local cache"}},
    "index": {"ok": True, "detail": {"state": "current", "index_build_id": "IDX_b1"}, "message": None},
    "ram": {"ok": False, "detail": {"available_gb": 3.1, "llm_model_ram_gb": 3.89}, "message": "low RAM"},
    "tesseract": {"ok": True, "detail": {"version": "5.4.0"}, "message": None},
    "jobs": {"queued": 0, "running": 0, "done": 0, "failed": 0},
    "models_loaded_in_process": [], "checked_at": "2026-11-06T10:00:00Z",
}


def _doc(doc_id, name, status, state):
    return {"doc_id": doc_id, "display_label": "DOC_001", "filename": name, "status": status, "page_count": 1,
            "file_size_bytes": 2048, "ingested_at": "2026-11-06T10:00:00Z", "document_warning_count": 0,
            "index_state": state, "stale_reasons": []}


DOC_ID = "DOC_0123456789abcdef"
DOCUMENTS = {"documents": [_doc(DOC_ID, "table_heavy.pdf", "PROCESSED_WITH_WARNINGS", "indexed")],
             "index_build_id": "IDX_b1", "index_error": None}
DETAIL = {
    "document": {"schema_version": "1.1", "record_type": "document",
                 "document": {"doc_id": DOC_ID, "filename": "table_heavy.pdf", "file_hash": "a" * 64},
                 "display_label": "DOC_001", "file_size_bytes": 2048, "page_count": 1, "status": "PROCESSED_WITH_WARNINGS",
                 "warnings": []},
    "pages": [{"page_num": 1, "width_pt": 612.0, "height_pt": 792.0, "rotation": 0, "page_type": "SCANNED",
               "extraction_methods": ["tesseract_ocr"], "ocr_applied_by": "tesseract_ocr",
               "ocr_mean_confidence": 0.62, "element_count": 3, "table_count": 1,
               "warning_codes": ["LOW_OCR_CONFIDENCE"]}],
    "element_count": 3, "table_count": 1,
    "warnings": [{"level": "page", "ref_id": f"{DOC_ID}_P1", "page_num": 1, "code": "LOW_OCR_CONFIDENCE",
                  "severity": "warning", "message": "mean OCR confidence 0.62 below 0.70", "is_ocr_quality": True},
                 {"level": "table", "ref_id": f"{DOC_ID}_P1_T0", "page_num": 1, "code": "NO_TABLE_HEADER",
                  "severity": "info", "message": "no header row detected", "is_ocr_quality": False}],
    "chunk_status": [], "index_state": "indexed", "stale_reasons": [],
}


def _job(job_id, kind, state, stage=None, result=None, error=None):
    return {"job_id": job_id, "kind": kind, "state": state, "stage": stage,
            "stages": [{"stage": stage, "started_at": "2026-11-06T10:00:00Z", "detail": {}}] if stage else [],
            "created_at": "2026-11-06T10:00:00Z", "started_at": "2026-11-06T10:00:00Z" if state != "queued" else None,
            "finished_at": None, "queue_position": 1 if state == "queued" else None, "params": {},
            "result": result, "error": error}


class MockAPI:
    """Routes like the real API; jobs report 'running' on the first poll, then 'done'."""

    def __init__(self, ask: Optional[dict] = None, ask_error: Optional[dict] = None) -> None:
        self.ask = ask if ask is not None else ask_result()
        self.ask_error = ask_error
        self.calls: list[httpx.Request] = []
        self.polls: dict[str, int] = {}
        self.jobs: dict[str, str] = {}

    def requests(self, method: str, prefix: str) -> list[httpx.Request]:
        return [r for r in self.calls if r.method == method and r.url.path.startswith(prefix)]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        path, m = request.url.path, request.method
        if path == "/health":
            return httpx.Response(200, json=HEALTH)
        if path == "/documents" and m == "GET":
            return httpx.Response(200, json=DOCUMENTS)
        if re.fullmatch(r"/documents/DOC_[0-9a-f]{16}", path) and m == "DELETE":
            return httpx.Response(200, json={"doc_id": path.split("/")[-1], "removed_from_disk": True})
        if re.fullmatch(r"/documents/DOC_[0-9a-f]{16}", path):
            return httpx.Response(200, json=DETAIL)
        if path.endswith("/image"):
            return httpx.Response(200, content=tiny_png(), headers={"content-type": "image/png"})
        if path == "/documents/upload":
            body = request.content
            names = re.findall(rb'filename="([^"]+)"', body)
            acc, rej = [], []
            for i, n in enumerate(names):
                name = n.decode()
                if name.endswith(".pdf"):
                    acc.append({"upload_id": f"UP_{i:032x}", "filename": name, "size_bytes": 10, "page_count": 1,
                                "sha256": "b" * 64, "already_registered_as": None, "warnings": []})
                else:
                    rej.append({"filename": name, "code": "PDF_VALIDATION_ERROR", "message": "not a PDF"})
            return httpx.Response(200, json={"accepted": acc, "rejected": rej})
        if path == "/documents/process":
            jid = "JOB_" + "1" * 32
            self.jobs[jid] = "ingest"
            return httpx.Response(202, json=_job(jid, "ingest", "queued"))
        if path in ("/ask_trustqa", "/query"):
            jid = "JOB_" + "2" * 32
            self.jobs[jid] = "ask"
            return httpx.Response(202, json=_job(jid, "ask", "queued"))
        if path.startswith("/jobs/"):
            jid = path.split("/")[-1]
            kind = self.jobs[jid]
            n = self.polls[jid] = self.polls.get(jid, 0) + 1
            if n == 1:
                return httpx.Response(200, json=_job(jid, kind, "running",
                                                     "processing" if kind == "ingest" else "generation"))
            if kind == "ask" and self.ask_error:
                return httpx.Response(200, json=_job(jid, kind, "failed", "retrieval", error=self.ask_error))
            if kind == "ask":
                return httpx.Response(200, json=_job(jid, kind, "done", "verification", result=self.ask))
            res = IngestResult(items=[IngestItem(upload_id="UP_" + "0" * 32, filename="a.pdf", outcome="processed",
                                                 doc_id=DOC_ID, status="PROCESSED", page_count=1,
                                                 parser_used="docling")],
                               index=IndexSummary(index_build_id="IDX_b2", changed=True, added=[DOC_ID]))
            return httpx.Response(200, json=_job(jid, kind, "done", "indexing", result=res.model_dump(mode="json")))
        return httpx.Response(404, json={"detail": {"code": "NOT_FOUND", "message": path}})


def mock_api_client(api: MockAPI) -> TrustQAClient:
    return TrustQAClient("http://api.test", http=httpx.Client(base_url="http://api.test",
                                                              transport=httpx.MockTransport(api)))


__all__ = ["DETAIL", "DOCUMENTS", "DOC_ID", "HEALTH", "MockAPI", "SURVEY", "ask_result", "mock_api_client", "scenario"]
