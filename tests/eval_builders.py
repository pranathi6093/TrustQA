"""Phase 8 test helpers. EVERYTHING HERE IS SYNTHETIC.

* ``synthetic_dataset(dir)``: six small PDFs built with ``tests/pdf_factory.py`` and a SYNTHETIC gold file
  (annotator ``SYNTHETIC-TEST``), one question per category. These labels exist only to test the
  evaluation code; they are never an evaluation of TrustQA.
* ``RoutedLLM``: a fake LLM client that answers by question (it reads the rendered prompt to find the
  evidence alias holding a keyword) and records every request, so tests can prove gold answers never
  reach a prompt.
* ``eval_models`` / ``eval_overrides``: fake embedder, reranker, NLI, the routed LLM and a pipeline that
  always uses the PyMuPDF baseline (no Docling model download), with the tiny local tokenizer.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import pymupdf

import pdf_factory as F
from generation_builders import DIGEST, MODEL, OLLAMA_VERSION
from retrieval_builders import FakeEmbedder, FakeReranker, local_tokenizer
from trustqa.evaluation.workspace import DatasetManifest, Models
from trustqa.generation.llm_client import LLMRequest, LLMResponse
from verification_builders import C, E, FakeNLI, contains_rule

SYNTHETIC_ANNOTATOR = "SYNTHETIC-TEST"

FINANCE = "Revenue rose 12 percent in 2025 to 4.2 billion euros, driven by the northern region."
RESEARCH = "Three new laboratories opened in Lyon, Graz and Porto during 2025."
PRESS = "The press office announced that revenue in 2025 was 3.9 billion euros."
SURVEY = "The field survey recorded forty two stations in the coastal district."


def _text_pdf(path: Path, heading: str, paras: list[str]) -> Path:
    doc = pymupdf.open()
    F._text_page(doc, heading, paras)
    doc.save(path)
    return path


def _scan_pdf(path: Path, heading: str, paras: list[str]) -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=F.LETTER[0], height=F.LETTER[1])
    pg.insert_image(pg.rect, pixmap=F._bitmap_of(heading, paras, 200))
    doc.save(path)
    return path


def synthetic_documents(d: Path) -> dict[str, Path]:
    d.mkdir(parents=True, exist_ok=True)
    return {"digital.pdf": F.digital(d / "digital.pdf"),
            "table_heavy.pdf": F.table_heavy(d / "table_heavy.pdf"),
            "survey_scan.pdf": _scan_pdf(d / "survey_scan.pdf", "Field Survey", [SURVEY]),
            "finance_2025.pdf": _text_pdf(d / "finance_2025.pdf", "Financial Results", [FINANCE]),
            "research_2025.pdf": _text_pdf(d / "research_2025.pdf", "Research", [RESEARCH]),
            "press_release_2025.pdf": _text_pdf(d / "press_release_2025.pdf", "Press Release", [PRESS])}


def ev(filename, page, role="answer", relevance=1, **kw):
    return {"filename": filename, "page": page, "role": role, "relevance": relevance, **kw}


def synthetic_gold() -> list[dict]:
    """SYNTHETIC gold, schema trustqa-gold-1.1 (labels exist only to test the evaluation code)."""
    a = SYNTHETIC_ANNOTATOR
    v = "trustqa-gold-1.1"
    return [
        {"schema_version": v, "question_id": "S01", "question": "Why did research spending rise in 2025?",
         "category": "digital_factual", "answer_type": "answerable",
         "gold_answer": "the institute expanded its laboratory network across three regions",
         "evidence": [ev("digital.pdf", 1, relevance=2, quote="expanded its laboratory network"),
                      ev("digital.pdf", 2, "supporting")],
         "expected_claims": [{"claim_id": "C1", "text": "Research spending rose because the institute expanded its "
                              "laboratory network across three regions.", "label": "SUPPORTED",
                              "evidence": [{"filename": "digital.pdf", "page": 1}]}],
         "annotator": a},
        {"schema_version": v, "question_id": "S02", "question": "How many stations did the field survey record?",
         "category": "scanned", "answer_type": "answerable", "gold_answer": "forty two",
         "numeric_answer": {"expected_result": 42}, "evidence": [ev("survey_scan.pdf", 1)],
         "expected_claims": [{"claim_id": "C1", "text": "The field survey recorded forty two stations.",
                              "label": "SUPPORTED"}],
         "tags": ["scanned_ocr"], "annotator": a},
        {"schema_version": v, "question_id": "S03", "question": "What was the revenue of the North region?",
         "category": "table_numerical", "answer_type": "answerable", "gold_answer": "1,234.5 USD m",
         "numeric_answer": {"expected_result": 1234.5, "unit": "USD m", "raw_text": "1,234.5", "formula": "north",
                            "operands": [{"name": "north", "value": 1234.5, "unit": "USD m", "raw_text": "1,234.5",
                                          "filename": "table_heavy.pdf", "page": 1, "table_index": 0, "row": 1,
                                          "col": 1}]},
         "evidence": [ev("table_heavy.pdf", 1, bbox=[72, 100, 522, 220], table_index=0,
                         cells=[{"row": 1, "col": 1, "text": "1,234.5", "row_label": "North",
                                 "col_label": "Revenue (USD m)"}])],
         "expected_claims": [{"claim_id": "C1", "text": "The revenue of the North region was 1,234.5 USD m.",
                              "label": "SUPPORTED"}],
         "tags": ["table_heavy"], "annotator": a},
        {"schema_version": v, "question_id": "S04",
         "question": "How much did revenue rise in 2025, and how many laboratories opened?",
         "category": "multi_document", "answer_type": "answerable", "gold_answer": "12 percent; three laboratories",
         "evidence": [ev("finance_2025.pdf", 1), ev("research_2025.pdf", 1)],
         "expected_claims": [{"claim_id": "C1", "text": "Revenue rose 12 percent in 2025.", "label": "SUPPORTED"},
                             {"claim_id": "C2", "text": "Three new laboratories opened in 2025.",
                              "label": "SUPPORTED"}],
         "tags": ["multi_document"], "annotator": a},
        {"schema_version": v, "question_id": "S05", "question": "What was the institute's net profit in 2025?",
         "category": "insufficient_evidence", "answer_type": "unanswerable", "evidence": [], "annotator": a},
        {"schema_version": v, "question_id": "S06", "question": "What was the revenue in 2025?",
         "category": "conflicting", "answer_type": "contradictory",
         "evidence": [ev("finance_2025.pdf", 1, "supporting"), ev("press_release_2025.pdf", 1, "conflict")],
         "expected_claims": [{"claim_id": "C1", "text": "Revenue in 2025 was 4.2 billion euros.",
                              "label": "INSUFFICIENT_EVIDENCE"}],
         "conflict": {"sources": [{"filename": "finance_2025.pdf", "page": 1, "value": "4.2 billion euros",
                                   "period": "2025", "unit": "EUR bn"},
                                  {"filename": "press_release_2025.pdf", "page": 1, "value": "3.9 billion euros",
                                   "period": "2025", "unit": "EUR bn"}],
                      "interpretation": "unresolved",
                      "explanation": "same year, unit and definition; nothing in the documents decides"},
         "tags": ["conflicting_evidence"], "annotator": a},
    ]


def with_canaries(records: list[dict]) -> list[dict]:
    """Add strings that exist ONLY in the gold file (alias, notes, tag), to prove they never leak."""
    for r in records:
        r["notes"] = f"GOLDNOTE-CANARY-{r['question_id']}"
        if r.get("answer_type", "answerable" if r.get("answerable") else "unanswerable") == "answerable":
            r["answer_aliases"] = [f"GOLDALIAS-CANARY-{r['question_id']}"]
    return records


def write_gold(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def synthetic_dataset(base: Path) -> DatasetManifest:
    docs = base / "documents"
    synthetic_documents(docs)
    gold = write_gold(base / "gold" / "questions.jsonl", with_canaries(synthetic_gold()))
    return DatasetManifest(documents_dir=docs, gold=gold, conflicting_documents=["press_release_2025.pdf"],
                           synthetic=True)


# --------------------------------------------------------------------------- fake LLM
ROUTES = {
    "Why did research spending rise": [("Research spending rose because the institute expanded its laboratory "
                                        "network across three regions.", "laboratory network", False)],
    "How many stations": [("The field survey recorded forty two stations.", "stations", True)],
    "revenue of the North region": [("The revenue of the North region was 1,234.5 USD m.", "1,234.5", True)],
    "how many laboratories opened": [("Revenue rose 12 percent in 2025.", "Revenue rose", True),
                                     ("Three new laboratories opened in 2025.", "laboratories opened", True)],
    "What was the revenue in 2025": [("Revenue in 2025 was 4.2 billion euros.", "4.2 billion", True)],
}
NLI_RULES = {("laboratory network", "laboratory network"): E, ("forty two stations", "forty two stations"): E,
             ("Revenue rose 12 percent", "Revenue rose 12 percent"): E,
             ("laboratories opened", "laboratories opened"): E, ("4.2 billion", "4.2 billion"): E,
             ("3.9 billion", "4.2 billion"): C}
_BLOCK = re.compile(r'<evidence id="(E\d+)"[^>]*>\n(.*?)\n</evidence>', re.S)


class RoutedLLM:
    def __init__(self, fail_once_on: Optional[str] = None) -> None:
        self.requests: list[LLMRequest] = []
        self.fail_once_on = fail_once_on
        self.unloads = 0

    def _resp(self, request: LLMRequest, content: str) -> LLMResponse:
        return LLMResponse(purpose=request.purpose, content=content, model_id=MODEL, model_digest=DIGEST,
                           server_version=OLLAMA_VERSION, options={"temperature": 0.0, "seed": 42},
                           prompt_tokens=700, prompt_cached_tokens=0, output_tokens=90, done_reason="stop",
                           durations_s={"total": 0.01}, latency_s=0.01, cache_hit=False,
                           cache_key=f"{len(self.requests):064x}", attempts=1,
                           estimated_prompt_tokens=request.estimated_prompt_tokens(), warnings=[],
                           raw={"message": {"content": content}})

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self.fail_once_on and self.fail_once_on in request.user:
            self.fail_once_on = None
            raise RuntimeError("simulated crash in the LLM call")
        route = next((v for k, v in ROUTES.items() if k in request.user), None)
        if request.purpose == "baseline_answer":
            ans = " ".join(t for t, _, _ in route) if route else "INSUFFICIENT_EVIDENCE"
            return self._resp(request, json.dumps({"answer": ans}))
        blocks = _BLOCK.findall(request.user)
        if not route:
            return self._resp(request, json.dumps({"answer": "", "claims": [], "conflicts": [],
                                                   "uncertainty_notes": ["not in the evidence"],
                                                   "status": "insufficient_evidence"}))
        claims = []
        for text, key, num in route:
            alias = next((a for a, body in blocks if key in body), blocks[0][0] if blocks else "E1")
            claims.append({"text": text, "evidence_ids": [alias], "is_numerical": num})
        return self._resp(request, json.dumps({"answer": " ".join(t for t, _, _ in route), "claims": claims,
                                               "conflicts": [], "uncertainty_notes": [], "status": "answered"}))

    def unload(self) -> bool:
        self.unloads += 1
        return True


class PyMuPDFOnly:
    """Real IngestionPipeline, but always the PyMuPDF baseline parser (tests never download Docling models)."""

    def __init__(self, cfg) -> None:
        from trustqa.ingestion.pipeline import IngestionPipeline

        self.p = IngestionPipeline(cfg)

    def process_pdf(self, path, force=False, parser=None):
        return self.p.process_pdf(path, force=force, parser="pymupdf")


def eval_overrides(base: Path) -> dict:
    tok = str(local_tokenizer(base / "tok"))
    return {"chunking": {"allow_tokenizer_download": False, "tokenizer_id": tok, "child_budget_tokenizers": []},
            "models": {"allow_download": False, "embedding": {"model_id": tok}, "reranker": {"model_id": tok},
                       "nli": {"model_id": tok}},
            "paths": {"llm_cache_dir": str(base / "llm_cache"), "eval_dir": str(base / "eval")}}


def eval_models(llm: Optional[RoutedLLM] = None) -> tuple[Models, RoutedLLM, FakeNLI]:
    llm = llm or RoutedLLM()
    nli = FakeNLI(contains_rule(NLI_RULES))
    return Models(embedder=FakeEmbedder(), reranker=FakeReranker(), nli=nli, llm_client_factory=lambda cfg: llm,
                  pipeline_factory=PyMuPDFOnly), llm, nli
