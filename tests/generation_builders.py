"""Phase 5 test helpers: scripted fake LLM client, evidence builders, Ollama mock transport.

No network and no key: every LLM call in unit tests goes to ``FakeLLM`` or to an
``httpx.MockTransport`` that imitates the Ollama 0.40.14 endpoints."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional, Union

import httpx

from factories import DOC_ID, INDEX_ID, QUERY_ID, document_meta, table_data
from trustqa.config import TrustQAConfig, load_config
from trustqa.generation.llm_client import LLMRequest, LLMResponse, OllamaClient, ResponseCache
from trustqa.ids import make_chunk_id, make_evidence_id
from trustqa.ingestion.warnings import make_warning
from trustqa.schemas.schema import (
    Content,
    ContentType,
    DocumentMeta,
    EvidenceRecord,
    ExtractionMethod,
    Provenance,
    Relationships,
    RetrievalScores,
    Severity,
    TableData,
)

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DIGEST = "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0"
OLLAMA_VERSION = "0.40.14"


def gen_config(tmp: Optional[Path] = None, **generation: Any) -> TrustQAConfig:
    overrides: dict[str, Any] = {"generation": generation}
    if tmp is not None:
        overrides["paths"] = {k: str(tmp / k) for k in ("uploads_dir", "extracted_dir", "indexes_dir", "logs_dir",
                                                        "eval_dir", "llm_cache_dir")}
    else:
        overrides["paths"] = {"llm_cache_dir": None}
    return load_config(env={}, overrides=overrides)


# --------------------------------------------------------------------------- evidence
def make_evidence(text: str, n: int = 0, *, rank: Optional[int] = None, query_id: str = QUERY_ID,
                  build: str = INDEX_ID, table: bool = False, warnings: tuple[str, ...] = (),
                  ocr_confidence: Optional[float] = None, page: int = 1, severity: Severity = Severity.WARNING, section: tuple[str, ...] = ("Results",),
                  filename: str = "annual_report_2025.pdf", parent_chunk_id: Optional[str] = None) -> EvidenceRecord:
    chunk_id = make_chunk_id(DOC_ID, page, n)
    method = ExtractionMethod.TESSERACT_OCR if ocr_confidence is not None else ExtractionMethod.DOCLING
    prov = Provenance(page_num=page, bbox=(72, 100, 540, 300), extraction_method=method, ocr_confidence=ocr_confidence,
                      extraction_warnings=[make_warning(c, f"{c} on this item", severity, page_num=page)
                                           for c in warnings])
    if table:
        content = Content(type=ContentType.TABLE, text_representation=text,
                          structured_data=TableData.model_validate(table_data()))
    else:
        content = Content(type=ContentType.PARAGRAPH, text_representation=text)
    return EvidenceRecord(
        evidence_id=make_evidence_id(query_id, chunk_id), query_id=query_id, chunk_id=chunk_id,
        document=DocumentMeta.model_validate({**document_meta(), "filename": filename}), provenance=[prov],
        content=content, relationships=Relationships(section_path=list(section), parent_chunk_id=parent_chunk_id),
        scores=RetrievalScores(bm25_rank=n + 1, bm25_score=1.0, final_rank=rank or n + 1), index_build_id=build)


TABLE_TEXT = ("| | | |\n|---|---|---|\n| Region | Revenue (USD m) | Staff |\n| North | 1,234.5 | 120 |\n"
              "| South | (65) | 1O5 |\n| East | 12% | |")
SURVEY_TEXT = "Scanned appendix: the field survey recorded forty two stations in total."


def table_evidence(**kw) -> EvidenceRecord:
    return make_evidence(TABLE_TEXT, 0, table=True, warnings=("NO_TABLE_HEADER", "MISSING_UNIT"), **kw)


def survey_evidence(**kw) -> EvidenceRecord:
    return make_evidence(SURVEY_TEXT, 1, ocr_confidence=0.62, **kw)


# --------------------------------------------------------------------------- model outputs
def answer_json(answer: str = "", claims: tuple = (), conflicts: tuple = (), notes: tuple = (),
                status: str = "answered") -> str:
    return json.dumps({"answer": answer,
                       "claims": [{"text": t, "evidence_ids": list(ids), "is_numerical": num}
                                  for t, ids, num in claims],
                       "conflicts": [{"attribute": a, "values": list(v), "evidence_ids": list(ids)}
                                     for a, v, ids in conflicts],
                       "uncertainty_notes": list(notes), "status": status})


class FakeLLM:
    """Scripted LLMClient: returns the given contents in order and records every request."""

    def __init__(self, *contents: Union[str, dict], done_reason: str = "stop", warnings=()) -> None:
        self.contents = [c if isinstance(c, str) else json.dumps(c) for c in contents]
        self.done_reason = done_reason
        self.extra_warnings = list(warnings)
        self.requests: list[LLMRequest] = []
        self.unloads = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self.contents:
            raise AssertionError("FakeLLM: no scripted response left")
        content = self.contents.pop(0)
        from trustqa.generation.llm_client import OUTPUT_TRUNCATED
        warnings = list(self.extra_warnings)
        if self.done_reason == "length":
            warnings.append(make_warning(OUTPUT_TRUNCATED, "truncated", Severity.ERROR))
        return LLMResponse(purpose=request.purpose, content=content, model_id=MODEL, model_digest=DIGEST,
                           server_version=OLLAMA_VERSION, options={"temperature": 0.0, "seed": 42},
                           prompt_tokens=800, prompt_cached_tokens=0, output_tokens=120,
                           done_reason=self.done_reason, durations_s={"total": 1.0}, latency_s=1.0,
                           cache_hit=False, cache_key=f"{len(self.requests):064x}", attempts=1,
                           estimated_prompt_tokens=request.estimated_prompt_tokens(), warnings=warnings,
                           raw={"message": {"content": content}})

    def unload(self) -> bool:
        self.unloads += 1
        return True


# --------------------------------------------------------------------------- Ollama HTTP mock
def chat_body(content: str, *, prompt_tokens: int = 782, cached: int = 0, output_tokens: int = 168,
              done_reason: str = "stop") -> dict:
    return {"model": MODEL, "created_at": "2026-11-04T10:00:00Z",
            "message": {"role": "assistant", "content": content}, "done": True, "done_reason": done_reason,
            "total_duration": 48_560_000_000, "load_duration": 12_530_000_000,
            "prompt_eval_count": prompt_tokens, "prompt_eval_cached_count": cached,
            "prompt_eval_duration": 15_100_000_000, "eval_count": output_tokens, "eval_duration": 18_840_000_000}


class OllamaMock:
    """Imitates /api/version, /api/tags, /api/ps, /api/chat and /api/generate.

    ``chat`` is a list of responses (dict body, int status, or Exception) consumed in order;
    the last one repeats."""

    def __init__(self, chat: Optional[list] = None, *, models: Optional[list[dict]] = None, loaded=(),
                 down: bool = False) -> None:
        self.chat = chat if chat is not None else [chat_body(answer_json("ok", status="answered"))]
        self.models = models if models is not None else [{"name": MODEL, "model": MODEL, "digest": DIGEST,
                                                          "size": 2_497_293_803, "details": {}}]
        self.loaded = list(loaded)
        self.down = down
        self.calls: list[httpx.Request] = []

    def path_calls(self, path: str) -> list[httpx.Request]:
        return [r for r in self.calls if r.url.path == path]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": OLLAMA_VERSION})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": self.models})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": m, "size": 3_889_000_000} for m in self.loaded]})
        if path == "/api/generate":
            return httpx.Response(200, json={"model": MODEL, "done": True, "done_reason": "unload"})
        if path == "/api/chat":
            item = self.chat[0] if len(self.chat) == 1 else self.chat.pop(0)
            if isinstance(item, Exception):
                raise item
            if isinstance(item, tuple):
                status, headers = item
                return httpx.Response(status, text="busy", headers=headers)
            if isinstance(item, int):
                return httpx.Response(item, text=f"error {item}")
            if isinstance(item, str):
                return httpx.Response(200, text=item)
            return httpx.Response(200, json=item)
        return httpx.Response(404, text="not found")


def mock_client(cfg: TrustQAConfig, mock: OllamaMock, *, sleeps: Optional[list] = None,
                ram: Callable[[], Optional[int]] = lambda: None, env=None, cache: Optional[ResponseCache] = None
                ) -> OllamaClient:
    http = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(mock))
    record = sleeps if sleeps is not None else []
    return OllamaClient(cfg, http=http, cache=cache, sleep=record.append, ram_probe=ram, env=env or {})
