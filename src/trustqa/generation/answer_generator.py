"""Grounded answer generation (Phase 5): question + retrieved evidence -> ``GeneratedAnswer``.

Flow of ``AnswerGenerator.generate(question, evidence)``:

1. Check inputs: non-empty question; evidence from one query and one index build.
2. Freshness: ``assert_current(evidence)`` (``Retriever.assert_evidence_current``) raises
   ``StaleEvidenceError`` before anything is sent to the model.
3. No evidence (or none fits the budget): no LLM call, status INSUFFICIENT_EVIDENCE.
4. Render evidence within the budget ``num_ctx - num_predict - overhead`` (prompts.py).
5. One answer call (structured JSON). Malformed, schema-invalid or truncated output raises
   ``LLMOutputError``; so does an empty ``answer`` while claims exist.
6. Claims: inline (default) or a second decomposition call; see claim_decomposer.py. The
   answer text gets the same number and unit verbatim checks as the claims.
7. Status is DERIVED IN CODE: conflicts -> CONFLICTING_EVIDENCE, else claims -> ANSWERED,
   else INSUFFICIENT_EVIDENCE. The model's status is kept as ``model_reported_status``;
   a disagreement is flagged (``status_mismatch`` + ``STATUS_MISMATCH``).
8. Extraction-quality warnings of all evidence shown to the model are recorded in
   ``evidence_quality`` whatever the model says.
9. ``GenerationMetadata`` records provider, model tag, digest, Ollama version, every
   option, prompt version, per-call usage, cache hits and the number of LLM calls.
10. The model is unloaded afterwards (``generation.unload_after_generation``, D-05), also
    when generation fails.

This is not verification: no claim is marked supported or contradicted here (Phase 6).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from enum import Enum
from typing import Annotated, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr

from trustqa.config import TrustQAConfig, load_config
from trustqa.exceptions import ConfigError, GenerationError, LLMOutputError
from trustqa.generation.claim_decomposer import ClaimDecomposer, check_answer_text, page_references
from trustqa.generation.llm_client import PROVIDER, LLMClient, LLMResponse, make_llm_client
from trustqa.generation.prompts import (
    PROMPT_VERSION,
    AnswerDraft,
    DraftConflict,
    EvidenceContext,
    answer_overhead_tokens,
    build_answer_request,
    parse_output,
    quality_warnings,
    render_evidence,
)
from trustqa.ids import make_answer_id, make_conflict_id
from trustqa.ingestion.warnings import make_warning
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import (
    AnswerId,
    ChunkRecord,
    ClaimRecord,
    ConflictRecord,
    EvidenceId,
    EvidenceRecord,
    ExtractionWarning,
    GenerationMetadata,
    IndexBuildId,
    QueryId,
    Severity,
)

log = get_logger("generation.answer_generator")

NO_EVIDENCE = "NO_EVIDENCE"
STATUS_MISMATCH = "STATUS_MISMATCH"
CONFLICT_NOT_STRUCTURED = "CONFLICT_NOT_STRUCTURED"
FRESHNESS_NOT_CHECKED = "EVIDENCE_FRESHNESS_NOT_CHECKED"
PROMPT_SAFETY_MARGIN_TOKENS = 64


class DraftStatus(str, Enum):
    """Generation-level status derived in code (not a verification result)."""

    ANSWERED = "ANSWERED"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


_COMPATIBLE = {
    DraftStatus.ANSWERED: {"answered", "partially_answered"},
    DraftStatus.CONFLICTING_EVIDENCE: {"conflicting_evidence"},
    DraftStatus.INSUFFICIENT_EVIDENCE: {"insufficient_evidence"},
}


class GeneratedAnswer(BaseModel):
    """Phase 5 output: draft answer + structured claim records, ready for Phase 6."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    answer_id: AnswerId
    query_id: Optional[QueryId] = None
    question: Annotated[StrictStr, Field(min_length=1)]
    answer_text: StrictStr
    status: DraftStatus
    model_reported_status: Optional[StrictStr] = None
    status_mismatch: StrictBool = False
    claims: list[ClaimRecord] = Field(default_factory=list)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    uncertainty_notes: list[StrictStr] = Field(default_factory=list)
    evidence_ids: list[EvidenceId] = Field(default_factory=list, description="evidence shown to the model")
    evidence_aliases: dict[StrictStr, EvidenceId] = Field(default_factory=dict)
    omitted_evidence_ids: list[EvidenceId] = Field(default_factory=list)
    evidence_quality: dict[EvidenceId, list[ExtractionWarning]] = Field(default_factory=dict)
    warnings: list[ExtractionWarning] = Field(default_factory=list)
    index_build_id: Optional[IndexBuildId] = None
    generation: GenerationMetadata
    timings_s: dict[StrictStr, float] = Field(default_factory=dict)

    @property
    def llm_calls(self) -> int:
        return int(self.generation.extra_params.get("llm_calls", 0))


def derive_status(claims: Sequence[ClaimRecord], conflicts: Sequence[DraftConflict]) -> DraftStatus:
    if conflicts:
        return DraftStatus.CONFLICTING_EVIDENCE
    if claims:
        return DraftStatus.ANSWERED
    return DraftStatus.INSUFFICIENT_EVIDENCE


def _warn(code: str, message: str, severity: Severity = Severity.WARNING, **details) -> ExtractionWarning:
    return make_warning(code, message, severity, component="generation", **details)


class AnswerGenerator:
    def __init__(self, config: Optional[TrustQAConfig] = None, client: Optional[LLMClient] = None, *,
                 assert_current: Optional[Callable[[Iterable[EvidenceRecord]], None]] = None,
                 parent_lookup: Optional[Callable[[str], Optional[ChunkRecord]]] = None) -> None:
        self.cfg = config or load_config()
        self.gen = self.cfg.generation
        if self.gen.prompt_version != PROMPT_VERSION:
            raise ConfigError(f"generation.prompt_version is {self.gen.prompt_version!r} but the prompts module is "
                              f"{PROMPT_VERSION!r}; cached responses would be keyed under the wrong prompt version")
        self.client: LLMClient = client or make_llm_client(self.cfg)
        self.assert_current = assert_current
        self.parent_lookup = parent_lookup
        self.decomposer = ClaimDecomposer(self.gen.claim_decomposition, self.client)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _check_inputs(question: str, evidence: Sequence[EvidenceRecord], query_id: Optional[str]
                      ) -> tuple[Optional[str], Optional[str]]:
        if not isinstance(question, str) or not question.strip():
            raise GenerationError("question must be a non-empty string")
        qids = {e.query_id for e in evidence}
        builds = {e.index_build_id for e in evidence}
        if len(qids) > 1:
            raise GenerationError("evidence comes from more than one query", details={"query_ids": sorted(qids)})
        if len(builds) > 1:
            raise GenerationError("evidence comes from more than one index build",
                                  details={"index_build_ids": sorted(builds)})
        if query_id is not None and qids and qids != {query_id}:
            raise GenerationError(f"evidence belongs to {next(iter(qids))}, not {query_id}")
        if len({e.evidence_id for e in evidence}) != len(evidence):
            raise GenerationError("duplicate evidence_id in evidence")
        return (query_id or (next(iter(qids)) if qids else None)), (next(iter(builds)) if builds else None)

    def _metadata(self, responses: Sequence[LLMResponse]) -> GenerationMetadata:
        g = self.gen
        versions = {r.server_version for r in responses if r.server_version}
        digests = {r.model_digest for r in responses if r.model_digest}
        extra = {
            "seed": g.seed, "num_ctx": g.num_ctx, "num_predict": g.max_output_tokens, "keep_alive": g.keep_alive,
            "unload_after_generation": g.unload_after_generation, "configured_model_digest": g.model_digest,
            "model_digest": next(iter(digests)) if len(digests) == 1 else sorted(digests) or None,
            "ollama_version": next(iter(versions)) if len(versions) == 1 else sorted(versions) or None,
            "claim_decomposition": g.claim_decomposition, "include_parent_context": g.include_parent_context,
            "llm_calls": len(responses), "cache_hits": sum(r.cache_hit for r in responses),
            "calls": [r.usage() for r in responses],
        }
        tokens_in = [r.prompt_tokens for r in responses if r.prompt_tokens is not None]
        tokens_out = [r.output_tokens for r in responses if r.output_tokens is not None]
        version = extra["ollama_version"]
        return GenerationMetadata(
            provider=g.provider or PROVIDER, model_id=g.model_id or "", prompt_version=g.prompt_version,
            temperature=float(g.temperature), max_output_tokens=g.max_output_tokens,
            api_version=(f"ollama {version}" if (g.provider or PROVIDER) == PROVIDER else version)
            if isinstance(version, str) else None, extra_params=extra,
            input_tokens=sum(tokens_in) if tokens_in else None, output_tokens=sum(tokens_out) if tokens_out else None)

    def _conflicts(self, drafts: Sequence[DraftConflict], answer_id: str, ctx: EvidenceContext
                   ) -> tuple[list[ConflictRecord], list[str], list[ExtractionWarning]]:
        records: list[ConflictRecord] = []
        notes: list[str] = []
        warnings: list[ExtractionWarning] = []
        for d in drafts:
            ids: list[str] = []
            for raw in d.evidence_ids:
                eid = ctx.resolve(raw)
                if eid and eid not in ids:
                    ids.append(eid)
            values = [v.strip() for v in d.values if v.strip()]
            if len(ids) >= 2 and len(values) >= 2:
                records.append(ConflictRecord(conflict_id=make_conflict_id(answer_id, len(records)),
                                              evidence_ids=ids, attribute=d.attribute.strip() or "unspecified",
                                              values=values))
            else:
                note = f"Reported conflict ({d.attribute}): {', '.join(values) or 'no values'}"
                notes.append(note)
                warnings.append(_warn(CONFLICT_NOT_STRUCTURED, "the model reported a conflict without two valid "
                                      "evidence IDs and two values; kept as an uncertainty note",
                                      attribute=d.attribute, cited=list(d.evidence_ids), values=values))
        return records, notes, warnings

    # ------------------------------------------------------------------ main entry
    def generate(self, question: str, evidence: Sequence[EvidenceRecord], query_id: Optional[str] = None,
                 answer_id: Optional[str] = None) -> GeneratedAnswer:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        evidence = list(evidence)
        qid, build_id = self._check_inputs(question, evidence, query_id)
        aid = answer_id or make_answer_id()
        warnings: list[ExtractionWarning] = []

        if evidence:
            if self.assert_current is not None:
                self.assert_current(evidence)        # StaleEvidenceError propagates
            else:
                warnings.append(_warn(FRESHNESS_NOT_CHECKED, "no freshness check was supplied; evidence was not "
                                      "checked against the current index build"))

        budget = (self.gen.num_ctx - self.gen.max_output_tokens - answer_overhead_tokens(question)
                  - PROMPT_SAFETY_MARGIN_TOKENS)
        ctx = render_evidence(evidence, max(budget, 0), self.parent_lookup, self.gen.include_parent_context)
        warnings.extend(ctx.warnings)
        quality = {i.evidence.evidence_id: quality_warnings(i.evidence) for i in ctx.items}
        quality = {k: v for k, v in quality.items() if v}

        def result(**kw) -> GeneratedAnswer:
            timings["generation_total"] = round(time.perf_counter() - t0, 3)
            return GeneratedAnswer(
                answer_id=aid, query_id=qid, question=question, index_build_id=build_id,
                evidence_ids=[i.evidence.evidence_id for i in ctx.items], evidence_aliases=ctx.aliases,
                omitted_evidence_ids=ctx.omitted, evidence_quality=quality, timings_s=timings, **kw)

        if not ctx.items:
            reason = "no evidence was retrieved" if not evidence else "no evidence fits the context budget"
            warnings.append(_warn(NO_EVIDENCE, f"{reason}; the model was not called"))
            return result(answer_text="", status=DraftStatus.INSUFFICIENT_EVIDENCE, warnings=warnings,
                          uncertainty_notes=[reason], generation=self._metadata([]))

        responses: list[LLMResponse] = []
        try:
            t = time.perf_counter()
            resp = self.client.complete(build_answer_request(question, ctx))
            responses.append(resp)
            timings["llm_answer"] = round(time.perf_counter() - t, 3)
            warnings.extend(resp.warnings)
            draft: AnswerDraft = parse_output(resp, AnswerDraft)  # type: ignore[assignment]
            answer_text = draft.answer.strip()
            if not answer_text and draft.claims:
                raise LLMOutputError("answer is empty while claims exist (malformed output)",
                                     details={"purpose": resp.purpose, "cache_key": resp.cache_key,
                                              "claims": len(draft.claims)})

            t = time.perf_counter()
            claims, claim_warnings, extra = self.decomposer.decompose(question, answer_text, draft.claims, aid, ctx)
            if extra:
                timings["llm_decompose"] = round(time.perf_counter() - t, 3)
            responses.extend(extra)
            for r in extra:
                warnings.extend(r.warnings)
            warnings.extend(claim_warnings)
        finally:
            if self.gen.unload_after_generation:
                self.client.unload()

        warnings.extend(check_answer_text(answer_text, question, claims, ctx))
        for ref in page_references(answer_text):
            warnings.append(_warn("PAGE_REFERENCE_IN_TEXT", f"the answer mentions {ref!r}; page numbers come only "
                                  "from evidence provenance", reference=ref))
        conflicts, conflict_notes, conflict_warnings = self._conflicts(draft.conflicts, aid, ctx)
        warnings.extend(conflict_warnings)
        status = derive_status(claims, draft.conflicts)
        mismatch = draft.status not in _COMPATIBLE[status]
        if mismatch:
            warnings.append(_warn(STATUS_MISMATCH, f"model reported {draft.status!r} but the claims and conflicts "
                                  f"give {status.value}", model_status=draft.status, derived_status=status.value))
        meta = self._metadata(responses)
        log.info("generated %s: %s, %d claims, %d LLM call(s), %d cache hit(s)", aid, status.value, len(claims),
                 len(responses), meta.extra_params["cache_hits"])
        return result(answer_text=answer_text, status=status, model_reported_status=draft.status,
                      status_mismatch=mismatch, claims=claims, conflicts=conflicts,
                      uncertainty_notes=[n.strip() for n in draft.uncertainty_notes if n.strip()] + conflict_notes,
                      warnings=warnings, generation=meta)


def generate_answer(question: str, evidence: Sequence[EvidenceRecord], config: Optional[TrustQAConfig] = None, *,
                    client: Optional[LLMClient] = None, retriever=None) -> GeneratedAnswer:
    """Spec §10: question + retrieved evidence -> grounded draft answer with claim records.

    Evidence freshness is checked against the current index build (a ``Retriever`` is created
    from ``config`` when none is given; that loads no models)."""
    cfg = config or (retriever.cfg if retriever is not None else load_config())
    if retriever is None and evidence:
        from trustqa.retrieval.retriever import Retriever

        retriever = Retriever(cfg)
    parent_lookup = None
    if retriever is not None and cfg.generation.include_parent_context:
        build = retriever.manager.load_current()
        parent_lookup = build.chunks.get
    gen = AnswerGenerator(cfg, client, assert_current=retriever.assert_evidence_current if retriever else None,
                          parent_lookup=parent_lookup)
    return gen.generate(question, evidence)
