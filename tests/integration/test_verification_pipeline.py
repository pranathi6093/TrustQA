"""ask_trustqa end to end on real files: retrieval (real index, fake retrieval models) -> generation
(real client code, mocked Ollama HTTP API) -> verification (mocked NLI, REAL stored page records
as citation ground truth). No network, no model download, no key."""

from __future__ import annotations

import json

import pytest

from generation_builders import OllamaMock, answer_json, chat_body, mock_client
from retrieval_builders import FakeEmbedder, FakeReranker, local_tokenizer, retrieval_config, write_corpus, \
    write_extraction
from verification_builders import E, C, FakeNLI, contains_rule
from trustqa.retrieval.lifecycle import IndexManager
from trustqa.retrieval.retriever import Retriever
from trustqa.schemas.schema import AnswerStatus, ClaimStatus, FinalAnswer
from trustqa.verification import ask_trustqa_report, verify_answer

pytestmark = pytest.mark.integration
CLAIM = "Revenue rose 12 percent in 2025 to 4.2 billion euros."


@pytest.fixture
def env(tmp_path):
    tok = local_tokenizer(tmp_path / "tok")
    cfg = retrieval_config(tmp_path / "data", tok)
    cfg.paths.llm_cache_dir = tmp_path / "llm_cache"
    mgr = IndexManager(cfg, embedder=FakeEmbedder(), reranker=FakeReranker())
    write_corpus(cfg)
    mgr.refresh()
    return cfg, Retriever(cfg, manager=mgr), mgr


def _alias(retriever, question, needle):
    ev = retriever.retrieve(question)
    return next(f"E{i}" for i, e in enumerate(ev, 1) if needle in e.content.text_representation)


def test_ask_trustqa_verified_with_stored_ground_truth(env):
    cfg, retriever, _ = env
    q = "How much did revenue rise in 2025?"
    alias = _alias(retriever, q, "Revenue rose 12 percent")
    llm = OllamaMock([chat_body(answer_json(CLAIM, claims=((CLAIM, [alias], True),)))])
    nli = FakeNLI(contains_rule({("Revenue rose 12 percent", "Revenue rose 12 percent"): E}))
    rep = ask_trustqa_report(q, cfg, retriever=retriever, client=mock_client(cfg, llm), nli=nli)
    fa = rep.final_answer
    assert fa.overall_status is AnswerStatus.VERIFIED and not fa.abstained
    v = fa.verifications[0]
    assert v.status is ClaimStatus.SUPPORTED
    assert {ch.matches for ch in v.numerical_checks} == {True}           # "12 percent" and "4.2 billion euros"
    cit = fa.citations[0].validation
    assert cit.is_valid and cit.document_exists and cit.page_exists       # read from extracted_dir/<doc>/*.jsonl
    assert fa.index_build_id == retriever.manager.current_build_id()
    assert {"retrieval", "generation_total", "verify_nli", "verification_total"} <= set(fa.stage_timings_s)
    assert fa.confidence is None and rep.score_method == "uncalibrated-heuristic-v1"
    assert len(llm.path_calls("/api/chat")) == 1                        # the only LLM call: generation
    FinalAnswer.model_validate_json(fa.model_dump_json())


def test_contradicting_document_in_the_corpus(env):
    cfg, retriever, mgr = env
    write_extraction(cfg, "press", [["Revenue rose 9 percent in 2025 to 3.9 billion euros, the press office said."]],
                     heading="Press release")
    mgr.refresh()
    q = "How much did revenue rise in 2025?"
    alias = _alias(retriever, q, "Revenue rose 12 percent")
    llm = OllamaMock([chat_body(answer_json(CLAIM, claims=((CLAIM, [alias], True),)))])
    nli = FakeNLI(contains_rule({("Revenue rose 12 percent", "Revenue rose 12 percent"): E,
                                 ("Revenue rose 9 percent", "Revenue rose 12 percent"): C}))
    fa = ask_trustqa_report(q, cfg, retriever=retriever, client=mock_client(cfg, llm), nli=nli).final_answer
    assert fa.verifications[0].status is ClaimStatus.INSUFFICIENT_EVIDENCE
    assert any(not c.is_resolved for c in fa.conflicts)
    assert fa.overall_status is AnswerStatus.INSUFFICIENT_EVIDENCE and fa.abstained


def test_evidence_from_an_old_build_is_stale_at_verification(env):
    cfg, retriever, mgr = env
    q = "How much did revenue rise in 2025?"
    from trustqa.generation.answer_generator import generate_answer

    alias = _alias(retriever, q, "Revenue rose 12 percent")
    evidence = retriever.retrieve(q, "Q_stale")
    gen = generate_answer(q, evidence, cfg, client=mock_client(cfg, OllamaMock([chat_body(
        answer_json(CLAIM, claims=((CLAIM, [alias], True),)))])), retriever=retriever)
    write_extraction(cfg, "late", [["A later document."]], heading="Late")
    mgr.refresh()                                                          # new index build
    nli = FakeNLI(contains_rule({("Revenue rose 12 percent", "Revenue rose 12 percent"): E}))
    fa = verify_answer(gen, evidence, cfg, retriever=retriever, nli=nli)
    assert all(c.validation.is_stale for c in fa.citations)
    assert fa.overall_status is not AnswerStatus.VERIFIED
    assert "STALE_EVIDENCE" in [w.code for w in fa.warnings]
    assert json.loads(fa.model_dump_json())["record_type"] == "final_answer"
