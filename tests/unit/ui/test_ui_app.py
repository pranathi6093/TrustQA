"""Streamlit UI with the official testing API (streamlit.testing.v1.AppTest) against a mocked API.

The mocked API serves genuine Phase 6 VerificationReport JSON (tests/ui_builders.py)."""

from __future__ import annotations

import subprocess
import sys

from streamlit.testing.v1 import AppTest

from ui_builders import DETAIL, DOC_ID, DOCUMENTS, HEALTH, SURVEY, MockAPI, _job, ask_result, mock_api_client
from trustqa.api.display import REGION_UNAVAILABLE, TRACE_NOTE
from trustqa.api.models import AskResult, DocumentDetail, DocumentList, HealthResponse, JobStatus

TIMEOUT = 30


def _app(client):
    from trustqa.ui.app import main

    main(client=client)


def _start(api: MockAPI) -> AppTest:
    at = AppTest.from_function(_app, kwargs={"client": mock_api_client(api)}, default_timeout=TIMEOUT)
    return at.run()


def _advanced(at: AppTest) -> AppTest:
    """Turn on the advanced Library and Evidence tabs (System status in the sidebar)."""
    at.toggle(key="tq_show_explorer").set_value(True).run()
    assert not at.exception, at.exception
    return at


def _text(at: AppTest) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "code", "metric", "title",
                 "subheader", "header"):
        for el in getattr(at, kind):
            parts.append(str(getattr(el, "value", "")) + " " + str(getattr(el, "label", "")))
    for ex in at.expander:
        parts.append(ex.label)
    for b in at.button:
        parts.append(b.label)
    return "\n".join(parts)


def _frames(at: AppTest) -> list:
    return [df.value for df in at.dataframe]


def _sources(at: AppTest) -> AppTest:
    """Click "Check sources" under a plain answer: the side panel opens on the first source, with every source
    and the full check."""
    at.button(key="tq_check_sources").click().run()
    assert not at.exception, at.exception
    return at


def _ask(api: MockAPI) -> AppTest:
    at = _start(api)
    at.chat_input(key="tq_question").set_value("What do the reports say?").run()   # submit -> job queued
    at.run()                                           # poll 1: running
    at.run()                                           # poll 2: done -> answer rendered
    assert not at.exception, at.exception
    return at


def test_mocked_api_fixtures_match_the_real_response_models():
    """The mocked API must not drift from the API's schema (field names, types)."""
    HealthResponse.model_validate(HEALTH)
    DocumentList.model_validate(DOCUMENTS)
    DocumentDetail.model_validate(DETAIL)
    AskResult.model_validate(ask_result())
    JobStatus.model_validate(_job("JOB_" + "3" * 32, "ask", "running", "generation"))
    JobStatus.model_validate(_job("JOB_" + "3" * 32, "ask", "done", "verification", result=ask_result()))


def test_health_sidebar_and_document_manager():
    at = _advanced(_start(MockAPI()))
    assert not at.exception, at.exception
    side = "\n".join(str(m.value) for m in at.sidebar.markdown)
    assert "degraded" in side and "Index: current" in side and "nli: weights NOT cached" in side
    assert "RAM available: 3.1 GB (LLM needs 3.89 GB)" in side
    text = _text(at)
    assert "Library" in text and "System status" in text and "Index and diagnostics" in text
    docs = _frames(at)[0]
    assert list(docs["file"]) == ["table_heavy.pdf"] and list(docs["index"]) == ["indexed"]
    sdoc = at.button(key=f"tq_sdoc_{DOC_ID}")                       # the sidebar library lists the document
    assert sdoc.label == "table heavy"
    # extraction warnings and OCR-quality warnings of the selected document
    assert any("LOW_OCR_CONFIDENCE (page 1" in w.value for w in at.warning)
    pages = next(df for df in _frames(at) if "raw OCR score" in df.columns and "rotation" in df.columns)
    assert "0.620 (uncalibrated)" in str(pages["raw OCR score"].tolist())


def test_multiple_pdf_upload_and_processing_status():
    api = MockAPI()
    at = _advanced(_start(api))
    up = at.file_uploader(key="tq_uploader")
    assert up.accept_multiple_files and up.allowed_type == [".pdf"]
    up.set_value([("a.pdf", b"%PDF-1.7 a", "application/pdf"), ("b.pdf", b"%PDF-1.7 b", "application/pdf")])
    at.run()
    at.button(key="tq_upload_btn").click().run()
    assert not at.exception, at.exception
    body = api.requests("POST", "/documents/upload")[0].content
    assert b'filename="a.pdf"' in body and b'filename="b.pdf"' in body           # both files in ONE request
    assert len(api.requests("POST", "/documents/process")) == 1
    running = [i.value for i in at.info if "Processing job running" in i.value]   # first poll: running + stage
    assert running and "stage **processing**" in running[0]
    at.run()                                                                      # second poll: done
    assert not at.exception, at.exception
    assert "Last processing job" in _text(at)
    ingest = next(df for df in _frames(at) if "outcome" in df.columns)
    assert list(ingest["outcome"]) == ["processed"]


def test_answer_status_claims_and_honest_scores():
    at = _ask(MockAPI())
    text = _text(at)
    assert "PARTIALLY_SUPPORTED" in text and "Claim-level verification" not in text      # answer first, quietly
    assert "Read " not in text and "Check sources · 3" in text
    at = _sources(at)
    text = _text(at)
    assert "Hide sources" in text and "Claim-level verification" in text
    assert "(uncalibrated score)" in text and "not probabilities" in text
    assert "Calibrated confidence: not available" in text
    assert "%" not in "\n".join(c.value for c in at.caption if "score" in c.value)   # never a percentage
    # semantic vs quality-adjusted status shown with the action and reason
    differ = [w.value for w in at.warning if "Semantic status (NLI + numbers only)" in w.value]
    assert differ and "SUPPORTED" in differ[0] and "INSUFFICIENT_EVIDENCE" in differ[0] and "abstention" in differ[0]
    assert any("Quality action(s): score_reduction, qualification" in i.value for i in at.info)
    # conflict with both sources
    assert any("Unresolved conflict" in e.value for e in at.warning)
    conflict = next(df for df in _frames(at) if "value (verbatim)" in df.columns)
    assert len(conflict) == 2 and {"report_a.pdf", "press.pdf"} == set(conflict["document"])
    # OCR quality of the evidence: the low-OCR survey sentence
    ocr = next(df for df in _frames(at) if "raw OCR score" in df.columns and "method" in df.columns)
    assert "0.550 (uncalibrated)" in list(ocr["raw OCR score"])
    assert "Generator uncertainty notes" in text


def test_citation_navigation_and_source_viewer_with_and_without_bbox():
    api = MockAPI()
    at = _ask(api)
    assert not [b for b in at.button if b.key and b.key.startswith("tq_cit_")]      # sources wait behind one link
    n = len(api.calls)
    at = _sources(at)
    assert [r for r in api.calls[n:] if r.url.path.endswith("/image")]             # one click opens the page
    cit_buttons = [b for b in at.button if b.key and b.key.startswith("tq_cit_")]
    assert len(cit_buttons) == 3
    table_btn = next(b for b in cit_buttons if "table_heavy.pdf" in b.label)
    n = len(api.calls)
    table_btn.click().run()
    assert not at.exception, at.exception
    img = [r for r in api.calls[n:] if r.url.path.endswith("/image")][0]       # the source panel's page
    assert img.url.params.get_list("bbox") == ["72.00,100.00,540.00,300.00"]    # the recorded box only
    if img.url.params.get("quote"):                                                 # the supporting row/sentence
        assert any("Highlighted in yellow" in c.value for c in at.caption)
    else:
        assert any("Highlighted: the region(s) recorded" in c.value for c in at.caption)
    assert at.image                                                                 # page image shown
    assert any("Citation validation" in m.value for m in at.markdown)

    survey_btn = next(b for b in at.button if b.key and b.key.startswith("tq_cit_") and "survey.pdf" in b.label)
    n = len(api.calls)
    survey_btn.click().run()
    img = [r for r in api.calls[n:] if r.url.path.endswith("/image")][0]
    assert img.url.params.get_list("bbox") == []                                    # no box guessed
    assert any(REGION_UNAVAILABLE in w.value for w in at.warning)
    assert any(SURVEY in c.value for c in at.code)                                 # the extracted passage


def test_evidence_explorer_shows_evidence_nli_numbers_citations_and_trace():
    at = _ask(MockAPI())
    assert "Evidence" not in [t.label for t in at.tabs]                       # hidden from visitors by default
    at.toggle(key="tq_show_explorer").set_value(True).run()                   # System status > show it
    assert not at.exception, at.exception
    assert "Evidence" in [t.label for t in at.tabs]
    frames = _frames(at)
    ev = next(df for df in frames if "rerank rank" in df.columns)
    assert len(ev) == 4 and {"dense rank", "bm25 rank", "rrf rank", "rerank score"} <= set(ev.columns)
    nli = next(df for df in frames if "P(entailment)" in df.columns)
    assert {"P(neutral)", "P(contradiction)", "premise truncated"} <= set(nli.columns)
    ops = next(df for df in frames if "raw text" in df.columns and "row" in df.columns)
    assert "1,234.5" in list(ops["raw text"])                                       # operand from the table cell
    log = next(df for df in frames if "formula" in df.columns and "claim" in df.columns)
    assert "match" in set(log["outcome"])
    cits = next(df for df in frames if "region contains evidence" in df.columns)
    assert {"supports claim", "stale", "failure reasons"} <= set(cits.columns)
    text = _text(at)
    assert TRACE_NOTE in text and "SEMANTIC SUPPORT" in text and "QUALITY POLICY" in text
    assert "proof note:" in text
    assert "chain-of-thought" not in text.replace(TRACE_NOTE, "")                   # only the disclaimer


def test_suggestion_cards_ask_and_new_question_clears_the_chat():
    api = MockAPI()
    at = _start(api)
    at.button(key="tq_example_1").click().run()                     # a suggestion card asks right away
    at.run()
    at.run()
    assert not at.exception, at.exception
    assert len(api.requests("POST", "/ask_trustqa")) == 1
    assert "Check sources" in _text(at)
    assert any(b.key == "tq_hist_0" for b in at.sidebar.button)        # the question is listed under Recent
    at.button(key="tq_new_btn").click().run()
    assert "Trust the answer." in _text(at) and "Check sources" not in _text(at)
    at.button(key="tq_hist_0").click().run()                        # and can be shown again
    assert "Check sources" in _text(at)


def test_failed_question_shows_stage_and_error():
    at = _ask(MockAPI(ask_error={"code": "INDEX_ERROR", "message": "no index has been built", "details": {}}))
    assert any("failed at stage retrieval: [INDEX_ERROR] no index has been built" in e.value for e in at.error)


def test_ui_never_imports_model_code():
    code = ("import sys; import trustqa.ui.app, trustqa.ui.views, trustqa.ui.client; "
            "heavy = ['torch', 'transformers', 'sentence_transformers', 'faiss', 'docling', 'trustqa.retrieval.models',"
            " 'trustqa.verification', 'trustqa.ingestion.pipeline']; print([m for m in heavy if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_any_document_opens_in_full_from_the_sidebar():
    api = MockAPI()
    at = _start(api)
    at.button(key=f"tq_sdoc_{DOC_ID}").click().run()
    assert not at.exception, at.exception
    text = _text(at)
    assert "Page 1 of 1 · table_heavy.pdf" in text and "Your upload · 1 page" in text
    assert any(r.url.path == f"/documents/{DOC_ID}/pages/1/image" for r in api.calls)
    at.button(key="tq_ask_reader_close").click().run()
    assert not [b for b in at.button if b.key == "tq_ask_reader_close"]
    _advanced(at)
    assert any(b.key == "tq_lib_reader_next" for b in at.button)     # the Library tab reads papers too


def test_not_covered_answer_hides_the_claim_counts():
    res = ask_result()
    fa = res["report"]["final_answer"]
    fa.update(overall_status="INSUFFICIENT_EVIDENCE", abstained=True, claims=[], verifications=[], citations=[],
              conflicts=[], answer_text=None, abstention_reason="no evidence")
    res["report"]["claims"] = []
    at = _ask(MockAPI(ask=res))
    text = _text(at)
    assert "Not in your documents" in text and "couldn't find this in your documents" in text
    assert "Show the proof" not in text and "Claim-level verification" not in text and "0 of 0" not in text


def test_a_pdf_attached_in_the_chat_is_processed_then_the_question_is_answered():
    api = MockAPI()
    at = _start(api)
    assert "Evidence" not in [t.label for t in at.tabs] and "Library" not in [t.label for t in at.tabs]
    # what the chat box's on_submit stores for a PDF + question (AppTest cannot attach files to st.chat_input)
    at.session_state["tq_pending_files"] = {"files": [("a.pdf", b"%PDF-1.7 a")], "question": "What is in it?"}
    at.run()
    assert not at.exception, at.exception
    assert len(api.requests("POST", "/documents/upload")) == 1 and len(api.requests("POST", "/documents/process")) == 1
    text = _text(at)
    assert "Uploading a.pdf" in text and "Finding the answer" in text   # drawn before the upload, one list in order
    at.run()                                                     # the job is polled: reading
    assert "Reading your PDF" in _text(at)
    at.run()                                                     # processing done -> the question is asked
    assert len(api.requests("POST", "/ask_trustqa")) == 1
    at.run()
    at.run()
    assert not at.exception, at.exception
    text = _text(at)
    assert "a.pdf" in text and "Check sources" in text and "added a.pdf" not in text   # the answer, not a receipt


def test_a_pdf_attached_without_a_question_is_just_added():
    api = MockAPI()
    at = _start(api)
    at.session_state["tq_pending_files"] = {"files": [("a.pdf", b"%PDF-1.7 a")], "question": ""}
    at.run()
    at.run()
    at.run()
    assert not at.exception, at.exception
    assert "Added a.pdf to your PDFs" in _text(at) and not api.requests("POST", "/ask_trustqa")


def test_a_visitor_deletes_their_own_pdf_from_the_sidebar(monkeypatch):
    import copy
    import ui_builders

    docs = copy.deepcopy(ui_builders.DOCUMENTS)
    docs["documents"][0]["private"] = True
    monkeypatch.setattr(ui_builders, "DOCUMENTS", docs)
    api = MockAPI()
    at = _start(api)
    at.button(key=f"tq_del_{DOC_ID}").click().run()
    assert not at.exception, at.exception
    assert [r.url.path for r in api.requests("DELETE", "/documents/")] == [f"/documents/{DOC_ID}"]
