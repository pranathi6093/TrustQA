"""Export of one answer with its citations (Markdown and PDF), against genuine verifier output."""

from __future__ import annotations

import pymupdf
from streamlit.testing.v1 import AppTest

from ui_builders import MockAPI, ask_result, mock_api_client
from trustqa.ui import export as X
from trustqa.ui import views as V


def test_markdown_export_has_question_answer_verdict_and_quoted_sources():
    view = V.AnswerView(ask_result())
    md = X.to_markdown(view)
    assert "**Question:** What do the reports say?" in md
    assert "**Verdict:** Partially supported\n" in md and "PARTIALLY_SUPPORTED" not in md
    assert "North revenue was 1,234.5 USD m." in md
    assert "## Sources" in md and "page 1" in md
    assert "> The field survey recorded 42 stations in total." in md      # passage quoted when no span recorded
    assert "> Region | Revenue (USD m) | Staff" in md                    # the recorded quoted span
    assert X.export_name(view, "md") == "trustqa_what_do_the_reports_say.md"


def test_an_abstained_answer_is_exported_as_an_unverified_draft():
    res = ask_result()
    res["report"]["final_answer"]["abstained"] = True
    md = X.to_markdown(V.AnswerView(res))
    assert "**Unverified draft**" in md and "**Answer:**" not in md


def test_pdf_export_is_a_readable_pdf():
    doc = pymupdf.open(stream=X.to_pdf(V.AnswerView(ask_result())), filetype="pdf")
    text = "".join(p.get_text() for p in doc)
    assert "TrustQA answer" in text and "What do the reports say?" in text and "Sources" in text


def _app(client):
    from trustqa.ui.app import main

    main(client=client)


def test_the_answer_offers_markdown_and_pdf_downloads():
    at = AppTest.from_function(_app, kwargs={"client": mock_api_client(MockAPI())}, default_timeout=30).run()
    at.chat_input(key="tq_question").set_value("What do the reports say?").run()
    at.run()
    at.run()
    assert not at.exception, at.exception
    keys = {el.proto.id for el in at.get("download_button")}
    assert any("tq_export_md" in k for k in keys) and any("tq_export_pdf" in k for k in keys)


def test_upload_limit_rejections_are_explained_in_plain_words():
    from trustqa.ui.app import _friendly_reason

    text, limit = _friendly_reason("big.pdf has 140 pages; limit is 100 (raise limits.max_pages_per_pdf to process "
                                   "it; pages are never dropped silently)")
    assert limit and text.startswith("big.pdf has 140 pages, and TrustQA takes PDFs of up to 100 pages.")
    assert "limits." not in text
    text, limit = _friendly_reason("big.pdf is 61.2 MB; limit is 50 MB (raise limits.max_upload_mb to process it)")
    assert limit and "up to 50 MB" in text and "limits." not in text
    assert _friendly_reason("x.pdf is not a PDF (no %PDF- header)") == ("x.pdf is not a PDF (no %PDF- header)", False)
