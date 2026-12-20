"""The Streamlit UI (AppTest) driving the REAL FastAPI app (TestClient transport) with fake models:
upload a PDF -> processing job -> ask -> verified answer -> citation -> real page render with the box."""

from __future__ import annotations

import time

import pytest
from streamlit.testing.v1 import AppTest

import pdf_factory as F
from api_builders import answer_json, chat_body, make_env
from verification_builders import E
from trustqa.ui.client import TrustQAClient

pytestmark = pytest.mark.integration
CLAIM = "The audit committee reviewed the methodology."


def _app(client):
    from trustqa.ui.app import main

    main(client=client)


def _until(at: AppTest, cond, timeout_s: float = 90.0) -> AppTest:
    t0 = time.monotonic()
    while not cond(at):
        assert not at.exception, at.exception
        if time.monotonic() - t0 > timeout_s:
            raise AssertionError("UI condition not reached")
        time.sleep(0.2)
        at.run()
    return at


def test_ui_against_the_real_api(tmp_path):
    env = make_env(tmp_path, chat=[chat_body(answer_json(CLAIM, claims=((CLAIM, ["E1"], False),)))],
                   nli_rules={("audit committee reviewed", "audit committee reviewed"): E})
    client = TrustQAClient("http://127.0.0.1", http=env.client)
    at = AppTest.from_function(_app, kwargs={"client": client}, default_timeout=60).run()
    assert not at.exception, at.exception

    at.toggle(key="tq_show_explorer").set_value(True).run()         # Library tab is behind the advanced toggle
    pdf = F.digital(tmp_path / "digital.pdf")
    at.file_uploader(key="tq_uploader").set_value([("digital.pdf", pdf.read_bytes(), "application/pdf")]).run()
    at.button(key="tq_upload_btn").click().run()
    _until(at, lambda a: any("Last processing job" in m.value for m in a.markdown))
    ingest = next(df.value for df in at.dataframe if "outcome" in df.value.columns)
    assert list(ingest["outcome"]) == ["processed"]
    docs = next(df.value for df in at.dataframe if "index" in df.value.columns and "file" in df.value.columns)
    assert list(docs["index"]) == ["indexed"]

    at.chat_input(key="tq_question").set_value("Who reviewed the methodology?").run()
    _until(at, lambda a: any(b.key == "tq_check_sources" for b in a.button))
    assert any("VERIFIED" in m.value for m in at.markdown)
    at.button(key="tq_check_sources").click().run()                   # one click opens the cited page
    assert any("Claim-level verification" in m.value for m in at.markdown)
    assert any("digital.pdf" in m.value for m in at.markdown)
    assert not at.exception, at.exception
    assert at.image                                                   # rendered by the API with PyMuPDF
    assert not any("Page image unavailable" in e.value for e in at.error)
    assert len(env.llm.path_calls("/api/chat")) == 1
