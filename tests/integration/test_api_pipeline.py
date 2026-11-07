"""The API end to end on real files: upload -> process (PyMuPDF ingestion, real chunking with the
local exact tokenizer, real FAISS/BM25 index with fake retrieval models) -> retrieve -> ask
(real OllamaClient against the mocked Ollama HTTP API, FakeNLI). No model load, no network."""

from __future__ import annotations

import threading

import pytest

import pdf_factory as F
from api_builders import answer_json, chat_body, make_env, upload, wait_job
from verification_builders import E
from trustqa.api.models import AskResult
from trustqa.schemas.schema import FinalAnswer

pytestmark = pytest.mark.integration
CLAIM = "The audit committee reviewed the methodology."


@pytest.fixture
def env(tmp_path):
    chat = [chat_body(answer_json(CLAIM, claims=((CLAIM, ["E1"], False),)))]
    return make_env(tmp_path, chat=chat, nli_rules={("audit committee reviewed", "audit committee reviewed"): E})


def _process(env, *paths, **kw):
    up = upload(env.client, *paths)
    r = env.client.post("/documents/process", json={"upload_ids": [a["upload_id"] for a in up["accepted"]], **kw})
    assert r.status_code == 202, r.text
    return up, wait_job(env.client, r.json()["job_id"])


def test_upload_process_index_and_inspect(env, tmp_path):
    digital = F.digital(tmp_path / "digital.pdf")
    table = F.table_heavy(tmp_path / "table_heavy.pdf")
    up, job = _process(env, digital, table)
    assert job["state"] == "done" and job["kind"] == "ingest", job
    assert [s["stage"] for s in job["stages"]] == ["processing", "processing", "indexing"]
    assert job["stages"][0]["detail"] == {"file": "digital.pdf", "index": 1, "total": 2}
    items = job["result"]["items"]
    assert [i["outcome"] for i in items] == ["processed", "processed"]
    assert {i["parser_used"] for i in items} == {"pymupdf"}
    ix = job["result"]["index"]
    assert sorted(ix["added"]) == sorted(i["doc_id"] for i in items) and ix["index_build_id"].startswith("IDX_")
    assert not list((env.cfg.paths.uploads_dir / "_staging").iterdir())        # staged copies cleaned up

    docs = env.client.get("/documents").json()
    assert docs["index_build_id"] == ix["index_build_id"]
    assert {d["filename"] for d in docs["documents"]} == {"digital.pdf", "table_heavy.pdf"}
    assert {d["index_state"] for d in docs["documents"]} == {"indexed"}

    tid = next(i["doc_id"] for i in items if i["filename"] == "table_heavy.pdf")
    det = env.client.get(f"/documents/{tid}").json()
    assert det["pages"][0]["page_num"] == 1 and det["table_count"] == 1 and det["chunk_status"] == []
    codes = {w["code"] for w in det["warnings"]}
    assert "OCR_SUSPECT_NUMBER" in codes                                         # the planted '1O5' cell
    suspect = [w for w in det["warnings"] if w["code"] == "OCR_SUSPECT_NUMBER"]
    assert all(w["is_ocr_quality"] for w in suspect) and "table" in {w["level"] for w in suspect}
    assert "1O5" in suspect[0]["message"]                                       # names the cell, never corrected

    h = env.client.get("/health").json()
    assert h["index"]["detail"]["state"] == "current" and h["index"]["ok"]

    # same bytes again -> duplicate, flagged at upload and at processing
    up2, job2 = _process(env, digital)
    assert up2["accepted"][0]["already_registered_as"] == items[0]["doc_id"]
    assert job2["result"]["items"][0]["outcome"] == "duplicate"
    assert job2["result"]["index"]["unchanged"] == [items[0]["doc_id"]]


def test_retrieve_and_ask_and_the_query_alias(env, tmp_path):
    _process(env, F.digital(tmp_path / "digital.pdf"))
    r = env.client.post("/retrieve", json={"query": "Who reviewed the methodology?"})
    ret = wait_job(env.client, r.json()["job_id"])
    assert ret["state"] == "done" and ret["result"]["kind"] == "retrieve"
    ev = ret["result"]["evidence"]
    assert ev and all(e["scores"]["final_rank"] == i for i, e in enumerate(ev, 1))
    diag = ret["result"]["diagnostics"]
    assert diag["dense"] and diag["bm25"] and diag["fused"] and diag["reranked"]

    r = env.client.post("/ask_trustqa", json={"question": "Who reviewed the methodology?"})
    assert r.status_code == 202 and r.json()["state"] in ("queued", "running")
    job = wait_job(env.client, r.json()["job_id"])
    assert job["state"] == "done", job
    assert [s["stage"] for s in job["stages"]] == ["retrieval", "generation", "verification"]
    res = AskResult.model_validate(job["result"])
    fa = res.report.final_answer
    FinalAnswer.model_validate_json(fa.model_dump_json())
    assert fa.overall_status.value == "VERIFIED", [v.decision_trace for v in fa.verifications]
    assert fa.confidence is None and fa.calibration_method is None                 # never a probability
    assert res.report.score_method == "uncalibrated-heuristic-v1"
    assert fa.citations and all(c.validation.is_valid for c in fa.citations)       # checked against stored pages
    assert {"retrieval", "generation_total", "verification_total"} <= set(fa.stage_timings_s)
    assert res.generation.llm_calls == 1 and res.generation.evidence_aliases["E1"] == fa.evidence[0].evidence_id
    assert res.retrieval.index_build_id == fa.index_build_id
    assert len(env.llm.path_calls("/api/chat")) == 1                               # verification never calls it

    q = env.client.post("/query", json={"question": "Who reviewed the methodology?"})
    alias = wait_job(env.client, q.json()["job_id"])
    assert alias["kind"] == "ask" and alias["state"] == "done"
    assert alias["result"]["report"]["final_answer"]["overall_status"] == "VERIFIED"


def test_failures_are_job_states_not_http_errors(env):
    r = env.client.post("/ask_trustqa", json={"question": "Anything?"})
    job = wait_job(env.client, r.json()["job_id"])
    assert job["state"] == "failed" and job["stage"] == "retrieval"
    assert job["error"]["code"] == "INDEX_ERROR" and "no index" in job["error"]["message"]
    assert env.client.post("/ask_trustqa", json={"question": ""}).status_code == 422


def test_one_missing_upload_does_not_fail_the_others(env, tmp_path):
    """Two queued jobs share an upload: the second finds it consumed and reports that file only."""
    gate = threading.Event()
    real = env.service.pipeline.process_pdf

    def slow(*a, **k):
        gate.wait(10)
        return real(*a, **k)

    env.service.pipeline.process_pdf = slow
    up = upload(env.client, F.digital(tmp_path / "digital.pdf"), F.rotated(tmp_path / "rotated.pdf"))
    ids = [a["upload_id"] for a in up["accepted"]]
    first = env.client.post("/documents/process", json={"upload_ids": ids[:1]}).json()
    second = env.client.post("/documents/process", json={"upload_ids": ids}).json()   # both valid at submit
    gate.set()
    assert wait_job(env.client, first["job_id"])["result"]["items"][0]["outcome"] == "processed"
    job = wait_job(env.client, second["job_id"])
    assert job["state"] == "done"
    items = job["result"]["items"]
    assert [i["outcome"] for i in items] == ["failed", "processed"]
    assert items[0]["error"]["code"] == "NOT_FOUND" and items[1]["filename"] == "rotated.pdf"
    assert job["result"]["index"]["added"] == [items[1]["doc_id"]]


def test_reads_during_an_ingestion_job_use_snapshots_never_the_files(env, tmp_path):
    """Windows: os.replace fails while another thread has the file open, so request threads must not open
    registry/extraction/index files while a writer job runs."""
    first_pdf = F.digital(tmp_path / "digital.pdf")
    _, first = _process(env, first_pdf)
    doc_id = first["result"]["items"][0]["doc_id"]
    before = env.client.get("/documents").json()
    assert not before["busy"] and before["as_of"]
    env.client.get(f"/documents/{doc_id}")                                         # detail snapshot exists
    assert env.client.get("/health").json()["index"]["detail"]["busy"] is False    # index snapshot exists

    gate, entered = threading.Event(), threading.Event()
    real = env.service.pipeline.process_pdf

    def slow(*a, **k):
        entered.set()
        gate.wait(10)
        return real(*a, **k)

    env.service.pipeline.process_pdf = slow
    up = upload(env.client, F.rotated(tmp_path / "rotated.pdf"))
    job = env.client.post("/documents/process", json={"upload_ids": [up["accepted"][0]["upload_id"]]}).json()
    assert entered.wait(10)
    opened = []
    import builtins
    real_open = builtins.open

    def spy(file, *a, **k):
        if str(env.cfg.paths.extracted_dir) in str(file) or str(env.cfg.paths.indexes_dir) in str(file):
            opened.append(str(file))
        return real_open(file, *a, **k)

    builtins.open = spy
    try:
        docs = env.client.get("/documents").json()
        detail = env.client.get(f"/documents/{doc_id}").json()
        health = env.client.get("/health").json()
        env.service._snapshots.pop("index_status")
        no_snapshot = env.client.get("/health").json()["index"]
        unseen = env.client.get("/documents/DOC_ffffffffffffffff")
        upload_during = upload(env.client, first_pdf)                              # same bytes again
    finally:
        builtins.open = real_open
    assert opened == []                                                            # no pipeline file touched
    assert docs["busy"] and docs["as_of"] == before["as_of"] and docs["documents"] == before["documents"]
    assert detail["busy"] and detail["document"]["document"]["doc_id"] == doc_id
    assert health["index"]["detail"]["busy"] is True and health["index"]["detail"]["state"] == "current"
    assert no_snapshot["detail"] == {"state": "busy", "busy": True} and not no_snapshot["ok"]
    assert unseen.status_code == 503 and unseen.json()["detail"]["code"] == "BUSY"  # no snapshot: retry later
    assert unseen.headers["retry-after"] == "5"
    acc = upload_during["accepted"][0]
    assert acc["duplicate_check_complete"] is False and acc["already_registered_as"] == doc_id
    gate.set()
    assert wait_job(env.client, job["job_id"])["state"] == "done"
    assert not env.client.get("/documents").json()["busy"]


def test_ui_like_polling_during_ingestion_never_breaks_it(env, tmp_path):
    """The original failure: GET /documents during processing made the registry replace fail (WinError 5)."""
    pdfs = [F.digital(tmp_path / "a.pdf"), F.rotated(tmp_path / "b.pdf"), F.table_heavy(tmp_path / "c.pdf"),
            F.mixed(tmp_path / "d.pdf")]
    up = upload(env.client, *pdfs)
    job = env.client.post("/documents/process", json={"upload_ids": [a["upload_id"] for a in up["accepted"]]}).json()
    stop = threading.Event()
    errors = []

    def poll():
        while not stop.is_set():
            for path in ("/documents", "/health", "/jobs"):
                r = env.client.get(path)
                if r.status_code not in (200, 503):
                    errors.append((path, r.status_code, r.text[:200]))

    threads = [threading.Thread(target=poll) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        done = wait_job(env.client, job["job_id"])
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert errors == []
    assert [i["outcome"] for i in done["result"]["items"]] == ["processed"] * 4, done["result"]["items"]
    assert not done["result"]["index"]["failed"]


def test_ask_against_an_index_without_documents(env, tmp_path):
    up, job = _process(env, F.digital(tmp_path / "digital.pdf"))
    env.service.manager.delete_documents([job["result"]["items"][0]["doc_id"]])     # build exists, 0 documents
    assert env.client.get("/health").json()["index"]["detail"]["state"] == "empty"
    ask = wait_job(env.client, env.client.post("/ask_trustqa", json={"question": "Anything?"}).json()["job_id"])
    assert ask["state"] == "done", ask
    fa = ask["result"]["report"]["final_answer"]
    assert fa["overall_status"] == "INSUFFICIENT_EVIDENCE" and fa["abstained"] and fa["evidence"] == []
    assert "INDEX_EMPTY" in [w["code"] for w in ask["result"]["retrieval"]["warnings"]]
    assert env.llm.path_calls("/api/chat") == []                                   # no evidence -> no LLM call


def test_one_model_job_at_a_time(env, tmp_path):
    """limits.max_concurrent_jobs = 1: a question submitted while processing runs waits in the queue."""
    gate = threading.Event()
    real = env.service.pipeline.process_pdf

    def slow(*a, **k):
        gate.wait(10)
        return real(*a, **k)

    env.service.pipeline.process_pdf = slow
    up = upload(env.client, F.digital(tmp_path / "digital.pdf"))
    ingest = env.client.post("/documents/process", json={"upload_ids": [up["accepted"][0]["upload_id"]]}).json()
    ask = env.client.post("/ask_trustqa", json={"question": "Who reviewed the methodology?"}).json()
    st = env.client.get(f"/jobs/{ask['job_id']}").json()
    assert st["state"] == "queued" and st["queue_position"] == 1
    assert env.client.get("/health").json()["jobs"]["running"] == 1                # health stays responsive
    gate.set()
    assert wait_job(env.client, ingest["job_id"])["state"] == "done"
    assert wait_job(env.client, ask["job_id"])["state"] == "done"


def test_ingest_alias_uploads_and_processes(env, tmp_path):
    pdf = F.digital(tmp_path / "digital.pdf")
    r = env.client.post("/ingest", files=[("files", ("digital.pdf", pdf.read_bytes(), "application/pdf"))],
                        data={"parser": "pymupdf"})
    assert r.status_code == 202, r.text
    body = r.json()
    assert len(body["upload"]["accepted"]) == 1 and body["job"]["kind"] == "ingest"
    job = wait_job(env.client, body["job"]["job_id"])
    assert job["state"] == "done" and job["params"]["parser"] == "pymupdf"
    assert job["result"]["items"][0]["outcome"] == "processed"

    r = env.client.post("/index/refresh")
    ix = wait_job(env.client, r.json()["job_id"])
    assert ix["state"] == "done" and ix["result"]["index"]["changed"] is False
