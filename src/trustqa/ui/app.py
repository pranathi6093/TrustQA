"""TrustQA Streamlit frontend (Phase 7).

    .venv\\Scripts\\python.exe scripts\\run_ui.py        (or: streamlit run src/trustqa/ui/app.py)

The UI never loads a model and never reads the data directories: everything goes through the API
(``TrustQAClient``). Long work (processing, indexing, questions) is submitted as an API job and
polled every ``ui.poll_interval_s`` seconds.

Display honesty: scores are shown as "uncalibrated score", never as a probability or a confidence
percentage; the semantic and the quality-adjusted claim status are both shown when they differ; the
decision trace is labelled as rule outcomes (no LLM chain-of-thought exists or is requested); a
source region is highlighted only from recorded bounding boxes.
"""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timezone
from html import escape
from typing import Callable, Optional

import streamlit as st

from trustqa.api.display import REGION_UNAVAILABLE, SCORE_NOTE, TRACE_NOTE
from trustqa.ui import components as C
from trustqa.ui import export as X
from trustqa.ui import views as V
from trustqa.ui.client import APIError, TrustQAClient
from trustqa.ui.styles import inject_css
from trustqa.ui.theme import init_theme

ACTIVE = "tq_active_jobs"      # {job_id: kind} of queued/running jobs
STATUS = "tq_job_status"       # {job_id: last JobStatus JSON}
RESULTS = "tq_results"         # {kind: last finished JobStatus JSON}
VIEWER = "tq_viewer"           # {"evidence_id", "page", "citation_id"}
READER = "tq_reader"           # {"doc_id"}: a whole document open in the chat side panel
FULL_RUN = "tq_full_run"
HISTORY = "tq_history"         # finished question jobs of this session, oldest first
QUESTIONS = "tq_questions"     # {job_id: question text} of submitted questions
PENDING = "tq_pending_question"  # a suggestion card's question, submitted on the next run
STREAMED = "tq_streamed"       # answer ids already revealed with the typing effect
LANDING_URL = "https://pranathi6093.github.io/TrustQA/"   # the "How it works" landing page (GitHub Pages, site/)
PANEL_SOURCES = "tq_panel_sources"  # a plain answer's numbered sources, listed in the source panel
EXPLORER = "tq_show_explorer"  # Settings toggle: show the technical Library and Evidence tabs
CHAT_UPLOAD = "tq_chat_upload"  # the PDF(s) attached in the chat box: {"job_id", "files", "question", "state", ...}
PENDING_FILES = "tq_pending_files"  # files attached in the chat box, uploaded at the top of the next run
ATTACH = "tq_attach"           # {ask job_id: [file dicts]}: questions asked together with an attached PDF
NEW_DOCS = "tq_new_docs"       # doc_ids added from the chat this session
JOB_LABEL = {"ingest": "Processing", "index": "Index refresh", "ask": "Question", "retrieve": "Retrieval"}
# Pipeline stages the backend reports per job kind (api/jobs.py), in order, for the step indicator.
JOB_STEPS = {"ingest": (("processing", "Processing"), ("indexing", "Indexing")),
             "ask": (("retrieval", "Retrieval"), ("generation", "Generation"), ("verification", "Verification"))}


# --------------------------------------------------------------------------- setup
def _client(client: Optional[TrustQAClient]) -> TrustQAClient:
    if client is not None:
        st.session_state.setdefault("tq_poll", 2.0)
        return client
    if "tq_client" not in st.session_state:
        from trustqa.config import load_config

        cfg = load_config(load_dotenv_file=False)
        st.session_state["tq_client"] = TrustQAClient(cfg.ui.api_base_url, timeout_s=cfg.ui.request_timeout_s)
        st.session_state["tq_poll"] = cfg.ui.poll_interval_s
    return st.session_state["tq_client"]


def _init_state() -> None:
    for k in (ACTIVE, STATUS, RESULTS, QUESTIONS):
        st.session_state.setdefault(k, {})
    st.session_state.setdefault(HISTORY, [])
    st.session_state.setdefault(STREAMED, set())
    st.session_state.setdefault(VIEWER, None)
    st.session_state.setdefault(READER, None)
    st.session_state.setdefault(ATTACH, {})
    st.session_state.setdefault(NEW_DOCS, set())
    st.session_state.setdefault(CHAT_UPLOAD, None)


def _new_chat() -> None:
    st.session_state[RESULTS].pop("ask", None)
    st.session_state[VIEWER] = None
    st.session_state[CHAT_UPLOAD] = None


def _show_history(i: int) -> None:
    st.session_state[RESULTS]["ask"] = st.session_state[HISTORY][i]
    st.session_state[VIEWER] = None
    st.session_state[CHAT_UPLOAD] = None


def _ask_example(text: str) -> None:
    st.session_state[PENDING] = text


def _question_of(job: dict) -> str:
    if job.get("state") == "done" and job.get("result"):
        return job["result"]["report"]["final_answer"]["question"]
    return st.session_state[QUESTIONS].get(job.get("job_id"), (job.get("params") or {}).get("question", ""))


def _submit(client: TrustQAClient, question: str, files: Optional[list] = None) -> Optional[dict]:
    try:
        job = client.ask(question)
    except APIError as e:
        _err("The question could not be submitted", e)
        return None
    st.session_state[QUESTIONS][job["job_id"]] = question
    if files:
        st.session_state[ATTACH][job["job_id"]] = files
    _track(job)
    st.session_state[VIEWER] = None
    st.session_state[READER] = None      # the new question takes the page; the run goes on to show it at once
    st.session_state[CHAT_UPLOAD] = None
    return job


def _send_files(client: TrustQAClient, pending: dict) -> None:
    """PDFs attached in the chat box: upload, start processing, and show the progress in the conversation. The
    question typed with them (if any) is asked automatically once they are searchable (see ``_poll``)."""
    q = pending.get("question") or ""
    st.session_state[RESULTS].pop("ask", None)
    st.session_state[VIEWER] = None
    st.session_state[READER] = None
    cu = {"job_id": None, "files": [{"name": n, "pages": None, "size": len(b)} for n, b in pending["files"]],
          "question": q, "state": "failed", "rejected": [], "error": None}
    st.session_state[CHAT_UPLOAD] = cu
    try:
        up = client.upload(pending["files"])
    except APIError as e:
        cu["error"] = {"code": e.code, "message": e.message}
        return
    cu["rejected"] = up.get("rejected") or []
    if not up["accepted"]:
        return
    cu["files"] = [{"name": a["filename"], "pages": a.get("page_count"), "size": a.get("size_bytes")}
                   for a in up["accepted"]]
    try:
        job = client.process([a["upload_id"] for a in up["accepted"]])
    except APIError as e:
        cu["error"] = {"code": e.code, "message": e.message}
        return
    st.session_state["tq_processing_files"] = [a["filename"] for a in up["accepted"]]
    cu.update(job_id=job["job_id"], state="running")
    _track(job)


def _chat_upload_done(client: TrustQAClient, job: dict) -> None:
    """The chat's processing job finished: mark the new documents and ask the waiting question."""
    cu = st.session_state.get(CHAT_UPLOAD)
    if not cu or cu.get("job_id") != job.get("job_id"):
        return
    items = (job.get("result") or {}).get("items") or []
    ok = [it for it in items if it.get("outcome") != "failed" and it.get("doc_id")]
    st.session_state[NEW_DOCS].update(it["doc_id"] for it in ok)
    for f in cu["files"]:
        it = next((i for i in items if i.get("filename") == f["name"]), None)
        if it and it.get("page_count"):
            f["pages"] = it["page_count"]
    cu["items"] = items
    cu["error"] = job.get("error")
    cu["state"] = "done" if ok and job.get("state") == "done" else "failed"
    if cu["state"] == "done" and cu.get("question"):
        _submit(client, cu["question"], cu["files"])


def _queue_typed() -> None:
    """``on_submit`` of the chat box: the question (and any attached PDF) is sent at the top of the next run,
    before anything renders, so the question bubble and the progress appear immediately (no blank gap, no stale
    answer)."""
    v = st.session_state.get("tq_question")
    if v is None:
        return
    text = v if isinstance(v, str) else (getattr(v, "text", None) or (v.get("text") if hasattr(v, "get") else ""))
    files = [] if isinstance(v, str) else list(getattr(v, "files", None) or (v.get("files") if hasattr(v, "get")
                                                                            else None) or [])
    q = (text or "").strip()
    if files:
        st.session_state[PENDING_FILES] = {"files": [(f.name, f.getvalue()) for f in files], "question": q}
        _mark_sending(st.session_state[PENDING_FILES])
    elif q:
        st.session_state[PENDING] = q


def _mark_sending(pending: dict) -> None:
    """PDFs attached in the chat box are shown straight away ("Uploading …"); the upload itself runs after the
    page is drawn (see ``main``)."""
    st.session_state[RESULTS].pop("ask", None)
    st.session_state[VIEWER] = None
    st.session_state[READER] = None
    st.session_state[CHAT_UPLOAD] = {"job_id": None, "files": [{"name": n, "pages": None, "size": len(b)}
                                                               for n, b in pending["files"]],
                                     "question": pending.get("question") or "", "state": "sending",
                                     "rejected": [], "error": None}


def _track(job: dict) -> None:
    st.session_state[ACTIVE][job["job_id"]] = job["kind"]
    st.session_state[STATUS][job["job_id"]] = job


def _select(evidence_id: str, page: Optional[int] = None, citation_id: Optional[str] = None,
            quote: Optional[str] = None) -> None:
    st.session_state[VIEWER] = {"evidence_id": evidence_id, "page": page, "citation_id": citation_id,
                                "quote": quote}
    st.session_state[READER] = None


def _open_doc(doc_id: str, page: int = 1) -> None:
    """Open a whole document in the chat side panel (replaces any open source)."""
    st.session_state[READER] = {"doc_id": doc_id}
    st.session_state["tq_ask_reader_page"] = page
    st.session_state[VIEWER] = None


def _close_reader() -> None:
    st.session_state[READER] = None


def _turn_page(page_key: str, delta: int, total: int) -> None:
    st.session_state[page_key] = min(max(1, int(st.session_state.get(page_key) or 1) + delta), total)


def _close_viewer() -> None:
    st.session_state[VIEWER] = None


def _err(prefix: str, e: APIError) -> None:
    if e.code == "BUSY":                       # an ingestion/index job is writing; not an error
        st.info(f"{prefix}: a processing or index job is running; this view refreshes when it has finished.")
        return
    st.error(f"{prefix}: [{e.code}] {e.message}")


def _snapshot_note(obj: dict) -> None:
    if obj.get("busy"):
        st.caption(f"⏳ A processing or index job is running: showing the state as of {obj.get('as_of')}.")


# --------------------------------------------------------------------------- jobs (processing status)
def _poll(client: TrustQAClient) -> bool:
    """Poll every active job once. Returns True when a job finished (the page must be re-rendered)."""
    changed = False
    for job_id, kind in list(st.session_state[ACTIVE].items()):
        try:
            job = client.job(job_id)
        except APIError as e:
            if e.status == 404:                       # pruned or the backend restarted: report, stop polling
                job = {**st.session_state[STATUS].get(job_id, {"job_id": job_id, "kind": kind}), "state": "failed",
                       "error": {"code": "JOB_LOST", "message": e.message}}
            else:
                st.warning(f"Could not poll job {job_id}: [{e.code}] {e.message}")
                continue
        st.session_state[STATUS][job_id] = job
        if job["state"] in ("done", "failed"):
            del st.session_state[ACTIVE][job_id]
            st.session_state[RESULTS][kind] = job
            if kind == "ask":
                st.session_state[VIEWER] = None
                st.session_state[HISTORY].append(job)
            if kind == "ingest":                      # clear the uploader and say what was added
                _chat_upload_done(client, job)
                items = (job.get("result") or {}).get("items") or []
                st.session_state["tq_upload_done"] = {
                    "ok": [it["filename"] for it in items if it.get("outcome") != "failed"],
                    "failed": [it["filename"] for it in items if it.get("outcome") == "failed"]
                    + ([] if job["state"] == "done" else st.session_state.get("tq_processing_files") or [])}
                st.session_state["tq_upl_gen"] = st.session_state.get("tq_upl_gen", 0) + 1
            changed = True
    return changed


def _show_active_jobs() -> None:
    now = datetime.now(timezone.utc)
    for job_id, kind in st.session_state[ACTIVE].items():
        cu = st.session_state.get(CHAT_UPLOAD) or {}
        if kind == "ask" or job_id == cu.get("job_id"):   # questions and chat uploads show progress in the chat
            continue
        job = st.session_state[STATUS].get(job_id, {})
        label = JOB_LABEL.get(job.get("kind"), job.get("kind"))
        steps = JOB_STEPS.get(job.get("kind"))
        if job.get("state") == "queued":
            st.info(f"{label} job queued (position {job.get('queue_position') or '?'}). One job runs at a time.",
                    icon=":material/hourglass_top:")
            if steps:
                C.stage_steps(steps, None, queued=True)
            continue
        started = job.get("started_at")
        secs = ""
        if started:
            try:
                secs = f", {max(0, int((now - datetime.fromisoformat(started)).total_seconds()))} s"
            except ValueError:
                pass
        stages = job.get("stages") or []
        detail = stages[-1].get("detail", {}) if stages else {}
        extra = f" — {detail.get('file')} ({detail.get('index')}/{detail.get('total')})" if detail.get("file") else ""
        st.info(f"{label} job running{secs}: stage **{job.get('stage') or 'starting'}**{extra}", icon=":material/sync:")
        if steps:
            C.stage_steps(steps, job.get("stage"))
        i, total = detail.get("index"), detail.get("total")
        if detail.get("file") and isinstance(i, int) and isinstance(total, int) and total > 0:
            st.progress(min(1.0, max(0.0, i / total)), text=f"File {i} of {total}")   # file progress, not a score


def _jobs_panel(client: TrustQAClient) -> None:
    # Always rendered, even with no active job: st.tabs below then keeps the same position in the element
    # tree, so the browser does not remount the tabs (which jumped back to "Documents" when a job started
    # or finished).
    with st.container():
        # a PDF being sent from the chat box has no job yet: the timer starts anyway (and ticks faster), so the
        # job it gets at the end of this run is picked up without an extra full rerun
        sending = (st.session_state.get(CHAT_UPLOAD) or {}).get("state") == "sending"
        if not st.session_state[ACTIVE] and not sending:
            return

        def panel() -> None:
            changed = _poll(client)
            if not st.session_state.get(FULL_RUN) and (changed or (sending and st.session_state[ACTIVE])):
                st.rerun()                             # timer run of the fragment: re-render everything
            _show_active_jobs()

        every = min(0.5, st.session_state.get("tq_poll", 2.0)) if sending else st.session_state.get("tq_poll", 2.0)
        st.fragment(run_every=every)(panel)()


# --------------------------------------------------------------------------- sidebar: health
def _refresh_health(client: TrustQAClient) -> None:
    """Fetch /health into ``tq_health`` (first load, and ``on_click`` of the Check health button)."""
    try:
        st.session_state["tq_health"] = client.health()
    except APIError as e:
        st.session_state["tq_health"] = {"error": f"[{e.code}] {e.message}"}


def _sidebar(client: TrustQAClient, docs: Optional[dict], about: Optional[str] = None) -> None:
    """Sidebar: brand, new question, this session's questions, the library at a glance, and system status
    (health, technical details) folded into one expander."""
    with st.sidebar:
        C.brand()
        st.button("New question", key="tq_new_btn", icon=":material/add:", width="stretch", on_click=_new_chat)
        hist = st.session_state[HISTORY]
        if hist:
            C.block('<div class="tq-side-label">Recent</div>')
            current = (st.session_state[RESULTS].get("ask") or {}).get("job_id")
            for i in range(len(hist) - 1, max(-1, len(hist) - 9), -1):
                q = _question_of(hist[i]) or "Question"
                st.button(q if len(q) <= 46 else q[:44] + "…", key=f"tq_hist_{i}", type="tertiary",
                          width="stretch", on_click=_show_history, args=(i,),
                          disabled=hist[i].get("job_id") == current)
        ds = (docs or {}).get("documents") or []
        mine = [d for d in ds if d.get("private") or d["filename"] not in V.KNOWN_TITLES]
        samples = [d for d in ds if d not in mine]
        C.block('<div class="tq-side-label">Your PDFs</div>'
                + ('<div class="tq-muted tq-side-hint">PDFs you attach in the chat appear here. Only you can see '
                   'them.</div>' if not mine else ""))
        for d in mine:
            with st.container(horizontal=True, gap=None, vertical_alignment="center", key=f"tq_mine_{d['doc_id']}"):
                _side_doc(d, mine=True)
                if d.get("private"):
                    with st.popover("", icon=":material/delete:", help="Delete this PDF",
                                    key=f"tq_del_pop_{d['doc_id']}"):
                        st.markdown(f"Delete **{V.doc_title(d)}**? It is removed from your PDFs and can't be "
                                    "searched any more.")
                        st.button("Delete", key=f"tq_del_{d['doc_id']}", type="primary", icon=":material/delete:",
                                  on_click=_delete_doc, args=(client, d["doc_id"]))
        if samples:
            C.block(f'<div class="tq-side-label"><span>Sample papers</span><span>{len(samples)}</span></div>')
            for d in samples:
                _side_doc(d)
        if st.session_state.get("tq_delete_note"):
            st.caption(st.session_state.pop("tq_delete_note"))
        if "tq_health" not in st.session_state:
            _refresh_health(client)
        h = st.session_state["tq_health"]
        foot = st.container(key="tq_side_foot")          # pinned to the bottom of the sidebar by CSS
        foot.markdown(f'<div class="tq-block"><a class="tq-side-link" href="{LANDING_URL}" target="_blank" rel="noopener">'
                      f'{C.icon("auto_awesome")}How TrustQA works</a></div>', unsafe_allow_html=True)
        # health is shown once, in the header chip; this holds the details and the advanced options
        with foot.container(key="tq_side_settings"), st.expander("Settings", icon=":material/tune:"):
            if "error" in h:
                st.error(f"API unavailable: {h['error']}")
                st.info("Start the backend in a second terminal: `.venv\\Scripts\\python.exe scripts\\run_api.py`, "
                        "then press Check health.")
            else:
                _health_card(h)
            st.button("Check health", key="health_btn", icon=":material/refresh:", on_click=_refresh_health,
                      args=(client,), width="stretch")
            if "error" not in h:
                jobs = h.get("jobs", {})
                st.caption(f"Jobs: {jobs.get('running', 0)} running, {jobs.get('queued', 0)} queued")
            st.toggle("Show the advanced tabs: Library (upload options, index diagnostics) and Evidence "
                      "(retrieval ranks, NLI scores, number checks)", key=EXPLORER)
            st.markdown("**Technical details**")
            st.caption(f"API: {client.base_url}")
            if "error" not in h:
                od = h["ollama"]["detail"]
                if _hosted_llm(od):
                    st.caption(f"Hosted LLM {od.get('model_id')} at {od.get('base_url')}")
                else:
                    st.caption(f"Ollama {od.get('server_version') or 'version unknown'} at {od.get('base_url')}; "
                               f"installed digest {od.get('installed_digest') or 'none'}; configured digest "
                               f"{od.get('configured_digest') or 'none'}")
                for comp in ("ollama", "index", "ram", "tesseract"):
                    if h[comp].get("message"):
                        st.caption(f"{comp}: {h[comp]['message']}")
        if about:
            C.block(f'<div class="tq-side-about">{about}</div>')


def _side_doc(d: dict, mine: bool = False) -> None:
    ready = d["index_state"] == "indexed"
    with st.container(key=f"tq_{'mydoc' if mine else 'doc'}_{d['doc_id']}"):
        st.button(V.doc_title(d), key=f"tq_sdoc_{d['doc_id']}", type="tertiary",
                  width="stretch", icon=":material/description:" if ready else ":material/hourglass_top:",
                  help=V.doc_summary(d).rstrip(".") + ". Click to read it." if ready else "Still being processed.",
                  on_click=_open_doc, args=(d["doc_id"],))


def _delete_doc(client: TrustQAClient, doc_id: str) -> None:
    """``on_click`` of a sidebar Delete button: remove one of the visitor's own uploads."""
    try:
        client.delete_document(doc_id)
        st.session_state[NEW_DOCS].discard(doc_id)
        if (st.session_state.get(READER) or {}).get("doc_id") == doc_id:
            st.session_state[READER] = None
        st.session_state["tq_delete_note"] = "Deleted."
    except APIError as e:
        st.session_state["tq_delete_note"] = f"Could not delete it: {e.message}"


def _hosted_llm(detail: dict) -> bool:
    return detail.get("provider") == "openai_compatible"


def _health_card(h: dict) -> None:
    """Compact health summary: one line per check in the existing wording (kept contiguous, the tests
    read it from the sidebar markdown), grouped LLM / Models / Index / Resources."""
    ok = h["status"] == "ok"
    o, od = h["ollama"], h["ollama"]["detail"]
    llm_name = "Hosted LLM" if _hosted_llm(od) else "Ollama"
    llm = (f"{llm_name}: {'reachable' if od.get('reachable') else 'unreachable'}; model {od.get('model_id')} "
           f"{'present' if od.get('model_present') else 'missing'}"
           + (f", digest {'matches' if od.get('digest_matches') else 'DIFFERS'}"
              if od.get("digest_matches") is not None else ""))
    models = []
    for name, m in h["models"].items():
        rev = m["detail"].get("revision")
        models.append(C.health_row(m["ok"], f"{name}: weights {'cached' if m['ok'] else 'NOT cached'}"
                                            + (f" (rev {rev[:8]})" if rev else "")))
    idx = h["index"]
    index = (f"Index: {idx['detail'].get('state')}"
             + (f" ({idx['detail'].get('index_build_id')})" if idx["detail"].get("index_build_id") else ""))
    ram = h["ram"]["detail"]
    with st.container(border=True):
        C.block(
            f'<div class="tq-hrow tq-overall tq-{"ok" if ok else "warn"}"><span class="tq-dot"></span>'
            f'<span>{"System healthy" if ok else "Needs attention"} '
            f'<span class="tq-raw">Status: {"ok" if ok else "degraded"}</span></span></div>'
            + C.group("LLM") + C.health_row(o["ok"], llm)
            + C.group("Models") + "".join(models)
            + C.group("Index") + C.health_row(idx["ok"], index)
            + C.group("Resources")
            + C.health_row(h["ram"]["ok"], f"RAM available: {ram.get('available_gb')} GB"
                                           + (f" (LLM needs {ram['llm_model_ram_gb']} GB)"
                                              if ram.get("llm_model_ram_gb") else ""))
            + C.health_row(h["tesseract"]["ok"], f"Tesseract: {h['tesseract']['detail'].get('version') or 'not found'}"))
    failing = [name for name, comp in ((llm_name, o), *h["models"].items(), ("index", idx), ("RAM", h["ram"]),
                                       ("Tesseract", h["tesseract"])) if not comp["ok"]]
    if failing:
        st.warning("Check: " + ", ".join(f"{n} weights" if n in h["models"] else n for n in failing), icon=":material/warning:")


# --------------------------------------------------------------------------- documents tab
DOCS_TABLE_CONFIG = {
    "title": st.column_config.TextColumn("Title", width="medium"),
    "file": st.column_config.TextColumn("File", width="medium"),
    "pages": st.column_config.NumberColumn("Pages", width="small"),
    "status": st.column_config.TextColumn("Status", width="medium"),
    "index": st.column_config.TextColumn("Search index", width="small"),
    "warnings": st.column_config.NumberColumn("Warnings", width="small"),
}


def _fetch_docs(client: TrustQAClient) -> tuple[Optional[dict], Optional[APIError]]:
    """``GET /documents`` once per run; the sidebar, the chat and the Library tab share the result."""
    try:
        return client.documents(), None
    except APIError as e:
        return None, e


def _documents_tab(client: TrustQAClient, docs: Optional[dict], docs_error: Optional[APIError]) -> None:
    """Library: add PDFs, the list of documents, and (folded away) index diagnostics and per-document
    details."""
    C.section("Library", "Your PDFs. Every answer is searched and verified against these documents.")
    _upload_card(client)
    with st.container():                                # always present: stable positions below it
        _last_run()

    if docs_error is not None:
        _err("Cannot list documents", docs_error)
        return
    _snapshot_note(docs)
    if docs.get("index_error"):
        st.error(f"The index could not be read: {docs['index_error']}")
    ds = docs["documents"]
    if not ds:
        C.empty_state("No documents yet", "Add PDFs to build a searchable, verifiable library.",
                      ["Upload PDFs", "Process", "Ask a question"])
        st.info("No documents yet. Upload PDFs above.")
        with st.expander("Index and diagnostics", icon=":material/tune:"):
            _index_tools(client, docs)
        return
    rows = [{"title": V.doc_title(d), "file": d["filename"], "pages": d.get("page_count"),
             "status": V.status_label(d["status"]), "index": d["index_state"],
             "warnings": d["document_warning_count"]} for d in ds]
    st.dataframe(rows, hide_index=True, key="tq_docs_table", column_config=DOCS_TABLE_CONFIG, width="stretch")
    _library_reader(client, ds)
    with st.expander("Index and diagnostics", icon=":material/tune:"):
        c = st.columns(4)
        c[0].metric("Documents", len(ds))
        c[1].metric("Indexed", sum(d["index_state"] == "indexed" for d in ds))
        c[2].metric("Stale", sum(d["index_state"] == "stale" for d in ds))
        c[3].metric("Warnings", sum(d["document_warning_count"] for d in ds))
        _index_tools(client, docs)
        st.dataframe([{"label": d.get("display_label"), "file": d["filename"], "raw status": d["status"],
                       "size KB": round(d["file_size_bytes"] / 1024, 1), "index": d["index_state"],
                       "stale reasons": ", ".join(d.get("stale_reasons", [])), "doc_id": d["doc_id"]} for d in ds],
                     hide_index=True, key="tq_docs_raw")
    with st.expander("Document details: pages, warnings, OCR quality, preview", icon=":material/description:"):
        ids = [d["doc_id"] for d in ds]
        names = {d["doc_id"]: f"{V.doc_title(d)} ({d['filename']})" for d in ds}
        doc_id = st.selectbox("Document", ids, format_func=lambda i: names[i], key="tq_doc_select")
        if doc_id:
            _document_detail(client, doc_id)


def _reset_lib_page() -> None:
    st.session_state["tq_lib_reader_page"] = 1


def _library_reader(client: TrustQAClient, ds: list) -> None:
    """Read any document in the library in full, with a one-line summary of what it covers."""
    with st.expander("Read a paper", icon=":material/menu_book:", expanded=False):
        ids = [d["doc_id"] for d in ds]
        byid = {d["doc_id"]: d for d in ds}
        doc_id = st.selectbox("Paper", ids, format_func=lambda i: V.doc_title(byid[i]), key="tq_lib_reader_doc",
                              on_change=_reset_lib_page)
        if doc_id in byid:
            _reader(client, byid[doc_id], "lib")


def _index_tools(client: TrustQAClient, docs: dict) -> None:
    st.caption(f"Index build: {docs.get('index_build_id') or 'none'} · indexed = searchable, stale = refresh the "
               "index, not_indexed = not searchable yet")
    if st.button("Refresh index", key="tq_refresh_btn", icon=":material/sync:",
                 help="Bring the index in line with every processed document (background job)"):
        try:
            _track(client.refresh_index())
            st.rerun()
        except APIError as e:
            _err("Index refresh failed", e)


def _processing_files() -> Optional[list]:
    """Names of the files an active processing job is working on (None when no processing job runs)."""
    if not any(k == "ingest" for k in st.session_state[ACTIVE].values()):
        return None
    return st.session_state.get("tq_processing_files") or []


def _upload_status() -> None:
    """In the upload card: a live spinner while files process, then a plain "added to your library" note."""
    names = _processing_files()
    if names is not None:
        what = ", ".join(names) if names else "your files"
        C.block(f'<div class="tq-upload-status"><span class="tq-spin"></span><span>Processing {escape(what)}. '
                'Reading pages and building the search index; this takes a few seconds per page.</span></div>')
        return
    done = st.session_state.get("tq_upload_done")
    if done:
        if done["ok"]:
            st.success(f"{', '.join(done['ok'])} {'is' if len(done['ok']) == 1 else 'are'} processed and added to "
                       "your library. Ask about it in the **Chat** tab.", icon=":material/check_circle:")
        if done["failed"]:
            st.error(f"Could not process {', '.join(done['failed'])}. See Last run below for the reason.")


def _upload_card(client: TrustQAClient) -> None:
    gen = st.session_state.get("tq_upl_gen", 0)
    busy = _processing_files() is not None
    with st.container(border=True, key="tq_upload_card"):
        files = st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True,
                                 key="tq_uploader" if gen == 0 else f"tq_uploader_{gen}", disabled=busy,
                                 help="PDF files only. The server enforces the size limit and validates each file.")
        _upload_status()
        if st.session_state.get("tq_upload_note"):
            st.caption(st.session_state["tq_upload_note"])
        with st.expander("Processing options"):
            c1, c2 = st.columns(2)
            force = c1.checkbox("Re-process documents that were already processed", key="tq_force")
            parser = c2.selectbox("Parser", ["configured default", "docling", "pymupdf"], key="tq_parser")
        if st.button("Upload and process" + (f" {len(files)} file{'s' if len(files) > 1 else ''}" if files else ""),
                     key="tq_upload_btn", disabled=not files or busy, type="primary", icon=":material/upload:"):
            try:
                up = client.upload([(f.name, f.getvalue()) for f in files])
                st.session_state["tq_last_upload"] = up
                st.session_state["tq_upload_done"] = None
                st.session_state["tq_processing_files"] = [a["filename"] for a in up["accepted"]]
                if up["accepted"]:
                    _track(client.process([a["upload_id"] for a in up["accepted"]], force,
                                          None if parser == "configured default" else parser))
                    st.rerun()
            except APIError as e:
                _err("Upload failed", e)


def _last_run() -> None:
    """Results of the last upload, processing job and index refresh, grouped in one card."""
    up = st.session_state.get("tq_last_upload")
    ingest, index = st.session_state[RESULTS].get("ingest"), st.session_state[RESULTS].get("index")
    if not (up or ingest or index):
        return
    with st.container(border=True):
        st.markdown("#### Last run")
        if up:
            for r in up.get("rejected", []):
                st.error(f"Rejected {r.get('filename')}: [{r['code']}] {r['message']}")
            for a in up.get("accepted", []):
                if not a.get("duplicate_check_complete", True):
                    st.caption(f"{a['filename']}: duplicate check used a registry snapshot (a job was running); "
                               "processing checks duplicates again.")
                if a.get("already_registered_as"):
                    st.info(f"{a['filename']} is identical to the registered document {a['already_registered_as']} "
                            "(duplicate by SHA-256); it is not processed twice.")
        _ingest_result(ingest)
        _index_result(index)


def _ingest_result(job: Optional[dict]) -> None:
    if not job:
        return
    if job["state"] == "failed":
        e = job.get("error") or {}
        st.error(f"Processing job failed at stage {job.get('stage')}: [{e.get('code')}] {e.get('message')}")
        return
    res = job["result"]
    st.markdown("**Last processing job**")
    st.dataframe([{"file": it["filename"], "outcome": it["outcome"], "doc_id": it.get("doc_id"),
                   "status": it.get("status"), "pages": it.get("page_count"), "parser": it.get("parser_used"),
                   "warnings": ", ".join(it.get("warning_codes", [])),
                   "error": f"[{it['error']['code']}] {it['error']['message']}" if it.get("error") else None}
                  for it in res["items"]], hide_index=True, key="tq_ingest_table")
    for it in res["items"]:
        if it["outcome"] == "failed":
            st.error(f"{it['filename']}: [{it['error']['code']}] {it['error']['message']}")
    if res.get("index") and res["index"].get("failed"):
        st.error(f"Indexing failed for: {res['index']['failed']}")


def _index_result(job: Optional[dict]) -> None:
    if not job:
        return
    if job["state"] == "failed":
        e = job.get("error") or {}
        st.error(f"Index refresh failed: [{e.get('code')}] {e.get('message')}")
        return
    ix = job["result"]["index"]
    st.caption(f"Last index refresh: build {ix.get('index_build_id')}; added {len(ix['added'])}, replaced "
               f"{len(ix['replaced'])}, removed {len(ix['removed'])}, failed {len(ix['failed'])}")


def _document_detail(client: TrustQAClient, doc_id: str) -> None:
    try:
        d = client.document(doc_id)
    except APIError as e:
        _err("Cannot load the document", e)
        return
    rec = d["document"]
    _snapshot_note(d)
    C.block(f'{C.status_chip(rec["status"])}&nbsp; {C.status_chip(d["index_state"])}')
    c = st.columns(4)
    c[0].metric("Status", V.status_label(rec["status"]), help=f"Raw status: {rec['status']}")
    c[1].metric("Pages", rec.get("page_count"))
    c[2].metric("Elements / tables", f"{d['element_count']} / {d['table_count']}")
    c[3].metric("Index", d["index_state"])
    if d.get("stale_reasons"):
        st.warning("Index state: " + ", ".join(d["stale_reasons"]))
    if d.get("chunk_status"):
        st.warning("Chunks are out of date: " + ", ".join(d["chunk_status"]) + " (refresh the index)")
    ws = d["warnings"]
    ocr = [w for w in ws if w["is_ocr_quality"]]
    t_pages, t_warn, t_ocr, t_prev = st.tabs(["Pages", f"Warnings ({len(ws)})", f"OCR quality ({len(ocr)})",
                                              "Preview"])
    with t_pages:
        st.dataframe([{"page": p["page_num"], "type": p["page_type"], "rotation": p["rotation"],
                       "size (pt)": f"{p['width_pt']:.0f} x {p['height_pt']:.0f}",
                       "methods": ", ".join(p["extraction_methods"]), "OCR by": p.get("ocr_applied_by"),
                       "raw OCR score": None if p.get("ocr_mean_confidence") is None
                       else f"{p['ocr_mean_confidence']:.3f} (uncalibrated)",
                       "warnings": ", ".join(p["warning_codes"])} for p in d["pages"]],
                     hide_index=True, key="tq_pages_table")
        st.caption("Raw OCR scores are the OCR engine's own values rescaled to [0, 1]; they are uncalibrated.")
    with t_warn:
        if ws:
            st.dataframe([{"level": w["level"], "ref": w["ref_id"], "page": w.get("page_num"), "code": w["code"],
                           "severity": w["severity"], "message": w["message"]} for w in ws],
                         hide_index=True, key="tq_warn_table")
        else:
            st.success("No extraction warnings.")
    with t_ocr:
        if ocr:
            for w in ocr:
                st.warning(f"{w['code']} (page {w.get('page_num')}, {w['level']} {w['ref_id']}): {w['message']}")
        else:
            st.success("No OCR-quality warnings.")
    with t_prev:
        if not d["pages"]:
            st.caption("This document has no pages to preview.")
        elif st.checkbox("Show page preview", key="tq_preview"):
            page = st.selectbox("Page", [p["page_num"] for p in d["pages"]], key="tq_preview_page")
            try:
                st.image(client.page_image(doc_id, page), caption=f"{rec['document']['filename']}, page {page}")
            except APIError as e:
                _err("Page preview unavailable", e)


# --------------------------------------------------------------------------- ask tab
# Plain guidance shown NEXT TO (never instead of) the technical error of a failed question.
FAILURE_HINT = {
    "INDEX_ERROR": "Attach your PDFs with the paperclip below, then ask again.",
    "INDEX_CONSISTENCY_ERROR": "The index no longer matches the documents: in the Library tab, open Index and "
                               "diagnostics, press Refresh index, then ask again.",
    "STALE_EVIDENCE": "The index changed while the question ran: ask again.",
    "LLM_UNAVAILABLE": "The language model could not be reached (local: check that Ollama is running; hosted: "
                       "check the API key and rate limits), then ask again.",
    "LLM_TIMEOUT": "The local language model took too long: close other applications to free memory, then ask again.",
    "MODEL_LOAD_ERROR": "A model could not be loaded: see Settings in the sidebar (Check health).",
    "LLM_OUTPUT_ERROR": "The language model returned an unusable answer: ask again, possibly rephrased.",
    "RESOURCE_LIMIT_EXCEEDED": "The question or its evidence exceeded a configured limit: try a shorter question.",
    "JOB_LOST": "The backend restarted or forgot this job: ask again.",
}


WELCOME_TITLE = ("Ask your PDFs.", "Trust the answer.")
WELCOME = "Attach your own PDF with the paperclip, or ask about the five sample AI papers."
TRUST_POINTS = ("Cited to the page", "Fact-checked claim by claim", "Never makes things up")
EXAMPLES = ("How many identical layers make up the Transformer's encoder stack?",
            "What attention variants do Gemma 2B and Mistral 7B use instead of standard multi-head attention?",
            "What BLEU score does Transformer (big) achieve on WMT 2014 English-to-French?",
            "What MMLU score did GPT-5 get?")
EXAMPLE_HINTS = ("Find a fact", "Compare papers", "Sources that disagree", "Try to trick it")
EXAMPLE_ICONS = (":material/search:", ":material/compare_arrows:", ":material/balance:", ":material/psychology_alt:")
ASK_STEPS = (("retrieval", "Searching your documents"), ("generation", "Drafting the answer"),
             ("verification", "Checking every claim"))


SCROLL_TOP_JS = """<script>(function () {
  // A root st.chat_input turns on Streamlit's "stick to bottom" scrolling for the whole page: the welcome
  // screen opened scrolled past the header and tabs, the Library tab jumped, and opening a source dragged the
  // page down. Fighting it with timers is racy, so the page's scroll box simply refuses programmatic scrolls
  // DOWN unless the Chat tab is following a new answer (the "thinking" steps or the typing answer are on
  // screen). The visitor's own scrolling is never affected, and a tab switch starts at the top. Installed
  // once per page.
  var VER = "%s";                             // a new deploy's script takes over in a tab that is already open
  if (window.__tqScrollGuard === VER) return;
  window.__tqScrollGuard = VER;
  document.documentElement.classList.remove("tq-sent", "tq-leaving");   // left over from older versions
  var live = function () { return window.__tqScrollGuard === VER; };
  var native = Object.getOwnPropertyDescriptor(Element.prototype, "scrollTop");
  var box = function () { return document.querySelector('[data-testid="stAppScrollToBottomContainer"]'); };
  var chatConversation = function () {
    var tab = document.querySelector('[data-testid="stTabs"] [role="tab"][aria-selected="true"]');
    return !document.querySelector(".tq-welcome") && (!tab || tab.innerText.trim() === "Chat")
      && !!document.querySelector(".tq-think, .tq-caret, .tq-proc");
  };
  var guard = function () {
    var b = box();
    if (!b || b.__tqGuarded === VER) return;
    b.__tqGuarded = VER;
    Object.defineProperty(b, "scrollTop", {
      configurable: true,
      get: function () { return native.get.call(this); },
      set: function (v) { if (v <= native.get.call(this) || chatConversation() || !live()) native.set.call(this, v); }
    });
    native.set.call(b, 0);
  };
  var touched = false;                         // the visitor scrolled the welcome screen themselves
  ["wheel", "touchmove", "keydown"].forEach(function (ev) {
    document.addEventListener(ev, function (e) { if (e.isTrusted) touched = true; }, { capture: true, passive: true });
  });
  var tick = function () {
    if (!live()) return;
    guard();                                   // the box can be re-created on a full re-render
    var welcome = document.querySelector(".tq-welcome");
    if (!welcome) { touched = false; return; }
    var b = box();
    if (b && !touched && welcome.getClientRects().length && native.get.call(b) > 0) native.set.call(b, 0);
  };
  tick();
  setInterval(tick, 300);
  document.addEventListener("click", function (e) {        // "Upload your own PDF" card -> the paperclip
    var card = e.target.closest && e.target.closest(".tq-upload-card");
    if (!card || !live()) return;
    var input = document.querySelector('[data-testid="stChatInput"] input[type="file"]');
    if (input) input.click();
  }, true);
  document.addEventListener("click", function (e) {
    if (e.isTrusted && e.target.closest && e.target.closest('[data-testid="stTabs"] [role="tab"]')) {
      var b = box(); if (b) native.set.call(b, 0);
    }
  }, { capture: true, passive: true });
})();</script>"""
SCROLL_TOP_JS = SCROLL_TOP_JS.replace('"%s"', '"' + hashlib.sha1(SCROLL_TOP_JS.encode()).hexdigest()[:10] + '"', 1)


def _welcome() -> None:
    points = "".join(f'<span>{C.icon("check_circle")}{escape(p)}</span>' for p in TRUST_POINTS)
    C.block(f'<div class="tq-welcome"><div class="tq-welcome-glow"></div><div class="tq-mark">{C.logo(30)}</div>'
            f'<div class="tq-welcome-title">{escape(WELCOME_TITLE[0])} <em>{escape(WELCOME_TITLE[1])}</em></div>'
            f'<div class="tq-welcome-text">{escape(WELCOME)}</div><div class="tq-trust">{points}</div></div>')


def _examples() -> None:
    """Four equal cards in two rows (each row is its own pair of columns, so the rows line up)."""
    picks = [(n, text, hint, ico) for n, (text, hint, ico) in enumerate(zip(EXAMPLES, EXAMPLE_HINTS, EXAMPLE_ICONS), 1)
             if hint != "Sources that disagree"]                 # four cards: upload + three examples
    with st.container(key="tq_examples"):
        for row in range(2):
            cols = st.columns(2)
            for c in range(2):
                k = row * 2 + c
                if k == 0:
                    # opens the chat box's file picker (a click handler in SCROLL_TOP_JS, so the browser treats
                    # it as the visitor's own click)
                    cols[c].markdown(f'<div class="tq-block"><div class="tq-upload-card" role="button" tabindex="0">'
                                     f'{C.icon("upload_file")}<div><b>Upload your own PDF</b><span>Click the paperclip below, '
                                     'then ask about it</span></div></div></div>', unsafe_allow_html=True)
                    continue
                n, text, hint, ico = picks[k - 1]
                cols[c].button(f"**{hint}**  \n{text}", key=f"tq_example_{n}", on_click=_ask_example,
                               args=(text,), width="stretch", icon=ico)


def _chat_tab(client: TrustQAClient, docs: Optional[dict] = None) -> None:
    """Conversation (left) and source panel (right). The split is always rendered so opening or closing
    the panel never moves the conversation in the element tree."""
    job = st.session_state[RESULTS].get("ask")
    view = V.AnswerView(job["result"]) if job and job["state"] == "done" else None
    with st.container(key="tq_scroll_top"):    # the page's scroll guard (installed once, every run is a no-op)
        st.html(SCROLL_TOP_JS, unsafe_allow_javascript=True)
    left, right = _split("ask")
    with left:
        _conversation(client, docs, job, view)
    with right:
        _source_panel(client, view, "ask", docs)


def _active_ask() -> Optional[str]:
    return next((jid for jid, kind in st.session_state[ACTIVE].items() if kind == "ask"), None)


def _conversation(client: TrustQAClient, docs: Optional[dict], job: Optional[dict],
                  view: Optional[V.AnswerView]) -> None:
    active = _active_ask()
    cu = st.session_state.get(CHAT_UPLOAD)
    with st.container():                     # always present: the conversation keeps its place in the tree
        if not job and not active and not cu:
            _welcome()
            _examples()
            if (docs is not None and not st.session_state.get("tq_loading")
                    and not any(d["index_state"] == "indexed" for d in docs["documents"])):
                st.info("No indexed documents yet: attach a PDF with the paperclip below first.")
    if cu and not active:                        # a PDF attached in the chat box: progress, then the result
        _upload_turn(cu)
        return
    if job and not active:                       # a new question replaces the previous answer straight away
        if job["state"] == "failed":
            _user_bubble(_question_of(job))
            e = job.get("error") or {}
            st.error(f"The question failed at stage {job.get('stage')}: [{e.get('code')}] {e.get('message')}")
            st.info(FAILURE_HINT.get(e.get("code"), "Check the backend (sidebar, Settings) and ask again."))
        else:
            with st.container(key="tq_answer"):
                _answer(view, docs)
    if active:
        _ask_progress(active)


def _user_bubble(text: str, files: Optional[list] = None) -> None:
    chips = "".join(_file_chip(f) for f in files or [])
    C.block('<div class="tq-qbubble-row">' + chips
            + (f'<div class="tq-qbubble">{escape(text)}</div>' if text else "") + "</div>")


PDF_ICON = ('<svg width="30" height="36" viewBox="0 0 30 36" aria-hidden="true">'
            '<path d="M4 0h15l11 11v21a4 4 0 0 1-4 4H4a4 4 0 0 1-4-4V4a4 4 0 0 1 4-4z" fill="#E2353A"/>'
            '<path d="M19 0v7a4 4 0 0 0 4 4h7z" fill="#F7A6A8"/>'
            '<text x="15" y="28" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-weight="800" '
            'font-size="8.5" letter-spacing=".3" fill="#fff">PDF</text></svg>')


def _file_chip(f: dict, note: Optional[str] = None) -> str:
    size = f.get("size")
    bits = [f"{f['pages']} page{'' if f['pages'] == 1 else 's'}" if f.get("pages") else None,
            (f"{size / 1048576:.1f} MB" if size >= 1048576 else f"{max(1, round(size / 1024))} KB") if size else None,
            note]
    return (f'<div class="tq-fchip"><span class="tq-fchip-ico">{PDF_ICON}</span><span><b>{escape(f["name"])}</b>'
            f'<small>{escape(" · ".join(b for b in bits if b))}</small></span></div>')


FILE_ASK_STEPS = ("Reading your PDF", "Finding the answer", "Checking it against the pages")


def _steps(job_id: str, labels: list[str], pos: int, note: str = "") -> None:
    """The quiet step list (no card, no moving bar). Steps only ever move forward: the furthest step reached
    for this job is remembered, so a late or unknown stage never makes a finished step look unfinished."""
    seen = st.session_state.setdefault("tq_step_pos", {})
    pos = max(pos, seen.get(job_id, -1))
    seen[job_id] = pos
    rows = []
    for i, label in enumerate(labels):
        state = "done" if i < pos else ("current" if i == pos else "todo")
        mark = C.icon("check") if state == "done" else ('<span class="tq-spin"></span>' if state == "current" else "")
        rows.append(f'<div class="tq-think-row {state}"><span class="tq-think-mark">{mark}</span>{escape(label)}</div>')
    C.block(f'<div class="tq-assistant"><div class="tq-avatar">{C.logo(22)}</div><div class="tq-think">'
            + "".join(rows) + (f'<div class="tq-think-note">{escape(note)}</div>' if note else "") + "</div></div>")


def _upload_turn(cu: dict) -> None:
    """A PDF attached in the chat box: the visitor's turn (file + question), then live processing steps, then
    either the automatic answer (a new ask job takes over) or a short "added" / "could not add" note."""
    _user_bubble(cu.get("question") or "", cu["files"])
    names = ", ".join(f["name"] for f in cu["files"]) or "your PDF"
    if cu["state"] in ("sending", "running"):
        # one live element from "Uploading" to "Reading": the same fragment draws both, so the list never
        # re-mounts (and never fades in a second time) when the upload turns into a processing job
        def render() -> None:
            if cu["state"] == "sending":
                rest = list(FILE_ASK_STEPS) if cu.get("question") else ["Reading your PDF", "Making it searchable"]
                _steps("sending", [f"Uploading {names}", *rest], 0, "Usually under a minute.")
                return
            job_id = cu["job_id"]
            job = st.session_state[STATUS].get(job_id, {})
            if cu.get("question"):
                labels, pos = [f"Uploaded {names}", *FILE_ASK_STEPS], 1
            else:
                labels = [f"Uploaded {names}", "Reading your PDF", "Making it searchable"]
                pos = 2 if job.get("stage") == "indexing" else 1
            note = ("Waiting for another upload to finish first." if job.get("state") == "queued"
                    else "Usually under a minute.")
            _steps(job_id, labels, pos, note)

        st.fragment(run_every=st.session_state.get("tq_poll", 2.0))(render)()
        return
    if cu["state"] == "done":
        pages = sum(int(f.get("pages") or 0) for f in cu["files"])
        C.block(f'<div class="tq-assistant"><div class="tq-avatar">{C.logo(16)}</div><div class="tq-proc tq-proc-ok">'
                f'<div class="tq-added">{C.icon("check_circle")}Added {escape(names)} to your PDFs'
                + (f" ({pages} page{'' if pages == 1 else 's'})" if pages else "") + '.</div><div class="tq-proc-note">Ask anything about it '
                'in the box below. Only you can see your PDFs, and they are removed after a few hours without use.'
                '</div></div></div>')
        return
    reasons = [r.get("message") for r in cu.get("rejected") or [] if r.get("message")]
    reasons += [(it.get("error") or {}).get("message") for it in cu.get("items") or [] if it.get("outcome") == "failed"]
    if cu.get("error") and cu["error"].get("message"):
        reasons.append(cu["error"]["message"])
    reason, too_big = _friendly_reason(next((r for r in reasons if r), "The file could not be read."))
    hint = "" if too_big else " Try another PDF, or check that the file opens in a PDF viewer."
    C.block(f'<div class="tq-assistant"><div class="tq-avatar">{C.logo(16)}</div><div class="tq-proc tq-proc-bad">'
            f'<div class="tq-proc-title">{C.icon("error")}Couldn\'t add {escape(names)}</div>'
            f'<div class="tq-proc-note">{escape(reason)}{hint}</div></div></div>')


def _friendly_reason(msg: str) -> tuple[str, bool]:
    """A size or page-limit rejection in plain words (the API's message names config keys). Returns the text and
    whether it was a limit."""
    m = re.match(r"(.+?) has (\d+) pages; limit is (\d+)", msg)
    if m:
        return (f"{m[1]} has {m[2]} pages, and TrustQA takes PDFs of up to {m[3]} pages. Try a shorter PDF, or "
                "split this one into parts.", True)
    m = re.match(r"(.+?) is ([\d.]+) MB; limit is (\d+) MB", msg)
    if m:
        return (f"{m[1]} is {m[2]} MB, and TrustQA takes PDFs of up to {m[3]} MB. Try a smaller PDF, or split "
                "this one into parts.", True)
    return msg, False


def _ask_progress(job_id: str) -> None:
    files = st.session_state[ATTACH].get(job_id)
    _user_bubble(st.session_state[QUESTIONS].get(job_id, ""), files)

    def render() -> None:
        job = st.session_state[STATUS].get(job_id, {})
        stage = job.get("stage")
        queued = job.get("state") == "queued"
        if files:          # the PDF attached with this question is already read: one list from upload to answer
            names = ", ".join(f["name"] for f in files)
            labels = [f"Uploaded {names}", *FILE_ASK_STEPS]
            pos = 3 if stage == "verification" else 2
        else:
            labels = [label for _, label in ASK_STEPS]
            names_ = [n for n, _ in ASK_STEPS]
            pos = names_.index(stage) if stage in names_ else (-1 if queued else 0)
        note = "Starting…" if queued else ""
        _steps(job_id, labels, pos, note)

    st.fragment(run_every=st.session_state.get("tq_poll", 2.0))(render)()


def _reveal(answer_id: str, html_text: str, words: list[str]) -> None:
    """Show the answer with a short typing effect the first time it appears (about 1.5 s at most)."""
    done = st.session_state[STREAMED]
    if answer_id in done or len(words) < 4:
        C.block(html_text)
        return
    done.add(answer_id)
    slot = st.empty()
    step = max(1, len(words) // 60)
    for k in range(step, len(words), step):
        slot.markdown(f'<div class="tq-block"><div class="tq-answer">{escape(" ".join(words[:k]))}'
                      '<span class="tq-caret"></span></div></div>', unsafe_allow_html=True)
        time.sleep(0.022)
    slot.markdown(f'<div class="tq-block">{html_text}</div>', unsafe_allow_html=True)


def _answer(view: V.AnswerView, docs: Optional[dict] = None) -> None:
    fa, rep = view.fa, view.report
    status = fa["overall_status"]
    files = st.session_state[ATTACH].get((st.session_state[RESULTS].get("ask") or {}).get("job_id")) or []
    _user_bubble(fa["question"], files)
    claims = view.claims()
    abstained = bool(fa.get("abstained"))
    disagree = V.conflict_summary(view) if abstained else None
    # nothing in the documents answers this: a plain "not covered" card, no claim counts or checking details
    not_covered = abstained and not claims and not disagree
    text = fa.get("answer_text") or ""

    # sources: one per citation, numbered in claim order
    numbered: list[tuple[int, dict]] = []
    for c in claims:
        for cit in view.claim_citations(c["claim_id"]):
            numbered.append((len(numbered) + 1, cit))
    number_of = {cit["citation_id"]: n for n, cit in numbered}
    valid = [n for n, cit in numbered if (cit.get("validation") or {}).get("is_valid")]

    with st.container(key="tq_answer_card"):
        C.block(f'<div class="tq-avatar tq-avatar-abs">{C.logo(16)}</div>')
        # a plain answer reads answer-first: the text, then a small verdict tag and "Check sources", which opens
        # the highlighted page in the side panel in one click (the panel lists every source and the full check)
        plain = bool(text) and not disagree and not not_covered and not abstained
        st.session_state[PANEL_SOURCES] = numbered if plain and numbered else None
        if plain:
            chips = "".join(f'<span class="tq-cite">{n}</span>' for n in valid)
            _reveal(fa.get("answer_id") or fa["question"], f'<div class="tq-answer">{escape(text)}{chips}</div>',
                    text.split())
            _verdict_row(status, numbered, number_of, view)
        if not plain:
            # the verdict comes first, so a partially supported answer is never read as fully supported
            if disagree:
                C.verdict_pill(status, tone="warn", label="Sources disagree", meta="More than one value found")
            elif not_covered:
                C.verdict_pill(status, tone="neutral", label="Not in your documents", icon_name="search")
            else:
                meta = f"{len(valid)} source{'' if len(valid) == 1 else 's'}" if numbered else ""
                C.verdict_pill(status, meta=meta)
            if disagree:
                _disagreement(disagree)
            elif not_covered:
                _not_covered(view, docs)
            elif abstained:
                # an abstained answer is never presented as an answer: the model's draft is shown only as unverified
                C.block(f'<div class="tq-note-amber">{escape(V.abstention_message(fa.get("abstention_reason"), True))}'
                        '</div>')
                if text:
                    C.block('<div class="tq-label">Unverified draft · not confirmed by the documents</div>'
                            f'<div class="tq-answer tq-draft">{escape(text)}</div>')
            elif not text:
                st.markdown("_(no answer text)_")
            if numbered and not disagree:
                if abstained:
                    C.block('<div class="tq-label">Pages the draft cited</div>')
                _source_buttons(view, numbered)
                if text:
                    with st.container(horizontal=True, key="tq_export_row"):
                        _export_menu(view)

    warnings = fa.get("warnings") or []
    for w in warnings:
        if w.get("severity") == "error":                  # error-severity warnings are never hidden
            st.error(f"{w['code']}: {w.get('message')}")
    if not_covered or (plain and numbered):              # a plain answer's full check sits in the source panel
        return
    _proof(view, claims, number_of, disagree, text)


def _source_buttons(view: V.AnswerView, numbered: list[tuple[int, dict]]) -> None:
    """One button per source ("1 · paper p.4"); the open one is highlighted."""
    sel = st.session_state.get(VIEWER) or {}
    with st.container(horizontal=True, gap="small", key="tq_sources"):
        for n, cit in numbered:
            ok = (cit.get("validation") or {}).get("is_valid")
            st.button(f"{n} · {_short_label(view, cit['evidence_id'])}" + ("" if ok else " · not supporting"),
                      key=f"tq_cit_{'ok' if ok else 'bad'}_{cit['citation_id']}", on_click=_select,
                      type="primary" if sel.get("citation_id") == cit["citation_id"] else "secondary",
                      icon=":material/check_circle:" if ok else ":material/do_not_disturb_on:",
                      help="Open the page, with the supporting sentence highlighted" if ok
                      else "This page does not confirm the claim: open it to see why",
                      args=(cit["evidence_id"], cit.get("page_num"), cit["citation_id"]))


def _export_menu(view: V.AnswerView) -> None:
    """A quiet "Export" menu: the question, answer, verdict and every cited page with its quote, as Markdown or
    PDF (the PDF is built only when clicked)."""
    with st.popover("Export", type="tertiary", icon=":material/download:"):
        st.download_button("Markdown (.md)", X.to_markdown(view), file_name=X.export_name(view, "md"),
                           mime="text/markdown", key="tq_export_md", type="tertiary",
                           icon=":material/description:", on_click="ignore")
        st.download_button("PDF (.pdf)", lambda: X.to_pdf(view), file_name=X.export_name(view, "pdf"),
                           mime="application/pdf", key="tq_export_pdf", type="tertiary",
                           icon=":material/picture_as_pdf:", on_click="ignore")


def _verdict_row(status: Optional[str], numbered: list[tuple[int, dict]], number_of: dict,
                 view: Optional[V.AnswerView] = None) -> None:
    """Under a plain answer: a small verdict tag and "Check sources" (opens the first source's highlighted page
    in the side panel; "Hide sources" closes it again)."""
    tone = V.status_tone(status)
    label = "Verified" if tone == "ok" else V.status_label(status)
    ico = {"ok": "check_circle", "warn": "warning", "bad": "cancel"}.get(tone, "help")
    sel = st.session_state.get(VIEWER) or {}
    is_open = sel.get("citation_id") in number_of
    first = next((cit for _, cit in numbered if (cit.get("validation") or {}).get("is_valid")),
                 numbered[0][1] if numbered else None)
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="tq_vrow"):
        C.block(f'<span class="tq-vtag tq-{tone}">{C.icon(ico)}{escape(label)}'
                f' <span class="tq-raw">{escape(status or "unknown")}</span></span>')
        if first is not None:
            if is_open:
                st.button("Hide sources", key="tq_check_sources", type="tertiary", icon=":material/expand_less:",
                          on_click=_close_viewer)
            else:
                st.button(f"Check sources · {len(numbered)}", key="tq_check_sources", type="tertiary",
                          icon=":material/chevron_right:", help="Open the page, with the sentence highlighted",
                          on_click=_select, args=(first["evidence_id"], first.get("page_num"), first["citation_id"]))
        if view is not None:
            _export_menu(view)


def _panel_proof(view: V.AnswerView) -> None:
    """The full check of a plain answer, at the bottom of its source panel."""
    claims = view.claims()
    numbered = st.session_state.get(PANEL_SOURCES) or []
    number_of = {cit["citation_id"]: n for n, cit in numbered}
    _proof(view, claims, number_of, None, view.fa.get("answer_text") or "")


def _not_covered(view: V.AnswerView, docs: Optional[dict]) -> None:
    """The documents don't answer this: say so plainly, with what was searched (no claim counts)."""
    ds = [d for d in (docs or {}).get("documents") or [] if d.get("index_state") == "indexed"]
    pages = sum(int(d.get("page_count") or 0) for d in ds)
    chips = []
    if ds:
        chips.append(f"Searched {len(ds)} document{'' if len(ds) == 1 else 's'}")
    if pages:
        chips.append(f"{pages} page{'' if pages == 1 else 's'}")
    top = min(view.evidence.values(), key=lambda e: e["scores"]["final_rank"], default=None)
    if top is not None:
        page = min((p["page_num"] for p in top["provenance"]), default=None)
        chips.append(f"Closest match: {V.doc_title(top['document'])}" + (f", p. {page}" if page else ""))
    C.block('<div class="tq-nc"><div class="tq-nc-title">I couldn\'t find this in your documents.</div>'
            '<div class="tq-nc-text">TrustQA only answers from your PDFs, so rather than guess, it\'s telling you '
            'the answer isn\'t there. Try rephrasing, or attach a PDF that covers it with the paperclip below.</div>'
            + ('<div class="tq-nc-chips">' + "".join(f"<span>{escape(c)}</span>" for c in chips) + "</div>"
               if chips else "") + "</div>")


def _proof(view: V.AnswerView, claims: list[dict], number_of: dict, disagree: Optional[dict], text: str) -> None:
    """Everything about HOW the answer was checked, folded into one quiet "Show the proof" link."""
    fa, rep = view.fa, view.report
    supported = sum(1 for c in claims if V.claim_status_view(view.claim_reports.get(c["claim_id"]),
                                                             view.verifications.get(c["claim_id"]))["final_status"]
                    == "SUPPORTED")
    warnings = fa.get("warnings") or []
    ocr_rows = V.ocr_quality_rows(list(view.evidence.values()))
    notes = (view.result.get("generation") or {}).get("uncertainty_notes") or []
    with st.container(key="tq_proof"):
        with st.expander(f"See the full check · {supported} of {len(claims)} claims supported",
                         icon=":material/verified_user:"):
            names = ["Claims"] + (["Conflicts"] if fa.get("conflicts") else []) + ["Scores and warnings"]
            tabs = dict(zip(names, st.tabs(names)))
            with tabs["Claims"]:
                if fa.get("abstention_reason"):
                    st.caption(f"Why TrustQA abstained (technical): {fa['abstention_reason']}")
                if disagree and text:
                    st.caption(f"The model's unverified draft: {text}")
                st.markdown("**Claim-level verification**")
                if not claims:
                    st.info("Nothing in the retrieved passages answers this question, so no claim was written.")
                for i, c in enumerate(claims):
                    cid = c["claim_id"]
                    sv = V.claim_status_view(view.claim_reports.get(cid), view.verifications.get(cid))
                    with st.container(border=True, key=f"tq_claim_{V.status_tone(sv['final_status'])}_{i}"):
                        C.claim_header(sv["final_status"], c["text"])
                        if sv["differs"]:
                            st.warning(f"Semantic status (NLI + numbers only): **{sv['semantic_status']}** → "
                                       f"quality-adjusted status: **{sv['final_status']}**. Quality action(s): "
                                       f"{', '.join(sv['quality_actions'])}. Reason(s): {'; '.join(sv['quality_reasons'])}")
                        elif sv["quality_actions"]:
                            st.info(f"Quality action(s): {', '.join(sv['quality_actions'])}. "
                                    f"Reason(s): {'; '.join(sv['quality_reasons'])}")
                        cits = view.claim_citations(cid)
                        refs = " ".join(f"[{number_of[x['citation_id']]}]" for x in cits) if cits else "no citation"
                        st.caption(f"Sources {refs} · semantic score {V.fmt_score(sv['semantic_score'])} · "
                                   f"quality-adjusted score {V.fmt_score(sv['score'])}")
                        for x in cits:
                            val = x.get("validation") or {}
                            if not val.get("is_valid") and val.get("failure_reasons"):
                                st.caption(f"Citation failure: [{number_of[x['citation_id']]}] "
                                           + "; ".join(val["failure_reasons"]))
            if "Conflicts" in tabs:
                with tabs["Conflicts"]:
                    _conflicts(view, "ask", nested=True)
            with tabs["Scores and warnings"]:
                st.markdown(f"**Answer score:** {V.fmt_score(rep.get('answer_score'))}")
                st.caption(SCORE_NOTE.format(method=rep.get("score_method")) +
                           " Calibrated confidence: not available (empty).")
                st.markdown(f"**Answer-level warnings ({len(warnings)})**")
                if warnings:
                    st.dataframe(V.warning_rows(warnings), hide_index=True, key="tq_answer_warnings")
                else:
                    st.caption("No answer-level warnings.")
                st.markdown(f"**OCR quality of the evidence ({len(ocr_rows)})**")
                if ocr_rows:
                    st.dataframe(ocr_rows, hide_index=True, key="tq_answer_ocr")
                else:
                    st.caption("No retrieved evidence comes from OCR or carries OCR-quality warnings.")
                if notes:
                    st.markdown("**Generator uncertainty notes (a field of the model's structured answer)**")
                    for note in notes:
                        st.markdown(f"- {note}")


def _short_label(view: V.AnswerView, evidence_id: str) -> str:
    """``filename p.N`` for a citation pill (the evidence alias is dropped; the filename stays)."""
    label, alias = view.label(evidence_id), view.alias_of.get(evidence_id)
    return label[len(alias) + 3:] if alias and label.startswith(alias + " · ") else label


def _disagreement(d: dict) -> None:
    """Calm summary of conflicting values: one sentence, one amber note, each value once with a View button."""
    C.block(f'<div class="tq-answer">{escape(d["sentence"])}</div>'
            f'<div class="tq-note-amber">TrustQA shows {"both values" if len(d["rows"]) == 2 else "every value"} '
            'instead of picking one. Open each page to see which one applies.</div>')
    for i, r in enumerate(d["rows"]):
        with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"tq_disagree_{i}"):
            v = r["value"]
            shown = (f'<span class="tq-conflict-value">{escape(v)}</span>' if len(v) <= 32
                     else f'<span class="tq-conflict-text">“{escape(v if len(v) <= 140 else v[:138] + "…")}”</span>')
            C.block(f'<div class="tq-conflict-row">{shown}<span class="tq-conflict-where">{escape(r["title"])}, '
                    f'page {r["page"]}</span></div>')
            st.button("View", key=f"tq_disagree_view_{i}", type="secondary", icon=":material/visibility:",
                      on_click=_select, args=(r["evidence_id"], r["page"], None, r.get("quote")))


def _conflicts(view: V.AnswerView, key: str, nested: bool = False) -> None:
    """``nested``: rendered inside an expander already (no expander of its own for resolved conflicts)."""
    if key != "ask":
        st.markdown("#### Contradictions and conflicts")
    conflicts = view.fa.get("conflicts", [])
    if not conflicts:
        st.caption("No conflicts detected between sources.")
    for cf in conflicts:
        cv = V.conflict_view(cf, view)
        rows = [{k: v for k, v in s.items() if k != "evidence_id"} for s in cv["sources"]]
        if cv["resolved"]:
            st.info(f"Resolved conflict about {cv['attribute']}: {cv['resolution']}")
            if nested:
                st.dataframe(rows, hide_index=True, key=f"tq_{key}_conflict_{cv['conflict_id']}")
            else:
                with st.expander(f"Sources of the resolved conflict about {cv['attribute']}"):
                    st.dataframe(rows, hide_index=True, key=f"tq_{key}_conflict_{cv['conflict_id']}")
        else:
            st.warning(f"Unresolved conflict about {cv['attribute']}: the sources disagree and no detectable "
                     "difference (period, unit, definition, scope, population, version) explains it.")
            st.dataframe(rows, hide_index=True, key=f"tq_{key}_conflict_{cv['conflict_id']}")
        cols = st.columns(max(1, len(cv["sources"])))
        for col, s in zip(cols, cv["sources"]):
            col.button(f"View {s['source']}", key=f"tq_{key}_cfv_{cv['conflict_id']}_{s['evidence_id']}",
                       on_click=_select, args=(s["evidence_id"], s["pages"][0] if s["pages"] else None))


# --------------------------------------------------------------------------- source viewer (side panel)
def _split(key: str):
    """Conversation/content column and source-panel column. The layout is ALWAYS these two columns, so
    opening or closing the panel never moves the left column in the element tree (its expanders and
    nested tabs keep their state); with no source selected the right column holds only a marker and
    CSS gives the left column the full width."""
    with st.container(key=f"tq_split_{key}"):
        return st.columns([1, 1])


def _source_panel(client: TrustQAClient, view: Optional[V.AnswerView], key: str,
                  docs: Optional[dict] = None) -> None:
    reader = st.session_state.get(READER) if key == "ask" else None
    doc = next((d for d in (docs or {}).get("documents") or [] if reader and d["doc_id"] == reader["doc_id"]), None)
    if doc is not None:
        _reader(client, doc, key, closable=True)
        return
    sel = st.session_state.get(VIEWER)
    if view is None or not sel or sel["evidence_id"] not in view.evidence:
        C.block('<span class="tq-panel-closed"></span>')          # CSS: hide this column, full width
        return
    _viewer(client, view, key, docs)


def _reader(client: TrustQAClient, doc: dict, key: str, closable: bool = False) -> None:
    """A whole document, one page at a time: title, one-line summary, page N of total, prev/next."""
    total = max(1, int(doc.get("page_count") or 1))
    page_key = f"tq_{key}_reader_page"
    if not isinstance(st.session_state.get(page_key), int) or not 1 <= st.session_state[page_key] <= total:
        st.session_state[page_key] = 1
    page = st.session_state[page_key]
    with st.container(border=True, key=f"tq_source_reader_{key}"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small",
                          key=f"tq_source_head_reader_{key}"):
            C.block(f'<div class="tq-src-title">{escape(V.doc_title(doc))}</div>'
                    f'<div class="tq-src-sub">Page {page} of {total} · {escape(doc["filename"])}</div>')
            st.button("", key=f"tq_{key}_reader_prev", type="tertiary", icon=":material/chevron_left:",
                      help="Previous page", disabled=page <= 1, on_click=_turn_page, args=(page_key, -1, total))
            st.button("", key=f"tq_{key}_reader_next", type="tertiary", icon=":material/chevron_right:",
                      help="Next page", disabled=page >= total, on_click=_turn_page, args=(page_key, 1, total))
            if closable:
                st.button("", key=f"tq_{key}_reader_close", type="tertiary", icon=":material/close:",
                          help="Close the paper", on_click=_close_reader)
        C.block(f'<div class="tq-reader-summary">{escape(V.doc_summary(doc))}</div>')
        if total > 1:
            st.selectbox("Go to page", list(range(1, total + 1)), key=page_key)
        if doc.get("index_state") != "indexed":
            st.caption("This document is still being processed, so questions can't use it yet.")
        try:
            st.image(client.page_image(doc["doc_id"], page), caption=f"{doc['filename']}, page {page}",
                     width="stretch")
        except APIError as e:
            _err("Page image unavailable", e)


def _step_page(page_key: str, pages: list, current: int, delta: int) -> None:
    """Prev/next of a multi-page evidence item: moves the existing page selectbox (``tq_<key>_viewer_page``)."""
    i = pages.index(current) + delta
    if 0 <= i < len(pages):
        st.session_state[page_key] = pages[i]


def _viewer(client: TrustQAClient, view: V.AnswerView, key: str, docs: Optional[dict] = None) -> None:
    sel = st.session_state.get(VIEWER)
    ev = view.evidence[sel["evidence_id"]]
    t = V.viewer_target(ev, sel.get("page"))
    page_key = f"tq_{key}_viewer_page"
    multi = len(t["pages"]) > 1
    current = st.session_state.get(page_key) if multi and st.session_state.get(page_key) in t["pages"] else t["page"]
    total = next((d.get("page_count") for d in (docs or {}).get("documents", [])
                  if d.get("doc_id") == t["doc_id"]), None)
    cid = sel.get("citation_id")
    cit = view.citations.get(cid) if cid else None
    chip = ""
    if cit is not None:
        ok = (cit.get("validation") or {}).get("is_valid")
        chip = C.status_chip("valid" if ok else "INVALID", tone="ok" if ok else "bad",
                             label="Citation valid" if ok else "Citation invalid")
    alias = view.alias_of.get(ev["evidence_id"])
    with st.container(border=True, key=f"tq_source_{key}"):      # sticky beside the answer (CSS, best effort)
        with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"tq_source_head_{key}"):
            C.block(f'<div class="tq-src-title">{escape(t["filename"])}</div>'
                    f'<div class="tq-src-sub">Page {current}' + (f" of {total}" if total else "")
                    + (f" · {escape(alias)}" if alias else "") + (f" &nbsp;{chip}" if chip else "") + "</div>")
            if multi:
                i = t["pages"].index(current)
                st.button("", key=f"tq_{key}_viewer_prev", type="tertiary", icon=":material/chevron_left:",
                          help="Previous page of this evidence", disabled=i == 0,
                          on_click=_step_page, args=(page_key, t["pages"], current, -1))
                st.button("", key=f"tq_{key}_viewer_next", type="tertiary", icon=":material/chevron_right:",
                          help="Next page of this evidence", disabled=i == len(t["pages"]) - 1,
                          on_click=_step_page, args=(page_key, t["pages"], current, 1))
            st.button("", key="tq_viewer_close" if key == "ask" else f"tq_viewer_close_{key}", type="tertiary",
                      icon=":material/close:", help="Close the source panel", on_click=_close_viewer)
        panel_sources = st.session_state.get(PANEL_SOURCES) if key == "ask" else None
        if panel_sources and len(panel_sources) > 1:
            _source_buttons(view, panel_sources)
        _viewer_body(client, view, key, ev, t, cit, sel.get("quote"))
    if panel_sources:
        _panel_proof(view)


def _viewer_body(client: TrustQAClient, view: V.AnswerView, key: str, ev: dict, t: dict,
                 cit: Optional[dict], value_quote: Optional[str] = None) -> None:
    if len(t["pages"]) > 1:
        page = st.selectbox("Page of this evidence", t["pages"], index=t["pages"].index(t["page"]),
                            key=f"tq_{key}_viewer_page")
        t = V.viewer_target(ev, page)
    quote = cit.get("quoted_span") if cit is not None and cit.get("page_num") == t["page"] else None
    if quote is None and cit is None and value_quote:
        quote = value_quote
        C.block(f'<div class="tq-label">Where this value is written</div><div class="tq-quote">{escape(quote)}</div>')
        st.caption("Highlighted in yellow on the page.")
    elif quote:
        ok = (cit.get("validation") or {}).get("supports_claim")
        C.block(f'<div class="tq-label">{"Exact text used" if ok else "Closest passage to the claim"}</div>'
                f'<div class="tq-quote">{escape(quote)}</div>')
        st.caption("Highlighted in yellow on the page.")
    elif t["region"] == "available":
        st.caption("Highlighted: the region(s) recorded for this evidence at extraction (PDF points, top-left "
                   "origin, scaled to pixels).")
    elif t["region"] == "partial":
        st.warning("Some pieces of this evidence have no recorded bounding box; only the recorded boxes are "
                   "highlighted. Read the extracted passage below.")
    else:
        st.warning(REGION_UNAVAILABLE)
    try:
        png = client.page_image(t["doc_id"], t["page"], t["boxes"], quote=quote)
        st.image(png, caption=f"{t['filename']}, page {t['page']}", width="stretch")
    except APIError as e:
        _err("Page image unavailable", e)

    def passage() -> None:
        st.markdown("**Extracted passage**")
        st.code(t["passage"], language=None, wrap_lines=True)

    def validation() -> None:
        st.markdown("**Citation validation**")
        st.dataframe(V.citation_rows([cit], view), hide_index=True, key=f"tq_{key}_viewer_cit")

    if t["region"] == "available":           # the region is highlighted: the text details can wait
        with st.expander("Extracted passage" + (" and citation validation" if cit is not None else "")):
            passage()
            if cit is not None:
                validation()
    else:                                     # no or partial highlight: the notes above point to the passage
        passage()
        if cit is not None:
            with st.expander("Citation validation details"):
                validation()


# --------------------------------------------------------------------------- evidence explorer
def _explorer_tab(client: TrustQAClient, docs: Optional[dict] = None) -> None:
    job = st.session_state[RESULTS].get("ask")
    if not job or job["state"] != "done":
        st.info("The Evidence Explorer shows the retrieved evidence, claims, verification outcomes and numerical "
                "traces of the last answered question.")
        return
    view = V.AnswerView(job["result"])
    fa = view.fa
    C.block(f'<div class="tq-label">Question</div><div class="tq-question">{escape(fa["question"])}</div>'
            f'{C.status_chip(fa["overall_status"])}&nbsp; <span class="tq-muted">Technical view of how this answer '
            'was produced</span>')
    main_col, side_col = _split("explorer")
    with main_col:
        t_ev, t_claims, t_num, t_conf, t_run = st.tabs(
            ["Evidence", "Claims and verification", "Numbers", "Conflicts", "Run diagnostics"])
        with t_ev:
            _explorer_evidence(view)
        with t_claims:
            all_checks = _explorer_claims(view)
        with t_num:
            st.markdown("#### Numerical validation log")
            if all_checks:
                st.dataframe(all_checks, hide_index=True, key="tq_numlog")
            else:
                st.caption("No numerical checks in this answer.")
        with t_conf:
            _conflicts(view, "explorer")
        with t_run:
            _explorer_run(view)
    with side_col:                                   # ONE source panel, beside the nested tabs
        _source_panel(client, view, "explorer", docs)


def _explorer_evidence(view: V.AnswerView) -> None:
    fa, res = view.fa, view.result
    st.markdown("#### Retrieved evidence (per-stage ranks and raw scores)")
    st.caption("Raw retrieval scores (cosine, BM25, RRF, reranker activation) rank candidates; they are not "
               "probabilities.")
    st.dataframe(V.evidence_rows(fa["evidence"], (res.get("generation") or {}).get("evidence_aliases")),
                 hide_index=True, key="tq_ev_table")
    for e in sorted(fa["evidence"], key=lambda x: x["scores"]["final_rank"]):
        with st.expander(f"#{e['scores']['final_rank']} {view.label(e['evidence_id'])} ({e['content']['type']})"):
            st.caption("Section: " + (" > ".join(e["relationships"].get("section_path") or []) or "—"))
            st.code(e["content"]["text_representation"], language=None, wrap_lines=True)
            st.dataframe([{"page": p["page_num"], "bbox (pt)": p.get("bbox") or "not recorded",
                           "method": p["extraction_method"],
                           "raw OCR score": p.get("ocr_confidence"),
                           "warnings": ", ".join(w["code"] for w in p.get("extraction_warnings", []))}
                          for p in e["provenance"]], hide_index=True, key=f"tq_prov_{e['evidence_id']}")
            st.button("Show in source viewer", key=f"tq_evview_{e['evidence_id']}", on_click=_select,
                      icon=":material/visibility:", args=(e["evidence_id"], e["provenance"][0]["page_num"]))


TONE_MATERIAL = {"ok": ":material/check_circle:", "warn": ":material/warning:", "bad": ":material/cancel:",
                 "neutral": ":material/help:"}


def _explorer_claims(view: V.AnswerView) -> list[dict]:
    """Per-claim verification detail; returns the rows of the numerical validation log."""
    st.markdown("#### Claims and verification")
    st.caption(TRACE_NOTE)
    all_checks = []
    for c in view.claims():
        v = view.verifications.get(c["claim_id"], {})
        sv = V.claim_status_view(view.claim_reports.get(c["claim_id"]), v)
        status = sv["final_status"]
        with st.expander(f"{V.status_label(status)} ({status or 'unknown'}) · {c['text']}",
                         icon=TONE_MATERIAL[V.status_tone(status)]):
            st.markdown("**Cited evidence:** " + (", ".join(view.label(i) for i in c["cited_evidence_ids"]) or "none"))
            st.markdown("**Supporting:** " + (", ".join(view.label(i) for i in v.get("supporting_evidence_ids", []))
                                              or "none") + "  \n**Contradicting:** "
                        + (", ".join(view.label(i) for i in v.get("contradicting_evidence_ids", [])) or "none"))
            if sv["differs"]:
                st.warning(f"Semantic status {sv['semantic_status']} → quality-adjusted status {sv['final_status']} "
                           f"({', '.join(sv['quality_actions'])}): {'; '.join(sv['quality_reasons'])}")
            st.markdown("**NLI per evidence pair** (class probabilities from the NLI model's softmax; used against "
                        "uncalibrated thresholds)")
            nli = V.nli_rows(v, view)
            if nli:
                st.dataframe(nli, hide_index=True, key=f"tq_nli_{c['claim_id']}")
            else:
                st.caption("No NLI pairs.")
            st.markdown("**Numerical checks**")
            checks = v.get("numerical_checks", [])
            if not checks:
                st.caption("No numerical check for this claim.")
            for i, ch in enumerate(checks):
                nv = V.numeric_check_view(ch, view)
                all_checks.append({"claim": c["text"], **{k: nv[k] for k in ("formula", "claimed", "claimed unit",
                                                                             "computed", "computed unit", "outcome")},
                                   "notes": " | ".join(nv["notes"])})
                st.markdown(f"`{nv['formula']}` → **{nv['outcome']}** (claimed {nv['claimed']} {nv['claimed unit'] or ''}"
                            f", computed {nv['computed']} {nv['computed unit'] or ''}; units consistent: "
                            f"{nv['units consistent']}; tolerance {nv['tolerance (abs / rel)']})")
                st.dataframe(nv["operands"], hide_index=True, key=f"tq_ops_{c['claim_id']}_{i}")
                for n in nv["notes"]:
                    st.markdown(f"- proof note: {n}")
            trace = V.number_trace(v)
            if trace:
                st.code("\n".join(trace), language=None, wrap_lines=True)
            st.markdown("**Citation validation**")
            cits = view.claim_citations(c["claim_id"])
            if cits:
                st.dataframe(V.citation_rows(cits, view), hide_index=True, key=f"tq_cits_{c['claim_id']}")
            else:
                st.caption("No citation.")
            st.markdown("**Extraction quality (recorded)**")
            C.kv_table(sv["quality"], key=f"tq_kvq_{c['claim_id']}")
            if v.get("quality_warnings"):
                st.dataframe(V.warning_rows(v["quality_warnings"]), hide_index=True, key=f"tq_qw_{c['claim_id']}")
            st.markdown("**Decision trace (rule outcomes, not model reasoning)**")
            st.code("\n".join(v.get("decision_trace", [])), language=None, wrap_lines=True)
    return all_checks


def _explorer_run(view: V.AnswerView) -> None:
    fa, rep, r = view.fa, view.report, view.result["retrieval"]
    st.markdown("#### Retrieval stages")
    for stage in ("dense", "bm25", "reranked"):
        if r.get(stage):
            st.caption(stage)
            st.dataframe(r[stage], hide_index=True, key=f"tq_stage_{stage}")
    if r.get("fused"):
        st.caption("RRF fusion")
        st.dataframe([{k: v for k, v in f.items()} for f in r["fused"]], hide_index=True, key="tq_stage_rrf")
    if r.get("warnings"):
        st.markdown("**Retrieval warnings**")
        st.dataframe(V.warning_rows(r["warnings"]), hide_index=True, key="tq_ret_warn")
    st.markdown("#### Generation")
    C.kv_table(V.generation_rows(fa.get("generation")), key="tq_kv_generation")
    st.markdown("#### Verification thresholds (initial, uncalibrated)")
    C.kv_table(rep.get("thresholds", {}), key="tq_kv_thresholds")
    st.markdown("#### NLI run")
    C.kv_table(rep.get("nli", {}), key="tq_kv_nli")
    st.markdown("#### Stage timings (s)")
    C.kv_table(fa.get("stage_timings_s", {}), key="tq_kv_timings")


# --------------------------------------------------------------------------- entry point
def main(client: Optional[TrustQAClient] = None, notice: Optional[Callable[[], None]] = None,
         about: Optional[str] = None, upload_note: Optional[str] = None) -> None:
    """``notice``: optional callable rendered under the header (the hosted demo shows its loading state); it
    returns True while the app is still loading, which hides the empty-library hint meanwhile.
    ``about``: optional trusted HTML for the foot of the sidebar (credits, links).
    ``upload_note``: optional line under the upload box (the hosted demo explains that uploads are private)."""
    st.set_page_config(page_title="TrustQA", page_icon=C.favicon(), layout="wide",
                       initial_sidebar_state="expanded")
    client = _client(client)
    _init_state()
    st.session_state[FULL_RUN] = True
    inject_css(init_theme())
    if "tq_health" not in st.session_state:       # the first /health fetch, before the header chip needs it
        _refresh_health(client)
    C.header("TrustQA", "Verified answers from your PDFs", C.health_chip(st.session_state.get("tq_health")),
             link=(LANDING_URL, "How it works"))
    st.session_state["tq_upload_note"] = upload_note
    st.session_state["tq_loading"] = bool(notice()) if notice is not None else False
    docs, docs_error = _fetch_docs(client)
    pending = st.session_state.pop(PENDING, None)
    if pending:                                  # before the jobs panel, so it starts polling this job now
        _submit(client, pending)
    if st.session_state.get(PENDING_FILES) and (st.session_state.get(CHAT_UPLOAD) or {}).get("state") != "sending":
        _mark_sending(st.session_state[PENDING_FILES])
    _sidebar(client, docs, about)
    _jobs_panel(client)
    if st.session_state.get(EXPLORER):           # advanced: the technical Library and Evidence views
        tab_chat, tab_docs, tab_explorer = st.tabs(["Chat", "Library", "Evidence"])
        with tab_chat:
            _chat_tab(client, docs)
        with tab_docs:
            _documents_tab(client, docs, docs_error)
        with tab_explorer:
            _explorer_tab(client, docs)
    else:
        _chat_tab(client, docs)
    st.chat_input("Ask anything, or attach a PDF…", key="tq_question", on_submit=_queue_typed,
                  accept_file="multiple", file_type=["pdf"])
    st.session_state[FULL_RUN] = False
    pending_files = st.session_state.pop(PENDING_FILES, None)
    if pending_files:            # after drawing: the visitor already sees their file, question and "Uploading …"
        _send_files(client, pending_files)
        if (st.session_state.get(CHAT_UPLOAD) or {}).get("state") != "running":
            st.rerun()                           # rejected or failed: show that now (no job to wait for)


if __name__ == "__main__":
    main()
