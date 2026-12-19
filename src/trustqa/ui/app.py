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

from datetime import datetime, timezone
from html import escape
from typing import Callable, Optional

import streamlit as st

from trustqa.api.display import REGION_UNAVAILABLE, SCORE_NOTE, TRACE_NOTE
from trustqa.ui import components as C
from trustqa.ui import views as V
from trustqa.ui.client import APIError, TrustQAClient
from trustqa.ui.styles import inject_css
from trustqa.ui.theme import init_theme

ACTIVE = "tq_active_jobs"      # {job_id: kind} of queued/running jobs
STATUS = "tq_job_status"       # {job_id: last JobStatus JSON}
RESULTS = "tq_results"         # {kind: last finished JobStatus JSON}
VIEWER = "tq_viewer"           # {"evidence_id", "page", "citation_id"}
FULL_RUN = "tq_full_run"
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
    for k in (ACTIVE, STATUS, RESULTS):
        st.session_state.setdefault(k, {})
    st.session_state.setdefault(VIEWER, None)


def _track(job: dict) -> None:
    st.session_state[ACTIVE][job["job_id"]] = job["kind"]
    st.session_state[STATUS][job["job_id"]] = job


def _select(evidence_id: str, page: Optional[int] = None, citation_id: Optional[str] = None) -> None:
    st.session_state[VIEWER] = {"evidence_id": evidence_id, "page": page, "citation_id": citation_id}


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
            changed = True
    return changed


def _show_active_jobs() -> None:
    now = datetime.now(timezone.utc)
    for job_id in st.session_state[ACTIVE]:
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
        if not st.session_state[ACTIVE]:
            return

        def panel() -> None:
            changed = _poll(client)
            if changed and not st.session_state.get(FULL_RUN):
                st.rerun()                             # timer run of the fragment: re-render everything
            _show_active_jobs()

        st.fragment(run_every=st.session_state.get("tq_poll", 2.0))(panel)()


# --------------------------------------------------------------------------- sidebar: health
def _refresh_health(client: TrustQAClient) -> None:
    """Fetch /health into ``tq_health`` (first load, and ``on_click`` of the Check health button)."""
    try:
        st.session_state["tq_health"] = client.health()
    except APIError as e:
        st.session_state["tq_health"] = {"error": f"[{e.code}] {e.message}"}


def _sidebar(client: TrustQAClient) -> None:
    with st.sidebar:
        C.brand()
        if "tq_health" not in st.session_state:
            _refresh_health(client)
        h = st.session_state["tq_health"]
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
        with st.expander("Technical details"):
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
    "label": st.column_config.TextColumn("label", width="small"),
    "file": st.column_config.TextColumn("file", width="medium"),
    "status": st.column_config.TextColumn("status", width="medium"),
    "pages": st.column_config.NumberColumn("pages", width="small"),
    "size KB": st.column_config.NumberColumn("size KB", width="small", format="%.1f"),
    "document warnings": st.column_config.NumberColumn("document warnings", width="small"),
    "index": st.column_config.TextColumn("index", width="small"),
}


def _documents_tab(client: TrustQAClient) -> Optional[dict]:
    """Documents: overview, upload card, last run, library, details. ``GET /documents`` is fetched ONCE
    here; the result is returned so the Ask tab can reuse it (no second call). Returns None when the
    list could not be read."""
    docs, docs_error = None, None
    try:
        docs = client.documents()
    except APIError as e:
        docs_error = e
    if docs is not None and docs["documents"]:
        ds = docs["documents"]
        c = st.columns(4)
        c[0].metric("Documents", len(ds))
        c[1].metric("Indexed", sum(d["index_state"] == "indexed" for d in ds))
        c[2].metric("Stale", sum(d["index_state"] == "stale" for d in ds))
        c[3].metric("Warnings", sum(d["document_warning_count"] for d in ds))

    _upload_card(client)
    with st.container():                                # always present: stable positions below it
        _last_run()

    st.subheader("Document manager")
    if docs_error is not None:
        _err("Cannot list documents", docs_error)
        return None
    _snapshot_note(docs)
    if docs.get("index_error"):
        st.error(f"The index could not be read: {docs['index_error']}")
    if st.button("Refresh index", key="tq_refresh_btn", icon=":material/sync:",
                 help="Bring the index in line with every processed document (background job)"):
        try:
            _track(client.refresh_index())
            st.rerun()
        except APIError as e:
            _err("Index refresh failed", e)
    rows = [{"label": d.get("display_label"), "file": d["filename"], "status": d["status"], "pages": d.get("page_count"),
             "size KB": round(d["file_size_bytes"] / 1024, 1), "document warnings": d["document_warning_count"],
             "index": d["index_state"], "stale reasons": ", ".join(d.get("stale_reasons", [])), "doc_id": d["doc_id"]}
            for d in docs["documents"]]
    if not rows:
        C.empty_state("No documents yet", "Add PDFs to build a searchable, verifiable library.",
                      ["Upload PDFs", "Process", "Ask a question"])
        st.info("No documents yet. Upload PDFs above.")
        return docs
    st.caption(f"Index build: {docs.get('index_build_id') or 'none'} · index: indexed = searchable, stale = refresh "
               "the index, not_indexed = not searchable yet")
    st.dataframe(rows, hide_index=True, key="tq_docs_table", column_config=DOCS_TABLE_CONFIG)
    ids = [d["doc_id"] for d in docs["documents"]]
    names = {d["doc_id"]: f"{d.get('display_label') or ''} {d['filename']} ({d['status']})" for d in docs["documents"]}
    doc_id = st.selectbox("Document details", ids, format_func=lambda i: names[i], key="tq_doc_select")
    if doc_id:
        _document_detail(client, doc_id)
    return docs


def _upload_card(client: TrustQAClient) -> None:
    with st.container(border=True):
        st.markdown("#### Add documents")
        st.caption("PDF files only. The server enforces the size limit and validates each file.")
        files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True, key="tq_uploader")
        if files:
            st.caption(f"{len(files)} file(s) selected: "
                       + " · ".join(f"{f.name} ({f.size / 1024:.1f} KB)" for f in files))
        c1, c2 = st.columns(2)
        force = c1.checkbox("Re-process documents that were already processed", key="tq_force")
        parser = c2.selectbox("Parser", ["configured default", "docling", "pymupdf"], key="tq_parser")
        if st.button("Upload and process", key="tq_upload_btn", disabled=not files, type="primary",
                     icon=":material/upload:"):
            try:
                up = client.upload([(f.name, f.getvalue()) for f in files])
                st.session_state["tq_last_upload"] = up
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
    "INDEX_ERROR": "Open Documents and process your PDFs or refresh the index, then ask again.",
    "INDEX_CONSISTENCY_ERROR": "The index no longer matches the documents: open Documents, press Refresh index, "
                               "then ask again.",
    "STALE_EVIDENCE": "The index changed while the question ran: ask again.",
    "LLM_UNAVAILABLE": "The language model could not be reached (local: check that Ollama is running; hosted: "
                       "check the API key and rate limits), then ask again.",
    "LLM_TIMEOUT": "The local language model took too long: close other applications to free memory, then ask again.",
    "MODEL_LOAD_ERROR": "A model could not be loaded: see Technical details in the sidebar (Check health).",
    "LLM_OUTPUT_ERROR": "The language model returned an unusable answer: ask again, possibly rephrased.",
    "RESOURCE_LIMIT_EXCEEDED": "The question or its evidence exceeded a configured limit: try a shorter question.",
    "JOB_LOST": "The backend restarted or forgot this job: ask again.",
}


WELCOME = "Each answer is checked claim by claim against your PDFs, with the cited pages one click away."
EXAMPLES = ("How many identical layers make up the Transformer's encoder stack?",
            "What attention variants do Gemma 2B and Mistral 7B use instead of standard multi-head attention?",
            "What MMLU score did GPT-5 get?",
            "What BLEU score does Transformer (big) achieve on WMT 2014 English-to-French?")


def _fill_question(text: str) -> None:
    st.session_state["tq_question"] = text


PIPELINE = (("search", "Retrieve", "hybrid BM25 + dense search, reranked"),
            ("edit_note", "Answer", "LLM drafts claims that cite evidence"),
            ("fact_check", "Verify", "NLI and number checks on every claim"),
            ("menu_book", "Cite", "each claim links to its PDF page"))


def _welcome() -> None:
    steps = "".join(f'<div class="tq-pipe-step">{C.icon(ic)}<div><div class="tq-pipe-step-title">{escape(t)}</div>'
                    f'<div class="tq-pipe-step-text">{escape(d)}</div></div></div>' for ic, t, d in PIPELINE)
    C.block('<div class="tq-welcome"><div class="tq-welcome-title">Ask your documents</div>'
            f'<div class="tq-welcome-text">{escape(WELCOME)}</div>'
            f'<div class="tq-pipe">{steps}</div></div>')


def _examples() -> None:
    with st.container(horizontal=True, horizontal_alignment="center", gap="small", key="tq_examples"):
        for n, text in enumerate(EXAMPLES, 1):
            st.button(text, key=f"tq_example_{n}", on_click=_fill_question, args=(text,))


def _ask_tab(client: TrustQAClient, docs: Optional[dict] = None) -> None:
    """Conversation (left) and source panel (right). The split is always rendered so opening or closing
    the panel never moves the conversation in the element tree; the composer sits at the top of the
    conversation column."""
    job = st.session_state[RESULTS].get("ask")
    view = V.AnswerView(job["result"]) if job and job["state"] == "done" else None
    left, right = _split("ask")
    with left:
        _conversation(client, docs, job, view)
    with right:
        _source_panel(client, view, "ask", docs)


def _conversation(client: TrustQAClient, docs: Optional[dict], job: Optional[dict],
                  view: Optional[V.AnswerView]) -> None:
    with st.container():                     # always present: the composer keeps its place in the tree
        if not job:
            _welcome()
    with st.container(key="tq_composer"):    # CSS places the send button inside the box, bottom right
        q = st.text_area("Question", key="tq_question", height=120, label_visibility="collapsed",
                         placeholder="Ask a question about your documents…")
        # Always enabled: the text area commits its value on blur, so a disabled-until-typed button would
        # swallow the first click. Empty submits are ignored with a hint. The label "Ask" stays (CSS hides
        # it visually; screen readers still read it).
        submit = st.button("Ask", key="tq_ask_btn", type="primary", icon=":material/arrow_upward:",
                           help="Ask (Ctrl+Enter)", shortcut="Ctrl+Enter")
    C.block('<div class="tq-composer-hint">Ctrl+Enter to send</div>')
    if submit and not (q or "").strip():
        st.caption("Type a question first, or pick an example.")
        submit = False
    with st.container():                     # always present: example questions while nothing was asked
        if not job:
            _examples()
    if submit:
        try:
            _track(client.ask(q.strip()))
            st.rerun()
        except APIError as e:
            _err("The question could not be submitted", e)
    if docs is not None and not any(d["index_state"] == "indexed" for d in docs["documents"]):
        st.info("No indexed documents yet: add documents first (Documents tab). You can still ask; the "
                "backend decides.")
    if not job:
        return
    if job["state"] == "failed":
        e = job.get("error") or {}
        st.error(f"The question failed at stage {job.get('stage')}: [{e.get('code')}] {e.get('message')}")
        st.info(FAILURE_HINT.get(e.get("code"), "Check the backend (sidebar, Check health) and ask again."))
        return
    waiting = "ask" in st.session_state[ACTIVE].values()
    if waiting:
        st.caption("Showing the previous answer while the new question is processed.")
    with st.container(key="tq_answer"):
        if waiting:
            C.block('<span class="tq-dim"></span>')         # CSS dims this container while a new answer runs
        _answer(view)


def _answer(view: V.AnswerView) -> None:
    fa, rep = view.fa, view.report
    status = fa["overall_status"]
    explanation = V.STATUS_TEXT.get(status, "").split(": ", 1)[-1]
    C.block(f'<div class="tq-qbubble-row"><div class="tq-qbubble">{escape(fa["question"])}</div></div>')
    with st.container(border=True, key="tq_answer_card"):
        # the verdict comes first, so a partially supported answer is never read as fully supported
        C.verdict_line(status, explanation[:1].upper() + explanation[1:])
        if fa.get("abstained"):
            st.warning(f"Abstained: {fa.get('abstention_reason')}")
        C.block('<div class="tq-label">Answer (as generated)</div>'
                + (f'<div class="tq-answer">{escape(fa["answer_text"])}</div>' if fa.get("answer_text") else ""))
        if not fa.get("answer_text"):
            st.markdown("_(no answer text)_")
        st.markdown(f"**Answer score:** {V.fmt_score(rep.get('answer_score'))}")

    st.markdown("#### Claim-level verification")
    if not view.claims():
        st.info("The generator produced no claims.")
    sel = st.session_state.get(VIEWER) or {}
    n = 0
    for i, c in enumerate(view.claims()):
        cid = c["claim_id"]
        sv = V.claim_status_view(view.claim_reports.get(cid), view.verifications.get(cid))
        with st.container(border=True, key=f"tq_claim_{V.status_tone(sv['final_status'])}_{i}"):
            C.claim_header(sv["final_status"], c["text"])
            if sv["differs"]:
                st.warning(f"Semantic status (NLI + numbers only): **{sv['semantic_status']}** → quality-adjusted "
                           f"status: **{sv['final_status']}**. Quality action(s): {', '.join(sv['quality_actions'])}. "
                           f"Reason(s): {'; '.join(sv['quality_reasons'])}")
            elif sv["quality_actions"]:
                st.info(f"Quality action(s): {', '.join(sv['quality_actions'])}. "
                        f"Reason(s): {'; '.join(sv['quality_reasons'])}")
            st.caption(f"Semantic score {V.fmt_score(sv['semantic_score'])} · quality-adjusted score "
                       f"{V.fmt_score(sv['score'])}")
            cits = view.claim_citations(cid)
            if not cits:
                st.caption("No citation.")
            failures = []
            with st.container(horizontal=True, gap="small", key=f"tq_pills_{i}"):
                for cit in cits:
                    n += 1
                    val = cit.get("validation") or {}
                    ok = val.get("is_valid")
                    st.button(f"[{n}] {_short_label(view, cit['evidence_id'])} · {'valid' if ok else 'INVALID'}",
                              key=f"tq_cit_{cit['citation_id']}", on_click=_select,
                              type="primary" if sel.get("citation_id") == cit["citation_id"] else "secondary",
                              icon=None if ok else ":material/report:",
                              help="Open the cited page in the source panel",
                              args=(cit["evidence_id"], cit.get("page_num"), cit["citation_id"]))
                    if not ok and val.get("failure_reasons"):
                        failures.append(f"[{n}] " + "; ".join(val["failure_reasons"]))
            for f in failures:
                st.caption("Citation failure: " + f)

    _conflicts(view, "ask")

    warnings = fa.get("warnings") or []
    ocr_rows = V.ocr_quality_rows(list(view.evidence.values()))
    if warnings:
        codes = sorted({w["code"] for w in warnings})
        st.warning(f"{len(warnings)} answer-level warning(s): {', '.join(codes)}. Details below.")
    for w in warnings:
        if w.get("severity") == "error":                  # error-severity warnings are never hidden
            st.error(f"{w['code']}: {w.get('message')}")
    notes = (view.result.get("generation") or {}).get("uncertainty_notes") or []
    with st.expander("Details: scores, warnings, OCR quality" + (", uncertainty notes" if notes else "")):
        st.markdown("**About the scores**")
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


def _conflicts(view: V.AnswerView, key: str) -> None:
    st.markdown("#### Contradictions and conflicts")
    conflicts = view.fa.get("conflicts", [])
    if not conflicts:
        st.caption("No conflicts detected between sources.")
    for cf in conflicts:
        cv = V.conflict_view(cf, view)
        rows = [{k: v for k, v in s.items() if k != "evidence_id"} for s in cv["sources"]]
        if cv["resolved"]:
            st.info(f"Resolved conflict about {cv['attribute']}: {cv['resolution']}")
            with st.expander(f"Sources of the resolved conflict about {cv['attribute']}"):
                st.dataframe(rows, hide_index=True, key=f"tq_{key}_conflict_{cv['conflict_id']}")
        else:
            st.error(f"Unresolved conflict about {cv['attribute']}: the sources disagree and no detectable "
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
    sel = st.session_state.get(VIEWER)
    if view is None or not sel or sel["evidence_id"] not in view.evidence:
        C.block('<span class="tq-panel-closed"></span>')          # CSS: hide this column, full width
        return
    _viewer(client, view, key, docs)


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
        _viewer_body(client, view, key, ev, t, cit)


def _viewer_body(client: TrustQAClient, view: V.AnswerView, key: str, ev: dict, t: dict,
                 cit: Optional[dict]) -> None:
    if len(t["pages"]) > 1:
        page = st.selectbox("Page of this evidence", t["pages"], index=t["pages"].index(t["page"]),
                            key=f"tq_{key}_viewer_page")
        t = V.viewer_target(ev, page)
    if t["region"] == "available":
        st.caption("Highlighted: the region(s) recorded for this evidence at extraction (PDF points, top-left "
                   "origin, scaled to pixels).")
    elif t["region"] == "partial":
        st.warning("Some pieces of this evidence have no recorded bounding box; only the recorded boxes are "
                   "highlighted. Read the extracted passage below.")
    else:
        st.warning(REGION_UNAVAILABLE)
    try:
        png = client.page_image(t["doc_id"], t["page"], t["boxes"])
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
def main(client: Optional[TrustQAClient] = None, notice: Optional[Callable[[], None]] = None) -> None:
    """``notice``: optional callable rendered under the header (the hosted demo shows its loading state)."""
    st.set_page_config(page_title="TrustQA", layout="wide", initial_sidebar_state="collapsed")
    client = _client(client)
    _init_state()
    st.session_state[FULL_RUN] = True
    inject_css(init_theme())
    if "tq_health" not in st.session_state:       # the sidebar's first /health fetch, moved before the header
        _refresh_health(client)                   # so the header chip can show it (same single call)
    C.header("TrustQA", "Answers from your PDFs, verified claim by claim against the sources. Scores are "
                        "uncalibrated heuristic scores, not probabilities.",
             C.health_chip(st.session_state.get("tq_health")))
    if notice is not None:
        notice()
    _sidebar(client)
    _jobs_panel(client)
    tab_docs, tab_ask, tab_explorer = st.tabs(["Documents", "Ask", "Evidence Explorer"])
    with tab_docs:
        docs = _documents_tab(client)
    with tab_ask:
        _ask_tab(client, docs)
    with tab_explorer:
        _explorer_tab(client, docs)
    st.session_state[FULL_RUN] = False


if __name__ == "__main__":
    main()
