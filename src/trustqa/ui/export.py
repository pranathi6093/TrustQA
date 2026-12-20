"""Export one answer with its citations, as Markdown or PDF (pure helpers, no Streamlit).

The export says exactly what the app says: the verdict next to its raw status, an abstained answer labelled as an
unverified draft, and each source with its document, page, whether it supports the claim and the quoted passage.
"""

from __future__ import annotations

import re
from datetime import date
from html import escape
from trustqa.ui import views as V

APP_URL = "https://trust-q-a.streamlit.app"
QUOTE_CHARS = 320


def _quote(view: V.AnswerView, cit: dict) -> str:
    """The cited span when recorded, else the passage text on the cited page (trimmed)."""
    q = (cit.get("quoted_span") or "").strip()
    if not q:
        e = view.evidence.get(cit["evidence_id"]) or {}
        text = (e.get("content") or {}).get("text_representation") or ""
        spans = [(p["char_start"], p["char_end"]) for p in e.get("provenance") or []
                 if p.get("page_num") == cit.get("page_num") and p.get("char_start") is not None
                 and p.get("char_end") is not None]
        q = text[min(s for s, _ in spans):max(t for _, t in spans)] if spans else text
    q = re.sub(r"\s+", " ", q).strip()
    return q if len(q) <= QUOTE_CHARS else q[:QUOTE_CHARS].rsplit(" ", 1)[0] + " …"


def answer_export(view: V.AnswerView) -> dict:
    """Everything an export shows, in one structure (shared by the Markdown and PDF writers)."""
    fa = view.fa
    status = fa.get("overall_status")
    abstained = bool(fa.get("abstained"))
    sources, claims = [], []
    for c in view.claims():
        sv = V.claim_status_view(view.claim_reports.get(c["claim_id"]), view.verifications.get(c["claim_id"]))
        refs = []
        for cit in view.claim_citations(c["claim_id"]):
            e = view.evidence.get(cit["evidence_id"]) or {}
            doc = e.get("document") or {}
            sources.append({"n": len(sources) + 1, "title": V.doc_title(doc) if doc else cit["evidence_id"],
                            "filename": doc.get("filename") or "", "page": cit.get("page_num"),
                            "supports": bool((cit.get("validation") or {}).get("is_valid")),
                            "quote": _quote(view, cit)})
            refs.append(len(sources))
        claims.append({"text": c["text"], "status": sv["final_status"],
                       "label": V.status_label(sv["final_status"]), "refs": refs})
    label = "Verified" if V.status_tone(status) == "ok" else V.status_label(status)
    return {"question": fa.get("question") or "", "answer": fa.get("answer_text") or "", "status": status,
            "label": label, "abstained": abstained,
            "note": V.abstention_message(fa.get("abstention_reason"), True) if abstained else None,
            "claims": claims, "sources": sources, "date": date.today().isoformat()}


def file_stem(view: V.AnswerView) -> str:
    words = re.findall(r"[A-Za-z0-9]+", view.fa.get("question") or "")[:6]
    return "trustqa_" + ("_".join(words).lower() or "answer")


def to_markdown(view: V.AnswerView) -> str:
    x = answer_export(view)
    out = ["# TrustQA answer", "", f"**Question:** {x['question']}", "",
           f"**Verdict:** {x['label']} (`{x['status'] or 'unknown'}`)", ""]
    if x["abstained"]:
        out += [f"> {x['note']}", "", "**Unverified draft** (not confirmed by the documents):", ""]
    else:
        out += ["**Answer:**", ""]
    refs = "".join(f"[{s['n']}]" for s in x["sources"] if s["supports"])
    out += [x["answer"] + (f" {refs}" if refs else ""), ""]
    if x["claims"]:
        out += ["## Claims checked", ""]
        for c in x["claims"]:
            cites = " ".join(f"[{n}]" for n in c["refs"]) or "no citation"
            out.append(f"- **{c['label']}:** {c['text']} {cites}")
        out.append("")
    if x["sources"]:
        out += ["## Sources", ""]
        for s in x["sources"]:
            name = f"*{s['title']}*" + (f" ({s['filename']})" if s["filename"] else "")
            tag = "" if s["supports"] else " · does not support the claim"
            out.append(f"{s['n']}. {name}, page {s['page']}{tag}")
            if s["quote"]:
                out.append(f"   > {s['quote']}")
        out.append("")
    out += ["---", f"Exported from [TrustQA]({APP_URL}) on {x['date']}. Every claim was checked against the cited "
            "pages; scores are uncalibrated.", ""]
    return "\n".join(out)


PDF_CSS = """
* { font-family: sans-serif; }
body { font-size: 10.5pt; color: #1F1D1A; line-height: 1.45; }
h1 { font-size: 18pt; color: #C8442F; margin: 0 0 2pt 0; }
h2 { font-size: 12pt; margin: 14pt 0 4pt 0; color: #1F1D1A; }
.sub { font-size: 9pt; color: #6B665F; margin: 0 0 10pt 0; }
.label { font-size: 8.5pt; color: #6B665F; margin: 8pt 0 2pt 0; text-transform: uppercase; }
.q { font-size: 12pt; font-weight: bold; margin: 0; }
.a { font-size: 11pt; margin: 0; }
.ok { color: #177A4E; font-weight: bold; } .warn { color: #9A6700; font-weight: bold; }
.bad { color: #B3263E; font-weight: bold; } .neutral { color: #5F6670; font-weight: bold; }
.note { color: #9A6700; margin: 4pt 0; }
.raw { font-family: monospace; font-size: 8.5pt; color: #6B665F; }
li { margin: 0 0 6pt 0; }
.quote { color: #3C3934; font-style: italic; margin: 2pt 0 0 0; }
.foot { font-size: 8.5pt; color: #6B665F; margin-top: 16pt; }
"""


def to_html(view: V.AnswerView) -> str:
    x = answer_export(view)
    tone = V.status_tone(x["status"])
    h = [f'<h1>TrustQA answer</h1><p class="sub">Exported {x["date"]} · {escape(APP_URL)}</p>',
         f'<p class="label">Question</p><p class="q">{escape(x["question"])}</p>',
         f'<p class="label">Verdict</p><p><span class="{tone}">{escape(x["label"])}</span> '
         f'<span class="raw">{escape(x["status"] or "unknown")}</span></p>']
    if x["abstained"]:
        h.append(f'<p class="note">{escape(x["note"])}</p><p class="label">Unverified draft</p>')
    else:
        h.append('<p class="label">Answer</p>')
    refs = "".join(f"[{s['n']}]" for s in x["sources"] if s["supports"])
    h.append(f'<p class="a">{escape(x["answer"])}{" " + refs if refs else ""}</p>')
    if x["claims"]:
        h.append("<h2>Claims checked</h2><ul>")
        for c in x["claims"]:
            cites = " ".join(f"[{n}]" for n in c["refs"]) or "no citation"
            h.append(f'<li><span class="{V.status_tone(c["status"])}">{escape(c["label"])}:</span> '
                     f'{escape(c["text"])} {cites}</li>')
        h.append("</ul>")
    if x["sources"]:
        h.append("<h2>Sources</h2><ol>")
        for s in x["sources"]:
            tag = "" if s["supports"] else ' · <span class="bad">does not support the claim</span>'
            h.append(f'<li><b>{escape(s["title"])}</b>'
                     + (f' ({escape(s["filename"])})' if s["filename"] else "")
                     + f', page {s["page"]}{tag}'
                     + (f'<p class="quote">“{escape(s["quote"])}”</p>' if s["quote"] else "") + "</li>")
        h.append("</ol>")
    h.append('<p class="foot">Every claim was checked against the cited pages; scores are uncalibrated.</p>')
    return "<html><body>" + "".join(h) + "</body></html>"


def to_pdf(view: V.AnswerView) -> bytes:
    """An A4 PDF of the export, laid out by PyMuPDF's Story (no extra dependency)."""
    import io

    import pymupdf as fitz

    buf = io.BytesIO()
    story = fitz.Story(html=to_html(view), user_css=PDF_CSS)
    writer = fitz.DocumentWriter(buf)
    page, where = fitz.paper_rect("a4"), fitz.paper_rect("a4") + (54, 54, -54, -54)
    more = True
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()


def export_name(view: V.AnswerView, ext: str) -> str:
    return f"{file_stem(view)}.{ext}"


__all__ = ["answer_export", "to_markdown", "to_html", "to_pdf", "export_name"]

