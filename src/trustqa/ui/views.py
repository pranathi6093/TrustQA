"""Pure helpers that turn API JSON into display rows (no Streamlit, no model code).

Display honesty rules applied here:
* every score is labelled an "uncalibrated score"; nothing is formatted as a probability or a
  percentage confidence (NLI class probabilities are model outputs and are labelled as such);
* the semantic status and the quality-adjusted status are both shown when they differ, with the
  quality actions and reasons;
* a source region is highlighted only from recorded bounding boxes; when a box is missing the
  region is reported as unavailable.
"""

from __future__ import annotations

import re

import json
from typing import Any, Optional

from trustqa.api.display import OCR_QUALITY_CODES, SCORE_LABEL

STATUS_ICON = {"VERIFIED": "🟢", "PARTIALLY_SUPPORTED": "🟡", "INSUFFICIENT_EVIDENCE": "⚪",
               "SUPPORTED": "🟢", "CONTRADICTED": "🔴"}
STATUS_TEXT = {
    "VERIFIED": "Verified: every material claim is supported, every citation is valid, no unresolved conflict.",
    "PARTIALLY_SUPPORTED": "Partially supported: at least one claim is supported, but not all of them.",
    "INSUFFICIENT_EVIDENCE": "Insufficient evidence: the system abstains.",
}


def abstention_message(reason: Optional[str], has_claims: bool) -> str:
    """Plain-language abstention notice (the technical reason is shown in the checking details, not here). With
    claims, the model wrote a draft that the checks could not confirm; without, nothing in the documents answers."""
    if has_claims and "unresolved conflict" in (reason or ""):
        return "Your documents give different answers to this, so TrustQA shows both instead of picking one."
    if has_claims:
        return ("Your documents don't confirm this answer, so TrustQA won't state it as fact. The draft below is "
                "unverified.")
    return "This isn't covered in your documents. TrustQA only answers from the PDFs in your library."


def value_page(evidence: dict, value: Optional[str]) -> Optional[int]:
    """The page of ``evidence`` where ``value`` is written (first page when it can't be placed)."""
    from trustqa.textmatch import locate

    prov = evidence.get("provenance") or []
    text = (evidence.get("content") or {}).get("text_representation") or ""
    if value:
        i = text.find(value)
        span = (i, i + len(value)) if i >= 0 else locate(text, value, min_chars=1)
        if span:
            for p in prov:
                if p.get("char_start") is not None and p.get("char_end") is not None \
                        and p["char_start"] <= span[0] < p["char_end"]:
                    return p["page_num"]
    return prov[0]["page_num"] if prov else None


def value_sentence(evidence: dict, value: Optional[str]) -> Optional[str]:
    """The sentence (or table row) of ``evidence`` that contains ``value``, to highlight on the page."""
    text = (evidence.get("content") or {}).get("text_representation") or ""
    if not value:
        return None
    i = text.find(value)
    if i < 0:
        return value if len(value) >= 12 else None
    starts = [m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z(\[])|\n", text[:i])]
    start = starts[-1] if starts else 0
    m = re.search(r"(?<=[.!?])\s+(?=[A-Z(\[])|\n", text[i + len(value):])
    end = i + len(value) + m.start() if m else len(text)
    return text[start:end].strip() or None


def conflict_summary(view: "AnswerView") -> Optional[dict]:
    """One calm summary of the answer's UNRESOLVED conflicts: each distinct value once, with where it is written.
    None when there is no unresolved conflict."""
    rows: list[dict] = []
    seen: set[tuple] = set()
    for cf in view.fa.get("conflicts") or []:
        if cf.get("is_resolved"):
            continue
        vals = cf.get("values") or []
        for i, eid in enumerate(cf.get("evidence_ids") or []):
            e = view.evidence.get(eid)
            raw = vals[i] if i < len(vals) else None
            value = (raw or "").replace(" [other source]", "").replace(" [contradicting]", "").strip()
            if e is None or not value:
                continue
            page = value_page(e, value)
            key = (value, e["document"]["doc_id"], page)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"value": value, "title": doc_title(e["document"]), "filename": e["document"]["filename"],
                         "page": page, "evidence_id": eid, "quote": value_sentence(e, value)})
    if len({r["value"] for r in rows}) < 2:
        return None
    docs = {r["filename"] for r in rows}
    one = len(docs) == 1
    short = all(len(r["value"]) <= 32 for r in rows)
    if short:                                # numbers or short phrases: name them in the sentence
        where = ", ".join(f"{r['value']} (page {r['page']}" + ("" if one else f" of {r['title']}") + ")"
                          for r in rows)
        lead = f"{rows[0]['title']} reports different values: " if one else "Your documents report different values: "
    else:                                    # whole sentences: point to where, the rows quote them
        places = list(dict.fromkeys((r["title"], r["page"]) for r in rows))
        names = [f"page {p}" if one else f"{t} (page {p})" for t, p in places]
        where = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        lead = (f"{rows[0]['title']} says different things about this on " if one
                else "Your documents say different things about this: ")
    return {"rows": rows, "sentence": lead + where + ".", "one_document": one}


# Friendly labels shown NEXT TO the raw enum (the raw value always stays visible).
STATUS_LABEL = {
    "VERIFIED": "Verified", "PARTIALLY_SUPPORTED": "Partially supported", "INSUFFICIENT_EVIDENCE": "Insufficient evidence",
    "SUPPORTED": "Supported", "CONTRADICTED": "Contradicted",
    "indexed": "Indexed", "stale": "Stale", "not_indexed": "Not indexed",
    "REGISTERED": "Registered", "PROCESSING": "Processing", "PROCESSED": "Processed",
    "PROCESSED_WITH_WARNINGS": "Processed with warnings", "FAILED": "Failed", "DUPLICATE": "Duplicate",
    "REMOVED": "Removed",
}
# Meaning of a status for colour and icon: ok | warn | bad | neutral (never decoration).
STATUS_TONE = {
    "VERIFIED": "ok", "SUPPORTED": "ok", "PARTIALLY_SUPPORTED": "warn", "CONTRADICTED": "bad",
    "INSUFFICIENT_EVIDENCE": "neutral",
    "indexed": "ok", "stale": "warn", "not_indexed": "neutral",
    "PROCESSED": "ok", "PROCESSED_WITH_WARNINGS": "warn", "FAILED": "bad", "PROCESSING": "neutral",
    "REGISTERED": "neutral", "DUPLICATE": "neutral", "REMOVED": "neutral",
}


def status_label(status: Optional[str]) -> str:
    return STATUS_LABEL.get(status or "", status or "Unknown")


# Friendly titles for the hosted demo's papers (trustqa.cloud.DEMO_PAPERS); other files get a tidied name.
KNOWN_TITLES = {"attention_2017.pdf": "Attention Is All You Need", "bert_2018.pdf": "BERT",
                "gemma_2024.pdf": "Gemma", "llama2_2023.pdf": "Llama 2", "mistral_7b_2023.pdf": "Mistral 7B"}


# One line on what each hosted demo paper covers, so visitors know what they can ask about.
KNOWN_SUMMARIES = {
    "attention_2017.pdf": "The Transformer (2017): self-attention instead of recurrence, encoder-decoder layout, "
                          "WMT 2014 translation results.",
    "bert_2018.pdf": "BERT (2018): bidirectional pre-training with masked language modelling and next sentence "
                     "prediction; GLUE and SQuAD results.",
    "gemma_2024.pdf": "Gemma (2024): Google DeepMind's open 2B and 7B models, their architecture, training data and "
                      "benchmark results.",
    "llama2_2023.pdf": "Llama 2 (2023): Meta's open 7B-70B models, pretraining on 2 trillion tokens, chat "
                       "fine-tuning, RLHF and safety.",
    "mistral_7b_2023.pdf": "Mistral 7B (2023): grouped-query and sliding window attention; compared with Llama 2 "
                           "on reasoning, maths and code.",
}


def doc_summary(doc: dict) -> str:
    name = doc.get("filename") or ""
    pages = doc.get("page_count")
    return KNOWN_SUMMARIES.get(name) or (f"Your upload · {pages} page{'s' if pages != 1 else ''}" if pages
                                         else "Your upload")


def doc_title(doc: dict) -> str:
    """A readable document title for lists: a known title, else the file name without extension or
    underscores (the file name itself stays visible elsewhere)."""
    name = doc.get("filename") or ""
    if name in KNOWN_TITLES:
        return KNOWN_TITLES[name]
    stem = name[:-4] if name.lower().endswith(".pdf") else name
    return stem.replace("_", " ").replace("-", " ").strip() or name


def status_tone(status: Optional[str]) -> str:
    return STATUS_TONE.get(status or "", "neutral")


def kv_rows(data: Optional[dict]) -> list[dict]:
    """Two-column ``field`` / ``value`` rows for a former JSON block. Values are strings (nested
    structures as compact JSON) so the table has one column type; nothing is dropped."""
    rows = []
    for k, v in (data or {}).items():
        if isinstance(v, (dict, list, tuple)):
            value = json.dumps(v, ensure_ascii=False, default=str)
        elif v is None:
            value = "null"
        else:
            value = str(v)
        rows.append({"field": str(k), "value": value})
    return rows


def fmt_score(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.3f} ({SCORE_LABEL})"


def fmt_raw(x: Optional[float], digits: int = 4) -> Optional[str]:
    return None if x is None else f"{x:.{digits}f}"


def status_badge(status: Optional[str]) -> str:
    return f"{STATUS_ICON.get(status or '', '⚪')} {status or 'unknown'}"


# --------------------------------------------------------------------------- answer structure
class AnswerView:
    """Index over one AskResult JSON (``job.result`` of an ask job)."""

    def __init__(self, result: dict) -> None:
        self.result = result
        self.report = result["report"]
        self.fa = self.report["final_answer"]
        self.evidence = {e["evidence_id"]: e for e in self.fa.get("evidence", [])}
        self.verifications = {v["claim_id"]: v for v in self.fa.get("verifications", [])}
        self.citations = {c["citation_id"]: c for c in self.fa.get("citations", [])}
        self.claim_reports = {c["claim_id"]: c for c in self.report.get("claims", [])}
        aliases = (result.get("generation") or {}).get("evidence_aliases") or {}
        self.alias_of = {v: k for k, v in aliases.items()}

    def label(self, evidence_id: str) -> str:
        e = self.evidence.get(evidence_id)
        alias = self.alias_of.get(evidence_id)
        if e is None:
            return f"{alias or evidence_id} (not retrieved)"
        pages = sorted({p["page_num"] for p in e["provenance"]})
        return f"{alias + ' · ' if alias else ''}{e['document']['filename']} p.{','.join(map(str, pages))}"

    def claims(self) -> list[dict]:
        return list(self.fa.get("claims", []))

    def claim_citations(self, claim_id: str) -> list[dict]:
        v = self.verifications.get(claim_id) or {}
        return [self.citations[c] for c in v.get("citation_ids", []) if c in self.citations]


def claim_status_view(claim_report: Optional[dict], verification: Optional[dict]) -> dict:
    """Final vs semantic status, quality actions and both uncalibrated scores."""
    rep = claim_report or {}
    final = (verification or {}).get("status") or rep.get("status")
    semantic = rep.get("semantic_status", final)
    return {"final_status": final, "semantic_status": semantic, "differs": semantic != final,
            "quality_aware": rep.get("quality_aware"), "quality_actions": list(rep.get("quality_actions", [])),
            "quality_reasons": list(rep.get("quality_reasons", [])), "score": rep.get("score"),
            "semantic_score": rep.get("semantic_score"), "quality": rep.get("quality", {})}


def evidence_rows(evidence: list[dict], aliases: Optional[dict[str, str]] = None) -> list[dict]:
    alias_of = {v: k for k, v in (aliases or {}).items()}
    rows = []
    for e in sorted(evidence, key=lambda x: x["scores"]["final_rank"]):
        s = e["scores"]
        rows.append({
            "final rank": s["final_rank"], "alias": alias_of.get(e["evidence_id"]),
            "document": e["document"]["filename"], "pages": ",".join(str(p) for p in
                                                                     sorted({p["page_num"] for p in e["provenance"]})),
            "type": e["content"]["type"],
            "dense rank": s.get("dense_rank"), "dense score": fmt_raw(s.get("dense_score")),
            "bm25 rank": s.get("bm25_rank"), "bm25 score": fmt_raw(s.get("bm25_score")),
            "rrf rank": s.get("rrf_rank"), "rrf score": fmt_raw(s.get("rrf_score"), 5),
            "rerank rank": s.get("rerank_rank"), "rerank score": fmt_raw(s.get("rerank_score")),
            "evidence_id": e["evidence_id"], "chunk_id": e["chunk_id"],
        })
    return rows


def nli_rows(verification: dict, view: AnswerView) -> list[dict]:
    rows = []
    for n in verification.get("nli_results", []):
        sc = n.get("scores", {})
        rows.append({"evidence": " + ".join(view.label(i) for i in n["evidence_ids"]),
                     "premise strategy": n.get("premise_strategy"), "label": n.get("label"),
                     "P(entailment)": fmt_raw(sc.get("entailment")), "P(neutral)": fmt_raw(sc.get("neutral")),
                     "P(contradiction)": fmt_raw(sc.get("contradiction")),
                     "premise truncated": n.get("premise_truncated"), "model": n.get("model_id")})
    return rows


def numeric_check_view(check: dict, view: Optional[AnswerView] = None) -> dict:
    operands = [{"value": o.get("value"), "raw text": o.get("raw_text"), "unit": o.get("unit"),
                 "evidence": view.label(o["evidence_id"]) if view else o.get("evidence_id"),
                 "page": o.get("page_num"), "table": o.get("table_id"), "row": o.get("row"), "col": o.get("col"),
                 "period": o.get("period")} for o in check.get("operands", [])]
    outcome = {True: "match", False: "MISMATCH", None: "not evaluated"}[check.get("matches")]
    return {"formula": check.get("formula"), "computed": check.get("computed_value"),
            "computed unit": check.get("computed_unit"), "claimed": check.get("claimed_value"),
            "claimed unit": check.get("claimed_unit"), "units consistent": check.get("units_consistent"),
            "tolerance (abs / rel)": f"{check.get('abs_tolerance', 0)} / {check.get('rel_tolerance', 0)}",
            "outcome": outcome, "operands": operands, "notes": list(check.get("notes", []))}


def number_trace(verification: dict) -> list[str]:
    return [t for t in verification.get("decision_trace", []) if t.startswith("numbers:")]


def citation_rows(citations: list[dict], view: Optional[AnswerView] = None) -> list[dict]:
    rows = []
    for c in citations:
        v = c.get("validation") or {}
        rows.append({"citation": c["citation_id"],
                     "evidence": view.label(c["evidence_id"]) if view else c["evidence_id"],
                     "page": c.get("page_num"), "valid": v.get("is_valid"),
                     "evidence exists": v.get("evidence_exists"), "document exists": v.get("document_exists"),
                     "page exists": v.get("page_exists"), "page matches evidence": v.get("page_matches_evidence"),
                     "region contains evidence": v.get("region_contains_evidence"),
                     "supports claim": v.get("supports_claim"), "stale": v.get("is_stale"),
                     "failure reasons": "; ".join(v.get("failure_reasons", []))})
    return rows


def conflict_view(conflict: dict, view: AnswerView) -> dict:
    sources = []
    for i, eid in enumerate(conflict.get("evidence_ids", [])):
        e = view.evidence.get(eid)
        vals, periods, units = conflict.get("values", []), conflict.get("periods", []), conflict.get("units", [])
        sources.append({"source": view.label(eid), "document": e["document"]["filename"] if e else None,
                        "pages": sorted({p["page_num"] for p in e["provenance"]}) if e else [],
                        "value (verbatim)": vals[i] if i < len(vals) else None,
                        "period": periods[i] if i < len(periods) else None,
                        "unit": units[i] if i < len(units) else None, "evidence_id": eid})
    return {"conflict_id": conflict.get("conflict_id"), "attribute": conflict.get("attribute"),
            "resolved": conflict.get("is_resolved"), "resolution": conflict.get("resolution"), "sources": sources}


def warning_rows(warnings: list[dict]) -> list[dict]:
    return [{"code": w["code"], "severity": w.get("severity"), "page": w.get("page_num"),
             "component": w.get("component"), "message": w.get("message")} for w in warnings]


def ocr_quality_rows(evidence: list[dict]) -> list[dict]:
    """OCR facts and OCR-quality warnings of each retrieved evidence item (raw OCR scores, uncalibrated)."""
    rows = []
    for e in evidence:
        for p in e["provenance"]:
            codes = [w["code"] for w in p.get("extraction_warnings", []) if w["code"] in OCR_QUALITY_CODES]
            is_ocr = p.get("extraction_method") in ("docling_ocr", "tesseract_ocr")
            if is_ocr or codes:
                conf = p.get("ocr_confidence")
                rows.append({"document": e["document"]["filename"], "page": p["page_num"],
                             "method": p.get("extraction_method"),
                             "raw OCR score": "not recorded" if conf is None else f"{conf:.3f} (uncalibrated)",
                             "OCR warnings": ", ".join(codes), "evidence_id": e["evidence_id"]})
    return rows


# --------------------------------------------------------------------------- source viewer
def viewer_target(evidence: dict, page_num: Optional[int] = None) -> dict:
    """What the source viewer may draw for one evidence item on one page.

    ``boxes`` are recorded provenance bboxes only. ``region`` is ``available`` (every piece on the page
    has a box), ``partial`` (some pieces lack one; only the recorded ones are drawn) or ``unavailable``."""
    pages = sorted({p["page_num"] for p in evidence["provenance"]})
    page = page_num if page_num in pages else pages[0]
    on_page = [p for p in evidence["provenance"] if p["page_num"] == page]
    boxes = [p["bbox"] for p in on_page if p.get("bbox")]
    region = "available" if boxes and len(boxes) == len(on_page) else ("partial" if boxes else "unavailable")
    return {"doc_id": evidence["document"]["doc_id"], "filename": evidence["document"]["filename"], "page": page,
            "pages": pages, "boxes": boxes, "region": region, "passage": evidence["content"]["text_representation"],
            "evidence_id": evidence["evidence_id"]}


def generation_rows(meta: Optional[dict]) -> dict[str, Any]:
    if not meta:
        return {}
    x = meta.get("extra_params", {})
    return {"provider": meta.get("provider"), "model": meta.get("model_id"),
            "model digest": x.get("model_digest"), "prompt version": meta.get("prompt_version"),
            "temperature": meta.get("temperature"), "seed": x.get("seed"), "input tokens": meta.get("input_tokens"),
            "output tokens": meta.get("output_tokens"), "LLM calls": x.get("llm_calls"),
            "cache hits": x.get("cache_hits")}
