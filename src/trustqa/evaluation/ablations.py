"""The 11 planned ablations as NAMED VARIANTS of one pipeline, plus their runtime estimates (Phase 8).

A variant = (workspace, config overrides, kind). Everything not named in the overrides is the
default configuration of the complete system (``trustqa_full``), so each comparison changes one
factor:

kind
  ``full``           retrieve -> generate (D-01 LLM) -> verify, from scratch in the variant's workspace.
  ``basic_rag``      retrieve (dense, same final evidence count) -> one plain-prompt LLM call; no claims,
                     no verification (spec §12.4 fairness: same LLM, same retrieval budget).
  ``verify_replay``  NO LLM call: re-verify the base variant's saved evidence + generated answer with a
                     different verification configuration (ablations 6/7 and the quality_aware comparison).
  ``derived``        NO model at all: a deterministic view of the base variant's saved outputs (no
                     verification, no abstention, unvalidated citations).

workspace
  Documents are processed once per workspace (``workspace.py``); ablations that change parsing
  (2, 5, 10) or the corpus (11) or the index text (D-25) get their own workspace, everything else
  reuses ``docling``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

Kind = Literal["full", "basic_rag", "verify_replay", "derived"]
BASE = "trustqa_full"


@dataclass(frozen=True)
class WorkspaceSpec:
    name: str
    parser: Literal["docling", "pymupdf"] = "docling"
    derive_from: Optional[str] = None          # copy this workspace's extraction outputs, then transform
    transform: Optional[Literal["flatten_tables", "degrade_ocr", "exclude_documents"]] = None
    overrides: dict = field(default_factory=dict)   # config overrides that affect ingestion / index
    description: str = ""


WORKSPACES: dict[str, WorkspaceSpec] = {w.name: w for w in [
    WorkspaceSpec("docling", description="layout-aware extraction (Docling + pinned Tesseract), V1 default"),
    WorkspaceSpec("pymupdf", parser="pymupdf", description="basic extraction baseline (PyMuPDF text + ruling-line "
                                                           "tables, Tesseract only where needed)"),
    WorkspaceSpec("docling_flat_tables", derive_from="docling", transform="flatten_tables",
                  description="Docling extraction with every table replaced by plain linearised text (no "
                              "structured cells), then re-chunked and re-indexed"),
    WorkspaceSpec("docling_degraded_ocr", transform="degrade_ocr",
                  description="the selected documents rasterised and degraded (lower DPI, blur, noise, JPEG), "
                              "re-ingested with Docling OCR; the other documents copied from 'docling'"),
    WorkspaceSpec("docling_consistent", derive_from="docling", transform="exclude_documents",
                  description="the 'docling' workspace without the dataset's conflicting documents"),
    WorkspaceSpec("docling_section_path", derive_from="docling",
                  overrides={"retrieval": {"index_section_path": True}},
                  description="same extraction, section path prefixed to the indexed text (D-25)"),
]}


@dataclass(frozen=True)
class Variant:
    name: str
    title: str
    kind: Kind
    workspace: str = "docling"
    overrides: dict = field(default_factory=dict)      # TrustQAConfig overrides (query time)
    base: Optional[str] = None                         # replay / derived source variant
    numbers: bool = True                               # verify_replay: numerical verification on/off
    derive: Optional[Literal["no_verification", "no_abstention", "citations_unvalidated"]] = None
    default_categories: Optional[tuple[str, ...]] = None   # suggested question subset (runtime)
    llm_calls_per_question: float = 1.0
    description: str = ""

    def config_overrides(self) -> dict:
        ov = copy.deepcopy(WORKSPACES[self.workspace].overrides)
        for k, v in self.overrides.items():
            ov.setdefault(k, {}).update(v)
        return ov


VARIANTS: dict[str, Variant] = {v.name: v for v in [
    Variant(BASE, "Complete TrustQA", "full",
            description="hybrid retrieval (dense + BM25 + RRF + rerank, 5 evidence), D-01 LLM, NLI + numbers + "
                        "citation validation + contradiction checks + evidence-based abstention"),
    Variant("basic_rag", "Basic RAG baseline", "basic_rag",
            overrides={"retrieval": {"use_bm25": False, "use_reranker": False}},
            description="dense top-5 (same final evidence count as TrustQA), plain prompt, same LLM and decoding "
                        "settings, no claims, no verification"),
    Variant("parsing_basic", "Basic parsing (PyMuPDF)", "full", workspace="pymupdf"),
    Variant("retrieval_dense", "Dense retrieval only", "full", overrides={"retrieval": {"use_bm25": False}}),
    Variant("retrieval_bm25", "BM25 retrieval only", "full", overrides={"retrieval": {"use_dense": False}}),
    Variant("retrieval_no_rerank", "Hybrid retrieval without reranking", "full",
            overrides={"retrieval": {"use_reranker": False}}),
    Variant("tables_flattened", "Flattened tables", "full", workspace="docling_flat_tables",
            default_categories=("table_numerical",)),
    Variant("verify_nli_only", "NLI-only verification (no numerical verification)", "verify_replay", base=BASE,
            numbers=False, llm_calls_per_question=0.0),
    Variant("no_verification", "No verification", "derived", base=BASE, derive="no_verification",
            llm_calls_per_question=0.0,
            description="the generator's answer and citations as is; abstains only when the generator did"),
    Variant("citations_unvalidated", "Generated citations without ground-truth validation", "derived", base=BASE,
            derive="citations_unvalidated", llm_calls_per_question=0.0),
    Variant("no_abstention", "No evidence-based abstention", "derived", base=BASE, derive="no_abstention",
            llm_calls_per_question=0.0,
            description="the verified pipeline, but the generated answer is always delivered"),
    Variant("ocr_degraded", "Degraded OCR input", "full", workspace="docling_degraded_ocr",
            default_categories=("scanned",)),
    Variant("corpus_consistent", "Consistent corpus (conflicting documents removed)", "full",
            workspace="docling_consistent", default_categories=("conflicting",)),
    # extras carried over from earlier phases (not among the 11)
    Variant("quality_aware_off", "Extraction quality recorded only (quality_aware=false)", "verify_replay", base=BASE,
            overrides={"verification": {"quality_aware": False}}, llm_calls_per_question=0.0,
            description="Known issue 30 / D-34: controlled comparison of quality-aware verification"),
    Variant("index_section_path", "Section path in the indexed text", "full", workspace="docling_section_path",
            description="D-25 deferred ablation"),
    # the hosted demo (https://trust-q-a.streamlit.app): run with TRUSTQA_CONFIG=configs/cloud.yaml, which sets
    # the same LLM, reranker and NLI models as the live app (.github/workflows/eval-live.yml)
    Variant("live_demo", "Hosted demo profile (configs/cloud.yaml)", "full", workspace="pymupdf",
            description="the complete pipeline exactly as deployed: PyMuPDF parsing and the cloud.yaml models"),
    Variant("live_demo_no_verification", "Hosted demo profile without verification", "derived", base="live_demo",
            derive="no_verification", llm_calls_per_question=0.0,
            description="the hosted demo's generated answers and citations as is, before verification"),
]}


@dataclass(frozen=True)
class Ablation:
    number: int
    title: str
    variants: tuple[str, ...]          # first = reference / "without", last = "with"
    changes: str                       # exactly what differs; everything else is held fixed (spec §12.4)
    note: str = ""


_FIXED = ("Held fixed: corpus, questions, gold, evaluation protocol, chunking (300/800/80 parents, 448-token "
          "children), embedding/reranker/NLI models, the D-01 LLM with its digest and decoding settings.")
ABLATIONS: list[Ablation] = [
    Ablation(1, "Basic RAG vs complete TrustQA", ("basic_rag", BASE),
             "basic_rag changes FIVE components at once: (1) retrieval = dense only (no BM25, no RRF fusion, no "
             "cross-encoder reranking), same final evidence count 5 and same context budget; (2) prompt = plain "
             "'baseline-rag-v1' (no evidence aliases, no extraction-quality notes, no claim/citation/conflict "
             "fields), one LLM call; (3) no claims or citations; (4) no verification (no NLI, numbers, citation "
             "validation, contradiction checks); (5) abstention only when the model writes INSUFFICIENT_EVIDENCE. "
             "Same corpus/workspace, questions, LLM, digest and decoding settings. Differences cannot be attributed "
             "to one component; ablations 3, 4 and 6 separate them. " + _FIXED),
    Ablation(2, "Basic parsing vs layout-aware extraction", ("parsing_basic", BASE),
             "Changes only the parser (PyMuPDF baseline instead of Docling; Tesseract where needed), hence the "
             "extraction, chunks and index. " + _FIXED),
    Ablation(3, "Dense vs BM25 vs hybrid retrieval", ("retrieval_dense", "retrieval_bm25", BASE),
             "Changes only which first-stage retrievers run (dense only / BM25 only / both + RRF); the reranker and "
             "everything downstream are unchanged. " + _FIXED),
    Ablation(4, "No reranking vs reranking", ("retrieval_no_rerank", BASE),
             "Changes only the reranker (off: the first 5 RRF results are kept). " + _FIXED),
    Ablation(5, "Flattened vs structured tables", ("tables_flattened", BASE),
             "Changes only the table representation: tables linearised to plain text (no cells, headers, units or "
             "parsed values), re-chunked and re-indexed; same Docling extraction otherwise. " + _FIXED),
    Ablation(6, "No verification vs NLI verification", ("no_verification", "verify_nli_only"),
             "Same saved evidence and generated answers; changes only whether NLI verification (without numbers) "
             "runs; without it the generator's answer, citations and own abstention are delivered as is. " + _FIXED),
    Ablation(7, "NLI vs NLI + numerical verification", ("verify_nli_only", BASE),
             "Same saved evidence and generated answers; changes only whether the deterministic numerical "
             "validator runs (off: numerical claims are judged by NLI). " + _FIXED),
    Ablation(8, "Generated citations vs ground-truth citation validation", ("citations_unvalidated", BASE),
             "Same outputs; changes only whether citations are filtered by validation against the stored pages. "
             + _FIXED),
    Ablation(9, "No abstention vs evidence-based abstention", ("no_abstention", BASE),
             "Same outputs; changes only whether verification-based abstention withholds the answer. " + _FIXED),
    Ablation(10, "Clean OCR vs degraded OCR", (BASE, "ocr_degraded"),
             "Changes only the input images of the selected documents (rasterised 110 dpi, blur, noise, JPEG) and "
             "therefore their OCR. " + _FIXED,
             note="the degraded documents are chosen without gold data: the dataset manifest's degrade_documents, "
                  "else every document with a SCANNED or MIXED page in the docling workspace"),
    Ablation(11, "Consistent vs conflicting documents", ("corpus_consistent", BASE),
             "Changes only the corpus: the manifest's conflicting_documents removed (consistent) vs present. "
             "Questions, models and settings are unchanged.",
             note="the complete corpus contains the conflicting documents; the consistent corpus excludes the "
                  "dataset manifest's conflicting_documents"),
    Ablation(101, "Extra: quality_aware off vs on (Known issue 30)", ("quality_aware_off", BASE),
             "Same saved outputs; changes only verification.quality_aware. " + _FIXED),
    Ablation(102, "Extra: section path in the indexed text (D-25)", (BASE, "index_section_path"),
             "Changes only retrieval.index_section_path (the indexed text, hence the index). " + _FIXED),
]


def required_variants(names: list[str]) -> list[str]:
    """``names`` plus every base variant they replay or derive from, bases first."""
    out: list[str] = []

    def add(n: str) -> None:
        if n not in VARIANTS:
            raise KeyError(f"unknown variant {n!r}; known: {sorted(VARIANTS)}")
        v = VARIANTS[n]
        if v.base:
            add(v.base)
        if n not in out:
            out.append(n)
    for n in names:
        add(n)
    return out


def required_workspaces(variant_names: list[str]) -> list[str]:
    out: list[str] = []

    def add(w: str) -> None:
        spec = WORKSPACES[w]
        if spec.derive_from:
            add(spec.derive_from)
        if spec.transform == "degrade_ocr":
            add("docling")          # the non-degraded documents are copied from it
        if w not in out:
            out.append(w)
    for n in variant_names:
        v = VARIANTS[n]
        if v.kind in ("full", "basic_rag"):
            add(v.workspace)
    return out


# --------------------------------------------------------------------------- runtime estimates
# Measured on the target laptop (PROJECT_STATE §7.2-§7.7) unless marked ASSUMPTION. Seconds.
COSTS: dict[str, tuple[float, float, str]] = {
    # name: (low, high, source)
    "retrieval": (8.0, 11.0, "measured 8.3-10.8 s per later question with models reloaded per question (§7.5); "
                             "9.3 s in the real API run (§7.6)"),
    "retrieval_first": (35.0, 41.0, "measured first query incl. model load 34.8-41.4 s (§7.2, §7.5)"),
    "generation": (45.0, 80.0, "measured 43.6-75.6 s per uncached answer call incl. model load (§7.4, §7.6)"),
    "verification": (8.0, 40.0, "measured 10.5 s (6 NLI pairs, §7.6); 0.4-2.5 s wall per NLI pair (§7.5); "
                                "~10-15 pairs per question assumed"),
    "nli_load": (4.0, 54.0, "measured 4.1-4.7 s warm, 53.5 s cold first load (§7.5)"),
    "docling_page": (2.0, 6.0, "measured ~2-6 s per synthetic page on CPU (D-05, §7.1)"),
    "docling_first": (40.0, 70.0, "measured 39.4 s first document incl. model load (§7.1)"),
    "ocr_page": (10.0, 30.0, "ASSUMPTION: Docling + Tesseract on a full scanned page at 300 dpi; not measured on "
                             "real scans"),
    "pymupdf_page": (0.2, 1.0, "ASSUMPTION: PyMuPDF baseline (no layout model); Tesseract adds ocr_page on "
                               "scanned pages"),
    "index_page": (0.3, 1.5, "ASSUMPTION from §7.2-§7.3: gate + embed ~13-28 s for 7 small documents"),
}
USER_GUIDE_PER_QUESTION = (90.0, 120.0, "user guidance: ~1.5-2 min per question on this laptop")


def _r(low: float, high: float) -> dict:
    return {"low_s": round(low, 1), "high_s": round(high, 1)}


def estimate_variant(name: str, n_questions: int, *, pages: int = 0, scanned_pages: int = 0,
                     workspace_ready: bool = False) -> dict[str, Any]:
    """Wall-time range for one variant (ingestion of a new workspace + questions)."""
    v = VARIANTS[name]
    lo = hi = 0.0
    parts: dict[str, dict] = {}
    if v.kind in ("full", "basic_rag") and not workspace_ready:
        ws = WORKSPACES[v.workspace]
        if ws.derive_from and ws.transform != "degrade_ocr":
            il = pages * COSTS["index_page"][0]
            ih = pages * COSTS["index_page"][1]
        elif ws.parser == "pymupdf":
            il = pages * (COSTS["pymupdf_page"][0] + COSTS["index_page"][0]) + scanned_pages * COSTS["ocr_page"][0]
            ih = pages * (COSTS["pymupdf_page"][1] + COSTS["index_page"][1]) + scanned_pages * COSTS["ocr_page"][1]
        else:
            ocr_pages = scanned_pages
            il = COSTS["docling_first"][0] + pages * (COSTS["docling_page"][0] + COSTS["index_page"][0]) \
                + ocr_pages * COSTS["ocr_page"][0]
            ih = COSTS["docling_first"][1] + pages * (COSTS["docling_page"][1] + COSTS["index_page"][1]) \
                + ocr_pages * COSTS["ocr_page"][1]
        parts["ingestion_and_index"] = _r(il, ih)
        lo, hi = lo + il, hi + ih
    if v.kind == "full":
        ql = COSTS["retrieval"][0] + COSTS["generation"][0] + COSTS["verification"][0]
        qh = COSTS["retrieval"][1] + COSTS["generation"][1] + COSTS["verification"][1]
        ql, qh = max(ql, USER_GUIDE_PER_QUESTION[0]), max(qh, USER_GUIDE_PER_QUESTION[1])
    elif v.kind == "basic_rag":
        ql = COSTS["retrieval"][0] * 0.3 + COSTS["generation"][0]
        qh = COSTS["retrieval"][1] * 0.3 + COSTS["generation"][1]
    elif v.kind == "verify_replay":
        ql, qh = COSTS["verification"][:2]
    else:
        ql = qh = 0.05
    parts["per_question"] = _r(ql, qh)
    parts["questions"] = _r(ql * n_questions, qh * n_questions)
    if v.kind in ("full", "verify_replay"):
        parts["model_loads"] = _r(COSTS["retrieval_first"][0] if v.kind == "full" else 0, COSTS["nli_load"][1])
        lo += parts["model_loads"]["low_s"]
        hi += parts["model_loads"]["high_s"]
    lo += ql * n_questions
    hi += qh * n_questions
    return {"variant": name, "kind": v.kind, "workspace": v.workspace if v.kind in ("full", "basic_rag") else None,
            "questions": n_questions, "llm_calls": int(round(v.llm_calls_per_question * n_questions)),
            "parts": parts, "total": _r(lo, hi)}


def estimate_plan(variant_names: list[str], n_questions: dict[str, int], *, pages: int, scanned_pages: int,
                  ready_workspaces: tuple[str, ...] = ()) -> dict[str, Any]:
    rows = []
    seen_ws = set(ready_workspaces)
    for n in required_variants(variant_names):
        v = VARIANTS[n]
        ws_ready = v.workspace in seen_ws if v.kind in ("full", "basic_rag") else True
        rows.append(estimate_variant(n, n_questions.get(n, 0), pages=pages, scanned_pages=scanned_pages,
                                     workspace_ready=ws_ready))
        if v.kind in ("full", "basic_rag"):
            seen_ws.add(v.workspace)
    lo = sum(r["total"]["low_s"] for r in rows)
    hi = sum(r["total"]["high_s"] for r in rows)
    return {"rows": rows, "total": _r(lo, hi), "llm_calls": sum(r["llm_calls"] for r in rows),
            "sources": {k: v[2] for k, v in COSTS.items()} | {"per_question_floor": USER_GUIDE_PER_QUESTION[2]},
            "note": "ESTIMATES, not measurements; ranges from earlier measured stages and stated assumptions. Real "
                    "documents may be longer and slower; paging under low RAM (Known issues 22, 39) can multiply "
                    "any stage."}


PROPOSED_SCHEDULE = [
    ("S0", "validate gold + build the 'docling' workspace (ingest + index all documents)", ["(workspace docling)"]),
    ("S1", "smoke test: trustqa_full on 6 questions (one per category), then evaluate", [BASE]),
    ("S2", "trustqa_full on all 50 questions; derived views 6/8/9 come free", [BASE, "no_verification",
                                                                               "citations_unvalidated",
                                                                               "no_abstention"]),
    ("S3", "verification-only replays (no LLM): ablation 7 and quality_aware_off", ["verify_nli_only",
                                                                                   "quality_aware_off"]),
    ("S4", "retrieval ablations 3/4 as RETRIEVAL ONLY first (--until retrieval): retrieval metrics without any "
           "LLM call", ["retrieval_dense", "retrieval_bm25", "retrieval_no_rerank"]),
    ("S5", "basic RAG baseline (ablation 1), all questions", ["basic_rag"]),
    ("S6", "re-ingestion ablations on their category subsets: 5 (tables), 10 (scanned), 11 (conflicting)",
     ["tables_flattened", "ocr_degraded", "corpus_consistent"]),
    ("S7", "ablation 2 (PyMuPDF parsing) on all questions", ["parsing_basic"]),
    ("S8", "optional: full generation for ablations 3/4 and the D-25 extra if S4 shows retrieval differences",
     ["retrieval_dense", "retrieval_bm25", "retrieval_no_rerank", "index_section_path"]),
    ("L1", "hosted demo profile on all questions (TRUSTQA_CONFIG=configs/cloud.yaml)",
     ["live_demo", "live_demo_no_verification"]),
]
