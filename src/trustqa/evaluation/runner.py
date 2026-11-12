"""Evaluation runner (Phase 8): a script-level driver of the library pipeline, NOT the API.

Layout of a run (``data/eval/runs/<run_id>/``)::

    manifest.json                    run id, git commit + dirty files, platform, package versions,
                                     dataset (gold PATH and SHA-256 only, never its contents), workspaces,
                                     per-variant configuration hash and model ids/revisions/digests,
                                     and every invocation (argv, variants, questions, until)
    <variant>/config.json            the full TrustQAConfig used by the variant (frozen on first use)
    <variant>/questions/<qid>.json   raw per-question output (evidence, retrieval diagnostics, generated
                                     answer with claims and LLM usage, VerificationReport with statuses,
                                     NLI, numerical checks, citations, conflicts, decision traces, timings,
                                     errors)

Resumable and crash-safe: each question is saved atomically after EACH stage (retrieval, generation,
verification). A re-run skips finished questions, continues a question from its last saved stage, and
re-tries failed questions only with ``retry_errors``. A changed configuration for an existing variant
is refused (start a new run id instead), so one run never mixes settings.

Gold separation: the runner receives ``RunQuestion`` objects (id, question text, category, tags)
from ``load_run_questions``; gold answers and evidence locations are not loaded into it at all.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from trustqa.config import REPO_ROOT, TrustQAConfig
from trustqa.evaluation.ablations import VARIANTS, Variant, required_variants
from trustqa.evaluation.gold import RunQuestion, load_gold, run_questions
from trustqa.evaluation.views import build_view
from trustqa.evaluation.workspace import (
    DatasetManifest,
    Models,
    Workspace,
    WorkspaceBuilder,
    atomic_write_json,
    read_json,
)
from trustqa.exceptions import TrustQAError
from trustqa.logging_utils import get_logger

log = get_logger("evaluation.runner")

OUTPUT_SCHEMA = "trustqa-eval-output-1.0"
RUN_SCHEMA = "trustqa-eval-run-1.0"
STAGES = ("retrieval", "generation", "verification")
PACKAGES = ("torch", "transformers", "sentence-transformers", "faiss-cpu", "rank-bm25", "docling", "docling-core",
            "pymupdf", "pytesseract", "numpy", "pydantic", "httpx")


def load_run_questions(gold_path: Path) -> list[RunQuestion]:
    """The gold file -> question ids and texts ONLY. Refuses an invalid gold file."""
    golds, issues = load_gold(gold_path)
    errors = [str(i) for i in issues if i.level == "error"]
    if errors:
        raise TrustQAError("the gold file has errors; run scripts/validate_gold.py first: " + "; ".join(errors[:5]))
    ids = [g.question_id for g in golds]
    if len(ids) != len(set(ids)):
        raise TrustQAError("duplicate question_id in the gold file")
    return run_questions(golds)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_info(root: Path = REPO_ROOT) -> dict[str, Any]:
    def git(*args) -> Optional[str]:
        try:
            r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status) if status is not None else None,
            "changed_files": status.splitlines()[:200] if status else []}


def environment_info() -> dict[str, Any]:
    from importlib import metadata

    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    tess = None
    try:
        from trustqa.environment import check_tesseract

        st = check_tesseract()
        tess = getattr(st, "version", None)
    except Exception:  # informational only
        pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "packages": versions, "tesseract": tess}


def config_hash(cfg: TrustQAConfig) -> str:
    return hashlib.sha256(json.dumps(cfg.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


def _comparable_config(cfg: TrustQAConfig) -> dict:
    """Configuration without machine-specific paths (for the frozen-config check)."""
    d = cfg.model_dump(mode="json")
    d.pop("paths", None)
    return d


def _model_ids(cfg: TrustQAConfig) -> dict[str, Any]:
    return {"llm": {"provider": cfg.generation.provider, "model_id": cfg.generation.model_id,
                    "configured_digest": cfg.generation.model_digest, "prompt_version": cfg.generation.prompt_version},
            "embedder": cfg.models.embedding.model_dump(mode="json"),
            "reranker": cfg.models.reranker.model_dump(mode="json") if cfg.retrieval.use_reranker else None,
            "nli": cfg.models.nli.model_dump(mode="json")}


class _NoNumbers:
    """Numerical verification switched off (ablation 7): every claim is judged by NLI alone."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg

    def operands(self, evidence):
        return {}

    def check_claim(self, claim, cited, operands):
        from trustqa.verification.numerical_validator import ClaimNumericResult

        return ClaimNumericResult(claim.claim_id, trace=["numerical verification disabled (ablation 7)"])


class EvalRunner:
    def __init__(self, run_dir: Path, dataset: DatasetManifest, *, workspace_root: Path,
                 models: Optional[Models] = None, base_overrides: Optional[dict] = None,
                 env: Optional[dict] = None, progress: Callable[[str], None] = print) -> None:
        self.run_dir = Path(run_dir)
        self.dataset = dataset
        self.models = models or Models()
        self.builder = WorkspaceBuilder(workspace_root, dataset, base_overrides=base_overrides, env=env,
                                        models=self.models)
        self.progress = progress
        self._questions: Optional[list[RunQuestion]] = None
        self._clients: dict[str, Any] = {}
        self._retrievers: dict[str, Any] = {}

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    @property
    def questions(self) -> list[RunQuestion]:
        if self._questions is None:
            self._questions = load_run_questions(self.dataset.gold)
        return self._questions

    def out_path(self, variant: str, qid: str) -> Path:
        return self.run_dir / variant / "questions" / f"{qid}.json"

    def load_output(self, variant: str, qid: str) -> Optional[dict]:
        return read_json(self.out_path(variant, qid))

    def outputs(self, variant: str) -> list[dict]:
        d = self.run_dir / variant / "questions"
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))] if d.exists() else []

    # ------------------------------------------------------------------ selection
    def select(self, variant: Variant, *, question_ids: Optional[Sequence[str]] = None,
               categories: Optional[Sequence[str]] = None, default_subsets: bool = False,
               limit: Optional[int] = None) -> list[RunQuestion]:
        qs = self.questions
        known = {q.question_id for q in qs}
        if question_ids:
            missing = sorted(set(question_ids) - known)
            if missing:
                raise TrustQAError(f"unknown question ids: {missing}")
            qs = [q for q in qs if q.question_id in set(question_ids)]
        cats = categories or (variant.default_categories if default_subsets else None)
        if cats:
            qs = [q for q in qs if q.category in set(cats)]
        return qs[:limit] if limit else qs

    # ------------------------------------------------------------------ manifest
    def _manifest(self, variants: list[str], invocation: dict) -> dict:
        m = read_json(self.run_dir / "manifest.json")
        if m is None:
            from trustqa.ids import sha256_file

            m = {"schema": RUN_SCHEMA, "run_id": self.run_id, "created_at": _now(), "git": git_info(),
                 "environment": environment_info(),
                 "dataset": {"gold_path": str(self.dataset.gold), "gold_sha256": sha256_file(self.dataset.gold),
                             "documents_dir": str(self.dataset.documents_dir), "synthetic": self.dataset.synthetic,
                             "documents": {n: d.sha256 for n, d in self.builder.documents.items()},
                             "conflicting_documents": self.dataset.conflicting_documents,
                             "degrade_documents": self.dataset.degrade_documents,
                             "questions": len(self.questions)},
                 "note": "the gold file is referenced by path and SHA-256 only; it is never copied into run outputs",
                 "variants": {}, "workspaces": {}, "invocations": []}
        else:
            from trustqa.ids import sha256_file

            if m["dataset"]["gold_sha256"] != sha256_file(self.dataset.gold):
                raise TrustQAError("the gold file changed since this run started; start a new run id",
                                   details={"run": m["dataset"]["gold_sha256"]})
        m["invocations"].append(invocation | {"git_commit": git_info().get("commit")})
        return m

    def _freeze_config(self, variant: Variant, cfg: TrustQAConfig, ws: Workspace, manifest: dict) -> None:
        path = self.run_dir / variant.name / "config.json"
        saved = read_json(path)
        current = _comparable_config(cfg)
        if saved is not None and saved.get("comparable") != current:
            raise TrustQAError(f"variant {variant.name}: the configuration differs from the one this run started "
                               "with; start a new run id (one run never mixes settings)")
        if saved is None:
            atomic_write_json(path, {"variant": variant.name, "kind": variant.kind, "workspace": ws.name,
                                     "workspace_fingerprint": ws.fingerprint, "overrides": variant.config_overrides(),
                                     "numbers": variant.numbers, "derive": variant.derive, "base": variant.base,
                                     "comparable": current, "full": cfg.model_dump(mode="json")})
        manifest["variants"][variant.name] = {
            "kind": variant.kind, "title": variant.title, "workspace": ws.name, "base": variant.base,
            "overrides": variant.config_overrides(), "numbers": variant.numbers, "derive": variant.derive,
            "config_sha256": config_hash(cfg), "models": _model_ids(cfg)}
        manifest["workspaces"][ws.name] = {"path": str(ws.path), "fingerprint": ws.fingerprint,
                                           "index_build_id": ws.index_build_id}

    # ------------------------------------------------------------------ main
    def run(self, variants: Sequence[str], *, question_ids: Optional[Sequence[str]] = None,
            categories: Optional[Sequence[str]] = None, default_subsets: bool = False, limit: Optional[int] = None,
            until: str = "verification", retry_errors: bool = False, argv: Optional[list[str]] = None) -> dict:
        if until not in STAGES:
            raise ValueError(f"until must be one of {STAGES}")
        names = required_variants(list(variants))
        self.run_dir.mkdir(parents=True, exist_ok=True)
        manifest = self._manifest(names, {"at": _now(), "argv": argv or [], "variants": names, "until": until,
                                          "question_ids": list(question_ids or []),
                                          "categories": list(categories or []), "default_subsets": default_subsets,
                                          "limit": limit})
        atomic_write_json(self.run_dir / "manifest.json", manifest)
        summary: dict[str, dict] = {}
        for name in names:
            v = VARIANTS[name]
            ws_name = v.workspace if v.kind in ("full", "basic_rag") else VARIANTS[v.base].workspace
            self.progress(f"[{name}] workspace {ws_name} ...")
            ws = self.builder.build(ws_name)
            cfg = self.builder.config(ws.path, v.config_overrides())
            self._freeze_config(v, cfg, ws, manifest)
            atomic_write_json(self.run_dir / "manifest.json", manifest)
            qs = self.select(v, question_ids=question_ids, categories=categories, default_subsets=default_subsets,
                             limit=limit)
            counts = {"done": 0, "skipped": 0, "errors": 0}
            v_until = until if v.kind == "full" else "verification"
            for i, q in enumerate(qs, start=1):
                prev = self.load_output(name, q.question_id)
                if prev and self._complete(prev, v, v_until):
                    counts["skipped"] += 1
                    continue
                if prev and prev.get("status") == "error" and not retry_errors:
                    counts["skipped"] += 1
                    self.progress(f"[{name}] {q.question_id}: previous error kept (use --retry-errors)")
                    continue
                t = time.perf_counter()
                out = self._run_one(v, cfg, ws, q, prev, v_until)
                counts["errors" if out["status"] == "error" else "done"] += 1
                self.progress(f"[{name}] {i}/{len(qs)} {q.question_id}: {out['status']} "
                              f"({time.perf_counter() - t:.1f} s)" + (f" {out['error']['message'][:160]}"
                                                                      if out.get("error") else ""))
            summary[name] = {"questions": len(qs), **counts}
        manifest["invocations"][-1]["finished_at"] = _now()
        manifest["invocations"][-1]["summary"] = summary
        atomic_write_json(self.run_dir / "manifest.json", manifest)
        return summary

    @staticmethod
    def _complete(out: dict, v: Variant, until: str) -> bool:
        if out.get("status") != "ok":
            return False
        if v.kind != "full":
            return True
        return set(STAGES[: STAGES.index(until) + 1]) <= set(out.get("stages_done", []))

    # ------------------------------------------------------------------ one question
    def _new_output(self, v: Variant, ws: Workspace, q: RunQuestion, prev: Optional[dict]) -> dict:
        out = prev or {"schema": OUTPUT_SCHEMA, "run_id": self.run_id, "variant": v.name, "kind": v.kind,
                       "question_id": q.question_id, "question": q.question, "category": q.category,
                       "tags": list(q.tags), "workspace": ws.name, "workspace_fingerprint": ws.fingerprint,
                       "doc_map": ws.filename_by_doc_id(), "stages_done": [], "timings_s": {}, "attempts": 0,
                       "started_at": _now()}
        out["attempts"] = int(out.get("attempts", 0)) + 1
        out["status"] = "running"
        out.pop("error", None)
        try:
            from trustqa.generation.llm_client import available_ram_bytes

            ram = available_ram_bytes()
            out.setdefault("available_ram_gb_at_start", []).append(round(ram / 1024 ** 3, 2) if ram else None)
        except Exception:
            pass
        return out

    def _save(self, v: Variant, out: dict) -> None:
        atomic_write_json(self.out_path(v.name, out["question_id"]), out)

    def _run_one(self, v: Variant, cfg: TrustQAConfig, ws: Workspace, q: RunQuestion, prev: Optional[dict],
                 until: str) -> dict:
        out = self._new_output(v, ws, q, prev)
        stage = "setup"
        t_all = time.perf_counter()
        try:
            if v.kind == "full":
                for stage in STAGES[: STAGES.index(until) + 1]:
                    if stage in out["stages_done"]:
                        continue
                    t = time.perf_counter()
                    getattr(self, f"_stage_{stage}")(v, cfg, ws, q, out)
                    out["timings_s"][stage] = round(time.perf_counter() - t, 3)
                    out["stages_done"].append(stage)
                    self._save(v, out)
            elif v.kind == "basic_rag":
                stage = "retrieval"
                t = time.perf_counter()
                self._stage_retrieval(v, cfg, ws, q, out)
                out["timings_s"]["retrieval"] = round(time.perf_counter() - t, 3)
                stage = "generation"
                from trustqa.evaluation.baseline import answer, baseline_config

                bcfg = baseline_config(cfg)
                from trustqa.schemas.schema import EvidenceRecord

                ev = [EvidenceRecord.model_validate(e) for e in out["evidence"]]
                out["baseline"] = answer(q.question, ev, bcfg, self._client(v.name, bcfg))
                out["timings_s"]["generation"] = out["baseline"]["timings_s"]["generation"]
                out["stages_done"] = ["retrieval", "generation"]
            elif v.kind == "verify_replay":
                stage = "verification"
                self._replay(v, cfg, ws, q, out)
            elif v.kind == "derived":
                stage = "derive"
                self._derive(v, q, out)
            out["status"] = "ok"
        except KeyboardInterrupt:
            out["status"] = "interrupted"
            self._save(v, out)
            raise
        except Exception as e:      # recorded with the stage; the run continues with the next question
            log.error("%s %s failed at %s: %s", v.name, q.question_id, stage, e)
            out["status"] = "error"
            out["error"] = {"stage": stage, "type": type(e).__name__, "code": getattr(e, "code", None),
                            "message": str(e), "details": getattr(e, "details", None),
                            "traceback": traceback.format_exc()[-4000:]}
        out["timings_s"]["total_this_attempt"] = round(time.perf_counter() - t_all, 3)
        out["finished_at"] = _now()
        self._save(v, out)
        return out

    # ------------------------------------------------------------------ stages
    def _retriever(self, v: Variant, cfg: TrustQAConfig):
        if v.name not in self._retrievers:
            from trustqa.retrieval.lifecycle import IndexManager
            from trustqa.retrieval.retriever import Retriever

            mgr = IndexManager(cfg, embedder=self.models.embedder, reranker=self.models.reranker)
            self._retrievers[v.name] = Retriever(cfg, manager=mgr)
        return self._retrievers[v.name]

    def _client(self, key: str, cfg: TrustQAConfig):
        if key not in self._clients:
            self._clients[key] = self.models.llm_client(cfg)
        return self._clients[key]

    def _stage_retrieval(self, v, cfg, ws, q: RunQuestion, out: dict) -> None:
        res = self._retriever(v, cfg).search(q.question)       # the question text only
        out["query_id"] = res.query_id
        out["index_build_id"] = res.index_build_id
        out["evidence"] = [e.model_dump(mode="json") for e in res.evidence]
        out["retrieval"] = {
            "dense": [{"chunk_id": h.chunk_id, "rank": h.rank, "score": float(h.score)} for h in res.dense],
            "bm25": [{"chunk_id": h.chunk_id, "rank": h.rank, "score": float(h.score)} for h in res.bm25],
            "fused": [{"chunk_id": f.chunk_id, "rrf_rank": f.rrf_rank, "rrf_score": float(f.rrf_score),
                       "ranks": dict(f.ranks)} for f in res.fused],
            "reranked": [{"chunk_id": c, "rank": i, "score": float(s)} for i, (c, s) in enumerate(res.reranked, 1)],
            "warnings": [w.model_dump(mode="json") for w in res.warnings],
            "timings_s": dict(res.timings_s), "models": dict(res.models)}

    def _stage_generation(self, v, cfg, ws, q: RunQuestion, out: dict) -> None:
        from trustqa.generation.answer_generator import generate_answer
        from trustqa.schemas.schema import EvidenceRecord

        ev = [EvidenceRecord.model_validate(e) for e in out["evidence"]]
        gen = generate_answer(q.question, ev, cfg, client=self._client(v.name, cfg), retriever=self._retriever(v, cfg))
        out["generated"] = gen.model_dump(mode="json")

    def _stage_verification(self, v, cfg, ws, q: RunQuestion, out: dict) -> None:
        from trustqa.generation.answer_generator import GeneratedAnswer
        from trustqa.schemas.schema import EvidenceRecord
        from trustqa.verification.answer_verifier import verify_answer_report

        ev = [EvidenceRecord.model_validate(e) for e in out["evidence"]]
        gen = GeneratedAnswer.model_validate(out["generated"])
        rep = verify_answer_report(gen, ev, cfg, retriever=self._retriever(v, cfg), nli=self.models.nli)
        rep.final_answer.stage_timings_s["retrieval"] = float(out["timings_s"].get("retrieval", 0.0))
        out["report"] = rep.model_dump(mode="json")

    def _base_output(self, v: Variant, q: RunQuestion, need: str) -> dict:
        base = self.load_output(v.base, q.question_id)
        if not base or base.get("status") != "ok" or need not in base.get("stages_done", []):
            raise TrustQAError(f"base variant {v.base} has no completed '{need}' output for {q.question_id}; run "
                               f"{v.base} first", details={"base": v.base})
        return base

    def _replay(self, v: Variant, cfg: TrustQAConfig, ws: Workspace, q: RunQuestion, out: dict) -> None:
        """Re-verify the base variant's saved evidence + generated answer: NO retrieval, NO LLM call."""
        from trustqa.generation.answer_generator import GeneratedAnswer
        from trustqa.schemas.schema import EvidenceRecord
        from trustqa.verification.answer_verifier import AnswerVerifier
        from trustqa.verification.contradiction_detector import ContradictionDetector

        base = self._base_output(v, q, "generation")
        for k in ("query_id", "index_build_id", "evidence", "retrieval", "generated", "doc_map"):
            out[k] = base.get(k)
        out["replayed_from"] = {"variant": v.base, "attempts": base.get("attempts"),
                                "finished_at": base.get("finished_at")}
        ev = [EvidenceRecord.model_validate(e) for e in base["evidence"]]
        gen = GeneratedAnswer.model_validate(base["generated"])
        verifier = AnswerVerifier(cfg, self.models.nli)
        if not v.numbers:
            verifier.numbers = _NoNumbers(cfg.verification)
            verifier.contradictions = ContradictionDetector(cfg.verification, verifier.numbers)
        t = time.perf_counter()
        rep = verifier.verify(gen, ev)
        out["timings_s"]["verification"] = round(time.perf_counter() - t, 3)
        out["timings_s"]["retrieval"] = base["timings_s"].get("retrieval")
        out["timings_s"]["generation"] = base["timings_s"].get("generation")
        out["report"] = rep.model_dump(mode="json")
        out["stages_done"] = list(STAGES)
        out["note"] = ("verification replayed on the base variant's saved evidence and generated answer; evidence "
                       "freshness was checked when the base ran (no retriever here)")

    def _derive(self, v: Variant, q: RunQuestion, out: dict) -> None:
        base = self._base_output(v, q, "verification")
        out["derived_from"] = {"variant": v.base, "derive": v.derive, "finished_at": base.get("finished_at")}
        out["doc_map"] = base.get("doc_map")
        out["stages_done"] = list(base.get("stages_done", []))
        out["timings_s"].update({k: base["timings_s"].get(k) for k in ("retrieval", "generation")})
        if v.derive == "no_verification":
            out["timings_s"]["verification"] = 0.0
        else:
            out["timings_s"]["verification"] = base["timings_s"].get("verification")
        out["view"] = build_view(base, derive=v.derive).to_dict()

