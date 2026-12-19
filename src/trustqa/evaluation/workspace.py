"""Dataset manifest, configuration per workspace/variant, and workspace building (Phase 8).

A WORKSPACE is an isolated TrustQA data directory (uploads, extraction outputs, chunks, index) built
from the dataset's PDFs with one parsing setup. It lives in
``<workspace_root>/<name>-<fingerprint>/`` where the fingerprint hashes the corpus (filenames and
SHA-256), the ingestion/chunking/index configuration and the transform. A workspace that is already
``ready`` with the same fingerprint is reused; a half-built one resumes (each processed document is
recorded in ``ingestion.jsonl`` as it finishes). The repository's own ``data/`` directories are never
touched.

Files per workspace: ``workspace.json`` (spec, fingerprint, status), ``documents.json`` (original
filename -> doc_id in THIS workspace, page count, page types, parser, timings, warnings),
``ingestion.jsonl`` (one line per processed document), ``index_report.json``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from trustqa.config import REPO_ROOT, TrustQAConfig, load_config
from trustqa.evaluation.ablations import WORKSPACES, WorkspaceSpec
from trustqa.evaluation.gold import DocumentInfo, scan_documents
from trustqa.logging_utils import get_logger

log = get_logger("evaluation.workspace")


class DatasetManifest(BaseModel):
    """``data/eval/dataset.yaml``: where the user's evaluation inputs are. Paths are relative to the repo."""

    model_config = ConfigDict(extra="forbid")
    documents_dir: Path
    gold: Path
    second_annotator: Optional[Path] = None
    adjudication: Optional[Path] = Field(default=None, description="decisions on two-annotator disagreements; "
                                                                   "applied before scoring")
    references: Optional[Path] = None
    claim_judgements: list[Path] = Field(default_factory=list)
    conflicting_documents: list[str] = Field(default_factory=list,
                                             description="excluded from the consistent corpus (ablation 11)")
    degrade_documents: Optional[list[str]] = Field(default=None,
                                                   description="ablation 10; null = every document with a SCANNED "
                                                               "or MIXED page in the docling workspace")
    synthetic: bool = Field(default=False, description="true ONLY for test/demo data made from tests/pdf_factory")

    def resolved(self, root: Path = REPO_ROOT) -> "DatasetManifest":
        def r(p):
            return None if p is None else (p if Path(p).is_absolute() else root / p)
        return self.model_copy(update={"documents_dir": r(self.documents_dir), "gold": r(self.gold),
                                       "second_annotator": r(self.second_annotator),
                                       "adjudication": r(self.adjudication),
                                       "references": r(self.references),
                                       "claim_judgements": [r(p) for p in self.claim_judgements]})


def load_manifest(path: Path) -> DatasetManifest:
    import yaml

    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return DatasetManifest.model_validate(data).resolved(REPO_ROOT)


def deep_merge(base: Mapping, override: Mapping) -> dict:
    out = copy.deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:            # Windows: target briefly open elsewhere (Known issue 49)
            time.sleep(0.1 * (attempt + 1))
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


@dataclass
class Models:
    """Model injection point. ``None`` = the real models of the configuration (loaded lazily, D-05)."""

    embedder: Any = None
    reranker: Any = None
    nli: Any = None
    llm_client_factory: Optional[Callable[[TrustQAConfig], Any]] = None
    pipeline_factory: Optional[Callable[[TrustQAConfig], Any]] = None

    def llm_client(self, cfg: TrustQAConfig):
        if self.llm_client_factory is not None:
            return self.llm_client_factory(cfg)
        from trustqa.generation.llm_client import make_llm_client

        return make_llm_client(cfg)

    def pipeline(self, cfg: TrustQAConfig):
        if self.pipeline_factory is not None:
            return self.pipeline_factory(cfg)
        from trustqa.ingestion.pipeline import IngestionPipeline

        return IngestionPipeline(cfg)


@dataclass
class Workspace:
    name: str
    path: Path
    fingerprint: str
    config: TrustQAConfig
    documents: dict[str, dict] = field(default_factory=dict)     # original filename -> info in this workspace
    index_build_id: Optional[str] = None

    def doc_id(self, filename: str) -> Optional[str]:
        d = self.documents.get(filename)
        return d.get("doc_id") if d else None

    def filename_by_doc_id(self) -> dict[str, str]:
        return {d["doc_id"]: f for f, d in self.documents.items() if d.get("doc_id")}


class WorkspaceBuilder:
    def __init__(self, root: Path, dataset: DatasetManifest, *, base_overrides: Optional[Mapping] = None,
                 env: Optional[Mapping[str, str]] = None, models: Optional[Models] = None) -> None:
        self.root = Path(root)
        self.dataset = dataset
        self.base_overrides = dict(base_overrides or {})
        self.env = env
        self.models = models or Models()
        self._docs: Optional[dict[str, DocumentInfo]] = None
        self._built: dict[str, Workspace] = {}

    # ------------------------------------------------------------------ inputs
    @property
    def documents(self) -> dict[str, DocumentInfo]:
        if self._docs is None:
            docs, issues = scan_documents(self.dataset.documents_dir)
            errors = [str(i) for i in issues if i.level == "error"]
            if errors:
                from trustqa.exceptions import ConfigError

                raise ConfigError("dataset documents cannot be read: " + "; ".join(errors))
            self._docs = docs
        return self._docs

    def corpus(self, spec: WorkspaceSpec) -> list[str]:
        names = sorted(self.documents)
        if spec.transform == "exclude_documents":
            names = [n for n in names if n not in set(self.dataset.conflicting_documents)]
        return names

    def config(self, path: Optional[Path], overrides: Mapping = ()) -> TrustQAConfig:
        ov = copy.deepcopy(self.base_overrides)
        if path is not None:
            paths = {"uploads_dir": str(path / "uploads"), "extracted_dir": str(path / "extracted"),
                     "indexes_dir": str(path / "indexes"), "logs_dir": str(path / "logs")}
            ov = deep_merge(ov, {"paths": paths})
        ov = deep_merge(ov, dict(overrides or {}))
        return load_config(overrides=ov, env=self.env, load_dotenv_file=self.env is None)

    def fingerprint(self, spec: WorkspaceSpec, cfg: TrustQAConfig, extra: Optional[dict] = None) -> str:
        docs = self.documents
        payload = {"spec": {"name": spec.name, "parser": spec.parser, "derive_from": spec.derive_from,
                            "transform": spec.transform},
                   "corpus": [(n, docs[n].sha256) for n in self.corpus(spec)],
                   "ingestion": cfg.ingestion.model_dump(mode="json"), "ocr": cfg.ocr.model_dump(mode="json"),
                   "chunking": cfg.chunking.model_dump(mode="json"),
                   "index": {"embedding": cfg.models.embedding.model_dump(mode="json"),
                             "index_section_path": cfg.retrieval.index_section_path,
                             "bm25": [cfg.retrieval.bm25_k1, cfg.retrieval.bm25_b]},
                   "extra": extra or {}}
        if spec.transform == "exclude_documents":
            payload["excluded"] = sorted(self.dataset.conflicting_documents)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]

    # ------------------------------------------------------------------ build
    def build(self, name: str) -> Workspace:
        if name in self._built:
            return self._built[name]
        spec = WORKSPACES[name]
        probe = self.config(None, {**spec.overrides, "ingestion": {"parser": spec.parser}})
        extra = {}
        degrade: list[str] = []
        if spec.transform == "degrade_ocr":
            degrade = self._degrade_set()
            extra = {"degrade": degrade, "params": _DEGRADE}
        fp = self.fingerprint(spec, probe, extra)
        path = self.root / f"{name}-{fp}"
        cfg = self.config(path, {**spec.overrides, "ingestion": {"parser": spec.parser}})
        cfg.paths.ensure_dirs()
        meta = read_json(path / "workspace.json", {})
        if meta.get("status") == "ready" and meta.get("fingerprint") == fp:
            ws = Workspace(name, path, fp, cfg, read_json(path / "documents.json", {}), meta.get("index_build_id"))
            self._built[name] = ws
            return ws
        t0 = time.perf_counter()
        atomic_write_json(path / "workspace.json", {"name": name, "fingerprint": fp, "status": "building",
                                                    "spec": spec.__dict__ | {"overrides": spec.overrides},
                                                    "started_at": _now(), "extra": extra})
        corpus = self.corpus(spec)
        documents: dict[str, dict] = {}
        if spec.derive_from:
            base = self.build(spec.derive_from)
            from trustqa.evaluation.transforms import copy_documents, flatten_tables

            ids = [base.documents[f]["doc_id"] for f in corpus if base.documents.get(f, {}).get("doc_id")]
            copy_documents(base.config.paths.extracted_dir, cfg.paths.extracted_dir, ids,
                           base.config.paths.uploads_dir, cfg.paths.uploads_dir)
            for f in corpus:
                info = dict(base.documents.get(f, {"status": "missing_in_base"}))
                info["copied_from"] = base.name
                if spec.transform == "flatten_tables" and info.get("doc_id"):
                    info["flatten"] = flatten_tables(cfg.paths.extracted_dir / info["doc_id"])
                documents[f] = info
        elif spec.transform == "degrade_ocr":
            base = self.build("docling")
            from trustqa.evaluation.transforms import copy_documents, degrade_pdf

            keep = [base.documents[f]["doc_id"] for f in corpus if f not in degrade
                    and base.documents.get(f, {}).get("doc_id")]
            copy_documents(base.config.paths.extracted_dir, cfg.paths.extracted_dir, keep,
                           base.config.paths.uploads_dir, cfg.paths.uploads_dir)
            for f in corpus:
                if f in degrade:
                    src = path / "inputs" / f
                    params = degrade_pdf(Path(self.documents[f].path), src, **_DEGRADE)
                    documents[f] = self._ingest(cfg, path, f, src, spec.parser) | {"degraded": params}
                else:
                    documents[f] = dict(base.documents.get(f, {})) | {"copied_from": base.name}
        else:
            for f in corpus:
                documents[f] = self._ingest(cfg, path, f, Path(self.documents[f].path), spec.parser)

        from trustqa.retrieval.lifecycle import IndexManager

        t = time.perf_counter()
        mgr = IndexManager(cfg, embedder=self.models.embedder, reranker=self.models.reranker)
        rep = mgr.refresh()
        index_s = time.perf_counter() - t
        atomic_write_json(path / "index_report.json", rep.to_dict() if hasattr(rep, "to_dict") else rep.__dict__)
        for f, info in documents.items():
            info["source_sha256"] = self.documents[f].sha256
            if info.get("doc_id") in rep.failed:
                info["index_error"] = rep.failed[info["doc_id"]]
            if info.get("doc_id"):
                info.update(_page_summary(cfg.paths.extracted_dir / info["doc_id"]))
        atomic_write_json(path / "documents.json", documents)
        ws = Workspace(name, path, fp, cfg, documents, mgr.current_build_id())
        atomic_write_json(path / "workspace.json", {
            "name": name, "fingerprint": fp, "status": "ready", "spec": spec.__dict__ | {"overrides": spec.overrides},
            "finished_at": _now(), "build_seconds": round(time.perf_counter() - t0, 2),
            "index_seconds": round(index_s, 2), "index_build_id": ws.index_build_id, "extra": extra,
            "documents": len(documents), "failed": sorted(f for f, d in documents.items()
                                                          if d.get("status") == "failed" or d.get("index_error"))})
        self._built[name] = ws
        return ws

    def _ingest(self, cfg: TrustQAConfig, path: Path, filename: str, src: Path, parser: str) -> dict:
        """Process one PDF (resumable: a finished document is read back from ingestion.jsonl)."""
        log_path = path / "ingestion.jsonl"
        done = {}
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["filename"]] = rec
        prev = done.get(filename)
        if prev and prev.get("status") != "failed" and (cfg.paths.extracted_dir / prev["doc_id"]).exists():
            return prev
        t = time.perf_counter()
        try:
            res = self.models.pipeline(cfg).process_pdf(src, parser=parser)
            rec = {"filename": filename, "doc_id": res.document.document.doc_id, "status": res.document.status.value,
                   "parser_used": res.parser_used, "page_count": res.document.page_count,
                   "timings_s": {k: round(v, 3) for k, v in res.timings_s.items()},
                   "warning_codes": sorted(res.warning_codes()), "wall_s": round(time.perf_counter() - t, 3)}
        except Exception as e:     # recorded, never hidden; the evaluation reports the document as failed
            log.error("ingestion of %s failed: %s", filename, e)
            rec = {"filename": filename, "doc_id": None, "status": "failed", "error": f"{type(e).__name__}: {e}",
                   "wall_s": round(time.perf_counter() - t, 3)}
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return rec

    def _degrade_set(self) -> list[str]:
        if self.dataset.degrade_documents is not None:
            return sorted(self.dataset.degrade_documents)
        base = self.build("docling")
        return sorted(f for f, d in base.documents.items()
                      if set(d.get("page_types", [])) & {"SCANNED", "MIXED"})


_DEGRADE = {"dpi": 110, "blur_radius": 0.8, "noise_sigma": 12.0, "jpeg_quality": 35, "seed": 42}


def _page_summary(doc_dir: Path) -> dict:
    from trustqa.io.jsonl import read_jsonl
    from trustqa.schemas.schema import PageRecord

    p = doc_dir / "pages.jsonl"
    if not p.exists():
        return {}
    pages = read_jsonl(p, model=PageRecord).records
    return {"page_types": [pg.page_type.value for pg in pages],
            "ocr_pages": sum(1 for pg in pages if pg.ocr_applied_by is not None)}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
