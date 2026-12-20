"""NLI evidence assessment (Phase 6): premise = evidence text, hypothesis = claim.

Model: ``models.nli.model_id`` (D-04: ``cross-encoder/nli-deberta-v3-large``), loaded with the
installed transformers ``AutoModelForSequenceClassification`` (local cache first, revision
recorded, ``ModelPool``-managed like the Phase 4 models). Nothing is hard-coded about labels:

* the index -> label mapping is read from ``model.config.id2label`` at load time and normalised
  to ``entailment`` / ``neutral`` / ``contradiction``; a model whose labels are not exactly those
  three is refused (``ModelLoadError``), never silently re-interpreted;
* the input limit is ``min(tokenizer.model_max_length, config.max_position_embeddings)``.

Truncation is never hidden: every (premise, hypothesis) pair is measured with the model's own
tokenizer first. A pair over the limit is still scored with ``truncation="only_first"`` (only the
premise is cut, the claim stays whole), but the result carries ``premise_truncated=True`` and the
decision layer never accepts a truncated pair as support (D-07/D-22: claim + child must fit).

All pairs of one answer are scored in batches of ``models.nli.batch_size``; per-claim CPU time
is recorded. Softmax is applied to the logits here (the model returns raw logits).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional, Protocol

from trustqa.config import TrustQAConfig
from trustqa.exceptions import ModelLoadError
from trustqa.logging_utils import get_logger
from trustqa.retrieval.models import MODEL_POOL, ModelPool, _HFModel, _cache_dir, _load_local_first, resolve_device
from trustqa.schemas.schema import NLILabel, NLIResult

log = get_logger("verification.nli")

_LABEL_NAMES = {"entailment": NLILabel.ENTAILMENT, "entail": NLILabel.ENTAILMENT,
                "neutral": NLILabel.NEUTRAL,
                "contradiction": NLILabel.CONTRADICTION, "contradict": NLILabel.CONTRADICTION}
_HUGE = 10**6   # tokenizers without a limit report ~1e30


def label_map_from_config(id2label: dict) -> dict[int, NLILabel]:
    """Normalise ``config.id2label``; refuse anything that is not exactly the three NLI labels."""
    out: dict[int, NLILabel] = {}
    for idx, name in id2label.items():
        lab = _LABEL_NAMES.get(str(name).strip().lower())
        if lab is None:
            raise ModelLoadError(f"NLI model label {name!r} (index {idx}) is not entailment/neutral/contradiction",
                                 details={"id2label": {str(k): str(v) for k, v in id2label.items()}})
        out[int(idx)] = lab
    if sorted(out.values(), key=lambda x: x.value) != sorted(NLILabel, key=lambda x: x.value):
        raise ModelLoadError("NLI model must have exactly one entailment, one neutral and one contradiction label",
                             details={"id2label": {str(k): str(v) for k, v in id2label.items()}})
    return out


class NLIModel(Protocol):
    model_id: str

    @property
    def revision(self) -> Optional[str]: ...
    @property
    def labels(self) -> dict[int, NLILabel]: ...
    @property
    def max_length(self) -> int: ...
    def pair_length(self, premise: str, hypothesis: str) -> int: ...
    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[dict[NLILabel, float]]: ...


class HFNLIModel(_HFModel):
    _what = "NLI model"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._labels: Optional[dict[int, NLILabel]] = None
        self._max_len: Optional[int] = None
        self.half_embeddings = False

    def _construct(self):
        from transformers import AutoModelForSequenceClassification

        import torch

        # on a CPU, load straight into float32 (some checkpoints are stored in float16, which is many times slower
        # on a CPU); converting after loading held both copies in memory at once
        extra = {"dtype": torch.float32} if self.device == "cpu" else {}
        m = _load_local_first(AutoModelForSequenceClassification.from_pretrained, self.model_id, self.allow_download,
                              self._what, revision=self._revision_cfg, cache_dir=self.cache_dir, **extra)
        self._labels = label_map_from_config(m.config.id2label)
        if self.device == "cpu" and getattr(m, "dtype", None) is not None and str(m.dtype) != "torch.float32":
            m = m.float()
        m.to(self.device)
        if self.half_embeddings and self.device == "cpu":
            half_input_embeddings(m)
        return m

    @property
    def revision(self) -> Optional[str]:
        """Commit hash of the cached snapshot. Only the files TrustQA needs are downloaded (no ONNX), so
        ``snapshot_download(local_files_only=True)`` reports the snapshot as incomplete; the commit is
        read from the cached ``config.json`` path instead."""
        if self._revision is None:
            from pathlib import Path

            if Path(self.model_id).exists():
                return None
            from huggingface_hub import try_to_load_from_cache

            p = try_to_load_from_cache(self.model_id, "config.json", cache_dir=self.cache_dir,
                                       revision=self._revision_cfg)
            if isinstance(p, str):
                self._revision = Path(p).parent.name
        return self._revision

    @property
    def labels(self) -> dict[int, NLILabel]:
        if self._labels is None:
            self._get()
        assert self._labels is not None
        return self._labels

    @property
    def id2label(self) -> dict[int, str]:
        return {int(k): str(v) for k, v in self._get().config.id2label.items()}

    @property
    def max_length(self) -> int:
        if self._max_len is None:
            tok = int(self.tokenizer_max_length)
            pos = int(getattr(self._get().config, "max_position_embeddings", 0) or 0)
            limits = [x for x in (tok, pos) if 0 < x < _HUGE]
            if not limits:
                raise ModelLoadError(f"{self.model_id}: neither the tokenizer nor the config states an input limit")
            self._max_len = min(limits)
        return self._max_len

    def pair_length(self, premise: str, hypothesis: str) -> int:
        return len(self._tokenizer()(premise, hypothesis, add_special_tokens=True, truncation=False)["input_ids"])

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[dict[NLILabel, float]]:
        import torch

        if not pairs:
            return []
        model = self._get()
        tok = self._tokenizer()
        out: list[dict[NLILabel, float]] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i:i + self.batch_size]
            enc = tok([p for p, _ in batch], [h for _, h in batch], padding=True, truncation="only_first",
                      max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.no_grad():
                probs = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().tolist()
            for row in probs:
                out.append({self.labels[j]: float(p) for j, p in enumerate(row)})
        return out


def half_input_embeddings(m) -> None:
    """Store the token embedding table in float16; looked-up rows are returned as float32, so everything after
    the lookup computes exactly as before (only the stored table values are rounded to float16)."""
    import torch

    emb = m.get_input_embeddings()
    if not isinstance(emb, torch.nn.Embedding) or emb.weight.dtype != torch.float32:
        return

    class _HalfEmbedding(torch.nn.Embedding):
        def forward(self, ids):
            return super().forward(ids).float()

    new = _HalfEmbedding(emb.num_embeddings, emb.embedding_dim, padding_idx=emb.padding_idx, device="meta")
    new.weight = torch.nn.Parameter(emb.weight.detach().half(), requires_grad=False)
    m.set_input_embeddings(new)
    log.info("NLI token embeddings stored in float16 (%d x %d)", emb.num_embeddings, emb.embedding_dim)


_NLI: dict[tuple, HFNLIModel] = {}


def get_nli_model(cfg: TrustQAConfig, pool: ModelPool = MODEL_POOL) -> HFNLIModel:
    spec = cfg.models.nli
    pool.capacity = cfg.limits.max_loaded_models
    key = (spec.model_id, spec.revision, cfg.models.device, _cache_dir(cfg), spec.batch_size, cfg.models.allow_download,
           spec.half_embeddings)
    if key not in _NLI:
        _NLI[key] = HFNLIModel(spec.model_id, spec.revision, resolve_device(cfg.models.device), _cache_dir(cfg),
                               cfg.models.allow_download, spec.batch_size, pool)
        _NLI[key].half_embeddings = spec.half_embeddings
    return _NLI[key]


def free_nli_models() -> None:
    """Unload every resident NLI model (it reloads on the next use)."""
    for m in _NLI.values():
        if m._model is not None:
            m.unload()


# --------------------------------------------------------------------------- assessment
@dataclass
class NLIJob:
    claim_id: str
    hypothesis: str
    evidence_ids: list[str]
    premise: str
    strategy: str = "single"          # single | window | concatenated


@dataclass
class NLIOutcome:
    job: NLIJob
    result: NLIResult
    pair_tokens: int
    limit: int

    @property
    def truncated(self) -> bool:
        return self.result.premise_truncated

    def p(self, label: NLILabel) -> float:
        return self.result.scores[label]


@dataclass
class NLIRun:
    outcomes: list[NLIOutcome] = field(default_factory=list)
    cpu_seconds: float = 0.0
    wall_seconds: float = 0.0
    cpu_seconds_by_claim: dict[str, float] = field(default_factory=dict)
    model_id: Optional[str] = None
    revision: Optional[str] = None
    id2label: dict[int, str] = field(default_factory=dict)
    max_length: Optional[int] = None

    def for_claim(self, claim_id: str) -> list[NLIOutcome]:
        return [o for o in self.outcomes if o.job.claim_id == claim_id]


class NLIVerifier:
    def __init__(self, model: NLIModel) -> None:
        self.model = model

    def run(self, jobs: Sequence[NLIJob]) -> NLIRun:
        run = NLIRun(model_id=self.model.model_id)
        if not jobs:
            return run
        limit = int(self.model.max_length)
        lengths = [self.model.pair_length(j.premise, j.hypothesis) for j in jobs]
        t_wall, t_cpu = time.perf_counter(), time.process_time()
        probs = self.model.predict([(j.premise, j.hypothesis) for j in jobs])
        run.cpu_seconds = time.process_time() - t_cpu
        run.wall_seconds = time.perf_counter() - t_wall
        run.revision = self.model.revision
        run.id2label = dict(getattr(self.model, "id2label", {}) or {i: l.value for i, l in self.model.labels.items()})
        run.max_length = limit
        per_pair = run.cpu_seconds / len(jobs)
        for job, n, pr in zip(jobs, lengths, probs):
            total = sum(pr.values())
            scores = {lab: pr[lab] / total for lab in NLILabel}
            label = max(scores, key=lambda lab: scores[lab])
            res = NLIResult(evidence_ids=job.evidence_ids, premise_strategy=job.strategy, label=label, scores=scores,
                            model_id=self.model.model_id, model_revision=run.revision, premise_truncated=n > limit)
            run.outcomes.append(NLIOutcome(job, res, n, limit))
            run.cpu_seconds_by_claim[job.claim_id] = run.cpu_seconds_by_claim.get(job.claim_id, 0.0) + per_pair
        n_trunc = sum(o.truncated for o in run.outcomes)
        log.info("NLI: %d pairs in %.1f s wall / %.1f s CPU, %d over the %d-token limit", len(jobs),
                 run.wall_seconds, run.cpu_seconds, n_trunc, limit)
        return run
