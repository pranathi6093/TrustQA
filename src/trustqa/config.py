"""Central, validated configuration.

Load order (later wins):
  1. ``configs/default.yaml`` in the repository
  2. an optional override YAML (``path`` argument or ``TRUSTQA_CONFIG`` env var)
  3. explicit ``overrides`` dict (used by tests/experiments)
  4. env vars ``TRUSTQA__<SECTION>__<KEY>[__<SUBKEY>]=<yaml scalar>``

Secrets are read only from the environment (optionally populated from a local
``.env`` via python-dotenv) and never stored in the config object.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError, model_validator

from trustqa.exceptions import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
ENV_PREFIX = "TRUSTQA__"
ENV_CONFIG_PATH = "TRUSTQA_CONFIG"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ProjectConfig(_Section):
    name: str = "trustqa"
    seed: int = 42
    deterministic: bool = True


class PathsConfig(_Section):
    uploads_dir: Path
    extracted_dir: Path
    indexes_dir: Path
    logs_dir: Path
    eval_dir: Path
    model_cache_dir: Optional[Path] = None
    llm_cache_dir: Optional[Path] = None   # Phase 5 LLM response cache; None = caching disabled

    def resolved(self, root: Path) -> "PathsConfig":
        data = {k: (None if v is None else (v if Path(v).is_absolute() else root / v))
                for k, v in self.model_dump().items()}
        return PathsConfig(**data)

    def ensure_dirs(self) -> None:
        for k, v in self.model_dump().items():
            if v is not None and k != "model_cache_dir":
                Path(v).mkdir(parents=True, exist_ok=True)


class LimitsConfig(_Section):
    max_upload_mb: PositiveInt
    max_pages_per_pdf: PositiveInt
    max_concurrent_jobs: PositiveInt
    parse_timeout_s: PositiveInt
    ocr_page_timeout_s: PositiveInt
    model_load_timeout_s: PositiveInt
    llm_timeout_s: PositiveInt
    llm_max_retries: int = Field(ge=0)
    max_loaded_models: PositiveInt
    cleanup_temp_files: bool = True
    # small hosts (hosted demo): unload the NLI verifier before a processing job, so the embedder's batch never
    # runs while the verifier is resident (it reloads on the next question)
    free_verifier_for_processing: bool = False
    torch_threads: Optional[PositiveInt] = None   # cap torch's CPU threads (each keeps its own scratch memory)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


class OCRConfig(_Section):
    tesseract_cmd: Optional[str] = None
    languages: str = "eng"
    render_dpi: int = Field(default=300, ge=72, le=1200)
    psm: Optional[int] = Field(default=None, ge=0, le=13)
    min_word_confidence: float = Field(default=60.0, ge=0, le=100)   # Tesseract 0-100 scale
    low_page_confidence: float = Field(default=0.70, ge=0, le=1)     # mean word conf / 100


class DoclingConfig(_Section):
    do_ocr: bool = True                     # Docling OCRs with Tesseract (engine pinned, never auto)
    ocr_engine: Literal["tesseract_cli", "tesseract"] = "tesseract_cli"
    do_table_structure: bool = True
    num_threads: PositiveInt = 4
    artifacts_path: Optional[Path] = None   # pre-downloaded Docling models (offline use)


class ClassificationConfig(_Section):
    min_native_chars: PositiveInt = 30
    max_replacement_char_ratio: float = Field(default=0.02, ge=0, le=1)
    max_garbage_token_ratio: float = Field(default=0.35, ge=0, le=1)
    min_printable_ratio: float = Field(default=0.90, ge=0, le=1)
    high_image_coverage: float = Field(default=0.60, ge=0, le=1)
    low_image_coverage: float = Field(default=0.15, ge=0, le=1)
    min_ocr_region_area_ratio: float = Field(default=0.02, ge=0, le=1)
    max_native_words_in_ocr_region: int = Field(default=3, ge=0)
    blank_ink_ratio: float = Field(default=0.002, ge=0, le=1)
    reocr_embedded_text_layers: bool = False

    @model_validator(mode="after")
    def _check(self) -> "ClassificationConfig":
        if self.low_image_coverage > self.high_image_coverage:
            raise ValueError("low_image_coverage must be <= high_image_coverage")
        return self


class TablesConfig(_Section):
    merge_multipage: bool = True
    continuation_edge_fraction: float = Field(default=0.25, gt=0, le=0.5)
    number_locale: Literal["auto", "en", "de"] = "auto"
    numeric_column_min_fraction: float = Field(default=0.5, gt=0, le=1)


class QualityConfig(_Section):
    min_parser_text_overlap: float = Field(default=0.60, ge=0, le=1)


class IngestionConfig(_Section):
    parser: Literal["docling", "pymupdf"] = "docling"
    fallback_to_pymupdf: bool = True
    copy_uploads: bool = True
    docling: DoclingConfig = Field(default_factory=DoclingConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    tables: TablesConfig = Field(default_factory=TablesConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)


class ChunkingConfig(_Section):
    # Targets for PARENT chunks (section-level context units). Not rigid limits:
    # structural boundaries win (D-07).
    min_chunk_tokens: PositiveInt
    max_chunk_tokens: PositiveInt
    overlap_tokens: int = Field(ge=0)
    tokenizer_id: str
    tokenizer_revision: Optional[str] = None
    # CHILD chunks are the indexed units and must fit the 512-token input of the
    # embedder / reranker / NLI model together with the query or claim (D-07).
    model_max_input_tokens: PositiveInt = 512
    reserved_query_tokens: int = Field(default=64, ge=0)
    # D-07 amendment (D-22): further tokenizers the CHILD budget must satisfy (max count is used).
    child_budget_tokenizers: list[str] = Field(default_factory=list)
    allow_approximate_tokenizer: bool = True   # estimate is labelled in tokenizer_id; Phase 4 re-checks
    allow_tokenizer_download: bool = True
    exclude_furniture: bool = True             # page_header / page_footer elements
    drop_repeated_boilerplate: bool = True
    boilerplate_min_pages: PositiveInt = 3
    boilerplate_min_page_fraction: float = Field(default=0.5, gt=0, le=1)
    boilerplate_max_chars: PositiveInt = 120

    @property
    def child_max_tokens(self) -> int:
        return self.model_max_input_tokens - self.reserved_query_tokens

    @property
    def child_tokenizer_ids(self) -> list[str]:
        """Tokenizers whose MAX count is applied to the child budget (primary first, no duplicates)."""
        return list(dict.fromkeys([self.tokenizer_id, *self.child_budget_tokenizers]))

    @model_validator(mode="after")
    def _check(self) -> "ChunkingConfig":
        if self.min_chunk_tokens > self.max_chunk_tokens:
            raise ValueError("min_chunk_tokens must be <= max_chunk_tokens")
        if self.overlap_tokens >= self.min_chunk_tokens:
            raise ValueError("overlap_tokens must be < min_chunk_tokens")
        if self.child_max_tokens <= self.overlap_tokens:
            raise ValueError("model_max_input_tokens - reserved_query_tokens must exceed overlap_tokens")
        return self


class RetrievalConfig(_Section):
    dense_top_k: PositiveInt
    bm25_top_k: PositiveInt
    rrf_top_k: PositiveInt
    reranker_top_k: PositiveInt
    rrf_k: PositiveInt = 60
    # Phase 4 switches (ablations). reranker_top_k is the final evidence count either way.
    use_dense: bool = True
    use_bm25: bool = True
    use_reranker: bool = True
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    index_section_path: bool = False      # prefix relationships.section_path to the indexed text
    check_stale_on_query: bool = True     # refuse to answer from an index whose chunks changed on disk
    keep_previous_builds: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "RetrievalConfig":
        if not (self.use_dense or self.use_bm25):
            raise ValueError("at least one of use_dense / use_bm25 must be true")
        if self.reranker_top_k > self.rrf_top_k:
            raise ValueError("reranker_top_k must be <= rrf_top_k")
        if self.rrf_top_k > self.dense_top_k + self.bm25_top_k:
            raise ValueError("rrf_top_k cannot exceed dense_top_k + bm25_top_k")
        return self


class ModelSpec(_Section):
    model_id: str
    revision: Optional[str] = None
    batch_size: PositiveInt = 16
    # CPU only: keep the (large) token embedding table in float16 and compute in float32. Halves the table's
    # memory (~0.2 GB for DeBERTa-v3's 128k vocabulary) with no measurable effect on the scores
    half_embeddings: bool = False


class EmbeddingModelSpec(ModelSpec):
    normalize_embeddings: bool = True
    query_prompt: Optional[str] = None   # instruction prepended to queries only (never to documents)


class ModelsConfig(_Section):
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    allow_download: bool = True          # embedder / reranker: local cache first, then one download attempt
    embedding: EmbeddingModelSpec
    reranker: ModelSpec
    nli: ModelSpec


class GenerationConfig(_Section):
    """The primary LLM. D-01: a local model served by Ollama (the evaluated configuration).

    ``openai_compatible`` (added for the hosted demo) sends the same requests to any OpenAI-compatible
    chat completions API, e.g. Groq's free tier. Its key is read from the env var named by ``api_key_env``."""

    provider: Optional[Literal["ollama", "openai_compatible"]] = None
    model_id: Optional[str] = None
    model_digest: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    base_url: str = "http://localhost:11434"
    # Optional NAME of an env var whose value is sent as a Bearer token (proxy setups).
    # Never required: a local Ollama needs no key, and .env is never needed for generation.
    api_key_env: Optional[str] = None
    temperature: float = Field(default=0.0, ge=0.0)
    seed: int = 42
    num_ctx: PositiveInt = 8192
    max_output_tokens: PositiveInt = 2048          # Ollama num_predict
    prompt_version: str = "v2"
    keep_alive: Union[str, int] = "5m"             # Ollama keep_alive between the calls of one question
    unload_after_generation: bool = True           # D-05: free the RAM before Phase 6 loads the NLI model
    model_ram_gb: Optional[float] = Field(default=None, gt=0)   # measured footprint; low-RAM warning threshold
    claim_decomposition: Literal["inline", "llm"] = "inline"
    include_parent_context: bool = False
    truncation_margin_tokens: int = Field(default=64, ge=0)
    use_cache: bool = True
    # openai_compatible only: how the JSON schema is requested, and extra provider-specific body fields
    # (e.g. {"reasoning_effort": "low"} for reasoning models). Never holds secrets.
    response_format: Literal["json_schema", "json_object"] = "json_schema"
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_configured(self) -> bool:
        return bool(self.provider and self.model_id)

    @model_validator(mode="after")
    def _check(self) -> "GenerationConfig":
        if self.max_output_tokens >= self.num_ctx:
            raise ValueError("generation.max_output_tokens must be smaller than generation.num_ctx")
        return self


class VerificationConfig(_Section):
    """Phase 6 independent verification. Every threshold and score here is an INITIAL,
    UNCALIBRATED value (Phase 8 calibrates them on the benchmark); none is a probability."""

    # Part V §4: support is decided from NLI + numbers WITHOUT extraction quality; quality is then applied as
    # a qualification, score reduction or abstention. False = quality recorded only, never changes a status.
    quality_aware: bool = True
    entailment_threshold: float = Field(default=0.70, gt=0, lt=1)      # P(entailment) for NLI support
    contradiction_threshold: float = Field(default=0.70, gt=0, lt=1)   # P(contradiction) for NLI contradiction
    concatenate_premises: bool = True          # multi-premise: try the cited evidence jointly when no single one entails
    max_concatenated_premises: PositiveInt = 3
    # also score the k sentence windows of each cited chunk closest to the claim (support only; 0 = whole chunk only)
    sentence_windows: int = Field(default=0, ge=0, le=12)
    check_uncited_evidence: bool = True        # NLI + numbers against ALL retrieved evidence (cross-document checks)
    # an NLI contradiction from a retrieved passage the answer did NOT cite counts as a conflict (numerical
    # mismatches always do). Small NLI models read related-but-different passages (the decoder vs the encoder) as
    # contradictions, so the hosted demo turns this off.
    uncited_nli_conflicts: bool = True
    # a number matched in cited TEXT also needs NLI support: "entailment" (P(entailment) >= threshold), or
    # "not_contradicted" (no scored premise containing the value contradicts the claim), for small NLI models that
    # read paraphrases such as "our model" / "the big Transformer" as neutral
    numeric_text_support: Literal["entailment", "not_contradicted"] = "entailment"
    numeric_rel_tolerance: float = Field(default=0.0, ge=0)   # beyond the rounding of the stated figure
    numeric_abs_tolerance: float = Field(default=0.0, ge=0)
    min_ocr_confidence: float = Field(default=0.70, ge=0, le=1)  # OCR evidence below this cannot support numbers
    min_claim_score: float = Field(default=0.50, ge=0, le=1)     # SUPPORTED needs at least this uncalibrated score
    abstain_below_score: float = Field(default=0.50, ge=0, le=1) # answer-level abstention threshold (uncalibrated)
    unload_retrieval_models: bool = True       # D-05: free embedder + reranker before the NLI model loads
    unload_nli_after: bool = False             # keep the NLI model resident between questions
    score_method: str = "uncalibrated-heuristic-v1"


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


class APIConfig(_Section):
    """Phase 7 FastAPI backend. It binds to the loopback interface only (no remote access)."""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    max_files_per_request: PositiveInt = 10      # /documents/upload and /ingest
    max_queued_jobs: PositiveInt = 20            # queued + running jobs; further submissions get HTTP 429
    job_history: PositiveInt = 100               # finished jobs kept in memory (lost on restart)
    page_render_dpi: int = Field(default=110, ge=36, le=200)   # source viewer default
    max_render_dpi: int = Field(default=200, ge=36, le=300)
    staging_max_age_hours: PositiveInt = 24      # unprocessed uploads older than this are removed at startup
    # shared public deployments: uploads sent with the X-TrustQA-Owner header are visible and searchable only by
    # that visitor, and removed after this many hours without use (see trustqa.api.owners)
    private_uploads: bool = False
    private_upload_ttl_hours: float = Field(default=6.0, gt=0)

    @model_validator(mode="after")
    def _check(self) -> "APIConfig":
        if self.host not in LOOPBACK_HOSTS:
            raise ValueError(f"api.host must be a loopback address {LOOPBACK_HOSTS}; got {self.host!r}")
        if self.page_render_dpi > self.max_render_dpi:
            raise ValueError("api.page_render_dpi must be <= api.max_render_dpi")
        return self


class UIConfig(_Section):
    api_base_url: str = "http://127.0.0.1:8000"
    poll_interval_s: float = Field(default=2.0, ge=0.5, le=60)   # job status polling
    request_timeout_s: float = Field(default=30.0, gt=0)          # every UI call is short; long work runs as jobs


class LoggingConfig(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    json_format: bool = False
    to_file: bool = True


class TrustQAConfig(_Section):
    project: ProjectConfig
    paths: PathsConfig
    limits: LimitsConfig
    ocr: OCRConfig
    ingestion: IngestionConfig
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    models: ModelsConfig
    generation: GenerationConfig
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    api: APIConfig
    ui: UIConfig
    logging: LoggingConfig


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {path}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"top level of {path} must be a mapping")
    return data


def _env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, raw in env.items():
        if not key.startswith(ENV_PREFIX):
            continue
        parts = [p.lower() for p in key[len(ENV_PREFIX):].split("__") if p]
        if len(parts) < 2:
            raise ConfigError(f"env override {key} must be TRUSTQA__<SECTION>__<KEY>")
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as e:
            raise ConfigError(f"cannot parse value of {key}: {e}") from e
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def load_config(
    path: Optional[Path] = None,
    overrides: Optional[Mapping[str, Any]] = None,
    env: Optional[Mapping[str, str]] = None,
    root: Path = REPO_ROOT,
    load_dotenv_file: bool = True,
) -> TrustQAConfig:
    """Load, merge and validate the configuration. Raises ``ConfigError`` on any problem."""
    if load_dotenv_file and env is None:
        from dotenv import load_dotenv

        load_dotenv(root / ".env", override=False)
    env = os.environ if env is None else env

    data = _read_yaml(DEFAULT_CONFIG_PATH)
    override_path = path or (Path(env[ENV_CONFIG_PATH]) if env.get(ENV_CONFIG_PATH) else None)
    if override_path is not None:
        data = _deep_merge(data, _read_yaml(Path(override_path)))
    if overrides:
        data = _deep_merge(data, overrides)
    data = _deep_merge(data, _env_overrides(env))

    try:
        cfg = TrustQAConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"invalid configuration:\n{e}", details={"errors": e.errors(include_url=False)}) from e
    cfg.paths = cfg.paths.resolved(root)
    return cfg


def get_secret(env_var: str, env: Optional[Mapping[str, str]] = None) -> str:
    """Read a secret from the environment; raise a clear error instead of failing later."""
    env = os.environ if env is None else env
    value = env.get(env_var)
    if not value:
        raise ConfigError(
            f"environment variable {env_var} is not set. Copy .env.example to .env and fill it in."
        )
    return value
