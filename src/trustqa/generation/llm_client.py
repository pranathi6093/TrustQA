"""Client for the single primary LLM (D-01): a local model served by Ollama.

One provider only. ``OllamaClient.complete(request)`` sends one structured-output chat
request to ``POST /api/chat`` (``stream: false``, ``format`` = the JSON schema of the
expected output) with the configured options: ``temperature``, ``seed``, ``num_ctx``
and ``num_predict`` (= ``generation.max_output_tokens``).

Guarantees:

* **Response cache.** Every successful HTTP response is stored on disk, keyed by
  ``(model_id, prompt_version, sha256 of the full request)``. The raw response body is kept
  verbatim. Re-running an evaluation replays cached responses without calling the model.
  Reproducibility comes from this cache, not from temperature 0 + seed: on 2026-11-04
  the 7B candidate gave different output for the same request with Ollama's prompt cache
  on vs off. ``keep_alive`` is excluded from the key (it does not affect output); the
  configured model digest is included, so a re-pulled model never replays old answers.
* **Context budget.** Ollama silently truncates prompts longer than ``num_ctx`` (there is
  no truncate flag on /api/chat and no tokenize endpoint in 0.40.14). Before a call, a
  conservative token estimate (characters / 3; measured about 2x the real count) must fit
  ``num_ctx - num_predict``, otherwise ``ResourceLimitExceeded``. After a call,
  ``PROMPT_POSSIBLY_TRUNCATED`` is raised as a warning when the real prompt token count
  comes within ``truncation_margin_tokens`` of that budget, and ``done_reason == "length"``
  gives ``OUTPUT_TRUNCATED``.
* **Failures.** Connection errors and HTTP 408/429/5xx are retried
  ``limits.llm_max_retries`` times with exponential backoff (``Retry-After`` honoured).
  Timeouts (``limits.llm_timeout_s``) are not retried: a deterministic local model that
  timed out once will time out again. A missing model or digest mismatch raises
  ``ModelLoadError``; an unreadable response body raises ``LLMOutputError``.
* **Memory (D-05).** Before an uncached call, if the model is not loaded and available
  system RAM is below ``generation.model_ram_gb``, a ``LOW_AVAILABLE_RAM`` warning is
  logged (never an error). ``unload()`` frees the model (``keep_alive: 0``).
* **Secrets.** No key is needed. If ``generation.api_key_env`` names a set variable, its
  value is sent as a Bearer header and is never logged, cached or returned.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

import httpx

from trustqa.config import TrustQAConfig, load_config
from trustqa.exceptions import (
    ConfigError,
    LLMError,
    LLMOutputError,
    LLMTimeoutError,
    LLMUnavailableError,
    ModelLoadError,
    ResourceLimitExceeded,
)
from trustqa.ingestion.warnings import make_warning
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import ExtractionWarning, Severity

log = get_logger("generation.llm_client")

PROVIDER = "ollama"
CACHE_FORMAT = "trustqa-llm-cache-1"
CHARS_PER_TOKEN_ESTIMATE = 3.0
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
BACKOFF_BASE_S = 2.0
BACKOFF_MAX_S = 60.0

# warning codes raised by this module
OUTPUT_TRUNCATED = "OUTPUT_TRUNCATED"
PROMPT_POSSIBLY_TRUNCATED = "PROMPT_POSSIBLY_TRUNCATED"
LOW_AVAILABLE_RAM = "LOW_AVAILABLE_RAM"
LLM_RETRIED = "LLM_RETRIED"


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (over-counts; never used as a real count)."""
    return int(math.ceil(len(text) / CHARS_PER_TOKEN_ESTIMATE))


def _warn(code: str, message: str, severity: Severity = Severity.WARNING, **details: Any) -> ExtractionWarning:
    return make_warning(code, message, severity, component="llm", **details)


# --------------------------------------------------------------------------- request / response
@dataclass(frozen=True)
class LLMRequest:
    """One structured-output request. ``purpose`` names the call (``answer``, ``decompose``)."""

    purpose: str
    system: str
    user: str
    json_schema: dict

    def estimated_prompt_tokens(self) -> int:
        # + chat-template overhead for two messages
        return (estimate_tokens(self.system) + estimate_tokens(self.user)
                + estimate_tokens(json.dumps(self.json_schema, sort_keys=True)) + 32)


@dataclass
class LLMResponse:
    purpose: str
    content: str
    model_id: str
    model_digest: Optional[str]
    server_version: Optional[str]
    options: dict
    prompt_tokens: Optional[int]
    prompt_cached_tokens: Optional[int]
    output_tokens: Optional[int]
    done_reason: Optional[str]
    durations_s: dict[str, float]
    latency_s: Optional[float]
    cache_hit: bool
    cache_key: str
    attempts: int
    estimated_prompt_tokens: int
    warnings: list[ExtractionWarning] = field(default_factory=list)
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def truncated(self) -> bool:
        return any(w.code == OUTPUT_TRUNCATED for w in self.warnings)

    def usage(self) -> dict:
        """Per-call record stored in GenerationMetadata.extra_params['calls']."""
        return {"purpose": self.purpose, "cache_key": self.cache_key, "cache_hit": self.cache_hit,
                "model_digest": self.model_digest, "server_version": self.server_version,
                "prompt_tokens": self.prompt_tokens, "prompt_cached_tokens": self.prompt_cached_tokens,
                "output_tokens": self.output_tokens, "estimated_prompt_tokens": self.estimated_prompt_tokens,
                "done_reason": self.done_reason, "durations_s": dict(self.durations_s),
                "latency_s": self.latency_s, "attempts": self.attempts,
                "warnings": [w.code for w in self.warnings]}


class LLMClient(Protocol):
    """What the generator needs from a client (tests inject a scripted fake)."""

    def complete(self, request: LLMRequest) -> LLMResponse: ...

    def unload(self) -> bool: ...


# --------------------------------------------------------------------------- response cache
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class ResponseCache:
    """Raw LLM responses on disk: ``<root>/<model_id>/<prompt_version>/<request hash>.json``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @staticmethod
    def key(model_id: str, prompt_version: str, request: Mapping[str, Any]) -> str:
        return hashlib.sha256(_canonical({"model_id": model_id, "prompt_version": prompt_version,
                                          "request": request})).hexdigest()

    def path(self, model_id: str, prompt_version: str, key: str) -> Path:
        return self.root / _SAFE.sub("_", model_id) / _SAFE.sub("_", prompt_version) / f"{key}.json"

    def get(self, model_id: str, prompt_version: str, key: str) -> Optional[dict]:
        p = self.path(model_id, prompt_version, key)
        if not p.exists():
            return None
        try:
            entry = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            log.warning("ignoring unreadable LLM cache entry %s: %s", p, e)
            return None
        if (not isinstance(entry, dict) or entry.get("format") != CACHE_FORMAT or entry.get("key") != key
                or not isinstance(entry.get("response"), dict)):
            log.warning("ignoring invalid LLM cache entry %s", p)
            return None
        return entry

    def put(self, model_id: str, prompt_version: str, key: str, entry: dict) -> Path:
        p = self.path(model_id, prompt_version, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        return p


# --------------------------------------------------------------------------- system RAM
def available_ram_bytes() -> Optional[int]:
    """Available physical memory, standard library only. None if it cannot be determined."""
    try:
        if sys.platform == "win32":
            class _MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return int(st.ullAvailPhys)
            return None
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:  # diagnostics only; never fail a call because of this
        return None
    return None


# --------------------------------------------------------------------------- Ollama client
class OllamaClient:
    provider = PROVIDER
    chat_path = "/api/chat"
    server_name = "Ollama"

    def __init__(self, config: Optional[TrustQAConfig] = None, *, http: Optional[httpx.Client] = None,
                 cache: Optional[ResponseCache] = None, use_cache: Optional[bool] = None,
                 sleep: Callable[[float], None] = time.sleep,
                 ram_probe: Callable[[], Optional[int]] = available_ram_bytes,
                 env: Optional[Mapping[str, str]] = None) -> None:
        self.cfg = config or load_config()
        g = self.cfg.generation
        if not g.is_configured:
            raise ConfigError("generation.provider and generation.model_id must be set (D-01)")
        if g.provider != self.provider:
            raise ConfigError(f"generation.provider is {g.provider!r}; {type(self).__name__} serves "
                              f"{self.provider!r} (use make_llm_client)")
        self.gen = g
        self.model_id: str = g.model_id  # type: ignore[assignment]
        self.timeout_s = float(self.cfg.limits.llm_timeout_s)
        self.max_retries = self.cfg.limits.llm_max_retries
        self._sleep = sleep
        self._ram_probe = ram_probe
        self._auth: dict[str, str] = {}
        if g.api_key_env:
            secret = (os.environ if env is None else env).get(g.api_key_env)
            if secret:
                self._auth = {"Authorization": f"Bearer {secret}"}
        self._http = http or httpx.Client(base_url=g.base_url, timeout=httpx.Timeout(self.timeout_s, connect=10.0))
        use = g.use_cache if use_cache is None else use_cache
        if cache is not None:
            self.cache: Optional[ResponseCache] = cache if use else None
        elif use and self.cfg.paths.llm_cache_dir is not None:
            self.cache = ResponseCache(self.cfg.paths.llm_cache_dir)
        else:
            self.cache = None
        self._info: Optional[dict] = None

    def __repr__(self) -> str:  # never show headers
        return f"OllamaClient(model_id={self.model_id!r}, base_url={self.gen.base_url!r})"

    # ------------------------------------------------------------------ settings
    @property
    def options(self) -> dict[str, Any]:
        g = self.gen
        return {"temperature": g.temperature, "seed": g.seed, "num_ctx": g.num_ctx, "num_predict": g.max_output_tokens}

    @property
    def prompt_budget_tokens(self) -> int:
        return self.gen.num_ctx - self.gen.max_output_tokens

    def request_body(self, request: LLMRequest) -> dict[str, Any]:
        """The exact /api/chat body (without keep_alive, which is added at send time)."""
        return {"model": self.model_id, "stream": False, "format": request.json_schema, "options": self.options,
                "messages": [{"role": "system", "content": request.system},
                             {"role": "user", "content": request.user}]}

    def cache_key(self, body: Mapping[str, Any]) -> str:
        return ResponseCache.key(self.model_id, self.gen.prompt_version,
                                 {"body": body, "model_digest": self.gen.model_digest})

    # ------------------------------------------------------------------ HTTP helpers
    def _get(self, path: str) -> dict:
        try:
            r = self._http.get(path, headers=self._auth, timeout=30.0)
        except httpx.TransportError as e:
            raise LLMUnavailableError(f"cannot reach Ollama at {self.gen.base_url}: {type(e).__name__}",
                                      details={"base_url": self.gen.base_url}) from e
        if r.status_code != 200:
            raise LLMUnavailableError(f"Ollama {path} returned HTTP {r.status_code}",
                                      details={"status": r.status_code, "body": r.text[:300]})
        try:
            return r.json()
        except ValueError as e:
            raise LLMUnavailableError(f"Ollama {path} returned a non-JSON body") from e

    def model_info(self) -> dict:
        """Server version and the installed model's digest; checks the configured digest."""
        if self._info is None:
            version = self._get("/api/version").get("version")
            models = self._get("/api/tags").get("models") or []
            found = next((m for m in models if self.model_id in (m.get("name"), m.get("model"))), None)
            if found is None:
                raise ModelLoadError(f"model {self.model_id!r} is not installed in Ollama; run "
                                     f"`ollama pull {self.model_id}`",
                                     details={"model_id": self.model_id, "installed": [m.get("name") for m in models]})
            digest = found.get("digest")
            if self.gen.model_digest and digest != self.gen.model_digest:
                raise ModelLoadError(f"installed {self.model_id!r} has digest {digest}, configured "
                                     f"generation.model_digest is {self.gen.model_digest}",
                                     details={"installed_digest": digest, "configured_digest": self.gen.model_digest})
            self._info = {"server_version": version, "model_digest": digest, "size_bytes": found.get("size"),
                          "details": found.get("details") or {}}
        return self._info

    def loaded_models(self) -> Optional[list[str]]:
        try:
            return [m.get("name") for m in self._get("/api/ps").get("models") or []]
        except LLMError:
            return None

    def _ram_warning(self) -> Optional[ExtractionWarning]:
        need_gb = self.gen.model_ram_gb
        if not need_gb:
            return None
        avail = self._ram_probe()
        if avail is None:
            return None
        loaded = self.loaded_models()
        if loaded is not None and self.model_id in loaded:
            return None
        if avail < need_gb * 1e9:
            msg = (f"available system RAM {avail / 1e9:.2f} GB is below the measured footprint of "
                   f"{self.model_id} ({need_gb:.2f} GB); expect paging and slow generation. "
                   "Close other applications.")
            log.warning(msg)
            return _warn(LOW_AVAILABLE_RAM, msg, available_gb=round(avail / 1e9, 2), required_gb=need_gb)
        return None

    def _post_chat(self, body: dict) -> tuple[dict, int]:
        last: Optional[LLMError] = None
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            retry_after: Optional[float] = None
            try:
                r = self._http.post(self.chat_path, json=body, headers=self._auth, timeout=self.timeout_s)
            except httpx.TimeoutException as e:
                raise LLMTimeoutError(f"{self.server_name} call exceeded limits.llm_timeout_s={self.timeout_s:g} s",
                                      details={"timeout_s": self.timeout_s, "attempt": attempt}) from e
            except httpx.TransportError as e:
                last = LLMUnavailableError(f"cannot reach {self.server_name} at {self.gen.base_url}: "
                                           f"{type(e).__name__}", details={"base_url": self.gen.base_url})
            else:
                if r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError as e:
                        raise LLMOutputError("Ollama returned a non-JSON response body",
                                             details={"body_head": r.text[:300]}) from e
                    self._check_body(data)
                    return data, attempt
                text = r.text[:500]
                if r.status_code == 404:
                    raise ModelLoadError(f"{self.server_name} does not have model {self.model_id!r} (HTTP 404)",
                                         details={"body": text})
                if r.status_code not in RETRYABLE_STATUS:
                    raise LLMError(f"{self.server_name} {self.chat_path} returned HTTP {r.status_code}",
                                   details={"status": r.status_code, "body": text})
                last = LLMUnavailableError(f"{self.server_name} {self.chat_path} returned HTTP {r.status_code}",
                                           details={"status": r.status_code, "body": text})
                try:
                    retry_after = float(r.headers.get("Retry-After", ""))
                except ValueError:
                    retry_after = None
            if attempt < attempts:
                delay = retry_after if retry_after is not None else min(BACKOFF_BASE_S * 2 ** (attempt - 1),
                                                                        BACKOFF_MAX_S)
                log.warning("LLM call attempt %d/%d failed (%s); retrying in %.1f s",
                            attempt, attempts, last.message if last else "?", delay)
                self._sleep(delay)
        assert last is not None
        last.details["attempts"] = attempts
        raise last

    def _check_body(self, data: Any) -> None:
        if not isinstance(data, dict) or data.get("error"):
            raise LLMError("Ollama returned an error object",
                           details={"error": (data or {}).get("error") if isinstance(data, dict) else None})
        msg = data.get("message")
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise LLMOutputError("Ollama response has no message.content", details={"keys": sorted(data)})

    def _send_body(self, body: dict) -> dict:
        return dict(body, keep_alive=self.gen.keep_alive)

    # ------------------------------------------------------------------ public API
    def complete(self, request: LLMRequest) -> LLMResponse:
        est = request.estimated_prompt_tokens()
        if est > self.prompt_budget_tokens:
            raise ResourceLimitExceeded(
                f"estimated prompt of {est} tokens exceeds num_ctx - num_predict = {self.prompt_budget_tokens}; "
                "the prompt would be silently truncated by Ollama",
                details={"estimated_prompt_tokens": est, "num_ctx": self.gen.num_ctx,
                         "num_predict": self.gen.max_output_tokens})
        body = self.request_body(request)
        key = self.cache_key(body)
        if self.cache is not None:
            entry = self.cache.get(self.model_id, self.gen.prompt_version, key)
            if entry is not None:
                log.info("LLM cache hit (%s, %s)", request.purpose, key[:12])
                return self._response(request, entry["response"], key, cache_hit=True,
                                      latency_s=entry.get("latency_s"), attempts=0, est=est,
                                      digest=entry.get("model_digest"), version=entry.get("server_version"))

        pre_warnings = [w for w in [self._ram_warning()] if w is not None]
        info = self.model_info()
        send = self._send_body(body)
        t0 = time.perf_counter()
        raw, attempts = self._post_chat(send)
        latency = time.perf_counter() - t0
        if self.cache is not None:
            self.cache.put(self.model_id, self.gen.prompt_version, key, {
                "format": CACHE_FORMAT, "key": key, "provider": self.provider, "model_id": self.model_id,
                "prompt_version": self.gen.prompt_version, "purpose": request.purpose,
                "model_digest": info["model_digest"], "server_version": info["server_version"],
                "created_at": datetime.now(timezone.utc).isoformat(), "latency_s": round(latency, 3),
                "attempts": attempts, "request": body, "response": raw})
        resp = self._response(request, raw, key, cache_hit=False, latency_s=round(latency, 3), attempts=attempts,
                              est=est, digest=info["model_digest"], version=info["server_version"])
        resp.warnings[:0] = pre_warnings
        if attempts > 1:
            resp.warnings.append(_warn(LLM_RETRIED, f"call succeeded after {attempts} attempts", Severity.INFO,
                                       attempts=attempts))
        log.info("LLM call %s: %s prompt / %s output tokens, %.1f s (%s)", request.purpose, resp.prompt_tokens,
                 resp.output_tokens, latency, resp.done_reason)
        return resp

    def _response(self, request: LLMRequest, raw: dict, key: str, *, cache_hit: bool, latency_s: Optional[float],
                  attempts: int, est: int, digest: Optional[str], version: Optional[str]) -> LLMResponse:
        def secs(name: str) -> Optional[float]:
            v = raw.get(name)
            return round(v / 1e9, 3) if isinstance(v, (int, float)) else None

        durations = {k: v for k, v in (("load", secs("load_duration")), ("prompt_eval", secs("prompt_eval_duration")),
                                       ("eval", secs("eval_duration")), ("total", secs("total_duration")))
                     if v is not None}
        prompt_tokens = raw.get("prompt_eval_count")
        done = raw.get("done_reason")
        warnings: list[ExtractionWarning] = []
        if done == "length":
            warnings.append(_warn(OUTPUT_TRUNCATED, "the model stopped at num_predict (done_reason=length); "
                                  "the output is incomplete", Severity.ERROR,
                                  num_predict=self.gen.max_output_tokens))
        limit = self.prompt_budget_tokens - self.gen.truncation_margin_tokens
        if isinstance(prompt_tokens, int) and prompt_tokens >= limit:
            warnings.append(_warn(PROMPT_POSSIBLY_TRUNCATED,
                                  f"prompt used {prompt_tokens} tokens, within {self.gen.truncation_margin_tokens} "
                                  f"of the {self.prompt_budget_tokens}-token budget; Ollama may have truncated it",
                                  Severity.ERROR, prompt_tokens=prompt_tokens, num_ctx=self.gen.num_ctx))
        msg = raw.get("message") or {}
        return LLMResponse(
            purpose=request.purpose, content=msg.get("content", ""), model_id=self.model_id, model_digest=digest,
            server_version=version, options=self.options, prompt_tokens=prompt_tokens,
            prompt_cached_tokens=raw.get("prompt_eval_cached_count"), output_tokens=raw.get("eval_count"),
            done_reason=done, durations_s=durations, latency_s=latency_s, cache_hit=cache_hit, cache_key=key,
            attempts=attempts, estimated_prompt_tokens=est, warnings=warnings, raw=raw)

    def unload(self) -> bool:
        """Ask Ollama to free the model now (``keep_alive: 0``). Failures are logged, never raised."""
        try:
            r = self._http.post("/api/generate", json={"model": self.model_id, "keep_alive": 0},
                                headers=self._auth, timeout=60.0)
            if r.status_code == 200:
                return True
            log.warning("unloading %s returned HTTP %s", self.model_id, r.status_code)
        except httpx.HTTPError as e:
            log.warning("unloading %s failed: %s", self.model_id, type(e).__name__)
        return False

    def describe(self) -> dict:
        """Settings recorded in GenerationMetadata (no secrets)."""
        return {"provider": self.provider, "model_id": self.model_id, "configured_digest": self.gen.model_digest,
                "base_url": self.gen.base_url, "options": self.options, "keep_alive": self.gen.keep_alive}

    def close(self) -> None:
        self._http.close()


# --------------------------------------------------------------------------- hosted OpenAI-compatible client
class OpenAICompatibleClient(OllamaClient):
    """The same contract as ``OllamaClient`` against an OpenAI-compatible ``/chat/completions`` API.

    Added for the hosted demo (Groq's free tier by default, see ``configs/cloud.yaml``): free hosts cannot run
    Ollama. Cache, context budget, retries and warnings are inherited unchanged. Differences:

    * ``generation.base_url`` includes the version prefix (e.g. ``https://api.groq.com/openai/v1``).
    * The key is REQUIRED and read from the env var named by ``generation.api_key_env``; it is sent as a Bearer
      header and never logged, cached or returned.
    * The JSON schema goes in ``response_format`` (``json_schema``, best effort, or ``json_object``).
    * There is no model digest, no RAM check and nothing to unload.
    """

    provider = "openai_compatible"
    chat_path = "/chat/completions"
    server_name = "LLM API"

    def __init__(self, config: Optional[TrustQAConfig] = None, *, env: Optional[Mapping[str, str]] = None,
                 **kwargs: Any) -> None:
        super().__init__(config, env=env, **kwargs)
        if not self._auth:
            name = self.gen.api_key_env
            raise ConfigError(f"the hosted LLM needs an API key: set the environment variable {name!r}"
                              if name else "generation.api_key_env must name the env var holding the API key",
                              details={"api_key_env": name})

    def __repr__(self) -> str:
        return f"OpenAICompatibleClient(model_id={self.model_id!r}, base_url={self.gen.base_url!r})"

    @property
    def options(self) -> dict[str, Any]:
        g = self.gen
        return {"temperature": g.temperature, "seed": g.seed, "max_completion_tokens": g.max_output_tokens,
                **g.extra_body}

    def request_body(self, request: LLMRequest) -> dict[str, Any]:
        if self.gen.response_format == "json_schema":
            fmt: dict[str, Any] = {"type": "json_schema", "json_schema": {
                "name": _SAFE.sub("_", request.purpose) or "output", "schema": request.json_schema, "strict": False}}
            system = request.system
        else:
            fmt = {"type": "json_object"}
            system = (request.system + "\n\nReply with one JSON object that follows this JSON schema:\n"
                      + json.dumps(request.json_schema, sort_keys=True))
        return {"model": self.model_id, "stream": False, "response_format": fmt, **self.options,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": request.user}]}

    def _send_body(self, body: dict) -> dict:
        return body

    def _check_body(self, data: Any) -> None:
        if not isinstance(data, dict) or data.get("error"):
            raise LLMError("the LLM API returned an error object",
                           details={"error": (data or {}).get("error") if isinstance(data, dict) else None})
        choices = data.get("choices")
        msg = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise LLMOutputError("the LLM API response has no choices[0].message.content",
                                 details={"keys": sorted(data)})

    def model_info(self) -> dict:
        """Checks the key and that the model is served (``GET /models``). No digest exists for hosted models."""
        if self._info is None:
            data = self._get("/models").get("data") or []
            ids = [m.get("id") for m in data if isinstance(m, dict)]
            if ids and self.model_id not in ids:
                raise ModelLoadError(f"the LLM API does not serve model {self.model_id!r}",
                                     details={"model_id": self.model_id, "installed": ids[:50]})
            self._info = {"server_version": self.gen.base_url, "model_digest": None, "size_bytes": None,
                          "details": {}}
        return self._info

    def _get(self, path: str) -> dict:
        try:
            r = self._http.get(path, headers=self._auth, timeout=30.0)
        except httpx.TransportError as e:
            raise LLMUnavailableError(f"cannot reach the LLM API at {self.gen.base_url}: {type(e).__name__}",
                                      details={"base_url": self.gen.base_url}) from e
        if r.status_code in (401, 403):
            raise LLMUnavailableError(f"the LLM API rejected the API key (HTTP {r.status_code})",
                                      details={"status": r.status_code})
        if r.status_code != 200:
            raise LLMUnavailableError(f"LLM API {path} returned HTTP {r.status_code}",
                                      details={"status": r.status_code, "body": r.text[:300]})
        try:
            return r.json()
        except ValueError as e:
            raise LLMUnavailableError(f"LLM API {path} returned a non-JSON body") from e

    def loaded_models(self) -> Optional[list[str]]:
        return None

    def _ram_warning(self) -> Optional[ExtractionWarning]:
        return None

    def _response(self, request: LLMRequest, raw: dict, key: str, *, cache_hit: bool, latency_s: Optional[float],
                  attempts: int, est: int, digest: Optional[str], version: Optional[str]) -> LLMResponse:
        choice = (raw.get("choices") or [{}])[0]
        usage = raw.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        done = choice.get("finish_reason")
        warnings: list[ExtractionWarning] = []
        if done == "length":
            warnings.append(_warn(OUTPUT_TRUNCATED, "the model stopped at max_completion_tokens "
                                  "(finish_reason=length); the output is incomplete", Severity.ERROR,
                                  max_completion_tokens=self.gen.max_output_tokens))
        limit = self.prompt_budget_tokens - self.gen.truncation_margin_tokens
        if isinstance(prompt_tokens, int) and prompt_tokens >= limit:
            warnings.append(_warn(PROMPT_POSSIBLY_TRUNCATED,
                                  f"prompt used {prompt_tokens} tokens, within {self.gen.truncation_margin_tokens} "
                                  f"of the {self.prompt_budget_tokens}-token budget", Severity.ERROR,
                                  prompt_tokens=prompt_tokens, num_ctx=self.gen.num_ctx))
        timing = raw.get("usage") or {}
        durations = {k: round(float(timing[f]), 3) for k, f in (("prompt_eval", "prompt_time"), ("eval", "completion_time"),
                                                               ("total", "total_time"))
                     if isinstance(timing.get(f), (int, float))}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        return LLMResponse(
            purpose=request.purpose, content=(choice.get("message") or {}).get("content") or "", model_id=self.model_id,
            model_digest=digest, server_version=version, options=self.options, prompt_tokens=prompt_tokens,
            prompt_cached_tokens=cached, output_tokens=usage.get("completion_tokens"), done_reason=done,
            durations_s=durations, latency_s=latency_s, cache_hit=cache_hit, cache_key=key, attempts=attempts,
            estimated_prompt_tokens=est, warnings=warnings, raw=raw)

    def unload(self) -> bool:
        return True                                   # nothing is resident in this process


def make_llm_client(config: Optional[TrustQAConfig] = None, **kwargs: Any) -> OllamaClient:
    """The client for ``generation.provider``: ``OllamaClient`` (D-01) or ``OpenAICompatibleClient``."""
    cfg = config or load_config()
    cls = OpenAICompatibleClient if cfg.generation.provider == OpenAICompatibleClient.provider else OllamaClient
    return cls(cfg, **kwargs)
