"""Central logging for TrustQA.

* ``setup_logging`` configures the ``trustqa`` logger once (console + optional
  rotating file, plain or JSON lines).
* A redaction filter masks the values of secret environment variables so an
  API key can never reach a log file.
* ``stage_timer`` logs per-stage latency (spec §16) and can record it into a
  dict that later becomes ``FinalAnswer.stage_timings_s``.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import time
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT_LOGGER_NAME = "trustqa"
SECRET_ENV_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
_REDACTED = "***REDACTED***"
_STANDARD_ATTRS = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


def _secret_values() -> list[str]:
    return [
        v for k, v in os.environ.items()
        if k.upper().endswith(SECRET_ENV_SUFFIXES) and v and len(v) >= 6
    ]


class SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        secrets = _secret_values()
        if secrets:
            msg = record.getMessage()
            for s in secrets:
                msg = msg.replace(s, _REDACTED)
            record.msg, record.args = msg, None
        return True


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for k, v in vars(record).items():
            if k not in _STANDARD_ATTRS and not k.startswith("_"):
                payload[k] = v
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[Path] = None,
    json_format: bool = False,
    log_filename: str = "trustqa.log",
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """Configure the ``trustqa`` logger. Safe to call repeatedly (handlers are replaced)."""
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    numeric = logging.getLevelName(level.upper())
    if not isinstance(numeric, int):
        raise ValueError(f"unknown log level {level!r}")
    logger.setLevel(numeric)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()

    fmt: logging.Formatter = (
        JSONFormatter() if json_format
        else logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
    )
    redact = SecretRedactingFilter()

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console.addFilter(redact)
    logger.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_dir / log_filename, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        fh.addFilter(redact)
        logger.addHandler(fh)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child of the ``trustqa`` logger (``trustqa.<name>``)."""
    if name == ROOT_LOGGER_NAME or name.startswith(ROOT_LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


@contextmanager
def stage_timer(
    stage: str,
    logger: Optional[logging.Logger] = None,
    sink: Optional[MutableMapping[str, float]] = None,
) -> Iterator[None]:
    """Time a pipeline stage. Duration is logged and, if given, added to ``sink``
    (accumulated, so repeated stages sum). Failures are logged and re-raised."""
    log = logger or get_logger("timing")
    start = time.perf_counter()
    ok = True
    try:
        yield
    except BaseException:
        ok = False
        raise
    finally:
        elapsed = time.perf_counter() - start
        if sink is not None:
            sink[stage] = sink.get(stage, 0.0) + elapsed
        log.info(
            "stage %s %s in %.3fs", stage, "completed" if ok else "FAILED", elapsed,
            extra={"stage": stage, "duration_s": round(elapsed, 6), "ok": ok},
        )
