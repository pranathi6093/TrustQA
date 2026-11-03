"""JSONL persistence for contract records.

Writing
  * every record is re-validated against its model before it is written (nested
    lists can be mutated in place without triggering assignment validation);
  * ``mode="w"`` writes atomically (temp file in the same directory + ``os.replace``),
    so a crash never leaves a half-written file in place;
  * ``mode="a"`` appends and fsyncs.

Reading
  * each line is parsed, schema-version checked, and validated;
  * ``on_error="raise"`` (default) stops at the first bad line with a
    ``MalformedRecordError`` naming the line; ``on_error="collect"`` keeps going
    and returns every problem in ``JSONLReadResult.errors`` (and logs them).
    Malformed lines are never silently dropped.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, TypeVar, Union

from pydantic import ValidationError

from trustqa.exceptions import JSONLError, MalformedRecordError
from trustqa.logging_utils import get_logger
from trustqa.schemas.schema import ANY_RECORD_ADAPTER, RECORD_TYPES, SUPPORTED_SCHEMA_VERSIONS, RecordBase

log = get_logger("io.jsonl")

R = TypeVar("R", bound=RecordBase)
ErrorKind = Literal["json", "not_object", "version", "record_type", "schema"]
_EXCERPT_CHARS = 200


@dataclass(frozen=True)
class MalformedLine:
    line_number: int  # 1-based
    kind: ErrorKind
    message: str
    excerpt: str


@dataclass
class JSONLReadResult:
    path: Path
    records: list[RecordBase] = field(default_factory=list)
    errors: list[MalformedLine] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _validated_copy(record: RecordBase) -> RecordBase:
    if not isinstance(record, RecordBase):
        raise JSONLError(f"only contract records can be written, got {type(record).__name__}")
    try:
        return type(record).model_validate_json(record.model_dump_json())
    except ValidationError as e:
        raise MalformedRecordError(
            f"{type(record).__name__} {getattr(record, 'record_id', '?')} failed validation before write",
            details={"errors": e.errors(include_url=False)},
        ) from e


def _serialise(record: RecordBase) -> str:
    return record.model_dump_json(exclude_none=False)


def write_jsonl(
    path: Union[str, Path],
    records: Iterable[RecordBase],
    mode: Literal["w", "a"] = "w",
) -> int:
    """Validate and write records; returns the number written. Nothing is written
    in ``"w"`` mode if any record fails validation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_serialise(_validated_copy(r)) for r in records]

    if mode == "a":
        with open(path, "a", encoding="utf-8") as fh:
            for line in lines:
                fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return len(lines)
    if mode != "w":
        raise JSONLError(f"unsupported mode {mode!r}")

    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for line in lines:
                fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return len(lines)


def _parse_line(
    line_number: int, line: str, model: Optional[type[R]]
) -> Union[RecordBase, MalformedLine]:
    excerpt = line[:_EXCERPT_CHARS]
    try:
        obj: Any = json.loads(line)
    except json.JSONDecodeError as e:
        return MalformedLine(line_number, "json", f"invalid JSON: {e.msg}", excerpt)
    if not isinstance(obj, dict):
        return MalformedLine(line_number, "not_object", "line is not a JSON object", excerpt)
    version = obj.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        return MalformedLine(
            line_number, "version",
            f"unsupported schema_version {version!r} (supported: {list(SUPPORTED_SCHEMA_VERSIONS)})", excerpt,
        )
    rtype = obj.get("record_type")
    if rtype not in RECORD_TYPES:
        return MalformedLine(line_number, "record_type", f"unknown record_type {rtype!r}", excerpt)
    if model is not None and RECORD_TYPES[rtype] is not model:
        return MalformedLine(
            line_number, "record_type",
            f"expected {model.__name__} but found record_type {rtype!r}", excerpt,
        )
    try:
        return ANY_RECORD_ADAPTER.validate_python(obj)
    except ValidationError as e:
        summary = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:5]
        )
        return MalformedLine(line_number, "schema", summary, excerpt)


def iter_jsonl(path: Union[str, Path], model: Optional[type[R]] = None) -> Iterator[RecordBase]:
    """Stream validated records; raises ``MalformedRecordError`` at the first bad line."""
    path = Path(path)
    if not path.exists():
        raise JSONLError(f"JSONL file not found: {path}")
    with open(path, encoding="utf-8-sig") as fh:
        for i, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            parsed = _parse_line(i, line, model)
            if isinstance(parsed, MalformedLine):
                raise MalformedRecordError(
                    f"{path}:{parsed.line_number}: {parsed.kind}: {parsed.message}",
                    details={"path": str(path), "line_number": parsed.line_number, "kind": parsed.kind},
                )
            yield parsed


def read_jsonl(
    path: Union[str, Path],
    model: Optional[type[R]] = None,
    on_error: Literal["raise", "collect"] = "raise",
    check_unique_ids: bool = True,
) -> JSONLReadResult:
    """Read a whole JSONL file. See module docstring for error semantics.
    Duplicate record IDs are reported as errors when ``check_unique_ids`` is true."""
    path = Path(path)
    if on_error not in ("raise", "collect"):
        raise JSONLError(f"on_error must be 'raise' or 'collect', got {on_error!r}")
    if not path.exists():
        raise JSONLError(f"JSONL file not found: {path}")

    result = JSONLReadResult(path=path)
    seen: dict[str, int] = {}
    with open(path, encoding="utf-8-sig") as fh:
        for i, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            parsed = _parse_line(i, line, model)
            if isinstance(parsed, RecordBase) and check_unique_ids:
                key = f"{type(parsed).__name__}:{parsed.record_id}"
                if key in seen:
                    parsed = MalformedLine(
                        i, "schema", f"duplicate id {parsed.record_id} (first at line {seen[key]})",
                        line[:_EXCERPT_CHARS],
                    )
                else:
                    seen[key] = i
            if isinstance(parsed, MalformedLine):
                if on_error == "raise":
                    raise MalformedRecordError(
                        f"{path}:{parsed.line_number}: {parsed.kind}: {parsed.message}",
                        details={"path": str(path), "line_number": parsed.line_number, "kind": parsed.kind},
                    )
                log.warning("malformed record %s:%d (%s): %s", path, parsed.line_number, parsed.kind, parsed.message)
                result.errors.append(parsed)
            else:
                result.records.append(parsed)
    return result
