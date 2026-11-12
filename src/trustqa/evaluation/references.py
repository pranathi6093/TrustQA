"""Human reference inputs that are NOT part of the question gold file (Phase 8).

1. Document-processing references (``references.jsonl``, one record per line, ``record_type``):

   * ``transcription``: the manually CHECKED text of one page (CER/WER, Part V §4). ``checked`` must
     be ``true``: an unchecked OCR output is not a reference.
   * ``table``: the manually checked grid of one table (table structure accuracy). Tables on a page
     are numbered top to bottom from 0 (``table_index``).
   * ``extraction_failure``: whether a page's extraction failed in the annotator's judgement
     (extraction-failure detection: does TrustQA flag the pages that really failed?).

2. Claim judgements (``claim_judgements.jsonl``), written AFTER a run: a human labels each claim the
   system produced (SUPPORTED / CONTRADICTED / INSUFFICIENT_EVIDENCE against the cited and retrieved
   evidence). They enable claim-level verification metrics and the human unsupported-claim rate.
   ``export_claims_for_judgement`` writes a file to fill in; the label is left empty.

Documents are referenced by filename + page, exactly like the gold questions.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from trustqa.evaluation.gold import Issue

REFERENCE_SCHEMA_VERSION = "trustqa-ref-1.0"
JUDGEMENT_SCHEMA_VERSION = "trustqa-claimjudge-1.0"
CLAIM_LABELS = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE")


class _Ref(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["trustqa-ref-1.0"] = REFERENCE_SCHEMA_VERSION
    filename: str = Field(min_length=1)
    page: int = Field(ge=1)
    checked_by: str = Field(min_length=1, description="annotator who checked the reference by hand")
    notes: Optional[str] = None

    @field_validator("filename")
    @classmethod
    def _basename(cls, v: str) -> str:
        if "/" in v or "\\" in v or not v.lower().endswith(".pdf"):
            raise ValueError("filename must be a PDF basename")
        return v


class TranscriptionReference(_Ref):
    record_type: Literal["transcription"] = "transcription"
    reference_text: str = Field(min_length=1, description="full page text in reading order, checked by hand")
    checked: Literal[True] = Field(description="must be true: only manually checked text is a reference")


class TableReference(_Ref):
    record_type: Literal["table"] = "table"
    table_index: int = Field(ge=0, description="0 = topmost table on the page")
    header_rows: int = Field(ge=0)
    rows: list[list[str]] = Field(min_length=1, description="full grid incl. header rows; merged cells: text in the "
                                                             "top-left slot, '' in covered slots")


class ExtractionFailureReference(_Ref):
    record_type: Literal["extraction_failure"] = "extraction_failure"
    failed: bool
    failure_types: list[str] = Field(default_factory=list, description="e.g. missing_text, garbled_text, "
                                                                       "table_broken, wrong_order")


Reference = Union[TranscriptionReference, TableReference, ExtractionFailureReference]
_REF = TypeAdapter(Reference)


class ClaimJudgement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["trustqa-claimjudge-1.0"] = JUDGEMENT_SCHEMA_VERSION
    run_id: str
    variant: str
    question_id: str
    claim_id: str
    claim_text: str
    label: Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]
    annotator: str = Field(min_length=1)
    notes: Optional[str] = None


def _read_lines(path: Path) -> Iterable[tuple[int, Optional[dict], Optional[str]]]:
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                yield i, None, f"not valid JSON: {e}"
                continue
            yield i, obj, None


def load_references(path: Path) -> tuple[list[Reference], list[Issue]]:
    refs: list[Reference] = []
    issues: list[Issue] = []
    seen: set[tuple] = set()
    for i, obj, err in _read_lines(Path(path)):
        if err:
            issues.append(Issue("error", i, None, err))
            continue
        try:
            r = _REF.validate_python(obj)
        except ValidationError as e:
            for x in e.errors(include_url=False):
                issues.append(Issue("error", i, None, f"{'.'.join(map(str, x['loc']))}: {x['msg']}"))
            continue
        key = (r.record_type, r.filename, r.page, getattr(r, "table_index", None))
        if key in seen:
            issues.append(Issue("error", i, None, f"duplicate reference {key}"))
            continue
        seen.add(key)
        if isinstance(r, TableReference):
            widths = {len(row) for row in r.rows}
            if len(widths) > 1:
                issues.append(Issue("error", i, None, f"table rows have different lengths {sorted(widths)}"))
            if r.header_rows > len(r.rows):
                issues.append(Issue("error", i, None, "header_rows exceeds the number of rows"))
        refs.append(r)
    return refs, issues


def load_judgements(path: Path) -> tuple[list[ClaimJudgement], list[Issue]]:
    """Claim judgements; the ``_``-prefixed context fields of an exported file are ignored."""
    out: list[ClaimJudgement] = []
    issues: list[Issue] = []
    seen: set[tuple] = set()
    for i, obj, err in _read_lines(Path(path)):
        if err:
            issues.append(Issue("error", i, None, err))
            continue
        try:
            j = ClaimJudgement.model_validate({k: v for k, v in obj.items() if not str(k).startswith("_")})
        except ValidationError as e:
            for x in e.errors(include_url=False):
                issues.append(Issue("error", i, (obj or {}).get("question_id"),
                                    f"{'.'.join(map(str, x['loc']))}: {x['msg']}"))
            continue
        key = (j.run_id, j.variant, j.claim_id, j.annotator)
        if key in seen:
            issues.append(Issue("error", i, j.question_id, f"duplicate judgement for {j.claim_id} by {j.annotator}"))
            continue
        seen.add(key)
        out.append(j)
    return out, issues


def export_claims_for_judgement(outputs: Iterable[dict], run_id: str, variant: str, path: Path) -> int:
    """Write one line per system claim with an EMPTY label for the annotator to fill in.

    The file contains the claim text and the evidence the system retrieved (so the annotator can judge
    against it). It deliberately omits the system's own verification status to avoid anchoring."""
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for out in outputs:
            gen = out.get("generated") or {}
            ev = {e["evidence_id"]: e for e in out.get("evidence", [])}
            for c in gen.get("claims", []):
                cited = [{"evidence_id": eid, "filename": ev[eid]["document"]["filename"],
                          "pages": sorted({p["page_num"] for p in ev[eid]["provenance"]}),
                          "text": ev[eid]["content"]["text_representation"]} for eid in c["cited_evidence_ids"]
                         if eid in ev]
                fh.write(json.dumps({"schema_version": JUDGEMENT_SCHEMA_VERSION, "run_id": run_id, "variant": variant,
                                     "question_id": out["question_id"], "claim_id": c["claim_id"],
                                     "claim_text": c["text"], "label": None, "annotator": "", "notes": None,
                                     "_question": out.get("question"), "_cited_evidence": cited},
                                    ensure_ascii=False) + "\n")
                n += 1
    return n
