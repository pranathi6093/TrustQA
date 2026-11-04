"""Claim decomposition: draft answer -> atomic ``ClaimRecord``s linked to evidence IDs.

Two modes (``generation.claim_decomposition``):

* ``inline`` (default, 1 LLM call per question): the answer call already returns atomic
  claims with evidence aliases; they are validated here.
* ``llm`` (2 calls per question): a separate decomposition call splits the draft answer.

Both paths go through ``build_claims``, which is deterministic:

* aliases are resolved to real ``evidence_id``s; an ID the model invented is dropped and
  reported (``INVALID_CITATION``), so citations can only point at provided evidence;
  a claim left with no valid citation is kept and flagged ``UNCITED_CLAIM`` (Phase 6
  decides its status, never Phase 5);
* every number token in a claim (digits with their brackets, signs, separators and %,
  and number words such as "forty two") must occur verbatim in the cited evidence,
  otherwise ``NUMBER_NOT_VERBATIM``. The generator never interprets numbers: "(65)" vs
  "-65" or "forty two" vs "42" is a mismatch here and Phase 6's job to judge;
* every unit token next to a number ("USD m", "EUR 105", "12 percent", "4.2 billion euros")
  must occur verbatim in the cited evidence, otherwise ``UNIT_NOT_VERBATIM`` ("USD m" ->
  "USD million" is flagged, never corrected);
* ``check_answer_text`` applies the same number and unit checks to the answer text, against
  the evidence cited by the claims (all shown evidence when there are no claims) plus the
  question, so values restated from the question are not flagged;
* page references written by the model are flagged (``PAGE_REFERENCE_IN_TEXT``); page
  numbers come only from evidence provenance;
* claims citing evidence with extraction-quality warnings get
  ``CLAIM_USES_FLAGGED_EVIDENCE`` (info) listing the codes.

No verification status is produced here (that is Phase 6).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Optional

from trustqa.generation.llm_client import LLMClient, LLMResponse
from trustqa.generation.prompts import (
    DecompositionDraft,
    DraftClaim,
    EvidenceContext,
    build_decomposition_request,
    parse_output,
    quality_warnings,
)
from trustqa.ids import make_claim_id
from trustqa.ingestion.warnings import make_warning
from trustqa.schemas.schema import ClaimRecord, ExtractionWarning, Severity

INVALID_CITATION = "INVALID_CITATION"
UNCITED_CLAIM = "UNCITED_CLAIM"
EMPTY_CLAIM = "EMPTY_CLAIM"
NUMBER_NOT_VERBATIM = "NUMBER_NOT_VERBATIM"
UNIT_NOT_VERBATIM = "UNIT_NOT_VERBATIM"
PAGE_REFERENCE_IN_TEXT = "PAGE_REFERENCE_IN_TEXT"
CLAIM_USES_FLAGGED_EVIDENCE = "CLAIM_USES_FLAGGED_EVIDENCE"

# digits with optional sign/currency, brackets, separators, decimals and percent: 1,234.5  (65)  -3  12%  $4.2
_NUM = re.compile(r"(?<![\w.])[-+−]?[$€£]?\(?\d+(?:[.,]\d+|[  ]\d{3}(?!\d))*\)?%?(?![\w])")
_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
          "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred "
          "thousand million billion trillion").split()
_NUM_WORDS = re.compile(r"\b(?:" + "|".join(_WORDS) + r")(?:[\s-]+(?:and[\s-]+)?(?:" + "|".join(_WORDS) + r"))*\b",
                        re.IGNORECASE)
# unit tokens adjacent to a number (after it, or a currency code right before it)
_CUR = r"(?:USD|EUR|GBP|CHF|JPY|CNY|INR|CAD|AUD|SEK|NOK|DKK|PLN|CZK)"
_CURWORD = r"(?i:dollars?|euros?|pounds?|francs?|yen|rupees?)"
_SCALE = r"(?i:thousands?|millions?|billions?|trillions?|mn|mio|bn|mrd|m|k)"
_MEASURE = (r"(?i:percentage\s+points?|per\s+cent|percent|basis\s+points?|bps|bp|pp|"
            r"kwh|mwh|gwh|twh|kw|mw|gw|km²|km2|km|m²|m2|kg|tonnes?|tons?)")
_UNIT_AFTER = re.compile(rf"\s*({_CUR}(?:\s+{_SCALE})?|{_SCALE}(?:\s+(?:{_CUR}|{_CURWORD}))?|{_CURWORD}|{_MEASURE})"
                         r"(?![\w²])")
_UNIT_BEFORE = re.compile(rf"(?<![\w])({_CUR})\s*$")
_PAGE_REF = re.compile(r"\b(?:page|pages|pg\.?|p\.)\s*\d+", re.IGNORECASE)


def _warn(code: str, message: str, severity: Severity = Severity.WARNING, **details) -> ExtractionWarning:
    return make_warning(code, message, severity, component="generation", **details)


def _unit_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, unit) for every unit written next to a digit number."""
    spans: list[tuple[int, int, str]] = []
    for m in _NUM.finditer(text):
        after = _UNIT_AFTER.match(text, m.end())
        if after:
            spans.append((after.start(1), after.end(1), after.group(1)))
        before = _UNIT_BEFORE.search(text[:m.start()])
        if before:
            spans.append((before.start(1), before.end(1), before.group(1)))
    return spans


def number_tokens(text: str) -> list[str]:
    """Number tokens exactly as written (digit forms, then number-word phrases), in order, unique.
    A scale word that belongs to a unit after a digit number ("1,234.5 USD million") is a unit
    token, not a number word, so it is checked once (UNIT_NOT_VERBATIM), not twice."""
    units = _unit_spans(text)
    out: list[str] = []
    words = [m for m in _NUM_WORDS.finditer(text)
             if not any(s <= m.start() < e or s < m.end() <= e for s, e, _ in units)]
    for m in list(_NUM.finditer(text)) + words:
        tok = m.group(0).strip()
        if tok and tok not in out:
            out.append(tok)
    return out


def unit_tokens(text: str) -> list[str]:
    """Unit tokens written next to a number, exactly as written, in order, unique."""
    out: list[str] = []
    for _, _, tok in _unit_spans(text):
        tok = " ".join(tok.split())
        if tok not in out:
            out.append(tok)
    return out


def has_number(text: str) -> bool:
    return bool(number_tokens(text))


def _norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", s).casefold()


def _in_text(token: str, haystack: str) -> bool:
    """Verbatim occurrence (whitespace runs and letter case normalised only)."""
    tok = _norm_space(token)
    hay = _norm_space(haystack)
    if any(c.isdigit() for c in tok):
        return re.search(r"(?<![\w.])" + re.escape(tok) + r"(?![\w])", hay) is not None
    return re.search(r"\b" + re.escape(tok) + r"\b", hay) is not None


def _unit_in_text(unit: str, haystack: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(_norm_space(unit)) + r"(?![\w²])", _norm_space(haystack)) is not None


def verbatim_warnings(text: str, haystack: str, *, location: str, scope: str, claim_id: Optional[str] = None,
                      cited: Sequence[str] = ()) -> list[ExtractionWarning]:
    """NUMBER_NOT_VERBATIM / UNIT_NOT_VERBATIM for one text (a claim or the answer). Never corrects."""
    where = f"claim {claim_id}" if claim_id else "answer text"
    out: list[ExtractionWarning] = []
    for tok in number_tokens(text):
        if not _in_text(tok, haystack):
            out.append(_warn(NUMBER_NOT_VERBATIM, f"{where}: {tok!r} does not occur verbatim in {scope}",
                             location=location, claim_id=claim_id, token=tok, cited=list(cited)))
    for unit in unit_tokens(text):
        if not _unit_in_text(unit, haystack):
            out.append(_warn(UNIT_NOT_VERBATIM, f"{where}: unit {unit!r} does not occur verbatim in {scope}",
                             location=location, claim_id=claim_id, unit=unit, cited=list(cited)))
    return out


def check_answer_text(answer_text: str, question: str, claims: Sequence[ClaimRecord], ctx: EvidenceContext
                      ) -> list[ExtractionWarning]:
    """Number and unit checks on the answer text (it carries no citations of its own)."""
    cited = [e for c in claims for e in c.cited_evidence_ids]
    by_id = {i.evidence.evidence_id: i.evidence for i in ctx.items}
    sources = [by_id[e] for e in dict.fromkeys(cited) if e in by_id] or [i.evidence for i in ctx.items]
    haystack = "\n".join([question] + [e.content.text_representation for e in sources])
    scope = "the evidence cited by the claims" if cited else "any provided evidence"
    return verbatim_warnings(answer_text, haystack, location="answer", scope=scope, cited=list(dict.fromkeys(cited)))


def page_references(text: str) -> list[str]:
    return [m.group(0) for m in _PAGE_REF.finditer(text)]


def build_claims(draft_claims: Sequence[DraftClaim], answer_id: str, answer_text: str, ctx: EvidenceContext
                 ) -> tuple[list[ClaimRecord], list[ExtractionWarning]]:
    claims: list[ClaimRecord] = []
    warnings: list[ExtractionWarning] = []
    for dc in draft_claims:
        text = dc.text.strip()
        if not text:
            warnings.append(_warn(EMPTY_CLAIM, "the model returned an empty claim; dropped"))
            continue
        idx = len(claims)
        claim_id = make_claim_id(answer_id, idx)
        cited: list[str] = []
        for raw in dc.evidence_ids:
            eid = ctx.resolve(raw)
            if eid is None:
                warnings.append(_warn(INVALID_CITATION, f"claim {claim_id} cites {raw!r}, which is not a provided "
                                      "evidence ID; citation dropped", claim_id=claim_id, cited=raw,
                                      valid=list(ctx.aliases)))
            elif eid not in cited:
                cited.append(eid)
        if not cited:
            warnings.append(_warn(UNCITED_CLAIM, f"claim {claim_id} has no valid citation", claim_id=claim_id))

        by_id = {i.evidence.evidence_id: i.evidence for i in ctx.items}
        sources = [by_id[e] for e in cited] or [i.evidence for i in ctx.items]
        haystack = "\n".join(e.content.text_representation for e in sources)
        warnings.extend(verbatim_warnings(text, haystack, location="claim", claim_id=claim_id, cited=cited,
                                          scope="its cited evidence" if cited else "any provided evidence"))
        for ref in page_references(text):
            warnings.append(_warn(PAGE_REFERENCE_IN_TEXT, f"claim {claim_id} mentions {ref!r}; page numbers come "
                                  "only from evidence provenance", claim_id=claim_id, reference=ref))
        flagged = sorted({w.code for e in cited for w in quality_warnings(by_id[e])})
        if flagged:
            warnings.append(_warn(CLAIM_USES_FLAGGED_EVIDENCE, f"claim {claim_id} cites evidence with extraction "
                                  f"warnings: {', '.join(flagged)}", Severity.INFO, claim_id=claim_id, codes=flagged))

        start: Optional[int] = answer_text.find(text) if answer_text else -1
        claims.append(ClaimRecord(
            claim_id=claim_id, answer_id=answer_id, claim_index=idx, text=text, cited_evidence_ids=cited,
            is_numerical=bool(dc.is_numerical or has_number(text)),
            answer_char_start=start if start is not None and start >= 0 else None,
            answer_char_end=start + len(text) if start is not None and start >= 0 else None))
    return claims, warnings


class ClaimDecomposer:
    """Builds claim records; in ``llm`` mode it first asks the model to split the answer."""

    def __init__(self, mode: str = "inline", client: Optional[LLMClient] = None) -> None:
        if mode not in ("inline", "llm"):
            raise ValueError(f"unknown claim_decomposition mode {mode!r}")
        if mode == "llm" and client is None:
            raise ValueError("llm decomposition needs an LLM client")
        self.mode = mode
        self.client = client

    def decompose(self, question: str, answer_text: str, inline_claims: Sequence[DraftClaim], answer_id: str,
                  ctx: EvidenceContext) -> tuple[list[ClaimRecord], list[ExtractionWarning], list[LLMResponse]]:
        responses: list[LLMResponse] = []
        draft_claims: Sequence[DraftClaim] = inline_claims
        if self.mode == "llm" and answer_text.strip():
            assert self.client is not None
            resp = self.client.complete(build_decomposition_request(question, answer_text, ctx))
            responses.append(resp)
            draft_claims = parse_output(resp, DecompositionDraft).claims  # type: ignore[attr-defined]
        claims, warnings = build_claims(draft_claims, answer_id, answer_text, ctx)
        return claims, warnings, responses
