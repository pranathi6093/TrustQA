"""Deterministic parsing of numeric cell text (spec §4.4).

The raw text is never modified; this module only decides whether it can be
interpreted UNAMBIGUOUSLY and records how. Anything uncertain gets
``value=None`` plus a warning code:

* ``"1O5"``, ``"l2"``, ``"4S"`` — digits mixed with OCR-confusable letters ->
  OCR_SUSPECT_NUMBER, never "corrected" to 105/12/45.
* ``"1,234"`` / ``"1.234"`` — valid in both en and de conventions ->
  AMBIGUOUS_NUMBER_FORMAT unless a locale is configured or resolved from
  unambiguous evidence in the same column (``resolve_column_locale``).
* ``"(65)"`` -> -65 with ACCOUNTING_NEGATIVE (info); ``"65*"`` -> 65 with
  FOOTNOTE_MARKER (info); ``"12%"`` -> 12 with unit "%"; ``"$1,200"`` -> unit "$".
* ``"-"``, ``"—"``, ``"n/a"`` -> no value, PLACEHOLDER_VALUE (info): a dash may mean
  zero or not-applicable, so it is not interpreted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from trustqa.ingestion import warnings as W

Locale = Literal["en", "de"]
CURRENCY_SYMBOLS = "$€£¥₹"
PLACEHOLDERS = {"-", "–", "—", "n/a", "na", "nil", "...", "…", "n.a.", "–", "x"}
_FOOTNOTE_TAIL = re.compile(r"(\*+|[¹²³⁴⁵⁶⁷⁸⁹⁰]+|\([a-z]\)|\[[0-9a-z]\])$")
_CONFUSABLE = set("OoIlSBZ|")
_EN_THOUSANDS = re.compile(r"^\d{1,3}(,\d{3})+(\.\d+)?$")
_DE_THOUSANDS = re.compile(r"^\d{1,3}(\.\d{3})+(,\d+)?$")
_IN_THOUSANDS = re.compile(r"^\d{1,2}(,\d{2})+,\d{3}(\.\d+)?$")    # Indian grouping: 1,00,000 / 12,34,567
_PLAIN_INT = re.compile(r"^\d+$")
_DOT_DECIMAL = re.compile(r"^\d*\.\d+$")
_COMMA_DECIMAL = re.compile(r"^\d*,\d+$")
_SPACE_THOUSANDS = re.compile(r"^\d{1,3}([ \u00a0\u202f]\d{3})+([.,]\d+)?$")


@dataclass
class NumberParse:
    raw: str
    kind: Literal["number", "empty", "placeholder", "text", "suspect", "ambiguous"]
    value: Optional[float] = None
    unit: Optional[str] = None
    locale_used: Optional[Locale] = None
    candidates: dict[str, float] = field(default_factory=dict)  # for ambiguous: locale -> value
    codes: list[str] = field(default_factory=list)


def _interpretations(core: str) -> dict[str, float]:
    """All locale interpretations of an unsigned numeric core (no symbols)."""
    out: dict[str, float] = {}
    if _PLAIN_INT.match(core):
        return {"en": float(core), "de": float(core)}
    if _SPACE_THOUSANDS.match(core):
        flat = re.sub(r"[ \u00a0\u202f]", "", core)
        if "." in flat:
            out["en"] = float(flat)
        elif "," in flat:
            out["de"] = float(flat.replace(",", "."))
        else:
            out = {"en": float(flat), "de": float(flat)}
        return out
    if _EN_THOUSANDS.match(core):
        out["en"] = float(core.replace(",", ""))
    elif _IN_THOUSANDS.match(core):
        out["en"] = float(core.replace(",", ""))
    if _DE_THOUSANDS.match(core):
        out["de"] = float(core.replace(".", "").replace(",", "."))
    if _DOT_DECIMAL.match(core):
        out["en"] = float(core)
    if _COMMA_DECIMAL.match(core):
        out["de"] = float(core.replace(",", "."))
    return out


def parse_number(raw: Optional[str], locale: Optional[Locale] = None) -> NumberParse:
    if raw is None or not raw.strip():
        return NumberParse(raw or "", "empty")
    text = raw.strip()
    if text.lower() in PLACEHOLDERS:
        return NumberParse(raw, "placeholder", codes=[W.PLACEHOLDER_VALUE])

    codes: list[str] = []
    s = text
    m = _FOOTNOTE_TAIL.search(s)
    if m and any(ch.isdigit() for ch in s[: m.start()]):
        s = s[: m.start()].rstrip()
        codes.append(W.FOOTNOTE_MARKER)

    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1].strip()
        codes.append(W.ACCOUNTING_NEGATIVE)
    if s[:1] in ("-", "\u2212", "\u2013"):
        negative, s = (not negative), s[1:].strip()
    elif s[:1] == "+":
        s = s[1:].strip()

    unit: Optional[str] = None
    if s.endswith("%"):
        unit, s = "%", s[:-1].strip()
    if s[:1] and s[0] in CURRENCY_SYMBOLS:
        unit, s = s[0], s[1:].strip()
    elif s[-1:] and s[-1] in CURRENCY_SYMBOLS:
        unit, s = s[-1], s[:-1].strip()
    if s[:1] in ("-", "\u2212") and not negative:  # e.g. "$-5"
        negative, s = True, s[1:].strip()

    if not s or not any(ch.isdigit() for ch in s):
        return NumberParse(raw, "text")
    if any(ch in _CONFUSABLE for ch in s) and all(ch.isdigit() or ch in _CONFUSABLE or ch in ".,  " for ch in s):
        return NumberParse(raw, "suspect", codes=[W.OCR_SUSPECT_NUMBER])

    interp = _interpretations(s)
    if not interp:
        return NumberParse(raw, "text")
    sign = -1.0 if negative else 1.0
    values = {k: sign * v for k, v in interp.items()}
    if len(set(values.values())) == 1:
        loc = None if len(values) == 2 else next(iter(values))
        if loc is not None and loc != "en":
            codes.append(W.LOCALE_NUMBER_FORMAT)
        return NumberParse(raw, "number", next(iter(values.values())), unit, loc, codes=codes)  # type: ignore[arg-type]
    if locale and locale in values:
        return NumberParse(raw, "number", values[locale], unit, locale, codes=[*codes, W.LOCALE_NUMBER_FORMAT])
    return NumberParse(raw, "ambiguous", None, unit, None, values, codes=[*codes, W.AMBIGUOUS_NUMBER_FORMAT])


def resolve_column_locale(parses: list[NumberParse]) -> Optional[Locale]:
    """A column's locale is resolved only if its unambiguous cells agree on exactly one."""
    seen = {p.locale_used for p in parses if p.kind == "number" and p.locale_used}
    return next(iter(seen)) if len(seen) == 1 else None  # type: ignore[return-value]


_OCR_NUMERIC_TOKEN = re.compile(r"^[\(\-\u2212$€£¥₹]?[0-9OoIlSBZ|.,]*[0-9][0-9OoIlSBZ|.,]*%?\)?$")


def is_ocr_suspect_token(token: str) -> bool:
    """Numeric-looking OCR token that mixes digits with confusable letters."""
    t = token.strip(".,;:")
    return bool(_OCR_NUMERIC_TOKEN.match(t)) and any(ch in _CONFUSABLE for ch in t)
