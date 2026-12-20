"""Deterministic numerical verification (Phase 6). No model and no LLM are involved.

Interpretation (all deterministic, all recorded in ``NumericalCheck.notes``):

* digits via ``ingestion.numbers.parse_number`` (the Phase 2 parser): accounting negatives
  ``"(65)"`` = -65, thousands separators, decimals, ``%``; OCR-suspect (``1O5``) and
  locale-ambiguous (``1,234``) values are never interpreted;
* number words: ``"forty two"`` = 42, ``"one hundred and five"`` = 105, ``"two million"``;
* units: currency codes, symbols and words (``USD``, ``$``, ``euros``), scales
  (``k``/``thousand``, ``m``/``mn``/``million``, ``bn``/``billion``), percent, and a few
  measure families (energy, power, mass). ``"USD m"`` and ``"USD million"`` are the same unit
  (currency USD, scale 1e6). A bare ``m`` without a currency is ambiguous (million or metre)
  and is never used to prove equivalence;
* years 1900–2100 written without a unit are reporting periods, not quantities.

Evidence operands come from STRUCTURED table data wherever available: ``TableCell.parsed_value``,
the column unit (``column_units``, ``cell.unit``, or the unit in the column label), the row label
and the column label. When Docling missed the header row (``NO_TABLE_HEADER``, Known issue 11)
and the first body row is all text, that row is used as the column labels; the note says so.
Text evidence is parsed sentence by sentence.

A claim quantity is checked only against operands it is BOUND to: for a table cell the claim
must contain the row label and (when there is one) a content word of the column label; for
text, half of the claim's content words must occur in the operand's sentence. Values are
compared in base units (value × scale) within half a unit of the claim's last stated decimal
(plus the configured tolerances). Arithmetic claims (total, difference, change, percentage
change, ratio) are recomputed from the bound operands.

Units of a claimed number (Known issue 50): a unit written next to the number is its unit; a
number without one takes a unit stated elsewhere in the claim and attached to no other number
("The revenue (USD m) for North is 1,234.5"). A number with no unit at all is NEVER compared in
base units against a scaled evidence value: it is compared with the evidence value as written
(e.g. the cell "1,234.5" whose unit comes from the column label "Revenue (USD m)"), and the notes
say where the evidence unit came from. A number can fail (and so contradict) only when the claimed
and evidence units are both known and compatible (two unit-less values count as compatible); when
``units_consistent`` is unknown (None) a differing value is ``unverified_unit``, never a mismatch.

Same quantity (Known issues 64/65, 2026-11-16): binding a TEXT sentence to a claim only says the
sentence is about the claim's topic; a sentence holds many numbers. A claimed number can therefore
FAIL (mismatch, unit or period mismatch) against a text value only when the two are the same
quantity (``same_quantity``): when either is written as an identifier assignment ("N = 6",
"d_model = 512") the identifiers must be equal; otherwise the two numbers' local labels (content
words within 3 words before and 2 after the number, never across a neighbouring number or the words
attached to it, plus its unit) must share at least half of the larger label. A text value that is the same
quantity as the claimed number is a candidate even when its own sentence is not bound (a claim can
span several evidence sentences). And a claimed value that the cited text states verbatim (equal
value, compatible unit) is never failed against a different number: if it is not proven, it is
``unbound`` (INSUFFICIENT_EVIDENCE for that number), never a mismatch. Table cells are unchanged:
their row and column labels already identify the quantity.
"""

from __future__ import annotations

import functools
import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Optional

from trustqa.chunking.segmentation import sentence_spans
from trustqa.config import VerificationConfig
from trustqa.ingestion.numbers import parse_number
from trustqa.schemas.schema import ClaimRecord, ContentType, EvidenceRecord, NumericalCheck, NumericOperand

# --------------------------------------------------------------------------- units
CURRENCY_CODES = {"USD", "EUR", "GBP", "CHF", "JPY", "CNY", "INR", "CAD", "AUD", "SEK", "NOK", "DKK", "PLN", "CZK"}
CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR"}
CURRENCY_WORDS = {"dollar": "USD", "dollars": "USD", "euro": "EUR", "euros": "EUR", "pound": "GBP",
                  "pounds": "GBP", "yen": "JPY", "rupee": "INR", "rupees": "INR", "franc": "CHF", "francs": "CHF"}
SCALES = {"k": 1e3, "thousand": 1e3, "thousands": 1e3, "m": 1e6, "mn": 1e6, "mio": 1e6, "million": 1e6,
          "millions": 1e6, "bn": 1e9, "billion": 1e9, "billions": 1e9, "mrd": 1e9, "tn": 1e12, "trillion": 1e12,
          "trillions": 1e12}
MEASURES = {  # token -> (family, factor to the family's base unit)
    "%": ("percent", 1.0), "percent": ("percent", 1.0), "pct": ("percent", 1.0),
    "pp": ("percentage_point", 1.0), "bp": ("basis_point", 1.0), "bps": ("basis_point", 1.0),
    "kwh": ("energy", 1.0), "mwh": ("energy", 1e3), "gwh": ("energy", 1e6), "twh": ("energy", 1e9),
    "kw": ("power", 1.0), "mw": ("power", 1e3), "gw": ("power", 1e6),
    "kg": ("mass", 1.0), "t": ("mass", 1e3), "tonne": ("mass", 1e3), "tonnes": ("mass", 1e3),
    "ton": ("mass", 1e3), "tons": ("mass", 1e3),
}
PHRASES = {"per cent": "percent", "percentage point": "pp", "percentage points": "pp",
           "basis point": "bp", "basis points": "bp"}


@dataclass(frozen=True)
class Unit:
    raw: str = ""
    currency: Optional[str] = None
    scale: float = 1.0
    family: Optional[str] = None      # percent, energy, power, mass, ...
    factor: float = 1.0               # to the family's base unit
    ambiguous: bool = False           # bare "m": million or metre

    @property
    def is_empty(self) -> bool:
        return not (self.currency or self.family or self.scale != 1.0 or self.ambiguous)

    def describe(self) -> str:
        parts = []
        if self.currency:
            parts.append(f"currency {self.currency}")
        if self.scale != 1.0:
            parts.append(f"scale {self.scale:g}")
        if self.family:
            parts.append(f"{self.family}" + (f" x{self.factor:g}" if self.factor != 1.0 else ""))
        if self.ambiguous:
            parts.append("ambiguous 'm'")
        return ", ".join(parts) or "no unit"


NO_UNIT = Unit()


def _unit_tokens(s: str) -> list[str]:
    s = s.strip().strip("()[]").strip()
    for phrase, tok in PHRASES.items():
        s = re.sub(rf"\b{phrase}\b", tok, s, flags=re.IGNORECASE)
    out: list[str] = []
    for t in re.split(r"[\s/]+", s):
        if not t:
            continue
        if t[0] in CURRENCY_SYMBOLS and len(t) > 1:          # "€m", "$bn"
            out.extend([t[0], t[1:]])
        else:
            out.append(t)
    return out


def _is_unit_token(t: str) -> bool:
    tl = t.lower()
    return (t in CURRENCY_CODES or t in CURRENCY_SYMBOLS or tl in CURRENCY_WORDS or tl in SCALES
            or tl in MEASURES or t == "%")


def parse_unit(s: Optional[str]) -> Optional[Unit]:
    """Parse a unit string ("USD m", "€m", "billion euros", "%", "MWh"). None if any token is not a unit."""
    if not s or not s.strip():
        return None
    toks = _unit_tokens(s)
    if not toks or not all(_is_unit_token(t) for t in toks):
        return None
    currency = None
    scale = 1.0
    family = None
    factor = 1.0
    for t in toks:
        tl = t.lower()
        if t in CURRENCY_CODES:
            currency = t
        elif t in CURRENCY_SYMBOLS:
            currency = CURRENCY_SYMBOLS[t]
        elif tl in CURRENCY_WORDS:
            currency = CURRENCY_WORDS[tl]
        elif tl in SCALES:
            scale *= SCALES[tl]
        elif tl in MEASURES or t == "%":
            family, factor = MEASURES["%" if t == "%" else tl]
    ambiguous = currency is None and family is None and [t.lower() for t in toks] == ["m"]
    if ambiguous:
        scale = 1.0
    return Unit(raw=" ".join(s.split()), currency=currency, scale=scale, family=family, factor=factor,
                ambiguous=ambiguous)


def units_compatible(a: Unit, b: Unit) -> Optional[bool]:
    """True/False when both are stated; None when either is missing or ambiguous (unverifiable)."""
    if a.is_empty or b.is_empty or a.ambiguous or b.ambiguous:
        return None
    if a.currency != b.currency:
        return False
    return a.family == b.family


def _unit_key(u: Unit) -> tuple:
    return (u.currency, u.scale, u.family, u.factor)


def comparable_units(a: Unit, b: Unit) -> Optional[bool]:
    """Like ``units_compatible``, but two unit-less values are known and compatible (plain numbers)."""
    if a.is_empty and b.is_empty:
        return True
    return units_compatible(a, b)


def unit_label_from_text(label: str) -> Optional[Unit]:
    """The unit stated in a column label: "Revenue (USD m)" -> USD m; "Share %" -> %."""
    for inner in re.findall(r"\(([^()]{1,20})\)", label or ""):
        u = parse_unit(inner)
        if u is not None:
            return u
    m = re.search(r"(%|\b[A-Z]{3}\b(?:\s+(?:m|mn|bn|k|million|billion|thousand))?)\s*$", (label or "").strip())
    return parse_unit(m.group(1)) if m else None


# --------------------------------------------------------------------------- numbers
_SMALL = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
_BIG = {"hundred": 100, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_WORD = "|".join(list(_SMALL) + list(_TENS) + list(_BIG))
_NUM_WORDS = re.compile(rf"\b(?:{_WORD})(?:(?:\s+|-)(?:and\s+)?(?:{_WORD}))*\b", re.IGNORECASE)
_DIGITS = re.compile(r"(?<![\w.])[-+−]?[$€£¥₹]?\(?\d+(?:[.,]\d+|[  ]\d{3}(?!\d))*\)?%?(?![\w])")
_PERIOD = re.compile(r"\b(?:FY\s?)?(?:Q[1-4]\s?)?(19\d{2}|20\d{2}|21\d{2})(?:\s?/\s?(\d{2}))?\b", re.IGNORECASE)


def words_to_number(text: str) -> Optional[float]:
    total, current = 0.0, 0.0
    seen = False
    for tok in re.split(r"[\s-]+", text.lower()):
        if tok == "and" or not tok:
            continue
        if tok in _SMALL:
            current += _SMALL[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current = (current or 1) * 100
        elif tok in _BIG:
            total += (current or 1) * _BIG[tok]
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


def periods_in(text: str) -> set[str]:
    """Normalised reporting periods mentioned in a text ("FY2025" -> "2025", "Q3 2025" -> "Q3 2025")."""
    out = set()
    for m in _PERIOD.finditer(text or ""):
        q = re.search(r"Q[1-4]", m.group(0), re.IGNORECASE)
        out.add(f"{q.group(0).upper()} {m.group(1)}" if q else m.group(1))
    return out


def _period_compatible(claim_periods: set[str], op_period: Optional[str]) -> bool:
    if not claim_periods or not op_period:
        return True
    years = {p.split()[-1] for p in claim_periods}
    return op_period in claim_periods or op_period.split()[-1] in years and " " not in op_period


@dataclass
class Quantity:
    raw: str                      # number text exactly as written
    value: float                  # as written (accounting negatives and words interpreted), unscaled
    unit: Unit
    start: int
    end: int
    decimals: int = 0
    notes: list[str] = field(default_factory=list)   # interpretation steps (proofs)

    @property
    def base(self) -> float:
        return self.value * self.unit.scale * self.unit.factor

    @property
    def text(self) -> str:
        return f"{self.raw} {self.unit.raw}".strip() if self.unit.raw and self.unit.raw not in self.raw else self.raw


def _unit_after(text: str, pos: int) -> tuple[Optional[Unit], int]:
    m = re.match(r"\s*((?:[A-Za-z%€$£]+\.?)(?:\s+[A-Za-z%]+)?)", text[pos:])
    if not m:
        return None, pos
    words = m.group(1).split()
    for n in (2, 1):                                 # longest unit phrase first
        if len(words) >= n:
            cand = " ".join(words[:n]).rstrip(".")
            u = parse_unit(cand)
            if u is not None:
                end = pos + m.start(1) + len(" ".join(words[:n]))
                return u, end
    return None, pos


def _unit_before(text: str, start: int) -> Optional[Unit]:
    m = re.search(r"(?<![\w])([A-Z]{3})\s*$", text[:start])
    if m and m.group(1) in CURRENCY_CODES:
        return parse_unit(m.group(1))
    return None


CLOCK = Unit(raw="time of day", family="clock")
_TIME = re.compile(r"(?<![\w.:])(?:(?P<h>[01]?\d|2[0-3])(?::(?P<m>[0-5]\d)|\.(?P<m2>[0-5]\d)(?=\s*[aApP]\.?[mM]\b))"
                   r"(?:\s*(?P<ap>[aApP])\.?[mM]\.?(?![\w]))?"
                   r"|(?P<h3>1[0-2]|0?[1-9])\s*(?P<ap3>[aApP])\.?[mM]\.?(?![\w]))(?![\w:])")


def clock_times(text: str) -> list[Quantity]:
    """Times of day ("8:00 AM", "9 pm", "21:30") as one quantity each, valued in minutes after midnight, so
    "8 AM", "8:00 AM" and "08:00" compare equal and "8:00" is never read as the numbers 8 and 0."""
    out: list[Quantity] = []
    for m in _TIME.finditer(text):
        h = int(m.group("h") or m.group("h3"))
        mins = int(m.group("m") or m.group("m2") or 0)
        ap = (m.group("ap") or m.group("ap3") or "").lower()
        if ap:
            if not 1 <= h <= 12:
                continue
            h = h % 12 + (12 if ap == "p" else 0)
        raw = m.group(0).strip()
        if raw.endswith(".") and raw[-3:-2] != ".":      # "9:00 PM." ends a sentence; "9 p.m." keeps its dot
            raw = raw[:-1]
        out.append(Quantity(raw, float(h * 60 + mins), CLOCK, m.start(), m.start() + len(m.group(0).rstrip()), 0,
                            [f"'{raw}' is a time of day: {h:02d}:{mins:02d}"]))
    return out


def _text_locale(text: str) -> str:
    """'de' when the text's unambiguous numbers use a decimal comma or dot thousands ("3,5", "1.234,5"), else
    'en'."""
    votes = {"en": 0, "de": 0}
    for m in _DIGITS.finditer(text):
        p = parse_number(m.group(0), None)
        if p.kind == "number" and p.locale_used in votes and re.search(r"[.,]", m.group(0)):
            votes[p.locale_used] += 1
    return "de" if votes["de"] > votes["en"] else "en"


def extract_quantities(text: str, locale: Optional[str] = "en") -> list[Quantity]:
    """Quantities in running text, in order; years without units are periods and are skipped."""
    out: list[Quantity] = clock_times(text)
    taken: list[tuple[int, int]] = [(q.start, q.end) for q in out]
    guess = None
    for m in _DIGITS.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue                                   # part of a time of day
        raw = m.group(0)
        p = parse_number(raw, locale)
        notes: list[str] = []
        if p.kind == "ambiguous" and locale is None:
            # "1,240" / "9,500": thousands in English, a decimal in German. Read it the way the text's other,
            # unambiguous numbers are written; English (the answer language) when nothing tells.
            guess = guess or _text_locale(text)
            if p.candidates.get(guess) is not None:
                p = parse_number(raw, guess)
                notes.append(f"'{raw}' read as {p.value:g} ({'thousands separator' if guess == 'en' else 'decimal comma'}"
                             f", the text's number format)")
        if p.kind != "number" or p.value is None:
            continue
        value = float(p.value)
        if "ACCOUNTING_NEGATIVE" in p.codes:
            notes.append(f"'{raw}' is an accounting negative: {value:g}")
        unit, end = _unit_after(text, m.end())
        sym = raw.lstrip("-+−(")[:1]
        if sym in CURRENCY_SYMBOLS:
            unit = parse_unit(sym + (" " + unit.raw if unit else ""))
        before = _unit_before(text, m.start())
        if before is not None:
            unit = parse_unit(before.raw + (" " + unit.raw if unit else ""))
        if raw.endswith("%"):
            unit = parse_unit("%")
        unit = unit or NO_UNIT
        digits = raw.strip("()%$€£¥₹+-− ")
        if unit.is_empty and re.fullmatch(r"(19|20|21)\d{2}", digits):
            continue                                   # a year: reporting period, not a quantity
        dec = len(digits.split(".")[1]) if "." in digits else 0
        out.append(Quantity(raw, value, unit, m.start(), max(end, m.end()), dec, notes))
        taken.append((m.start(), max(end, m.end())))
    for m in _NUM_WORDS.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue                                   # "million" belonging to "1,234.5 USD million"
        value = words_to_number(m.group(0))
        if value is None:
            continue
        unit, end = _unit_after(text, m.end())
        out.append(Quantity(m.group(0), value, unit or NO_UNIT, m.start(), max(end, m.end()), 0,
                            [f"number words '{m.group(0)}' = {value:g}"]))
    return sorted(out, key=lambda q: q.start)


_MENTION_CODE = re.compile(r"(?<![\w])([A-Z]{3})(?:\s+(?:m|mn|bn|k|million|millions|billion|billions|thousand|"
                           r"thousands))?(?![\w])")


def claim_unit_mentions(text: str, quantities: Sequence[Quantity]) -> list[tuple[Unit, str]]:
    """Units stated in a claim but attached to no number, e.g. "(USD m)" in "The revenue (USD m)
    for the North region is 1,234.5." or in "the 'Revenue (USD m)' column". One entry per distinct
    unit, with the verbatim mention. A unit inside a quantity's span ("1,234.5 USD m") or directly
    in front of a number ("USD 15 m") belongs to that number and is not a mention."""
    def attached(s: int, e: int) -> bool:
        return any(q.start <= s < q.end or (q.start >= e and not text[e:q.start].strip()) for q in quantities)

    found: dict[tuple, tuple[Unit, str]] = {}
    for m in re.finditer(r"\(([^()]{1,20})\)", text):
        u = parse_unit(m.group(1))
        if u is not None and not u.ambiguous and not attached(m.start(), m.end()):
            found.setdefault(_unit_key(u), (u, m.group(0)))
    for m in _MENTION_CODE.finditer(text):
        if m.group(1) in CURRENCY_CODES and not attached(m.start(), m.end()):
            u = parse_unit(m.group(0))
            if u is not None:
                found.setdefault(_unit_key(u), (u, m.group(0)))
    return list(found.values())


# --------------------------------------------------------------------------- evidence operands
STOP = set("""a an and are as at be been by for from had has have in is it its of on or that the their this to was
were which with than then there these those also into per over under between both each other such about after
before during more most less least very total sum combined value values""".split())


def _fold(text: str) -> str:
    """Lower case without accents ("Café" -> "cafe"), so accented and plain spellings are the same word."""
    t = (text or "").lower()
    if t.isascii():
        return t
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z\-]{2,}", _fold(text))
            if w not in STOP and w not in SCALES and w not in CURRENCY_WORDS and w not in MEASURES
            and w not in _SMALL and w not in _TENS and w not in _BIG}


@dataclass
class Operand:
    operand: NumericOperand
    base: float
    unit: Unit
    evidence: EvidenceRecord
    row_label: Optional[str] = None
    col_label: Optional[str] = None
    context: str = ""                  # sentence (text) or "row | column" (table)
    notes: list[str] = field(default_factory=list)
    suspect: bool = False              # OCR-suspect / uncertain cell: never used for support
    low_ocr: bool = False              # OCR evidence below min confidence: cannot support a number
    # where the unit came from: "cell", "column_units", "column_label" (table), "text", or None (no unit)
    unit_source: Optional[str] = None
    # text operands: (start, end) of the number (and its unit) in ``context`` (Known issues 64/65)
    span: Optional[tuple[int, int]] = None

    @property
    def doc_id(self) -> str:
        return self.evidence.document.doc_id

    @property
    def is_table(self) -> bool:
        return self.row_label is not None or self.col_label is not None


_BLOCKING_CELL_CODES = {"OCR_SUSPECT_NUMBER", "OCR_UNCERTAIN_NUMBER", "AMBIGUOUS_NUMBER_FORMAT"}


def _is_text_cell(s: Optional[str]) -> bool:
    if s is None or not s.strip():
        return False
    p = parse_number(s)
    return p.kind in ("text",) and not re.search(r"\d", s)


def table_operands(ev: EvidenceRecord, min_ocr_conf: float) -> list[Operand]:
    data = ev.content.structured_data
    if data is None:
        return []
    n_head = len(data.header_rows)
    grid = [list(r) for r in data.header_rows] + [list(r) for r in data.rows]
    headers = list(data.headers) + [""] * max(0, data.n_cols - len(data.headers))
    label_row_used: Optional[int] = None
    if not any(h.strip() for h in headers) and data.rows:
        first = data.rows[0]
        cells = [c for c in first if c is not None and c.strip()]
        if len(cells) >= 2 and all(_is_text_cell(c) for c in cells):
            headers = [c or "" for c in first] + [""] * max(0, data.n_cols - len(first))
            label_row_used = n_head
    units = list(data.column_units) + [None] * max(0, data.n_cols - len(data.column_units))
    page = ev.page_nums[0]
    low_ocr = _low_ocr(ev, min_ocr_conf)
    out: list[Operand] = []
    for cell in data.cells:
        if cell.is_header or cell.row == label_row_used or cell.parsed_value is None:
            continue
        row = grid[cell.row] if cell.row < len(grid) else []
        row_label = next((c for c in row if _is_text_cell(c)), None)
        col_label = headers[cell.col] if cell.col < len(headers) else ""
        notes: list[str] = []
        is_pct = cell.raw_text.strip().endswith("%")
        unit = parse_unit("%") if is_pct else (parse_unit(cell.unit) if cell.unit else None)
        unit_source = "cell" if unit is not None else None
        if unit is None and units[cell.col]:
            unit = parse_unit(units[cell.col])
            if unit is not None:
                unit_source = "column_units"
                notes.append(f"unit '{unit.raw}' taken from the table's unit for column {cell.col}"
                             + (f" ('{col_label}')" if col_label else ""))
        if unit is None and col_label:
            unit = unit_label_from_text(col_label)
            if unit is not None:
                unit_source = "column_label"
                src = "the first body row (NO_TABLE_HEADER)" if label_row_used is not None else "the column header"
                notes.append(f"unit '{unit.raw}' taken from the column label '{col_label}' in {src}")
        p = parse_number(cell.raw_text)
        if "ACCOUNTING_NEGATIVE" in p.codes:
            notes.append(f"'{cell.raw_text}' is an accounting negative: {cell.parsed_value:g}")
        unit = unit or NO_UNIT
        period = next(iter(sorted(periods_in(col_label) or periods_in(row_label or ""))), None)
        suspect = any(w.code in _BLOCKING_CELL_CODES for w in cell.warnings)
        body_row = cell.row - n_head
        start = ev.relationships.table_row_range[0] if ev.relationships.table_row_range else 0
        op = NumericOperand(value=float(cell.parsed_value), raw_text=cell.raw_text, unit=unit.raw or None,
                            evidence_id=ev.evidence_id, page_num=cell.page_num or page, table_id=data.table_id,
                            row=n_head + body_row + start if body_row >= 0 else cell.row, col=cell.col,
                            period=period)
        out.append(Operand(op, float(cell.parsed_value) * unit.scale * unit.factor, unit, ev, row_label,
                           col_label or None, f"{row_label or ''} | {col_label or ''}", notes, suspect, low_ocr,
                           unit_source if not unit.is_empty else None))
    return out


def _low_ocr(ev: EvidenceRecord, min_conf: float) -> bool:
    confs = [p.ocr_confidence for p in ev.provenance if p.extraction_method.is_ocr and p.ocr_confidence is not None]
    return bool(confs) and min(confs) < min_conf


def text_operands(ev: EvidenceRecord, min_ocr_conf: float, text: Optional[str] = None) -> list[Operand]:
    text = ev.content.text_representation if text is None else text
    out: list[Operand] = []
    low = _low_ocr(ev, min_ocr_conf)
    for s, e in sentence_spans(text) or [(0, len(text))]:
        sent = text[s:e]
        periods = periods_in(sent)
        for q in extract_quantities(sent, locale=None):
            op = NumericOperand(value=q.value, raw_text=q.raw, unit=q.unit.raw or None, evidence_id=ev.evidence_id,
                                page_num=ev.page_nums[0], period=next(iter(sorted(periods)), None))
            out.append(Operand(op, q.base, q.unit, ev, None, None, sent, list(q.notes), False, low,
                               None if q.unit.is_empty else "text", span=(q.start, q.end)))
    return out


def evidence_operands(ev: EvidenceRecord, min_ocr_conf: float) -> list[Operand]:
    if ev.content.type == ContentType.TABLE and ev.content.structured_data is not None:
        # a cell holding prose (model cards, "key facts" tables) is read like text; numeric cells stay cells
        prose = [c.raw_text for c in ev.content.structured_data.cells
                 if c.parsed_value is None and c.raw_text and len(c.raw_text.split()) >= PROSE_CELL_WORDS]
        return table_operands(ev, min_ocr_conf) + [op for t in prose for op in text_operands(ev, min_ocr_conf, t)]
    return text_operands(ev, min_ocr_conf)


PROSE_CELL_WORDS = 6


# --------------------------------------------------------------------------- claim checking
def _contains_phrase(text: str, phrase: str) -> bool:
    return bool(phrase) and re.search(r"(?<!\w)" + re.escape(phrase.strip().lower()) + r"(?!\w)",
                                      text.lower()) is not None


def bound(claim_text: str, op: Operand) -> bool:
    if op.row_label is not None or op.col_label is not None:     # table cell
        if not op.row_label or not _contains_phrase(claim_text, op.row_label):
            return False
        col_words = content_words(op.col_label or "")
        return not col_words or bool(col_words & content_words(claim_text))
    cw = {_stem(w) for w in content_words(claim_text)}       # "opens" binds to "open", "Sundays" to "Sunday"
    if not cw:
        return False
    return len(cw & {_stem(w) for w in content_words(op.context)}) / len(cw) >= 0.5


# --------------------------------------------------------------------------- same quantity (Known issues 64/65)
LABEL_WORDS_BEFORE = 3
LABEL_WORDS_AFTER = 2
_LABEL_WORD = re.compile(r"[A-Za-z][A-Za-z\-]*")
_IDENT = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*(?:=|:=)\s*$")


@functools.lru_cache(maxsize=8192)
def _number_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Every written number: parsed quantities (with their units) AND raw digit runs the parser leaves
    uninterpreted (years, locale-ambiguous '300,000'), so a label never runs across another number."""
    spans = {(q.start, q.end) for q in extract_quantities(text, locale=None)}
    spans |= {(m.start(), m.end()) for m in _DIGITS.finditer(text)}
    return tuple(sorted(spans))


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


@functools.lru_cache(maxsize=16384)
def quantity_label(text: str, start: int, end: int) -> tuple[frozenset[str], Optional[str]]:
    """(local label, identifier) of the number at ``text[start:end]``: the content words within
    ``LABEL_WORDS_BEFORE`` words before and ``LABEL_WORDS_AFTER`` after it (never past a neighbouring
    number), its unit words, and the identifier when it is written as an assignment ("N = 6")."""
    spans = [s for s in _number_spans(text) if not (s[0] < end and start < s[1])]
    prev = [e for s, e in spans if e <= start]
    prev_end = max(prev, default=0)
    next_start = min((s for s, e in spans if s >= end), default=len(text))
    before, after = text[prev_end:start], text[end:next_start]
    m = _IDENT.search(before)
    ident = m.group(1) if m else None
    before_words = _LABEL_WORD.findall(before)
    if prev:
        # words directly attached to the previous number are ITS label ("100,000 steps or 12 hours"), but not
        # across punctuation ("table 3), step time was 1.0 seconds")
        attached = re.match(r"[^,;:()\[\].!?]*", before).group(0)
        before_words = before_words[min(LABEL_WORDS_AFTER, len(_LABEL_WORD.findall(attached))):]
    words = before_words[-LABEL_WORDS_BEFORE:] + _LABEL_WORD.findall(after)[:LABEL_WORDS_AFTER] \
        + _LABEL_WORD.findall(text[start:end])
    if ident is not None:
        words = [w for w in words if w != ident]
    return frozenset(_stem(w) for w in content_words(" ".join(words))), ident


def same_quantity(claim_text: str, q: Quantity, op: Operand) -> bool:
    """Whether evidence operand ``op`` states the same quantity as claim number ``q`` (see module doc).
    Table cells are identified by their row/column binding and always qualify."""
    if op.is_table or op.span is None:
        return True
    cl, cid = quantity_label(claim_text, q.start, q.end)
    ol, oid = quantity_label(op.context, op.span[0], op.span[1])
    if cid is not None or oid is not None:
        return cid is not None and cid == oid
    return bool(cl) and bool(ol) and _shared_label_words(cl, ol) / max(len(cl), len(ol)) >= 0.5


def _shared_label_words(a: frozenset[str], b: frozenset[str]) -> int:
    """Label words in common; a word also matches a longer word it ends ("trained" / "pretrained")."""
    return sum(1 for w in a if w in b or (len(w) >= 5 and any(len(x) > len(w) and x.endswith(w) for x in b))
               or any(len(x) >= 5 and len(w) > len(x) and w.endswith(x) for x in b))


_NAME_BEFORE = re.compile(r"([A-Z][A-Za-z]*(?:-[A-Za-z]+)*)[\s-]$")


def _name_before(text: str, q: Quantity) -> Optional[str]:
    m = _NAME_BEFORE.search(text[max(0, q.start - 40):q.start])
    return m.group(1) if m else None


def _is_name_number(text: str, q: Quantity, cited: Sequence[EvidenceRecord]) -> bool:
    """A unit-less integer written right after a capitalised word ("Llama 2", "GPT-4", "Figure 3") whose exact
    "<Name> <n>" form appears in the cited evidence is part of a name, not a quantity to verify."""
    if not q.unit.is_empty or q.decimals or not q.raw.isdigit():
        return False
    name = _name_before(text, q)
    if not name or text[q.end:q.end + 1].isalnum():
        return False
    pat = re.compile(r"(?<!\w)" + re.escape(name) + r"[\s-]" + re.escape(q.raw) + r"(?![\w.])")
    return any(pat.search(e.content.text_representation) for e in cited)


def _tolerance(q: Quantity, ref: float, cfg: VerificationConfig, multiplier: Optional[float] = None) -> float:
    """Half a unit of the claim's last decimal, in the units the comparison is made in."""
    mult = q.unit.scale * q.unit.factor if multiplier is None else multiplier
    rounding = 0.5 * 10 ** (-q.decimals) * mult
    return max(rounding, cfg.numeric_abs_tolerance, cfg.numeric_rel_tolerance * abs(ref))


_COLUMN_SOURCES = ("column_label", "column_units")


@dataclass
class _Comparison:
    """How one claimed number is compared with one evidence operand (Known issue 50)."""
    op: Operand
    unit: Unit                 # unit the claimed number is read in (own, mentioned in the claim, or none)
    units_consistent: Optional[bool]
    claimed: float
    computed: float
    tol: float
    as_written: bool           # compared with the evidence value as written (unscaled), not in base units
    notes: list[str]
    raw_equal: bool = False

    @property
    def matches(self) -> bool:
        return abs(self.claimed - self.computed) <= self.tol or self.raw_equal


ARITH_CUES = [
    ("percent_change", re.compile(r"\b(rose|increased|grew|fell|decreased|declined|dropped|changed)\b.*(%|percent)",
                                  re.IGNORECASE)),
    ("sum", re.compile(r"\b(total|sum|combined|together|altogether|aggregate)\b", re.IGNORECASE)),
    ("change", re.compile(r"\b(rose|increased|grew|fell|decreased|declined|dropped)\s+by\b", re.IGNORECASE)),
    ("difference", re.compile(r"\b(difference|gap|more than|less than|higher than|lower than)\b", re.IGNORECASE)),
    ("ratio", re.compile(r"\b(times|ratio)\b", re.IGNORECASE)),
]


@dataclass
class QuantityOutcome:
    quantity: Quantity
    # matched | mismatch | period_mismatch | unit_mismatch | arithmetic_error | unbound | unverified_arithmetic
    # | unverified_unit (value differs but the units are not both known: never a mismatch, Known issue 50)
    status: str
    check: Optional[NumericalCheck] = None
    operands: list[Operand] = field(default_factory=list)
    proof: list[str] = field(default_factory=list)
    # extraction-quality flags of the matched operands: recorded here, applied by the verifier's quality
    # policy (verification.quality_aware), never part of the semantic match itself
    quality_flags: list[str] = field(default_factory=list)


@dataclass
class ClaimNumericResult:
    claim_id: str
    quantities: list[Quantity] = field(default_factory=list)
    outcomes: list[QuantityOutcome] = field(default_factory=list)
    checks: list[NumericalCheck] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)

    @property
    def is_numerical(self) -> bool:
        return bool(self.quantities)

    @property
    def all_matched(self) -> bool:
        return bool(self.outcomes) and all(o.status == "matched" for o in self.outcomes)

    @property
    def failed(self) -> bool:
        return any(c.matches is False for c in self.checks)

    def evidence_ids(self, status: str) -> list[str]:
        return list(dict.fromkeys(op.operand.evidence_id for o in self.outcomes if o.status == status
                                  for op in o.operands))


def _identity_check(q: Quantity, c: _Comparison, matches: Optional[bool], cfg: VerificationConfig,
                    notes: list[str]) -> NumericalCheck:
    if not c.as_written:
        formula = "identity: claimed value = evidence value (base units)"
    elif c.units_consistent is True:
        formula = "identity: claimed value = evidence value as written (same unit)"
    else:
        formula = "identity: claimed value = evidence value as written (unscaled; units not both known)"
    return NumericalCheck(
        operands=[c.op.operand], formula=formula, computed_value=c.computed, computed_unit=c.op.unit.raw or None,
        claimed_value=c.claimed, claimed_unit=c.unit.raw or None, abs_tolerance=c.tol,
        rel_tolerance=cfg.numeric_rel_tolerance, units_consistent=c.units_consistent, matches=matches, notes=notes)


def _proof_notes(q: Quantity, c: _Comparison) -> list[str]:
    op, unit = c.op, c.unit
    notes = list(q.notes) + list(op.notes) + list(c.notes)
    if q.raw != op.operand.raw_text:
        notes.append(f"claimed '{q.raw}' = {q.value:g}; evidence '{op.operand.raw_text}' = {op.operand.value:g}")
    if unit.raw and op.unit.raw and unit.raw != op.unit.raw:
        notes.append(f"unit equivalence: claimed '{unit.raw}' ({unit.describe()}) vs evidence "
                     f"'{op.unit.raw}' ({op.unit.describe()})")
    if unit.raw and op.unit.is_empty:
        notes.append(f"evidence states no unit for this value; claimed unit '{unit.raw}' is unverified")
    return notes


def _compare(q: Quantity, op: Operand, mention: Optional[tuple[Unit, str]], cfg: VerificationConfig
             ) -> _Comparison:
    """Read the claimed number in its own unit, else in a unit mentioned elsewhere in the claim, else
    with no unit. A number without a known unit is compared with the evidence value AS WRITTEN, never
    in base units against a scaled value (Known issue 50)."""
    notes: list[str] = []
    own = not q.unit.is_empty
    if own:
        unit = q.unit
    elif mention is not None and not op.unit.is_empty:
        unit = mention[0]
        notes.append(f"claimed '{q.raw}' has no unit next to it; unit '{unit.raw}' taken from its mention "
                     f"elsewhere in the claim: {mention[1]!r}")
    else:
        unit = NO_UNIT
    uc = comparable_units(unit, op.unit)
    col = op.unit_source in _COLUMN_SOURCES
    if uc is True and not own and not op.unit.is_empty \
            and unit.scale * unit.factor == op.unit.scale * op.unit.factor:
        # the claim states the column's unit elsewhere: compare the bare number with the cell as written
        if col:
            notes.append(f"the evidence unit '{op.unit.raw}' was taken from the column; compared with the "
                         f"value as written ('{op.operand.raw_text}')")
        return _Comparison(op, unit, True, q.value, op.operand.value, _tolerance(q, op.operand.value, cfg, 1.0),
                           True, notes)
    if uc is None:
        if unit.is_empty and not op.unit.is_empty:
            where = "the column" if col else "the evidence"
            notes.append(f"claimed '{q.raw}' states no unit; compared with the evidence value as written "
                         f"('{op.operand.raw_text}' = {op.operand.value:g}), not in base units; the evidence unit "
                         f"'{op.unit.raw}' was taken from {where} and is not stated in the claim, so the unit is "
                         "unverified")
        else:
            notes.append(f"units not both known (claimed: {unit.describe()}; evidence: {op.unit.describe()}); "
                         f"compared as written ('{q.raw}' vs '{op.operand.raw_text}')")
        return _Comparison(op, unit, None, q.value, op.operand.value, _tolerance(q, op.operand.value, cfg, 1.0),
                           True, notes)
    claimed = q.value * unit.scale * unit.factor
    return _Comparison(op, unit, uc, claimed, op.base,
                       _tolerance(q, op.base, cfg, unit.scale * unit.factor), False, notes,
                       raw_equal=bool(uc) and op.operand.raw_text.strip() == q.raw.strip()
                       and op.unit.scale == unit.scale)


def _compute(kind: str, a: float, b: float) -> Optional[float]:
    if kind == "sum":
        return a + b
    if kind == "difference":
        return abs(b - a)
    if kind == "change":
        return b - a
    if kind == "percent_change":
        return None if a == 0 else (b - a) / abs(a) * 100
    if kind == "ratio":
        return None if a == 0 else b / a
    return None


class NumericalValidator:
    def __init__(self, cfg: VerificationConfig) -> None:
        self.cfg = cfg

    def operands(self, evidence: Iterable[EvidenceRecord]) -> dict[str, list[Operand]]:
        return {e.evidence_id: evidence_operands(e, self.cfg.min_ocr_confidence) for e in evidence}

    def check_claim(self, claim: ClaimRecord, cited: Sequence[EvidenceRecord],
                    operands: dict[str, list[Operand]]) -> ClaimNumericResult:
        quantities = extract_quantities(claim.text)
        names = [q for q in quantities if _is_name_number(claim.text, q, cited)]
        res = ClaimNumericResult(claim.claim_id, [q for q in quantities if q not in names])
        for q in names:
            res.trace.append(f"'{q.raw}' in '{_name_before(claim.text, q)} {q.raw}' is part of a name the evidence "
                             "states verbatim, not a quantity")
        if not res.quantities:
            return res
        claim_periods = periods_in(claim.text)
        mentions = claim_unit_mentions(claim.text, res.quantities)
        mention = mentions[0] if len(mentions) == 1 else None
        if len(mentions) > 1:
            res.trace.append(f"several units mentioned in the claim ({[m[1] for m in mentions]}): none is applied "
                             "to numbers without their own unit")
        pool = [op for e in cited for op in operands.get(e.evidence_id, [])]
        bound_ops = [op for op in pool if bound(claim.text, op)]
        matched: list[tuple[Quantity, Operand]] = []
        for q in res.quantities:
            out = self._check_quantity(q, bound_ops, claim_periods, mention, claim_text=claim.text, pool=pool,
                                       cited=cited)
            res.outcomes.append(out)
            if out.check is not None:
                res.checks.append(out.check)
            if out.status == "matched":
                matched.append((q, out.operands[0]))
        self._arithmetic(claim, res, matched, bound_ops, claim_periods, mention)
        for o in res.outcomes:
            res.trace.append(f"{o.quantity.text!r}: {o.status}" + (f" ({'; '.join(o.proof)})" if o.proof else ""))
        return res

    def _check_quantity(self, q: Quantity, ops: list[Operand], claim_periods: set[str],
                        mention: Optional[tuple[Unit, str]] = None, *, claim_text: str = "",
                        pool: Sequence[Operand] = (), cited: Sequence[EvidenceRecord] = ()) -> QuantityOutcome:
        # candidates: the bound operands, plus text values elsewhere in the cited evidence that are the
        # SAME quantity as this number (a claim may span several evidence sentences; Known issue 64)
        seen = {id(op) for op in ops}
        extra = [op for op in pool if id(op) not in seen and not op.is_table and same_quantity(claim_text, q, op)]
        cmps_all = [_compare(q, op, mention, self.cfg) for op in list(ops) + extra]
        dims_all = [c for c in cmps_all if c.units_consistent is not False]
        in_period_all = [c for c in dims_all if _period_compatible(claim_periods, c.op.operand.period)]
        hits = [c for c in in_period_all if c.matches]
        if not hits:
            # a number may FAIL only against the same quantity: never against another number that merely
            # shares a bound sentence (Known issues 64/65)
            cmps = [c for c in cmps_all if same_quantity(claim_text, q, c.op)]
            if any(not c.op.is_table for c in cmps):
                stated = self._stated_verbatim(q, mention, pool, cited)
                if stated is not None:
                    why = (f"the claimed value '{q.raw}' is stated in the cited evidence ({stated}) but is not "
                           "proven to be the same quantity: not compared with a different number, not contradicted")
                    return QuantityOutcome(q, "unbound", proof=[why])
            if len(cmps) < len(cmps_all) and not cmps:
                return QuantityOutcome(q, "unbound", proof=[
                    f"no bound evidence value is the same quantity as '{q.raw}' (other numbers in the bound "
                    "sentences are about different quantities)"])
        else:
            cmps = cmps_all
        dims = [c for c in cmps if c.units_consistent is not False]
        if not dims:
            if cmps:
                c = min(cmps, key=lambda c: abs(c.op.operand.value - q.value))
                why = (f"different units: claimed '{c.unit.raw}' ({c.unit.describe()}), evidence "
                       f"'{c.op.unit.raw}' ({c.op.unit.describe()}); no conversion between currencies or families")
                check = _identity_check(q, c, False, self.cfg, _proof_notes(q, c) + [why])
                return QuantityOutcome(q, "unit_mismatch", check, [c.op], [why])
            return QuantityOutcome(q, "unbound")
        in_period = [c for c in dims if _period_compatible(claim_periods, c.op.operand.period)]
        if hits:
            # semantic match only; extraction quality is reported separately (Part V §4). Clean operands first.
            hits = sorted(hits, key=lambda c: (c.op.suspect or c.op.low_ocr))
            c = hits[0]
            notes = _proof_notes(q, c)
            flags = [f"{h.op.operand.evidence_id}: " + ("OCR-uncertain or suspect cell" if h.op.suspect else
                                                        "OCR text below verification.min_ocr_confidence")
                     for h in hits if h.op.suspect or h.op.low_ocr]
            # every matching operand is a support candidate (several cited documents may state the value)
            return QuantityOutcome(q, "matched", _identity_check(q, c, True, self.cfg, notes), [h.op for h in hits],
                                   notes, flags)
        known = [c for c in in_period if c.units_consistent is True]
        if known:
            # only a value whose units are known and compatible can fail (and so contradict)
            c = min(known, key=lambda c: abs(c.computed - c.claimed))
            notes = _proof_notes(q, c) + ["value differs from the bound evidence value"]
            return QuantityOutcome(q, "mismatch", _identity_check(q, c, False, self.cfg, notes), [c.op], notes)
        if in_period:
            c = min(in_period, key=lambda c: abs(c.computed - c.claimed))
            why = ("value differs from the bound evidence value as written, but the claimed and evidence units are "
                   "not both known (units_consistent unknown): unverified, not a mismatch")
            notes = _proof_notes(q, c) + [why]
            return QuantityOutcome(q, "unverified_unit", _identity_check(q, c, None, self.cfg, notes), [c.op],
                                   notes)
        ops_in = [c.op for c in dims]
        return QuantityOutcome(q, "period_mismatch", operands=ops_in,
                               proof=[f"bound evidence values are for period(s) "
                                      f"{sorted({o.operand.period for o in ops_in if o.operand.period})}, claim states "
                                      f"{sorted(claim_periods)}"])

    def _stated_verbatim(self, q: Quantity, mention: Optional[tuple[Unit, str]], pool: Sequence[Operand],
                         cited: Sequence[EvidenceRecord] = ()) -> Optional[str]:
        """Where cited TEXT evidence states the claimed value, or None: a text operand with an equal value
        (units not incompatible), or the claimed number written verbatim in the text (this also covers
        values the parser deliberately leaves uninterpreted, e.g. the locale-ambiguous '300,000').
        Such a value is never failed against a different number (Known issue 64)."""
        for op in pool:
            if op.is_table:
                continue
            c = _compare(q, op, mention, self.cfg)
            if c.units_consistent is not False and c.matches:
                return f"'{op.operand.raw_text}' in {op.context.strip()[:120]!r}"
        raw = q.raw.strip()
        if not re.search(r"\d", raw):
            return None
        rx = re.compile(r"(?<![\w.,])" + re.escape(raw) + r"(?![\w]|[.,]\d)")
        for ev in cited:
            if ev.content.type == ContentType.TABLE and ev.content.structured_data is not None:
                continue
            # only numbers the parser left UNINTERPRETED: a parsed operand with this text was already
            # compared above with its unit (e.g. '4.2 billion euros' must still fail '4.2 billion dollars')
            parsed = {op.operand.raw_text.strip() for op in pool if op.evidence is ev or
                      op.operand.evidence_id == ev.evidence_id}
            if raw in parsed:
                continue
            m = rx.search(ev.content.text_representation)
            if m:
                t = ev.content.text_representation
                return f"'{raw}' written verbatim in {t[max(0, m.start() - 60):m.end() + 40].strip()!r}"
        return None

    def _arithmetic(self, claim: ClaimRecord, res: ClaimNumericResult, matched, bound_ops, claim_periods,
                    mention: Optional[tuple[Unit, str]] = None) -> None:
        kind = next((k for k, rx in ARITH_CUES if rx.search(claim.text)), None)
        if kind is None:
            return
        # a derived figure (e.g. "rose 30%" over EUR values) is not a direct unit mismatch
        targets = [o for o in res.outcomes if o.status in ("unbound", "mismatch", "period_mismatch", "unit_mismatch",
                                                           "unverified_unit")]
        if not targets:
            return
        target = targets[-1]
        q = target.quantity
        # the claimed number's unit: its own, else one mentioned elsewhere in the claim (Known issue 50)
        unit = q.unit if not q.unit.is_empty else (mention[0] if mention is not None else NO_UNIT)
        unit_note = ([] if not q.unit.is_empty or mention is None else
                     [f"claimed '{q.raw}' has no unit next to it; unit '{unit.raw}' taken from its mention elsewhere "
                      f"in the claim: {mention[1]!r}"])
        if kind == "percent_change" and unit.family != "percent":
            kind = "change"
        scale_free = kind in ("percent_change", "ratio")
        if target.status == "unit_mismatch" and not scale_free:
            return                                  # wrong currency/family: stays a failed unit check
        operands: list[Operand] = [op for _, op in matched]
        if len(operands) < 2:
            # implicit operands: the bound evidence values, one per (row label, period), in evidence order
            seen: set[tuple] = set()
            implicit: list[Operand] = []
            for op in bound_ops:
                if not (scale_free or units_compatible(unit, op.unit) is not False):
                    continue
                if claim_periods and op.operand.period and op.operand.period not in claim_periods:
                    continue
                key = (op.row_label, op.operand.period)
                if key not in seen:
                    seen.add(key)
                    implicit.append(op)
            if kind == "sum" and len(implicit) >= 2 or len(implicit) == 2:
                operands = sorted(implicit, key=lambda o: (o.operand.period or "", 0)) if claim_periods else implicit
        if len(operands) < 2:
            self._unverified(res, target, f"{kind} claimed but its operands could not be identified in the evidence")
            return
        if kind != "sum":
            operands = operands[:2]
        a, b = operands[0], operands[1]
        if not scale_free and units_compatible(unit, a.unit) is False:
            if target.status != "unit_mismatch":
                self._unverified(res, target, f"{kind}: claimed unit '{unit.raw}' differs from the operands' "
                                              f"'{a.unit.raw}'")
            return                                  # a currency/family mismatch stays a failed unit check
        # units known and compatible -> base units; otherwise the evidence values AS WRITTEN (Known issue 50)
        uc = True if scale_free else comparable_units(unit, a.unit)
        if uc is None and len({_unit_key(o.unit) for o in operands}) > 1:
            self._unverified(res, target, f"{kind} not computed: the claimed unit is unknown and the operands' units "
                                          "differ")
            return
        val = (lambda o: o.base) if uc else (lambda o: o.operand.value)
        if kind == "sum":
            if len({(o.unit.currency, o.unit.family) for o in operands}) > 1:
                self._unverified(res, target, "sum not computed: operands have different units")
                return
            value = sum(val(o) for o in operands)
            formula = " + ".join(f"'{o.operand.raw_text}'" for o in operands)
        else:
            if units_compatible(a.unit, b.unit) is False:
                self._unverified(res, target, f"{kind} not computed: operands have different units")
                return
            value = _compute(kind, val(a), val(b))
            formula = {"difference": "|b - a|", "change": "b - a", "percent_change": "(b - a) / |a| * 100",
                       "ratio": "b / a"}[kind] + f" with a='{a.operand.raw_text}', b='{b.operand.raw_text}'"
        if value is None:
            self._unverified(res, target, f"{kind} undefined (division by zero)")
            return
        mult = 1.0 if scale_free or not uc else unit.scale * unit.factor
        claimed = q.value * mult
        tol = 0.5 * 10 ** (-q.decimals) * mult
        tol = max(tol, self.cfg.numeric_abs_tolerance, self.cfg.numeric_rel_tolerance * abs(value))
        ok = abs(value - claimed) <= tol
        notes = unit_note + [f"{kind} recomputed deterministically from evidence values"]
        if not uc:
            src = "the column" if a.unit_source in _COLUMN_SOURCES else "the evidence"
            notes.append(f"claimed '{q.raw}' states no unit: recomputed from the evidence values as written, not in "
                         f"base units; the evidence unit '{a.unit.raw}' was taken from {src} and is not stated in the "
                         "claim, so the unit is unverified")
        if not ok and not uc:
            notes.append(f"claimed {claimed:g}, computed {value:g} (as written), but the units are not both known: "
                         "unverified, not an arithmetic error")
        elif not ok:
            notes.append(f"arithmetic error: claimed {claimed:g}, computed {value:g}")
        check = NumericalCheck(
            operands=[o.operand for o in operands], formula=f"{kind}: {formula}" + ("" if uc else " (as written)"),
            computed_value=value,
            computed_unit="%" if kind == "percent_change" else (None if kind == "ratio" else (a.unit.raw or None)),
            claimed_value=claimed, claimed_unit=unit.raw or None, abs_tolerance=tol,
            rel_tolerance=self.cfg.numeric_rel_tolerance, units_consistent=uc,
            matches=ok if ok or uc else None, notes=notes)
        if target.check is not None and target.check in res.checks:
            res.checks.remove(target.check)       # the arithmetic check replaces the identity comparison
        res.checks.append(check)
        target.check = check
        target.status = "matched" if ok else ("arithmetic_error" if uc else "unverified_arithmetic")
        target.operands = operands
        target.proof = check.notes
        target.quality_flags = [f"{o.operand.evidence_id}: " + ("OCR-uncertain or suspect cell" if o.suspect else
                                                                "OCR text below verification.min_ocr_confidence")
                                for o in operands if o.suspect or o.low_ocr]

    @staticmethod
    def _unverified(res: ClaimNumericResult, target: QuantityOutcome, why: str) -> None:
        """An arithmetic claim whose computation is impossible is UNVERIFIED, never contradicted."""
        if target.check is not None and target.check in res.checks:
            res.checks.remove(target.check)
        target.check = None
        target.status = "unverified_arithmetic"
        target.proof = [why]
