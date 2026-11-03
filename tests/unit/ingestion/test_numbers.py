"""Deterministic numeric parsing: uncertain values are never repaired."""

from __future__ import annotations

import pytest

from trustqa.ingestion.numbers import is_ocr_suspect_token, parse_number, resolve_column_locale


@pytest.mark.parametrize("raw,value,unit,codes", [
    ("1,234.5", 1234.5, None, []),
    ("1.234,5", 1234.5, None, ["LOCALE_NUMBER_FORMAT"]),
    ("12,5", 12.5, None, ["LOCALE_NUMBER_FORMAT"]),
    ("2024", 2024.0, None, []),
    ("0.75", 0.75, None, []),
    ("(65)", -65.0, None, ["ACCOUNTING_NEGATIVE"]),
    ("−12", -12.0, None, []),
    ("12%", 12.0, "%", []),
    ("$1,200.00", 1200.0, "$", []),
    ("€ 3.5", 3.5, "€", []),
    ("65*", 65.0, None, ["FOOTNOTE_MARKER"]),
    ("1 234 567", 1234567.0, None, []),
])
def test_unambiguous_numbers(raw, value, unit, codes):
    p = parse_number(raw)
    assert (p.kind, p.value, p.unit) == ("number", value, unit)
    assert p.codes == codes
    assert p.raw == raw  # raw is never modified


@pytest.mark.parametrize("raw", ["1O5", "l2", "4S", "1,O00", "2O2S", "|00"])
def test_ocr_corrupted_numbers_are_not_corrected(raw):
    p = parse_number(raw)
    assert p.kind == "suspect" and p.value is None and p.codes == ["OCR_SUSPECT_NUMBER"]


@pytest.mark.parametrize("raw,candidates", [("1,234", {"en": 1234.0, "de": 1.234}),
                                            ("1.234", {"en": 1.234, "de": 1234.0}),
                                            ("$1,200", {"en": 1200.0, "de": 1.2})])
def test_ambiguous_locale_is_not_guessed(raw, candidates):
    p = parse_number(raw)
    assert p.kind == "ambiguous" and p.value is None and p.candidates == candidates
    assert "AMBIGUOUS_NUMBER_FORMAT" in p.codes
    assert parse_number(raw, "en").value == candidates["en"]


@pytest.mark.parametrize("raw,kind", [("", "empty"), (None, "empty"), ("-", "placeholder"), ("n/a", "placeholder"),
                                      ("—", "placeholder"), ("Total", "text"), ("Q4", "text")])
def test_non_numbers(raw, kind):
    p = parse_number(raw)
    assert p.kind == kind and p.value is None


def test_column_locale_resolved_only_from_unambiguous_evidence():
    en = [parse_number(x) for x in ["1,234.5", "1,234", "17.25"]]
    assert resolve_column_locale(en) == "en"
    conflicting = [parse_number(x) for x in ["1,234.5", "1.234,5"]]
    assert resolve_column_locale(conflicting) is None
    assert resolve_column_locale([parse_number("1,234")]) is None


@pytest.mark.parametrize("tok,expected", [("1O5", True), ("12.S", True), ("105", False), ("Total", False),
                                          ("(1O)", True), ("2025.", False), ("Q4", False)])
def test_ocr_suspect_token(tok, expected):
    assert is_ocr_suspect_token(tok) is expected
