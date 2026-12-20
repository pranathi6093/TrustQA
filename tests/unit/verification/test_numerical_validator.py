"""Deterministic numbers: parsing, units, periods, structured operands, binding and arithmetic."""

from __future__ import annotations

import pytest

from verification_builders import claim, config, demo_table, table_ev, text_ev
from trustqa.verification.numerical_validator import (
    NumericalValidator,
    extract_quantities,
    parse_unit,
    periods_in,
    units_compatible,
    words_to_number,
)


@pytest.fixture
def v():
    return NumericalValidator(config().verification)


def check(v, text, evs):
    evs = evs if isinstance(evs, list) else [evs]
    return v.check_claim(claim(text, evs), evs, v.operands(evs))


@pytest.mark.parametrize("s,cur,scale,family,amb", [
    ("USD m", "USD", 1e6, None, False), ("USD million", "USD", 1e6, None, False), ("€m", "EUR", 1e6, None, False),
    ("billion euros", "EUR", 1e9, None, False), ("EUR", "EUR", 1.0, None, False), ("%", None, 1.0, "percent", False),
    ("percent", None, 1.0, "percent", False), ("MWh", None, 1.0, "energy", False), ("m", None, 1.0, None, True),
])
def test_parse_unit(s, cur, scale, family, amb):
    u = parse_unit(s)
    assert (u.currency, u.scale, u.family, u.ambiguous) == (cur, scale, family, amb)


def test_unit_equivalence_and_incompatibility():
    assert units_compatible(parse_unit("USD m"), parse_unit("USD million")) is True
    assert units_compatible(parse_unit("USD m"), parse_unit("EUR m")) is False
    assert units_compatible(parse_unit("m"), parse_unit("USD m")) is None          # bare "m" is ambiguous
    assert parse_unit("stations") is None and parse_unit("in 2025") is None


@pytest.mark.parametrize("text,value", [("forty two", 42), ("forty-two", 42), ("one hundred and five", 105),
                                        ("two million", 2e6), ("twelve", 12)])
def test_number_words(text, value):
    assert words_to_number(text) == value


def test_extract_quantities_interprets_deterministically():
    qs = extract_quantities("North was 1,234.5 USD million, South (65) USD m, the survey had forty two stations "
                            "and East grew 12% in 2025.")
    assert [(q.raw, q.value, q.unit.raw) for q in qs] == [
        ("1,234.5", 1234.5, "USD million"), ("(65)", -65.0, "USD m"), ("forty two", 42.0, ""), ("12%", 12.0, "%")]
    assert qs[1].notes == ["'(65)' is an accounting negative: -65"]
    assert qs[0].base == pytest.approx(1.2345e9)
    assert periods_in("in FY2025 and Q3 2024") == {"2025", "Q3 2024"}


def test_ocr_suspect_and_ambiguous_numbers_are_never_parsed():
    assert extract_quantities("Staff was 1O5.") == []
    # locale-ambiguous "1,234" is read in the text's own number format (English unless the text shows otherwise)
    assert [(q.raw, q.value) for q in extract_quantities("about 1,234 units", locale=None)] == [("1,234", 1234.0)]
    assert [q.value for q in extract_quantities("3,5 Mio und 1,234 Stück", locale=None)] == [3.5, 1.234]


def test_demo_table_operands_use_the_body_row_labels():
    ev = demo_table()
    ops = NumericalValidator(config().verification).operands([ev])[ev.evidence_id]
    by_raw = {o.operand.raw_text: o for o in ops}
    north = by_raw["1,234.5"]
    assert (north.row_label, north.col_label, north.unit.raw, north.base) == ("North", "Revenue (USD m)", "USD m",
                                                                             pytest.approx(1.2345e9))
    assert "first body row (NO_TABLE_HEADER)" in north.notes[0]
    assert by_raw["(65)"].operand.value == -65 and by_raw["12%"].unit.family == "percent"
    assert "1O5" not in by_raw                                                    # OCR-suspect: never an operand


def test_identity_match_with_unit_equivalence_proof(v):
    r = check(v, "The revenue for the North region was 1,234.5 USD million.", demo_table())
    assert r.all_matched and not r.failed
    notes = r.checks[0].notes
    assert any("unit equivalence: claimed 'USD million'" in n for n in notes)
    assert r.checks[0].units_consistent is True and r.checks[0].matches is True


def test_accounting_negative_proof(v):
    r = check(v, "The revenue for the South region was -65 USD m.", demo_table())
    assert r.all_matched
    assert "'(65)' is an accounting negative: -65" in r.checks[0].notes


def test_wrong_value_fails(v):
    r = check(v, "The revenue for the North region was 1,300 USD m.", demo_table())
    assert r.failed and r.outcomes[0].status == "mismatch"
    assert r.checks[0].computed_value == pytest.approx(1.2345e9) and r.checks[0].matches is False


def test_binding_needs_the_row_and_column_labels(v):
    assert check(v, "Revenue was 1,234.5 USD m.", demo_table()).outcomes[0].status == "unbound"    # no row label
    staff = check(v, "North had 120 staff.", demo_table())
    assert staff.all_matched and staff.outcomes[0].operands[0].col_label == "Staff"
    wrong_col = check(v, "North had 1,234.5 staff.", demo_table())
    assert wrong_col.failed                                                       # bound to Staff (120)


def test_arithmetic_sum_correct_and_error(v):
    ok = check(v, "North and South had a combined revenue of 1,169.5 USD m.", demo_table())
    assert ok.all_matched and ok.checks[0].formula.startswith("sum:") and ok.checks[0].matches
    bad = check(v, "North and South had a combined revenue of 1,300 USD m.", demo_table())
    assert bad.failed and "arithmetic error: claimed 1.3e+09, computed 1.1695e+09" in bad.checks[0].notes


RESEARCH = table_ev(["Department", "2024", "2025"], [["Research", "50", "65"]], units=[None, "EUR m", "EUR m"])


def test_reporting_periods_select_the_right_column(v):
    assert check(v, "Research spending was EUR 65 m in 2025.", RESEARCH).all_matched
    wrong = check(v, "Research spending was EUR 50 m in 2025.", RESEARCH)
    assert wrong.failed                                       # 50 is the 2024 value
    other = check(v, "Research spending was EUR 65 m in 2023.", RESEARCH)
    assert other.outcomes[0].status == "period_mismatch" and not other.failed and not other.all_matched


def test_change_and_percentage_change(v):
    assert check(v, "Research spending rose by EUR 15 m from 2024 to 2025.", RESEARCH).all_matched
    pct = check(v, "Research spending rose 30% from 2024 to 2025.", RESEARCH)
    assert pct.all_matched and pct.checks[0].formula.startswith("percent_change")
    err = check(v, "Research spending rose 20% from 2024 to 2025.", RESEARCH)
    assert err.failed and err.outcomes[0].status == "arithmetic_error"
    wrong_currency = check(v, "Research spending rose by USD 15 m from 2024 to 2025.", RESEARCH)
    assert wrong_currency.failed and wrong_currency.outcomes[0].status == "unit_mismatch"


def test_unverifiable_arithmetic_is_not_a_contradiction(v):
    r = check(v, "Research spending rose by EUR 15 m.", table_ev(["Department", "2025"], [["Research", "65"]],
                                                                    units=[None, "EUR m"]))
    assert not r.failed and r.outcomes[0].status == "unverified_arithmetic"


def test_different_units(v):
    usd = check(v, "Research spending was USD 65 m in 2025.", RESEARCH)
    assert usd.failed and usd.outcomes[0].status == "unit_mismatch" and usd.checks[0].units_consistent is False
    scaled = check(v, "Research spending was EUR 0.065 bn in 2025.", RESEARCH)
    assert scaled.all_matched                                  # scales convert; currencies never do


def test_text_evidence_operands_and_low_ocr(v):
    ev = text_ev("Revenue rose 12 percent in 2025 to 4.2 billion euros.")
    assert check(v, "Revenue reached 4,200 million euros in 2025.", ev).all_matched
    ocr = text_ev("Revenue rose 12 percent in 2025 to 4.2 billion euros.", 1, ocr=0.55)
    flagged = check(v, "Revenue reached 4.2 billion euros in 2025.", ocr)
    # the number engine decides the semantic match only; low OCR is reported, applied later (Part V §4)
    assert flagged.outcomes[0].status == "matched" and flagged.all_matched
    assert flagged.outcomes[0].quality_flags == [f"{ocr.evidence_id}: OCR text below "
                                                 "verification.min_ocr_confidence"]


def test_ocr_suspect_cell_is_never_corrected(v):
    r = check(v, "South had 105 staff.", demo_table())
    assert not r.all_matched and not r.failed                 # 1O5 is not 105; it is simply unusable
