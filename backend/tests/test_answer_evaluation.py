"""Deterministic checks used by the persisted answer/citation evaluator."""

from atlas_rag.evaluation.answers import (
    _answer_literals,
    _case_run_key,
    _fact_appears,
    _normalized,
)


def test_arabic_digits_match_numeric_expected_facts() -> None:
    assert _fact_appears(14, "يمكن طلب الإرجاع خلال ١٤ يوماً من التسليم.")
    assert _normalized("١٤ يومًا") == "14 يوما"


def test_expected_phrase_can_match_supported_source_wording() -> None:
    assert _fact_appears("unused and sealed", "The item must be unused and in its original sealed packaging.")


def test_boolean_expected_fact_uses_explicit_lexical_markers() -> None:
    assert _fact_appears(True, "This is an intentional evaluation conflict fixture.")
    assert _fact_appears(False, "The discrepancy is not intentional.")
    assert not _fact_appears(True, "The discrepancy is not intentional.")


def test_answer_literal_checks_include_identifiers_and_numbers() -> None:
    assert _answer_literals("PROD-0008 is linked to SUP-0001 and has a 14-day window.") == (
        "PROD-0008",
        "SUP-0001",
        "14",
    )


def test_case_matching_is_unicode_stable_and_whitespace_insensitive() -> None:
    assert _case_run_key("  ما مدة الإرجاع؟ ") == _case_run_key("ما مدة الإرجاع؟")
