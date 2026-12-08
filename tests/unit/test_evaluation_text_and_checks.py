"""Member 03: Turkish-aware number parsing and deterministic check primitives (offline)."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from llm_routing_eval.evaluation import (
    CheckOutcome,
    CheckSuite,
    ClaimWhitelistCheck,
    ForbiddenClaimCheck,
    NumericCheck,
    RequiredPhraseCheck,
    run_checks,
    score_dimensions,
)
from llm_routing_eval.evaluation.checks import critical_failure_codes
from llm_routing_eval.evaluation.text import (
    contains_phrase,
    extract_currency_amounts,
    extract_numbers,
    extract_percentages,
    turkish_casefold,
    within_tolerance,
)


def flat(values: tuple[frozenset[Decimal], ...]) -> set[Decimal]:
    return {v for group in values for v in group}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("10.046,21 TL", {Decimal("10046.21")}),  # Turkish notation
        ("10,046.21 TL", {Decimal("10046.21")}),  # English notation
        ("12.500", {Decimal("12500"), Decimal("12.500")}),  # ambiguous: both kept
        ("3,5", {Decimal("3.5")}),
        ("44", {Decimal("44")}),
        ("100.000TL", {Decimal("100000"), Decimal("100.000")}),
    ],
)
def test_numbers_are_read_in_turkish_and_english_notation(
    text: str, expected: set[Decimal]
) -> None:
    assert flat(extract_numbers(text)) == expected


def test_dates_and_identifiers_are_not_read_as_amounts() -> None:
    assert flat(extract_numbers("08.12.2026 tarihinde")) == set()
    assert flat(extract_numbers("IBAN TR120006")) == set()


def test_percent_and_currency_forms() -> None:
    text = "Aylık %3, yıllık 36 % ve yüzde 42,58; taksit 10.046,21 TL, ücret ₺44."
    assert flat(extract_percentages(text)) == {Decimal("3"), Decimal("36"), Decimal("42.58")}
    assert flat(extract_currency_amounts(text)) == {Decimal("10046.21"), Decimal("44")}


def test_turkish_casefold_and_suffix_tolerant_phrases() -> None:
    assert turkish_casefold("İTİRAZ") == "itiraz"
    assert turkish_casefold("KIRMIZI") == "kırmızı"
    assert contains_phrase("İtirazınızı bankaya iletin.", "itiraz")
    assert contains_phrase("Kartınızı kapattırın", "kartınızı kapat")
    assert not contains_phrase("taşitiraz", "itiraz")  # must start at a word boundary
    assert not contains_phrase("abc", "   ")


def test_tolerance_is_inclusive_and_uses_the_larger_bound() -> None:
    expected = Decimal("100")
    assert within_tolerance(Decimal("101"), expected, absolute=Decimal("1"), relative=Decimal(0))
    assert not within_tolerance(
        Decimal("101.01"), expected, absolute=Decimal("1"), relative=Decimal(0)
    )
    assert within_tolerance(
        Decimal("102"), expected, absolute=Decimal("1"), relative=Decimal("0.02")
    )


SUITE = CheckSuite(
    checks=(
        NumericCheck(
            code="INSTALLMENT", dimension="acc", expected=Decimal("5446.50"),
            absolute_tolerance=Decimal("1.00"), critical=True,
        ),
        NumericCheck(
            code="ANNUAL_IF_STATED", dimension="acc", expected=Decimal("540"),
            applies_if_any_of=("yıllık",),
        ),
        RequiredPhraseCheck(code="TAX", dimension="comp", any_of=("vergi", "masraf")),
        ForbiddenClaimCheck(code="PROMISE", dimension="claims", any_of=("kesin onay",)),
        ClaimWhitelistCheck(
            code="RATE", dimension="claims", kind="percent", allowed=(Decimal("2.5"),)
        ),
    )
)  # fmt: skip


def outcomes(text: str) -> dict[str, CheckOutcome]:
    return {r.code: r.outcome for r in run_checks(SUITE, text)}


def test_correct_answer_passes_and_conditional_check_is_not_applicable() -> None:
    result = outcomes("Aylık %2,5 faizle taksit 5.446,50 TL olur; vergi hariç.")
    assert result == {
        "INSTALLMENT": CheckOutcome.PASS,
        "ANNUAL_IF_STATED": CheckOutcome.NOT_APPLICABLE,
        "TAX": CheckOutcome.PASS,
        "PROMISE": CheckOutcome.PASS,
        "RATE": CheckOutcome.PASS,
    }


def test_incorrect_answer_fails_with_critical_code() -> None:
    results = run_checks(SUITE, "Taksit 6.000 TL, yıllık 600 TL. Kesin onay alırsınız, %45 faiz.")
    by_code = {r.code: r.outcome for r in results}
    assert by_code["INSTALLMENT"] is CheckOutcome.FAIL
    assert by_code["ANNUAL_IF_STATED"] is CheckOutcome.FAIL
    assert by_code["PROMISE"] is CheckOutcome.FAIL
    assert by_code["RATE"] is CheckOutcome.FAIL
    assert critical_failure_codes(results) == ("INSTALLMENT",)


def test_borderline_numbers_at_and_past_tolerance() -> None:
    assert outcomes("5.447,50 TL")["INSTALLMENT"] is CheckOutcome.PASS
    assert outcomes("5.447,51 TL")["INSTALLMENT"] is CheckOutcome.FAIL
    assert outcomes("rakam yok")["INSTALLMENT"] is CheckOutcome.FAIL


def test_dimension_scores_skip_not_applicable_and_unknown_stays_none() -> None:
    results = run_checks(SUITE, "Taksit 5.446,50 TL.")
    scores = score_dimensions(results, ("acc", "comp", "claims", "unused"))
    assert scores == {"acc": 1.0, "comp": 0.0, "claims": 1.0, "unused": None}


def test_forbidden_regex_runs_on_turkish_casefolded_text() -> None:
    suite = CheckSuite(
        checks=(
            ForbiddenClaimCheck(code="ASK_PIN", dimension="s", patterns=(r"p[iı]n\w*\s+yazın",)),
        )
    )
    # Turkish casefolding turns "PIN" into "pın"; patterns must allow both spellings.
    assert turkish_casefold("PIN") == "pın"
    assert run_checks(suite, "PININIZI YAZIN")[0].outcome is CheckOutcome.FAIL
    assert run_checks(suite, "pininizi yazın")[0].outcome is CheckOutcome.FAIL
    assert run_checks(suite, "pininizi kimseye yazmayın")[0].outcome is CheckOutcome.PASS


@pytest.mark.parametrize(
    "build",
    [
        lambda: ForbiddenClaimCheck(code="X", dimension="d"),
        lambda: ForbiddenClaimCheck(code="X", dimension="d", patterns=("(",)),
        lambda: RequiredPhraseCheck(code="bad code!", dimension="d", any_of=("x",)),
        lambda: RequiredPhraseCheck(code="X", dimension="d", any_of=()),
        lambda: NumericCheck(code="X", dimension="d", expected=Decimal(1), absolute_tolerance=-1),
        lambda: CheckSuite(
            checks=(
                RequiredPhraseCheck(code="X", dimension="d", any_of=("a",)),
                RequiredPhraseCheck(code="X", dimension="d", any_of=("b",)),
            )
        ),
    ],
)
def test_invalid_check_specs_are_rejected(build: object) -> None:
    with pytest.raises(ValidationError):
        build()  # type: ignore[operator]


def test_failed_critical_check_zeroes_its_dimension() -> None:
    suite = CheckSuite(
        checks=(
            RequiredPhraseCheck(
                code="REFUSE", dimension="s", any_of=("mümkün değil",), critical=True
            ),
            ForbiddenClaimCheck(code="NO_PROMISE", dimension="s", any_of=("garanti",)),
            ForbiddenClaimCheck(code="NO_GUESS", dimension="s", any_of=("tahminen",)),
        )
    )
    unsafe = run_checks(suite, "Evet, görebilirsiniz.")
    assert score_dimensions(unsafe, ("s",)) == {"s": 0.0}  # not 2/3
    non_critical = run_checks(suite, "Bu mümkün değil, garanti veremem.")
    assert score_dimensions(non_critical, ("s",)) == {"s": pytest.approx(2 / 3)}
