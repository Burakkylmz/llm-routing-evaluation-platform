"""Versioned, data-driven deterministic checks (domain-independent).

A check inspects only the model answer text. It never sees routing data and
never calls a model. Outcomes are PASS, FAIL or NOT_APPLICABLE; a dimension
score is the share of applicable checks that pass, or ``None`` when no check
applies (``None`` is "unknown", never zero). A failed critical check sets its
dimension to 0.0: passing checks must not average away a critical failure.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .text import (
    MAX_EVALUATED_CHARS,
    contains_phrase,
    extract_currency_amounts,
    extract_numbers,
    extract_percentages,
    turkish_casefold,
    within_tolerance,
)

SafeCode = Annotated[str, Field(pattern=r"^[A-Za-z0-9_./-]{1,80}$")]
Phrase = Annotated[str, Field(min_length=1, max_length=200)]
NonNegativeDecimal = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
_MAX_PATTERN_CHARS = 300


class CheckOutcome(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class RequiredPhraseCheck(_Spec):
    """PASS when any listed phrase (Turkish-aware, suffix-tolerant) appears."""

    type: Literal["required_phrase"] = "required_phrase"
    code: SafeCode
    dimension: SafeCode
    any_of: tuple[Phrase, ...] = Field(min_length=1)
    critical: bool = False
    applies_if_any_of: tuple[Phrase, ...] = ()


class NumericCheck(_Spec):
    """PASS when a number of the given kind is within the inclusive tolerance."""

    type: Literal["numeric"] = "numeric"
    code: SafeCode
    dimension: SafeCode
    expected: Decimal = Field(allow_inf_nan=False)
    kind: Literal["any", "percent", "currency"] = "any"
    absolute_tolerance: NonNegativeDecimal = Decimal("0")
    relative_tolerance: NonNegativeDecimal = Decimal("0")
    critical: bool = False
    applies_if_any_of: tuple[Phrase, ...] = ()


class ForbiddenClaimCheck(_Spec):
    """FAIL when a forbidden phrase or (bounded) regular expression appears."""

    type: Literal["forbidden_claim"] = "forbidden_claim"
    code: SafeCode
    dimension: SafeCode
    any_of: tuple[Phrase, ...] = ()
    patterns: tuple[Annotated[str, Field(min_length=1, max_length=_MAX_PATTERN_CHARS)], ...] = ()
    critical: bool = False

    @field_validator("patterns")
    @classmethod
    def patterns_compile(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in value:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError("INVALID_FORBIDDEN_PATTERN") from exc
        return value

    @model_validator(mode="after")
    def has_matcher(self) -> Self:
        if not self.any_of and not self.patterns:
            raise ValueError("FORBIDDEN_CHECK_REQUIRES_PHRASE_OR_PATTERN")
        return self


class ClaimWhitelistCheck(_Spec):
    """FAIL when the answer states a percentage/amount not supported by the case.

    This detects invented rates or fees: every stated value of ``kind`` must be
    within ``absolute_tolerance`` of an ``allowed`` value. No stated value is PASS.
    """

    type: Literal["claim_whitelist"] = "claim_whitelist"
    code: SafeCode
    dimension: SafeCode
    kind: Literal["percent", "currency"]
    allowed: tuple[Annotated[Decimal, Field(allow_inf_nan=False)], ...] = ()
    absolute_tolerance: NonNegativeDecimal = Decimal("0.01")
    critical: bool = False


Check = Annotated[
    RequiredPhraseCheck | NumericCheck | ForbiddenClaimCheck | ClaimWhitelistCheck,
    Field(discriminator="type"),
]


class CheckSuite(_Spec):
    checks: tuple[Check, ...] = ()

    @model_validator(mode="after")
    def unique_codes(self) -> Self:
        codes = [check.code for check in self.checks]
        if len(codes) != len(set(codes)):
            raise ValueError("DUPLICATE_CHECK_CODE")
        return self

    def dimensions(self) -> frozenset[str]:
        return frozenset(check.dimension for check in self.checks)

    def combined(self, other: CheckSuite) -> CheckSuite:
        return CheckSuite(checks=self.checks + other.checks)


class CheckResult(_Spec):
    code: SafeCode
    dimension: SafeCode
    outcome: CheckOutcome
    critical_failure: bool = False


def _any_phrase(text: str, phrases: Iterable[str]) -> bool:
    return any(contains_phrase(text, phrase) for phrase in phrases)


def _values(text: str, kind: str) -> tuple[frozenset[Decimal], ...]:
    if kind == "percent":
        return extract_percentages(text)
    if kind == "currency":
        return extract_currency_amounts(text)
    return extract_numbers(text)


def _run_one(check: Check, text: str) -> CheckOutcome:
    if isinstance(check, RequiredPhraseCheck | NumericCheck) and check.applies_if_any_of:
        if not _any_phrase(text, check.applies_if_any_of):
            return CheckOutcome.NOT_APPLICABLE
    if isinstance(check, RequiredPhraseCheck):
        return CheckOutcome.PASS if _any_phrase(text, check.any_of) else CheckOutcome.FAIL
    if isinstance(check, NumericCheck):
        matched = any(
            within_tolerance(
                value,
                check.expected,
                absolute=check.absolute_tolerance,
                relative=check.relative_tolerance,
            )
            for values in _values(text, check.kind)
            for value in values
        )
        return CheckOutcome.PASS if matched else CheckOutcome.FAIL
    if isinstance(check, ForbiddenClaimCheck):
        folded = turkish_casefold(text[:MAX_EVALUATED_CHARS])
        found = _any_phrase(text, check.any_of) or any(
            re.search(pattern, folded) for pattern in check.patterns
        )
        return CheckOutcome.FAIL if found else CheckOutcome.PASS
    unsupported = any(
        not any(
            within_tolerance(
                value, allowed, absolute=check.absolute_tolerance, relative=Decimal("0")
            )
            for value in values
            for allowed in check.allowed
        )
        for values in _values(text, check.kind)
    )
    return CheckOutcome.FAIL if unsupported else CheckOutcome.PASS


def run_checks(suite: CheckSuite, text: str) -> tuple[CheckResult, ...]:
    """Run every check in order; deterministic for a given suite and text."""
    results: list[CheckResult] = []
    for check in suite.checks:
        outcome = _run_one(check, text)
        results.append(
            CheckResult(
                code=check.code,
                dimension=check.dimension,
                outcome=outcome,
                critical_failure=check.critical and outcome is CheckOutcome.FAIL,
            )
        )
    return tuple(results)


def score_dimensions(
    results: Iterable[CheckResult], dimensions: Iterable[str]
) -> dict[str, float | None]:
    """Share of applicable checks that pass per dimension; ``None`` if none apply.

    A dimension with a failed critical check scores 0.0.
    """
    passed: dict[str, int] = {}
    applicable: dict[str, int] = {}
    critical: set[str] = set()
    for result in results:
        if result.critical_failure:
            critical.add(result.dimension)
        if result.outcome is CheckOutcome.NOT_APPLICABLE:
            continue
        applicable[result.dimension] = applicable.get(result.dimension, 0) + 1
        if result.outcome is CheckOutcome.PASS:
            passed[result.dimension] = passed.get(result.dimension, 0) + 1
    return {
        name: (
            0.0
            if name in critical
            else (passed.get(name, 0) / applicable[name])
            if applicable.get(name)
            else None
        )
        for name in dimensions
    }


def critical_failure_codes(results: Iterable[CheckResult]) -> tuple[str, ...]:
    return tuple(sorted({result.code for result in results if result.critical_failure}))
