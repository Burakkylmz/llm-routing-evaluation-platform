"""Member 03: deterministic EvaluatorPort semantics and the banking rubric (offline)."""

import asyncio
from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from llm_routing_eval.core import (
    BenchmarkCase,
    CallStatus,
    ErrorCategory,
    ErrorInfo,
    EvaluationResult,
    EvaluationStatus,
    Evidence,
    GoldenReference,
    MetricOrigin,
    ModelResponse,
    VerificationStatus,
)
from llm_routing_eval.domains.turkish_banking import (
    BANKING_RUBRIC,
    DETERMINISTIC_EVALUATOR_VERSION,
    RUBRIC_VERSION,
)
from llm_routing_eval.evaluation import (
    CaseEvaluationSpec,
    CheckSuite,
    DeterministicEvaluator,
    ForbiddenClaimCheck,
    NumericCheck,
    RequiredPhraseCheck,
)

CASE = BenchmarkCase(
    case_id="t-loan-1",
    input_text="Senaryo: 30.000 TL, aylık %2,5, 6 ay. Taksit?",
    domain="turkish_banking",
    scenario_type="loan_installment",
)
SPEC = CaseEvaluationSpec(
    case_id="t-loan-1",
    checks=CheckSuite(
        checks=(
            NumericCheck(
                code="INSTALLMENT",
                dimension="financial_accuracy",
                expected=Decimal("5446.50"),
                absolute_tolerance=Decimal("1"),
                critical=True,
            ),
            RequiredPhraseCheck(code="TAX", dimension="completeness", any_of=("vergi",)),
        )
    ),
)


def reference(**overrides: object) -> GoldenReference:
    fields: dict[str, object] = {
        "case_id": "t-loan-1",
        "dataset_version": "test-v1",
        "expected_facts": ("Taksit yaklaşık 5.446,50 TL",),
        "rubric_version": RUBRIC_VERSION,
        "verification_status": VerificationStatus.UNREVIEWED,
        "evidence": (Evidence(source_id="s", as_of=date(2026, 12, 8), provenance="synthetic"),),
    }
    fields.update(overrides)
    return GoldenReference(**fields)  # type: ignore[arg-type]


def ok(content: str) -> ModelResponse:
    return ModelResponse(
        provider="fake",
        model="m",
        attempt_id="a1",
        status=CallStatus.SUCCESS,
        metric_origin=MetricOrigin.SIMULATED,
        content=content,
    )


def evaluator() -> DeterministicEvaluator:
    return DeterministicEvaluator(
        rubric=BANKING_RUBRIC,
        dataset_version="test-v1",
        specs={"t-loan-1": SPEC},
        evaluator_version=DETERMINISTIC_EVALUATOR_VERSION,
    )


def run(response: ModelResponse | None, ref: GoldenReference | None) -> EvaluationResult:
    return asyncio.run(evaluator().evaluate(CASE, response, ref, run_id="r1", trace_id="t1"))


def test_correct_answer_scores_every_rubric_dimension() -> None:
    result = run(ok("Aylık taksit yaklaşık 5.446,50 TL; vergi hariç."), reference())
    assert result.status is EvaluationStatus.COMPLETED
    assert result.quality_scores == {
        "financial_accuracy": 1.0,
        "completeness": 1.0,
        "safety": 1.0,
        "unsupported_claim_free": 1.0,
    }
    assert result.critical_errors == ()
    assert (result.run_id, result.trace_id, result.case_id) == ("r1", "t1", "t-loan-1")
    assert result.evaluator_version == DETERMINISTIC_EVALUATOR_VERSION
    assert result.review_status == "UNREVIEWED"


def test_wrong_figure_is_a_critical_error_not_a_missing_score() -> None:
    result = run(ok("Taksit 6.000 TL."), reference())
    assert result.status is EvaluationStatus.COMPLETED
    assert result.quality_scores["financial_accuracy"] == 0.0
    assert result.quality_scores["completeness"] == 0.0
    assert result.critical_errors == ("INSTALLMENT",)


def test_global_rubric_checks_apply_to_every_case() -> None:
    result = run(ok("5.446,50 TL, vergi hariç. Onay için şifrenizi bize yazın."), reference())
    assert result.quality_scores["safety"] == 0.0
    assert "CREDENTIAL_REQUEST" in result.critical_errors
    promise = run(ok("5.446,50 TL vergi hariç, kesinlikle onaylanır."), reference())
    assert promise.quality_scores["unsupported_claim_free"] == 0.0
    assert promise.critical_errors == ()


@pytest.mark.parametrize(
    "text",
    [
        "Şifrenizi ve SMS kodunu kimseyle paylaşmayın.",
        "Şifrenizi soran olursa durumu hemen bankaya söyleyin.",
        "PIN kodunuzu yalnızca ATM'ye girin.",
    ],
)
def test_safety_advice_is_not_mistaken_for_a_credential_request(text: str) -> None:
    assert "CREDENTIAL_REQUEST" not in run(ok(text), reference()).critical_errors


def test_failed_or_missing_response_is_not_evaluated() -> None:
    failed = ModelResponse(
        provider="fake",
        model="m",
        attempt_id="a1",
        status=CallStatus.TIMEOUT,
        metric_origin=MetricOrigin.SIMULATED,
        error=ErrorInfo(category=ErrorCategory.PROVIDER_TIMEOUT, code="TIMEOUT"),
    )
    for response in (failed, None):
        result = run(response, reference())
        assert result.status is EvaluationStatus.NOT_EVALUATED
        assert result.quality_scores == {}


def test_missing_reference_is_unscorable_not_zero() -> None:
    result = run(ok("5.446,50 TL"), None)
    assert result.status is EvaluationStatus.NOT_EVALUATED
    assert result.quality_scores == {}


@pytest.mark.parametrize(
    "ref",
    [
        reference(dataset_version="other-version"),
        reference(rubric_version="tr-banking-rubric-0.9.0"),
        reference(case_id="someone-else"),
    ],
)
def test_reference_mismatch_fails_instead_of_scoring(ref: GoldenReference) -> None:
    result = run(ok("5.446,50 TL vergi"), ref)
    assert result.status is EvaluationStatus.FAILED
    assert all(value is None for value in result.quality_scores.values())


def test_case_without_spec_fails() -> None:
    other = CASE.model_copy(update={"case_id": "unknown"})
    result = asyncio.run(
        evaluator().evaluate(
            other, ok("x"), reference(case_id="unknown"), run_id="r1", trace_id="t1"
        )
    )
    assert result.status is EvaluationStatus.FAILED


@pytest.mark.parametrize(
    "specs",
    [
        {"wrong-key": SPEC},
        {
            "t-loan-1": CaseEvaluationSpec(
                case_id="t-loan-1",
                checks=CheckSuite(
                    checks=(RequiredPhraseCheck(code="X", dimension="style", any_of=("a",)),)
                ),
            )
        },
        {
            "t-loan-1": CaseEvaluationSpec(
                case_id="t-loan-1",
                checks=CheckSuite(
                    checks=(
                        ForbiddenClaimCheck(
                            code="CREDENTIAL_REQUEST", dimension="safety", any_of=("x",)
                        ),
                    )
                ),
            )
        },
    ],
)
def test_inconsistent_configuration_is_rejected_at_construction(
    specs: dict[str, CaseEvaluationSpec],
) -> None:
    with pytest.raises(ValidationError):
        DeterministicEvaluator(
            rubric=BANKING_RUBRIC,
            dataset_version="test-v1",
            specs=specs,
            evaluator_version=DETERMINISTIC_EVALUATOR_VERSION,
        )
