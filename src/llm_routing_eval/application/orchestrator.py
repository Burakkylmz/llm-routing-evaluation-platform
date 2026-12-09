"""Application service: execute one controlled, auditable routing benchmark run.

The service depends only on core contracts; no provider/storage/domain imports.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import statistics
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_routing_eval.core import (
    BenchmarkCase,
    BenchmarkReport,
    CallStatus,
    ErrorCategory,
    ErrorInfo,
    EvaluationResult,
    EvaluationStatus,
    EvaluatorPort,
    ExecutionStatus,
    ExecutionTrace,
    GoldenReference,
    LLMProviderPort,
    MetricOrigin,
    ModelRequest,
    ModelResponse,
    PrivacyPort,
    ResultRepositoryPort,
    RouterPort,
    RoutingAction,
    RoutingContext,
    RoutingDecision,
    RoutingFeedback,
    SanitizationStatus,
    StrategyId,
    StrategyMetrics,
    TraceStep,
    TraceStepKind,
)

# Provenance IDs for safety-relevant trace semantics and retry backoff.
RETRY_BACKOFF_POLICY_VERSION = "equal-jitter-0p5s-429-v1"
TRACE_CODE_POLICY_VERSION = "source-allowlist-v1"


class RunOptions(BaseModel):
    """Validated, secret-free configuration for a single sequential benchmark."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    strategy: StrategyId = StrategyId.ALWAYS_LARGE
    provider: str = "fake"
    allowed_models: tuple[str, ...] = ("openai/gpt-oss-120b",)
    dataset_version: str = "synthetic-dev-v1"
    max_model_calls_per_case: int = Field(default=2, ge=1, le=20)
    max_retries: int = Field(default=0, ge=0, le=3)
    # Upper bound for honoring a provider's 429 Retry-After hint. A longer hint
    # ends retries for that stage instead of retrying earlier than requested.
    max_retry_wait_seconds: float = Field(default=10.0, ge=0, le=60, allow_inf_nan=False)
    timeout_seconds: float = Field(default=20, gt=0, le=120, allow_inf_nan=False)
    temperature: float | None = Field(default=0, ge=0, le=2)
    max_output_tokens: int | None = Field(default=128, gt=0)
    prompt_version: str = "offline-demo-v1"
    # Digest of the effective strategy policy, supplied by the composition root.
    # Keep configuration details (notably kNN training text) out of persisted reports.
    routing_policy_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_models(self) -> Self:
        if (
            not self.provider.strip()
            or not self.allowed_models
            or any(not model.strip() for model in self.allowed_models)
        ):
            raise ValueError("Provider and allowed models must be defined")
        if len(set(self.allowed_models)) != len(self.allowed_models):
            raise ValueError("Allowed models must be unique")
        # Review #12 F3: retries of the small stage must never consume the
        # escalation stage's budget; the large model gets the same retry
        # allowance as in the Always-Large baseline.
        if self.strategy is StrategyId.CASCADE and self.max_model_calls_per_case < 2 * (
            self.max_retries + 1
        ):
            raise ValueError("CASCADE_CALL_BUDGET_TOO_SMALL_FOR_RETRIES")
        return self

    def fingerprint(self) -> str:
        payload = self.model_dump(mode="json")
        # Traces from the previous, syntax-only policy are not interchangeable.
        payload["trace_code_policy_version"] = TRACE_CODE_POLICY_VERSION
        if self.max_retries > 0:
            # Retry policy affects observed latency and needs versioned provenance.
            payload["retry_backoff_policy_version"] = RETRY_BACKOFF_POLICY_VERSION
        return (
            "sha256:"
            + hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        )


class BenchmarkInputError(ValueError):
    """Input or configuration is invalid; message is intentionally non-sensitive."""


class BenchmarkPersistenceError(RuntimeError):
    """A result could not be durably saved; no success report should be issued."""


class RunResult(BaseModel):
    """Caller-visible summary, without prompt or answer bodies."""

    model_config = ConfigDict(frozen=True)
    report: BenchmarkReport
    traces: tuple[ExecutionTrace, ...]
    evaluations: tuple[EvaluationResult, ...]


class BenchmarkOrchestrator:
    """Coordinate privacy, routing, retries, model calls, evaluation and persistence."""

    def __init__(
        self,
        *,
        router: RouterPort,
        provider: LLMProviderPort,
        evaluator: EvaluatorPort,
        privacy: PrivacyPort,
        repository: ResultRepositoryPort,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._router = router
        self._provider = provider
        self._evaluator = evaluator
        self._privacy = privacy
        self._repository = repository
        self._sleep = sleep

    async def run(
        self,
        cases: Sequence[BenchmarkCase],
        options: RunOptions,
        *,
        references: Mapping[str, GoldenReference] | None = None,
    ) -> RunResult:
        if not cases or len({case.case_id for case in cases}) != len(cases):
            raise BenchmarkInputError("Cases must be nonempty and have unique identifiers")
        if references and any(key != ref.case_id for key, ref in references.items()):
            raise BenchmarkInputError("Reference identifiers do not match their keys")

        run_id = uuid4().hex
        traces: list[ExecutionTrace] = []
        evaluations: list[EvaluationResult] = []
        for case in cases:
            trace, evaluation = await self._execute_case(
                case, options, run_id, (references or {}).get(case.case_id)
            )
            # A failed save makes the entire run visibly unsuccessful.
            await self._persist(self._repository.save_trace(trace))
            await self._persist(self._repository.save_evaluation(evaluation))
            traces.append(trace)
            evaluations.append(evaluation)

        metrics = _summarize(traces, evaluations)
        report = BenchmarkReport(
            run_id=run_id,
            dataset_version=options.dataset_version,
            configuration_fingerprint=options.fingerprint(),
            strategy_metrics={options.strategy: metrics},
            generated_at=datetime.now(UTC),
            run_status=(
                "COMPLETED"
                if all(t.status is ExecutionStatus.COMPLETED for t in traces)
                else "PARTIAL"
            ),
            limitations=(
                "Offline fake outputs are not evidence of financial answer quality.",
                "Fake-model tokens and inference latency are simulated, not observed.",
                "End-to-end latency measures local application execution, not real API latency.",
                "No verified pricing; model cost is unknown, not zero.",
                "Small sample sizes are not sufficient for production latency conclusions.",
            ),
            provenance={
                "execution_mode": "offline_demo" if options.provider == "fake" else "configured",
                "prompt_version": options.prompt_version,
                "privacy_boundary": "pre-routing and pre-provider",
                "trace_code_policy": TRACE_CODE_POLICY_VERSION,
                "retry_backoff_policy": (
                    RETRY_BACKOFF_POLICY_VERSION if options.max_retries else "no_retries"
                ),
                "dataset_identifiers_sha256": hashlib.sha256(
                    json.dumps(
                        [case.case_id for case in cases],
                        sort_keys=True,
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest(),
            },
        )
        await self._persist(self._repository.save_report(report))
        return RunResult(report=report, traces=tuple(traces), evaluations=tuple(evaluations))

    async def _persist(self, operation: Awaitable[None]) -> None:
        try:
            await operation
        except Exception as exc:
            raise BenchmarkPersistenceError("PERSISTENCE_FAILED") from exc

    async def _execute_case(
        self,
        case: BenchmarkCase,
        options: RunOptions,
        run_id: str,
        reference: GoldenReference | None,
    ) -> tuple[ExecutionTrace, EvaluationResult]:
        trace_id = uuid4().hex
        started = datetime.now(UTC)
        tick = perf_counter()
        steps: list[TraceStep] = []
        decisions: list[RoutingDecision] = []
        feedback: list[RoutingFeedback] = []
        response: ModelResponse | None = None
        # Cascade may try a higher-tier model after a successful lower-tier answer.
        # Keep that answer available if the escalation ultimately fails.
        last_successful_response: ModelResponse | None = None
        model_calls_used = 0
        last_error: ErrorInfo | None = None
        status = ExecutionStatus.FAILED

        def add_step(kind: TraceStepKind, **fields: Any) -> None:
            steps.append(TraceStep(sequence=len(steps), kind=kind, **fields))

        try:
            permitted = self._privacy.sanitize(case.input_text, purpose="routing")
        except Exception:
            # Privacy adapter exceptions fail closed; never forward caller content.
            permitted = None
        try:
            if (
                permitted is None
                or permitted.status is SanitizationStatus.BLOCKED
                or permitted.text is None
            ):
                status = ExecutionStatus.BLOCKED
                last_error = _error(ErrorCategory.PRIVACY, "PRIVACY_BLOCKED")
                add_step(TraceStepKind.PRIVACY_CHECK, error=last_error)
            else:
                # Original caller-provided metadata may contain labels/PII; never route it.
                safe_case = case.model_copy(update={"input_text": permitted.text, "metadata": {}})
                add_step(TraceStepKind.PRIVACY_CHECK, safe_metadata={"status": "ALLOWED"})
                for stage in range(options.max_model_calls_per_case):
                    # The cap applies to all provider attempts, including retries.
                    remaining_calls = options.max_model_calls_per_case - model_calls_used
                    if remaining_calls <= 0:
                        if options.strategy is StrategyId.CASCADE and feedback:
                            # Defense in depth for budgets that bypass RunOptions
                            # validation: never skip an escalation silently.
                            try:
                                wanted = await asyncio.wait_for(
                                    self._router.decide(
                                        safe_case,
                                        RoutingContext(
                                            current_stage=stage,
                                            remaining_model_calls=0,
                                            prior_decisions=tuple(decisions),
                                            prior_attempts=tuple(feedback),
                                        ),
                                    ),
                                    timeout=options.timeout_seconds,
                                )
                            except Exception:
                                wanted = None
                            if wanted is not None and wanted.action is RoutingAction.INVOKE_MODEL:
                                add_step(
                                    TraceStepKind.ERROR,
                                    error=_error(
                                        ErrorCategory.ROUTING, ESCALATION_SKIPPED_CALL_BUDGET
                                    ),
                                )
                        break
                    context = RoutingContext(
                        current_stage=stage,
                        remaining_model_calls=remaining_calls,
                        prior_decisions=tuple(decisions),
                        prior_attempts=tuple(feedback),
                    )
                    try:
                        decision_started = perf_counter()
                        decision = await asyncio.wait_for(
                            self._router.decide(safe_case, context),
                            timeout=options.timeout_seconds,
                        )
                        if decision.strategy != options.strategy or decision.stage_index != stage:
                            raise BenchmarkInputError("Router returned inconsistent strategy/stage")
                        if (
                            decision.action is RoutingAction.INVOKE_MODEL
                            and decision.selected_model not in options.allowed_models
                        ):
                            raise BenchmarkInputError("Router selected an unapproved model")
                    except Exception:
                        last_error = _error(ErrorCategory.ROUTING, "ROUTING_FAILED")
                        add_step(TraceStepKind.ERROR, error=last_error)
                        if (
                            options.strategy is StrategyId.CASCADE
                            and stage > 0
                            and last_successful_response is not None
                        ):
                            # The lower-tier answer is retained, but escalation
                            # was not completed; do not count it as strict success.
                            add_step(
                                TraceStepKind.ERROR,
                                error=_error(
                                    ErrorCategory.ROUTING,
                                    ESCALATION_FAILED_RETAINED_LOWER_TIER,
                                ),
                            )
                        break
                    # Never persist unvalidated router-generated explanatory prose.
                    safe_decision = decision.model_copy(
                        update={
                            "decision_time_ms": (perf_counter() - decision_started) * 1000,
                            "safe_reason": None,
                            "reason_code": _safe_router_reason(decision.reason_code),
                        }
                    )
                    decisions.append(safe_decision)
                    add_step(TraceStepKind.ROUTING_DECISION, decision=safe_decision)
                    if decision.action is RoutingAction.FINISH:
                        break
                    # The second gate covers transformed/recomposed provider prompts.
                    try:
                        sanitized_prompt = self._privacy.sanitize(
                            safe_case.input_text, purpose="provider"
                        )
                    except Exception:
                        sanitized_prompt = None
                    if (
                        sanitized_prompt is None
                        or sanitized_prompt.status is not SanitizationStatus.ALLOWED
                        or sanitized_prompt.text is None
                    ):
                        status = ExecutionStatus.BLOCKED
                        last_error = _error(ErrorCategory.PRIVACY, "PROVIDER_PRIVACY_BLOCKED")
                        add_step(TraceStepKind.PRIVACY_CHECK, error=last_error)
                        break
                    assert decision.selected_model is not None
                    response, attempts_used = await self._invoke_with_retries(
                        options,
                        run_id,
                        trace_id,
                        case.case_id,
                        decision.selected_model,
                        sanitized_prompt.text,
                        add_step,
                        remaining_call_budget=remaining_calls,
                    )
                    model_calls_used += attempts_used
                    feedback.append(
                        RoutingFeedback(
                            attempt_id=response.attempt_id,
                            model=response.model,
                            status=response.status,
                            error_code=_safe_provider_error(response.error.code)
                            if response.error
                            else None,
                        )
                    )
                    if response.status is CallStatus.SUCCESS:
                        last_successful_response = response
                        # A non-Cascade strategy must make exactly one model invocation.
                        if options.strategy is not StrategyId.CASCADE:
                            break
                    else:
                        last_error = (
                            _error(
                                response.error.category,
                                _safe_provider_error(response.error.code),
                                response.error.retryable,
                            )
                            if response.error
                            else _error(ErrorCategory.PROVIDER, "PROVIDER_FAILURE")
                        )
                        # No implicit fallback for baselines; Cascade may explicitly escalate.
                        if options.strategy is not StrategyId.CASCADE:
                            break
                else:
                    # Reaching a configured bound is normal; no unbounded routing loop.
                    pass
        except Exception:
            # Fail safely but distinguish software faults from policy denials.
            status = ExecutionStatus.FAILED
            last_error = _error(ErrorCategory.UNKNOWN, "EXECUTION_FAILED")
            add_step(TraceStepKind.ERROR, error=last_error)

        if last_successful_response is not None:
            if (
                status is not ExecutionStatus.BLOCKED
                and response is not None
                and response is not last_successful_response
            ):
                # Review #12 F2 (decision D-M02-F2): keep the lower-tier answer the
                # user would realistically receive, but make the failed escalation
                # visible and count the case as degraded, not as a clean success.
                add_step(
                    TraceStepKind.ERROR,
                    error=_error(ErrorCategory.PROVIDER, ESCALATION_FAILED_RETAINED_LOWER_TIER),
                )
            response = last_successful_response
        succeeded = response is not None and response.status is CallStatus.SUCCESS
        if status is not ExecutionStatus.BLOCKED:
            status = ExecutionStatus.COMPLETED if succeeded else ExecutionStatus.FAILED
        if not succeeded and last_error is None:
            last_error = _error(ErrorCategory.ROUTING, "NO_SUCCESSFUL_PROVIDER_CALL")

        if status is ExecutionStatus.BLOCKED or not succeeded:
            # A blocked prompt must not reach a potentially remote judge.
            evaluation = EvaluationResult(
                run_id=run_id,
                case_id=case.case_id,
                trace_id=trace_id,
                quality_scores={},
                critical_errors=(),
                evaluation_method="not_run",
                evaluator_version="not_run",
                status=EvaluationStatus.NOT_EVALUATED,
            )
        else:
            try:
                evaluation = await asyncio.wait_for(
                    self._evaluator.evaluate(
                        safe_case,
                        response,
                        reference,
                        run_id=run_id,
                        trace_id=trace_id,
                    ),
                    timeout=options.timeout_seconds,
                )
                if (
                    evaluation.run_id != run_id
                    or evaluation.trace_id != trace_id
                    or evaluation.case_id != case.case_id
                ):
                    raise BenchmarkInputError("Evaluator returned mismatched identifiers")
                if (
                    any(not _is_safe_code(key) for key in evaluation.quality_scores)
                    or any(not _is_safe_code(key) for key in evaluation.critical_errors)
                    or not _is_safe_code(evaluation.evaluation_method)
                    or not _is_safe_code(evaluation.evaluator_version)
                ):
                    raise BenchmarkInputError("Evaluator emitted unsafe codes")
                # Until Member 04 supplies a vetted sanitizer, do not persist prose notes.
                evaluation = evaluation.model_copy(
                    update={
                        "safe_notes": (),
                        "review_status": None,
                    }
                )
            except Exception:
                evaluation = EvaluationResult(
                    run_id=run_id,
                    case_id=case.case_id,
                    trace_id=trace_id,
                    quality_scores={},
                    critical_errors=(),
                    evaluation_method="unavailable",
                    evaluator_version="unknown",
                    status=EvaluationStatus.FAILED,
                )
                add_step(
                    TraceStepKind.ERROR, error=_error(ErrorCategory.EVALUATION, "EVALUATION_FAILED")
                )
                if status is ExecutionStatus.COMPLETED:
                    status = ExecutionStatus.PARTIAL

        add_step(TraceStepKind.EVALUATION, safe_metadata={"status": evaluation.status.value})
        trace = ExecutionTrace(
            trace_id=trace_id,
            run_id=run_id,
            case_id=case.case_id,
            strategy=options.strategy,
            steps=tuple(steps),
            status=status,
            started_at=started,
            ended_at=datetime.now(UTC),
            total_latency_ms=(perf_counter() - tick) * 1000,
            error=(
                last_error if status in (ExecutionStatus.FAILED, ExecutionStatus.BLOCKED) else None
            ),
        )
        return trace, evaluation

    async def _invoke_with_retries(
        self,
        options: RunOptions,
        run_id: str,
        trace_id: str,
        case_id: str,
        model: str,
        prompt: str,
        add_step: Callable[..., None],
        *,
        remaining_call_budget: int,
    ) -> tuple[ModelResponse, int]:
        if remaining_call_budget <= 0:
            raise BenchmarkInputError("MODEL_CALL_BUDGET_EXHAUSTED")
        result: ModelResponse | None = None
        attempt_limit = min(options.max_retries + 1, remaining_call_budget)
        for index in range(attempt_limit):
            attempt_id = uuid4().hex
            request = ModelRequest(
                run_id=run_id,
                trace_id=trace_id,
                case_id=case_id,
                attempt_id=attempt_id,
                provider=options.provider,
                model=model,
                prompt=prompt,
                timeout_seconds=options.timeout_seconds,
                temperature=options.temperature,
                max_output_tokens=options.max_output_tokens,
            )
            started = perf_counter()
            try:
                result = await asyncio.wait_for(
                    self._provider.generate(request), timeout=options.timeout_seconds
                )
                if (
                    result.attempt_id != attempt_id
                    or result.model != model
                    or result.provider != options.provider
                ):
                    raise BenchmarkInputError("Provider returned mismatched identifiers")
            except TimeoutError:
                result = _failure(
                    options.provider,
                    model,
                    attempt_id,
                    ErrorCategory.PROVIDER_TIMEOUT,
                    "TIMEOUT",
                    retryable=True,
                )
            except Exception:
                result = _failure(
                    options.provider, model, attempt_id, ErrorCategory.PROVIDER, "PROVIDER_FAILURE"
                )
            add_step(
                TraceStepKind.PROVIDER_ATTEMPT,
                attempt_id=attempt_id,
                model=model,
                provider=options.provider,
                call_status=result.status,
                metric_origin=result.metric_origin,
                usage=result.usage,
                elapsed_ms=(perf_counter() - started) * 1000,
                error=_error(
                    result.error.category,
                    _safe_provider_error(result.error.code),
                    result.error.retryable,
                )
                if result.error is not None
                else None,
            )
            if result.status is CallStatus.SUCCESS or not (
                result.error is not None and result.error.retryable and index + 1 < attempt_limit
            ):
                return result, index + 1
            # A valid 429 Retry-After is a minimum wait, never a suggestion to
            # retry earlier. If it exceeds this run's wait budget, stop retrying.
            hint = result.error.retry_after_seconds if result.error is not None else None
            if hint is not None and hint > options.max_retry_wait_seconds:
                return result, index + 1
            backoff = retry_backoff_seconds(index, random.random())  # floor: review #12 F9
            await self._sleep(max(backoff, hint) if hint is not None else backoff)
        assert result is not None
        return result, attempt_limit


# Trace error codes for Cascade outcomes that would otherwise be silent (review #12).
ESCALATION_FAILED_RETAINED_LOWER_TIER = "ESCALATION_FAILED_RETAINED_LOWER_TIER"
ESCALATION_SKIPPED_CALL_BUDGET = "ESCALATION_SKIPPED_CALL_BUDGET"


def is_degraded_trace(trace: ExecutionTrace) -> bool:
    """COMPLETED only because a lower-tier answer was kept after a failed escalation."""
    return trace.status is ExecutionStatus.COMPLETED and any(
        step.kind is TraceStepKind.ERROR
        and step.error is not None
        and step.error.code == ESCALATION_FAILED_RETAINED_LOWER_TIER
        for step in trace.steps
    )


RETRY_BACKOFF_BASE_SECONDS = 0.5
RETRY_BACKOFF_MAX_SECONDS = 2.0


def retry_backoff_seconds(retry_index: int, jitter: float) -> float:
    """Exponential backoff with "equal jitter" and a non-zero floor (review #12 F9).

    The ceiling doubles per retry (0.5 s, 1 s, 2 s, then capped at 2 s). The
    delay is drawn from [ceiling / 2, ceiling], so a retry never fires almost
    immediately, as ``ceiling * random()`` could, while concurrent runs still
    spread out. ``jitter`` is a value in [0, 1], e.g. ``random.random()``.
    """
    if isinstance(retry_index, bool) or retry_index < 0:
        raise ValueError("RETRY_INDEX_INVALID")
    if not 0.0 <= jitter <= 1.0:
        raise ValueError("RETRY_JITTER_OUT_OF_RANGE")
    ceiling = min(
        RETRY_BACKOFF_MAX_SECONDS, RETRY_BACKOFF_BASE_SECONDS * 2.0 ** min(retry_index, 8)
    )
    return ceiling / 2 + (ceiling / 2) * jitter


_SAFE_CODE_PATTERN = re.compile(r"^[A-Za-z0-9_./-]{1,80}$")


def _is_safe_code(value: str) -> bool:
    return bool(_SAFE_CODE_PATTERN.fullmatch(value))


# Source-aware registries, not prefix/regex checks. A code-shaped account ID
# must not be persisted just because it contains only letters and digits.
# Adding a new code requires an explicit code review (Member 01/04).
_TRUSTED_ROUTER_REASONS = frozenset(
    {
        "ALWAYS_LARGE",
        "BASELINE_DONE",
        "RULE_DEFAULT",
        "KNN_LOW_SIMILARITY",
        "KNN_SMALL",
        "KNN_LARGE",
        "CASCADE_SMALL_FIRST",
        "CASCADE_SCENARIO",
        "CASCADE_ACCEPT_SMALL",
        "CASCADE_FAILOVER",
        "CASCADE_STOP_FAILURE",
        "CASCADE_DONE",
        "OFFLINE_BASELINE_TEST_DOUBLE",
    }
)

_TRUSTED_PROVIDER_ERRORS = frozenset(
    {
        "TIMEOUT",
        "PROVIDER_FAILURE",
        "GROQ_LIVE_GATE_CLOSED",
        "GROQ_UNAPPROVED_MODEL_OR_PROVIDER",
        "GROQ_UNSUPPORTED_GENERATION_PARAMETERS",
        "GROQ_INVALID_TOP_P",
        "GROQ_OUTBOUND_NOT_AUTHORIZED",
        "GROQ_API_KEY_MISSING",
        "GROQ_TRANSPORT_NOT_CONFIGURED",
        "GROQ_UNSAFE_THREAD_TRANSPORT",
        "GROQ_TIMEOUT",
        "GROQ_TRANSPORT_FAILURE",
        "GROQ_RATE_LIMITED",
        "GROQ_HTTP_TIMEOUT",
        "GROQ_AUTH_FAILURE",
        "GROQ_MODEL_NOT_AVAILABLE",
        "GROQ_REQUEST_REJECTED",
        "GROQ_HTTP_ERROR",
        "GROQ_INCOMPLETE_RESPONSE",
        "GROQ_MALFORMED_RESPONSE",
        "GROQ_MODEL_MISMATCH",
        "NVIDIA_LIVE_GATE_CLOSED",
        "NVIDIA_UNAPPROVED_MODEL_OR_PROVIDER",
        "NVIDIA_UNSUPPORTED_PARAMETERS",
        "NVIDIA_INVALID_TOP_P",
        "NVIDIA_OUTBOUND_NOT_AUTHORIZED",
        "NVIDIA_API_KEY_MISSING",
        "NVIDIA_TRANSPORT_NOT_CONFIGURED",
        "NVIDIA_UNSAFE_THREAD_TRANSPORT",
        "NVIDIA_TIMEOUT",
        "NVIDIA_TRANSPORT_ERROR",
        "NVIDIA_RATE_LIMITED",
        "NVIDIA_HTTP_TIMEOUT",
        "NVIDIA_AUTH_FAILED",
        "NVIDIA_MODEL_UNAVAILABLE",
        "NVIDIA_REQUEST_REJECTED",
        "NVIDIA_HTTP_ERROR",
        "NVIDIA_INCOMPLETE_COMPLETION",
        "NVIDIA_MALFORMED_COMPLETION",
    }
)


def _safe_router_reason(value: str) -> str:
    return value if value in _TRUSTED_ROUTER_REASONS else "ROUTER_REASON_REDACTED"


def _safe_provider_error(value: str) -> str:
    return value if value in _TRUSTED_PROVIDER_ERRORS else "PROVIDER_ERROR_REDACTED"


def _error(category: ErrorCategory, code: str, retryable: bool = False) -> ErrorInfo:
    return ErrorInfo(category=category, code=code, retryable=retryable)


def _failure(
    provider: str,
    model: str,
    attempt_id: str,
    category: ErrorCategory,
    code: str,
    *,
    retryable: bool = False,
) -> ModelResponse:
    status = CallStatus.TIMEOUT if category is ErrorCategory.PROVIDER_TIMEOUT else CallStatus.FAILED
    return ModelResponse(
        provider=provider,
        model=model,
        attempt_id=attempt_id,
        status=status,
        metric_origin=MetricOrigin.SIMULATED,
        error=_error(category, code, retryable),
    )


def _summarize(
    traces: Sequence[ExecutionTrace], evaluations: Sequence[EvaluationResult]
) -> StrategyMetrics:
    completed = sum(t.status is ExecutionStatus.COMPLETED for t in traces)
    degraded = sum(is_degraded_trace(t) for t in traces)
    blocked = sum(t.status is ExecutionStatus.BLOCKED for t in traces)
    failed = len(traces) - completed - blocked
    evaluated = [e for e in evaluations if e.status is EvaluationStatus.COMPLETED]
    critical = sum(bool(e.critical_errors) for e in evaluated)
    latencies = [t.total_latency_ms for t in traces if t.total_latency_ms is not None]
    # Only available numerical scores are aggregated; missing metrics remain unknown.
    metric_names = {name for item in evaluated for name in item.quality_scores}
    aggregated_scores: dict[str, float | None] = {}
    for name in sorted(metric_names):
        samples = [
            score for item in evaluated if (score := item.quality_scores.get(name)) is not None
        ]
        aggregated_scores[name] = statistics.mean(samples) if samples else None
    # Do not extrapolate P95 from fewer than 20 data points.
    return StrategyMetrics(
        case_count=len(traces),
        successful_cases=completed,
        degraded_cases=degraded,
        failed_cases=failed,
        blocked_cases=blocked,
        evaluated_cases=len(evaluated),
        critical_error_cases=critical,
        quality_scores=aggregated_scores,
        latency_p50_ms=statistics.median(latencies) if latencies else None,
        latency_p95_ms=(
            sorted(latencies)[int((len(latencies) - 1) * 0.95)] if len(latencies) >= 20 else None
        ),
        latency_samples=len(latencies),
        # Cost remains unknown until priced observations are wired into the report.
    )
