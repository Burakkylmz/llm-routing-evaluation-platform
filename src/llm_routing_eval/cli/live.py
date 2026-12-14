"""Gated live Groq composition behind ``run --live`` (Member 01, issue #45).

Every gate fails closed, in this order, before any HTTP client exists:

1. ``--live`` plus ``execution.mode: live`` and ``execution.live_enabled: true``.
   CI sets ``BENCHMARK_MODE=offline``, which overrides the mode, so CI never
   reaches a provider.
2. ``providers.yaml`` enables Groq and the routing models equal its candidates.
3. ``GROQ_API_KEY`` is present. Only its presence is checked here; the adapter
   reads the value per request.
4. A reviewed per-request ``OutboundAuthorization`` is composed (Member 04).
   None exists yet, so the path ends with ``LIVE_OUTBOUND_AUTHORIZATION_NOT_APPROVED``.

Even with every gate open, a live run sends only the bundled synthetic prompts
(``AllowlistedDemoPrivacy``), does not score quality (the Member 03 evaluator is
pending) and reports cost as unknown.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from llm_routing_eval.adapters.providers.authorization import OutboundAuthorization
from llm_routing_eval.adapters.providers.groq import GroqConfig, GroqProvider
from llm_routing_eval.adapters.providers.httpx_transport import (
    HttpxGroqTransport,
    managed_httpx_client,
)
from llm_routing_eval.application import (
    BenchmarkInputError,
    BenchmarkOrchestrator,
    RunOptions,
    RunResult,
)
from llm_routing_eval.cli.configuration import OfflineSettings, strategy_options
from llm_routing_eval.cli.groq_preflight import ProviderManifest
from llm_routing_eval.cli.router_factory import (
    build_offline_router,
    build_trace_code_registry,
)
from llm_routing_eval.core import (
    BenchmarkCase,
    EvaluationResult,
    EvaluationStatus,
    GoldenReference,
    ModelResponse,
    ResultRepositoryPort,
    StrategyId,
)
from llm_routing_eval.demo.fakes import AllowlistedDemoPrivacy

LIVE_KEY_ENV = "GROQ_API_KEY"
# One sequential run needs one connection; keeps a pilot from bursting.
_LIVE_MAX_CONNECTIONS = 1


def reviewed_outbound_authorization() -> OutboundAuthorization | None:
    """Composition point for Member 04's reviewed authorizer.

    Returns ``None`` until that adapter exists and is reviewed, which keeps
    ``run --live`` blocked. Never return a permissive test double here.
    """
    return None


class LiveEvaluationPending:
    """Records that no quality evaluation ran; Member 03 owns the live evaluator."""

    async def evaluate(
        self,
        case: BenchmarkCase,
        response: ModelResponse | None,
        reference: GoldenReference | None,
        *,
        run_id: str,
        trace_id: str,
    ) -> EvaluationResult:
        _ = response, reference
        return EvaluationResult(
            run_id=run_id,
            case_id=case.case_id,
            trace_id=trace_id,
            quality_scores={},
            critical_errors=(),
            evaluation_method="live_evaluation_pending",
            evaluator_version="none",
            status=EvaluationStatus.NOT_EVALUATED,
        )


def live_options(
    settings: OfflineSettings,
    providers: ProviderManifest,
    *,
    strategy_override: StrategyId | None = None,
) -> RunOptions:
    """Gates 1–2: explicit live configuration and an enabled, aligned Groq entry."""
    if settings.execution.mode != "live" or not settings.execution.live_enabled:
        raise BenchmarkInputError("LIVE_MODE_NOT_ENABLED")
    groq = providers.providers.groq
    if not groq.enabled:
        raise BenchmarkInputError("LIVE_PROVIDER_DISABLED")
    routing = settings.routing.models
    if (routing.small, routing.large) != (groq.candidate_models.small, groq.candidate_models.large):
        raise BenchmarkInputError("LIVE_MODEL_CONFIGURATION_MISMATCH")
    return strategy_options(settings, provider="groq", strategy_override=strategy_override)


def require_live_credential() -> None:
    """Gate 3: presence only; the value is never read into this process's output."""
    if not os.getenv(LIVE_KEY_ENV, "").strip():
        raise BenchmarkInputError("LIVE_CREDENTIAL_NOT_CONFIGURED")


def require_outbound_authorization() -> OutboundAuthorization:
    """Gate 4: a reviewed per-request authorizer must be composed."""
    authorization = reviewed_outbound_authorization()
    if authorization is None:
        raise BenchmarkInputError("LIVE_OUTBOUND_AUTHORIZATION_NOT_APPROVED")
    return authorization


async def execute_live_run(
    settings: OfflineSettings,
    options: RunOptions,
    cases: Sequence[BenchmarkCase],
    *,
    authorization: OutboundAuthorization,
    repository: ResultRepositoryPort,
) -> RunResult:
    """Run one strategy against Groq through the cancellable HTTPX transport (F1).

    The client is opened only after every gate passed and is closed before
    returning, so no request outlives the run.
    """
    if options.provider != "groq":
        raise BenchmarkInputError("LIVE_PROVIDER_MISMATCH")
    router = await build_offline_router(settings, options.strategy)
    # Looked up at call time so offline tests can inject an HTTPX MockTransport.
    async with managed_httpx_client(max_connections=_LIVE_MAX_CONNECTIONS) as client:
        provider = GroqProvider(
            GroqConfig(
                allowed_models=frozenset(options.allowed_models),
                live_enabled=True,
                # Reached only with a reviewed authorizer (gate 4), which still
                # decides every request on its own.
                privacy_approved=True,
            ),
            transport=HttpxGroqTransport(client),
            outbound_authorization=authorization,
        )
        orchestrator = BenchmarkOrchestrator(
            router=router,
            trace_codes=build_trace_code_registry(settings, options.strategy),
            provider=provider,
            evaluator=LiveEvaluationPending(),
            privacy=AllowlistedDemoPrivacy(),
            repository=repository,
        )
        return await orchestrator.run(cases, options)
