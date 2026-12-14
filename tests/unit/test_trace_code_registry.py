"""Fail-closed, source-registered codes without runtime prefix exemptions."""

import pytest

from llm_routing_eval.core import StrategyId, TraceCodeRegistry


def test_only_configured_rule_reasons_survive_serialization_boundary() -> None:
    registry = TraceCodeRegistry(
        approved_rule_codes=frozenset({"GENERAL_ACCOUNT", "GENERAL_CARD"})
    )
    assert (
        registry.routing_reason("RULE_GENERAL_ACCOUNT", StrategyId.RULE_BASED)
        == "RULE_GENERAL_ACCOUNT"
    )
    assert (
        registry.routing_reason("RULE_GENERAL_CARD", StrategyId.RULE_BASED)
        == "RULE_GENERAL_CARD"
    )
    assert (
        registry.routing_reason("RULE_GENERAL_ACCOUNT", StrategyId.ALWAYS_LARGE)
        == "ROUTER_REASON_REDACTED"
    )
    for reason in (
        "ACCOUNT_123456789",
        "RULE_CUSTOMER_123456789",
        "RULE_NOT_CONFIGURED",
    ):
        assert registry.routing_reason(reason, StrategyId.RULE_BASED) == (
            "ROUTER_REASON_REDACTED"
        )


def test_default_registry_does_not_trust_dynamic_rule_prefixes() -> None:
    assert (
        TraceCodeRegistry().routing_reason(
            "RULE_GENERAL_ACCOUNT", StrategyId.RULE_BASED
        )
        == "ROUTER_REASON_REDACTED"
    )
    assert (
        TraceCodeRegistry().routing_reason("CASCADE_FAILOVER", StrategyId.CASCADE)
        == "CASCADE_FAILOVER"
    )
    assert (
        TraceCodeRegistry().provider_error("CUSTOMER_123456789")
        == "PROVIDER_ERROR_REDACTED"
    )
    assert (
        TraceCodeRegistry().provider_error("GROQ_RATE_LIMITED") == "GROQ_RATE_LIMITED"
    )


@pytest.mark.parametrize("identifier", ["ACCOUNT=123", "", "lowercase", "X" * 41])
def test_registry_fails_closed_on_invalid_registration(identifier: str) -> None:
    with pytest.raises(ValueError, match="TRACE_RULE_CODE_INVALID"):
        TraceCodeRegistry(approved_rule_codes=frozenset({identifier}))


def test_rule_registration_provenance_digest_is_order_independent() -> None:
    left = TraceCodeRegistry(
        approved_rule_codes=frozenset({"GENERAL_ACCOUNT", "GENERAL_CARD"})
    )
    right = TraceCodeRegistry(
        approved_rule_codes=frozenset({"GENERAL_CARD", "GENERAL_ACCOUNT"})
    )
    unconfigured = TraceCodeRegistry()
    assert left.registration_digest() == right.registration_digest()
    assert left.registration_digest() != unconfigured.registration_digest()
