"""Versioned, origin-registered machine codes permitted in persisted traces.

The application must not trust a string merely because it is shaped like a
machine-readable identifier. Configuration owners explicitly register rule
identifiers at the composition root; unknown runtime codes fail closed.
Human review of configuration values is still required before production.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from .enums import StrategyId

TRACE_CODE_POLICY_VERSION = "source-allowlist-v2"
_RULE_IDENTIFIER = re.compile(r"^[A-Z][A-Z0-9_]{0,39}$")

# Source-aware registries, not prefix/regex checks. A code-shaped account ID
# must not be persisted just because it contains only letters and digits.
# Changes to the trusted codes require an explicit Member 01/04 code review.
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



@dataclass(frozen=True, slots=True)
class TraceCodeRegistry:
    """Closed built-in codes plus exact configured Rule-Based identifiers.

    Only the composition root should provide approved_rule_codes. A custom
    router/provider cannot self-register reasons by returning arbitrary text.
    """

    approved_rule_codes: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if any(
            not isinstance(code, str) or _RULE_IDENTIFIER.fullmatch(code) is None
            for code in self.approved_rule_codes
        ):
            raise ValueError("TRACE_RULE_CODE_INVALID")

    def routing_reason(self, value: str, strategy: StrategyId) -> str:
        if value in _TRUSTED_ROUTER_REASONS:
            return value
        # Exact configuration membership, NOT a blanket RULE_ prefix exception.
        if (
            strategy is StrategyId.RULE_BASED
            and value.startswith("RULE_")
            and value[5:] in self.approved_rule_codes
        ):
            return value
        return "ROUTER_REASON_REDACTED"

    def provider_error(self, value: str) -> str:
        return value if value in _TRUSTED_PROVIDER_ERRORS else "PROVIDER_ERROR_REDACTED"

    def registration_digest(self) -> str:
        """Non-secret provenance; report the registered set's hash, not raw IDs."""
        payload = {
            "version": TRACE_CODE_POLICY_VERSION,
            "rule_codes": sorted(self.approved_rule_codes),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return "sha256:" + hashlib.sha256(encoded).hexdigest()
