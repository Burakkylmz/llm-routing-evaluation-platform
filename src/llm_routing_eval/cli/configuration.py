"""Strict configuration for the routing CLI.

This module never enables a provider adapter, reads credentials or makes
outbound requests. The only live composition is ``cli/live.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from llm_routing_eval.application import BenchmarkInputError, RunOptions
from llm_routing_eval.core import StrategyId
from llm_routing_eval.routing.embeddings import HASHING_EMBEDDING_VERSION


class _SettingsBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ExecutionSettings(_SettingsBase):
    mode: Literal["offline", "live"] = "offline"
    live_enabled: bool = False
    max_model_calls_per_case: int = Field(default=2, ge=1, le=20)
    max_retries: int = Field(default=0, ge=0, le=3)


class BenchmarkSettings(_SettingsBase):
    strategy: StrategyId = StrategyId.ALWAYS_LARGE
    domain: str = Field(min_length=1)
    locale: str = Field(min_length=1)


class ModelPairSettings(_SettingsBase):
    small: str = Field(default="offline-small", min_length=1)
    large: str = Field(default="offline-large", min_length=1)

    @model_validator(mode="after")
    def distinct_models(self) -> Self:
        if not self.small.strip() or not self.large.strip() or self.small == self.large:
            raise ValueError("ROUTER_MODELS_MUST_BE_DISTINCT")
        return self


class RuleSettings(_SettingsBase):
    code: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,39}$")
    scenario_types: tuple[str, ...] = Field(min_length=1)
    tier: Literal["small", "large"]

    @model_validator(mode="after")
    def valid_scenarios(self) -> Self:
        if any(not item.strip() for item in self.scenario_types):
            raise ValueError("RULE_SCENARIO_INVALID")
        return self


class RuleBasedSettings(_SettingsBase):
    default_tier: Literal["small", "large"] = "large"
    rules: tuple[RuleSettings, ...] = ()


class DevelopmentExampleSettings(_SettingsBase):
    example_id: str = Field(min_length=1)
    input_text: str = Field(min_length=1, repr=False)
    tier: Literal["small", "large"]
    split: Literal["development"]
    synthetic: Literal[True]

    @model_validator(mode="after")
    def valid_example(self) -> Self:
        if not self.example_id.strip() or not self.input_text.strip():
            raise ValueError("EMPTY_DEVELOPMENT_EXAMPLE")
        return self


class KnnSettings(_SettingsBase):
    k: int = Field(default=1, ge=1, le=100)
    minimum_similarity: float = Field(default=0.35, ge=0, le=1, allow_inf_nan=False)
    embedding_dimensions: int = Field(default=256, ge=16, le=4096)
    examples: tuple[DevelopmentExampleSettings, ...] = ()

    @model_validator(mode="after")
    def unique_example_ids(self) -> Self:
        ids = [example.example_id for example in self.examples]
        if len(set(ids)) != len(ids):
            raise ValueError("DUPLICATE_DEVELOPMENT_IDS")
        return self


class CascadeSettings(_SettingsBase):
    escalate_scenarios: tuple[str, ...] = ()
    escalate_on_failure: bool = True

    @model_validator(mode="after")
    def valid_scenarios(self) -> Self:
        if any(not name.strip() for name in self.escalate_scenarios):
            raise ValueError("INVALID_ESCALATION_SCENARIO")
        return self


class RouterSettings(_SettingsBase):
    models: ModelPairSettings = Field(default_factory=ModelPairSettings)
    rule_based: RuleBasedSettings = Field(default_factory=RuleBasedSettings)
    knn: KnnSettings = Field(default_factory=KnnSettings)
    cascade: CascadeSettings = Field(default_factory=CascadeSettings)


class OfflineSettings(_SettingsBase):
    schema_version: Literal["1.0.0"]
    execution: ExecutionSettings
    benchmark: BenchmarkSettings
    routing: RouterSettings = Field(default_factory=RouterSettings)


def read_settings(path: Path, *, mode_override: str | None = None) -> OfflineSettings:
    if not path.is_file():
        raise BenchmarkInputError("CONFIG_NOT_FOUND")
    try:
        source = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(source, dict):
            raise BenchmarkInputError("CONFIG_INVALID_FORMAT")
        settings = OfflineSettings.model_validate(source)
        raw_mode = mode_override if mode_override is not None else os.getenv("BENCHMARK_MODE")
        if raw_mode is not None:
            updated = settings.model_dump()
            updated["execution"]["mode"] = raw_mode
            settings = OfflineSettings.model_validate(updated)
        return settings
    except (yaml.YAMLError, UnicodeError, OSError, ValidationError, ValueError) as exc:
        raise BenchmarkInputError("CONFIG_INVALID") from exc


def routing_policy_digest(settings: OfflineSettings, strategy: StrategyId) -> str:
    """Fingerprint the *effective* selected policy, not unrelated YAML sections.

    kNN example text affects the digest but is never exported. This SHA-256 is
    for run reproducibility, not a substitute for privacy sanitization.
    """

    if strategy is StrategyId.ALWAYS_LARGE:
        selected_policy: dict[str, object] = {"baseline": "large-only-v1"}
    elif strategy is StrategyId.RULE_BASED:
        # Rule priority is defined by rule-list order, but order (or duplicate
        # entries) within each rule's scenario set does not affect matching.
        rule_policy = settings.routing.rule_based.model_dump(mode="json")
        rule_policy["rules"] = [
            {
                **rule.model_dump(mode="json"),
                "scenario_types": sorted(set(rule.scenario_types)),
            }
            for rule in settings.routing.rule_based.rules
        ]
        selected_policy = rule_policy
    elif strategy is StrategyId.KNN:
        # kNN sorts neighbours by score and stable example ID. List ordering
        # is not meaningful, but example IDs, labels and text remain material.
        knn_policy = settings.routing.knn.model_dump(mode="json")
        knn_policy["examples"] = [
            example.model_dump(mode="json")
            for example in sorted(
                settings.routing.knn.examples, key=lambda example: example.example_id
            )
        ]
        selected_policy = {
            "knn": knn_policy,
            "embedding_implementation": HASHING_EMBEDDING_VERSION,
        }
    elif strategy is StrategyId.CASCADE:
        cascade = settings.routing.cascade
        selected_policy = {
            "escalate_scenarios": sorted(set(cascade.escalate_scenarios)),
            "escalate_on_failure": cascade.escalate_on_failure,
        }
    else:
        raise BenchmarkInputError("UNSUPPORTED_ROUTING_STRATEGY")

    payload = {
        "fingerprint_schema": "offline-routing-policy-v1",
        "strategy": strategy.value,
        "models": settings.routing.models.model_dump(mode="json"),
        "selected_policy": selected_policy,
    }
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


def demo_options(
    settings: OfflineSettings,
    *,
    strategy_override: StrategyId | None = None,
) -> RunOptions:
    if settings.execution.mode != "offline" or settings.execution.live_enabled:
        # Offline commands never fall through to a provider; live needs `run --live`.
        raise BenchmarkInputError("LIVE_CONFIG_REQUIRES_RUN_LIVE")
    return strategy_options(settings, provider="fake", strategy_override=strategy_override)


def strategy_options(
    settings: OfflineSettings,
    *,
    provider: Literal["fake", "groq"],
    strategy_override: StrategyId | None = None,
) -> RunOptions:
    """Strategy guards shared by the offline and live paths; mode is checked by callers."""
    strategy = strategy_override if strategy_override is not None else settings.benchmark.strategy
    if strategy is StrategyId.KNN and (
        not settings.routing.knn.examples
        or settings.routing.knn.k > len(settings.routing.knn.examples)
    ):
        raise BenchmarkInputError("KNN_DEVELOPMENT_EXAMPLES_REQUIRED")
    if strategy is StrategyId.CASCADE and settings.execution.max_model_calls_per_case < 2:
        raise BenchmarkInputError("CASCADE_REQUIRES_TWO_CALL_SLOTS")
    if strategy is StrategyId.CASCADE and settings.execution.max_model_calls_per_case < 2 * (
        settings.execution.max_retries + 1
    ):
        # Review #12 F3: small-stage retries must not starve the escalation stage.
        raise BenchmarkInputError("CASCADE_CALL_BUDGET_TOO_SMALL_FOR_RETRIES")
    return RunOptions(
        strategy=strategy,
        provider=provider,
        allowed_models=(settings.routing.models.small, settings.routing.models.large),
        max_model_calls_per_case=settings.execution.max_model_calls_per_case,
        max_retries=settings.execution.max_retries,
        routing_policy_digest=routing_policy_digest(settings, strategy),
    )
