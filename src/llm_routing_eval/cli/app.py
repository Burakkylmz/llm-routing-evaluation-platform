"""Typer composition root: offline workflows plus the gated ``run --live`` path."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from llm_routing_eval.application import (
    BenchmarkInputError,
    BenchmarkOrchestrator,
    BenchmarkPersistenceError,
    RunResult,
)
from llm_routing_eval.cli.configuration import demo_options, read_settings
from llm_routing_eval.cli.development_isolation import enforce_development_isolation
from llm_routing_eval.cli.router_factory import (
    build_offline_router,
    build_trace_code_registry,
)
from llm_routing_eval.core import BenchmarkCase, StrategyId
from llm_routing_eval.demo.fakes import (
    AllowlistedDemoPrivacy,
    DemoFakeProvider,
    DemoFixtureEvaluator,
    InMemoryDemoRepository,
)

app = typer.Typer(help="LLM routing evaluation: offline by default, gated live Groq runs.")
DEFAULT_CONFIG = Path("config/settings.yaml")
DEFAULT_DATASET = Path("examples/offline_demo_cases.json")
DEFAULT_OUTPUT = Path("artifacts/offline_demo.jsonl")
DEFAULT_LIVE_OUTPUT = Path("artifacts/live_run.jsonl")
DEFAULT_PROVIDERS = Path("config/providers.yaml")


def _load_demo_cases(path: Path) -> tuple[str, list[BenchmarkCase]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
            raise BenchmarkInputError("DATASET_INVALID_FORMAT")
        dataset_version = data.get("dataset_version")
        if not isinstance(dataset_version, str) or not dataset_version:
            raise BenchmarkInputError("DATASET_MISSING_VERSION")
        cases = [BenchmarkCase.model_validate(record) for record in data["cases"]]
        # In this interim demo, never accept data other than explicitly marked synthetic.
        if any(case.metadata.get("synthetic") is not True for case in cases):
            raise BenchmarkInputError("DEMO_REQUIRES_SYNTHETIC_CASES")
        return dataset_version, cases
    except (OSError, UnicodeError, json.JSONDecodeError, ValidationError, TypeError) as exc:
        raise BenchmarkInputError("DATASET_INVALID") from exc


def _write_safe_jsonl(path: Path, repository: InMemoryDemoRepository) -> None:
    """Atomic interim demo export; Member 04 owns durable benchmark persistence."""
    temp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = (
            [("trace", item) for item in repository.traces]
            + [("evaluation", item) for item in repository.evaluations]
            + [("report", item) for item in repository.reports]
        )
        # Only schema-safe records: no ModelResponse.content or BenchmarkCase.input_text.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".offline-demo-",
            suffix=".jsonl",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            for kind, record in rows:
                handle.write(
                    json.dumps(
                        {"record_type": kind, "payload": record.model_dump(mode="json")},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        os.replace(temp_path, path)
    except OSError as exc:
        raise BenchmarkPersistenceError("OUTPUT_WRITE_FAILED") from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _strategy_override(value: str | None) -> StrategyId | None:
    if value is None:
        return None
    try:
        return StrategyId(value)
    except ValueError as exc:
        raise BenchmarkInputError("UNKNOWN_STRATEGY") from exc


@app.command("validate-config")
def validate_config(
    config: Annotated[Path, typer.Option(help="YAML settings file")] = DEFAULT_CONFIG,
    strategy: Annotated[str | None, typer.Option(help="Optional router strategy override")] = None,
) -> None:
    """Validate config and instantiate the selected offline router, without network."""
    try:
        settings = read_settings(config)
        options = demo_options(settings, strategy_override=_strategy_override(strategy))
        asyncio.run(build_offline_router(settings, options.strategy))
        typer.echo("CONFIG_VALID: offline demo (no network, no API keys)")
    except BenchmarkInputError as exc:
        typer.echo(f"CONFIG_ERROR: {exc}", err=True)
        raise typer.Exit(code=2) from None


def _run_live(
    config: Path, providers: Path, dataset: Path, strategy: str | None
) -> tuple[RunResult, StrategyId, InMemoryDemoRepository]:
    """Gated Groq run; every gate is checked before an HTTP client exists."""
    from llm_routing_eval.cli.groq_preflight import read_provider_manifest
    from llm_routing_eval.cli.live import (
        execute_live_run,
        live_options,
        require_live_credential,
        require_outbound_authorization,
    )

    settings = read_settings(config)
    try:
        manifest = read_provider_manifest(providers)
    except ValueError as exc:
        raise BenchmarkInputError("PROVIDER_CONFIG_INVALID") from exc
    options = live_options(settings, manifest, strategy_override=_strategy_override(strategy))
    require_live_credential()
    authorization = require_outbound_authorization()
    dataset_version, cases = _load_demo_cases(dataset)
    if options.strategy in (StrategyId.KNN, StrategyId.CASCADE):
        enforce_development_isolation(settings, cases)
    options = options.model_copy(update={"dataset_version": dataset_version})
    repo = InMemoryDemoRepository()
    result = asyncio.run(
        execute_live_run(settings, options, cases, authorization=authorization, repository=repo)
    )
    return result, options.strategy, repo


@app.command("run")
def run(
    config: Annotated[Path, typer.Option(help="YAML settings file")] = DEFAULT_CONFIG,
    dataset: Annotated[Path, typer.Option(help="Synthetic demo fixtures JSON")] = DEFAULT_DATASET,
    output: Annotated[Path | None, typer.Option(help="Safe JSONL result destination")] = None,
    live: Annotated[
        bool,
        typer.Option(help="Gated Groq run; fails closed unless every live gate is approved"),
    ] = False,
    providers: Annotated[
        Path, typer.Option(help="Provider manifest YAML (used only with --live)")
    ] = DEFAULT_PROVIDERS,
    strategy: Annotated[str | None, typer.Option(help="Optional router strategy override")] = None,
) -> None:
    """Run one router on synthetic cases: offline fake provider, or gated Groq with --live."""
    try:
        if live:
            output = output if output is not None else DEFAULT_LIVE_OUTPUT
            result, selected, repo = _run_live(config, providers, dataset, strategy)
            mode = (
                "MODE: LIVE_GROQ (synthetic allowlisted prompts only); "
                "quality NOT evaluated; cost UNKNOWN"
            )
        else:
            output = output if output is not None else DEFAULT_OUTPUT
            settings = read_settings(config)
            options = demo_options(settings, strategy_override=_strategy_override(strategy))
            dataset_version, cases = _load_demo_cases(dataset)
            if options.strategy in (StrategyId.KNN, StrategyId.CASCADE):
                # Calibrated Cascade also learns from development examples stored in
                # routing.knn.examples. Check the active evaluation split before run.
                enforce_development_isolation(settings, cases)
            router = asyncio.run(build_offline_router(settings, options.strategy))
            options = options.model_copy(update={"dataset_version": dataset_version})
            repo = InMemoryDemoRepository()
            orchestrator = BenchmarkOrchestrator(
                router=router,
                trace_codes=build_trace_code_registry(settings, options.strategy),
                provider=DemoFakeProvider(),
                evaluator=DemoFixtureEvaluator(),
                privacy=AllowlistedDemoPrivacy(),
                repository=repo,
            )
            result = asyncio.run(orchestrator.run(cases, options))
            selected = options.strategy
            mode = "MODE: OFFLINE_SIMULATION; financial quality and API cost NOT measured"
        _write_safe_jsonl(output, repo)
        metric = result.report.strategy_metrics[selected]
        typer.echo(f"RUN_ID: {result.report.run_id}")
        typer.echo(
            f"CASES: {metric.case_count}, SUCCESS: {metric.successful_cases}, "
            f"FAILED: {metric.failed_cases}, BLOCKED: {metric.blocked_cases}"
        )
        typer.echo(
            f"STRICT_SUCCESS: {metric.successful_cases - metric.degraded_cases}, "
            f"DEGRADED: {metric.degraded_cases} (lower-tier answer kept after failed escalation)"
        )
        typer.echo(mode)
        typer.echo(f"REPORT: {output}")
    except (BenchmarkInputError, BenchmarkPersistenceError, ValidationError) as exc:
        # Avoid exposing Pydantic validation inputs, file names or secrets in errors.
        reason = (
            str(exc)
            if isinstance(exc, (BenchmarkInputError, BenchmarkPersistenceError))
            else "INVALID_OPTIONS"
        )
        typer.echo(f"RUN_FAILED: {reason}", err=True)
        raise typer.Exit(code=2) from None


@app.command("groq-preflight")
def groq_preflight(
    config: Annotated[Path, typer.Option(help="YAML settings file")] = DEFAULT_CONFIG,
    providers: Annotated[Path, typer.Option(help="Provider manifest YAML")] = Path(
        "config/providers.yaml"
    ),
    pricing: Annotated[Path, typer.Option(help="Pricing manifest YAML")] = Path(
        "config/pricing.yaml"
    ),
    json_output: Annotated[
        bool, typer.Option("--json", help="Print machine-readable JSON")
    ] = False,
) -> None:
    """Offline live-readiness check for Groq. Never calls the network; always BLOCKED.

    Exit code 2 means BLOCKED (the expected result today); 3 means invalid config.
    """
    from llm_routing_eval.cli.groq_preflight import (
        assess_groq_preflight,
        read_pricing_manifest,
        read_provider_manifest,
    )

    try:
        result = assess_groq_preflight(
            read_provider_manifest(providers),
            read_pricing_manifest(pricing),
            read_settings(config),
        )
    except (BenchmarkInputError, ValueError) as exc:
        code = str(exc) if isinstance(exc, BenchmarkInputError) else str(exc.args[0])
        typer.echo(f"GROQ_PREFLIGHT_CONFIG_INVALID: {code}", err=True)
        raise typer.Exit(code=3) from None
    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        typer.echo(f"GROQ_PREFLIGHT_STATUS: {result.status}")
        for check in result.checks:
            typer.echo(f"  [{'PASS' if check.passed else 'FAIL'}] {check.name}")
        typer.echo("BLOCKERS:")
        for blocker in result.blockers:
            owner = result.external_owners.get(blocker)
            typer.echo(f"  - {blocker}" + (f" (needs: {owner})" if owner else ""))
        typer.echo("NOTE: offline diagnostic only; no network call was made.")
    raise typer.Exit(code=2)


@app.command("compare-routing")
def compare_routing(
    config: Annotated[Path, typer.Option(help="YAML settings file")] = DEFAULT_CONFIG,
    dataset: Annotated[Path, typer.Option(help="Synthetic demo fixtures JSON")] = DEFAULT_DATASET,
    output: Annotated[Path, typer.Option(help="Comparison summary JSON destination")] = Path(
        "artifacts/offline_comparison.json"
    ),
) -> None:
    """Run all four strategies on the same synthetic cases; offline, never live."""
    from llm_routing_eval.application import RunOptions, StrategyComparisonRunner
    from llm_routing_eval.cli.calibration import atomic_write

    try:
        settings = read_settings(config)
        dataset_version, cases = _load_demo_cases(dataset)
        # kNN is always part of the comparison, so the F4 guard always applies.
        enforce_development_isolation(settings, cases)

        def options_for(strategy: StrategyId) -> RunOptions:
            options = demo_options(settings, strategy_override=strategy)
            return options.model_copy(update={"dataset_version": dataset_version})

        async def orchestrator_for(strategy: StrategyId) -> BenchmarkOrchestrator:
            return BenchmarkOrchestrator(
                router=await build_offline_router(settings, strategy),
                trace_codes=build_trace_code_registry(settings, strategy),
                provider=DemoFakeProvider(),
                evaluator=DemoFixtureEvaluator(),
                privacy=AllowlistedDemoPrivacy(),
                repository=InMemoryDemoRepository(),
            )

        summary = asyncio.run(
            StrategyComparisonRunner(
                orchestrator_factory=orchestrator_for, options_factory=options_for
            ).compare(cases, dataset_version=dataset_version)
        )
        atomic_write(output, summary.model_dump_json(indent=2) + "\n")
        typer.echo("MODE: OFFLINE_SIMULATION (NOT financial quality or provider latency)")
        typer.echo(
            f"{'STRATEGY':<14}{'SUCCESS':>9}{'STRICT':>9}{'DEGRADED':>10}"
            f"{'ATTEMPTS':>10}{'ATT/CASE':>10}  CALLS BY MODEL"
        )
        for row in summary.strategies:
            calls = ", ".join(f"{model}={count}" for model, count in row.calls_by_model.items())
            typer.echo(
                f"{row.strategy.value:<14}"
                f"{row.successful_cases:>5}/{row.case_count:<3}"
                f"{row.strict_successful_cases:>5}/{row.case_count:<3}"
                f"{row.degraded_cases:>10}{row.provider_attempts:>10}"
                f"{row.attempts_per_case:>10.2f}  {calls}"
            )
        typer.echo("STRICT: excludes Cascade answers kept after a failed escalation")
        typer.echo("COST: UNKNOWN (no verified pricing); LATENCY: local application only")
        typer.echo(f"REPORT: {output}")
    except (BenchmarkInputError, BenchmarkPersistenceError) as exc:
        typer.echo(f"COMPARISON_FAILED: {exc}", err=True)
        raise typer.Exit(code=2) from None
    except (ValidationError, ValueError, OSError):
        typer.echo("COMPARISON_FAILED: COMPARISON_INPUT_INVALID", err=True)
        raise typer.Exit(code=2) from None


@app.command("calibrate-routing")
def calibrate_routing(
    examples: Annotated[Path, typer.Option(help="Development-only labeled calibration JSON")],
    config: Annotated[Path, typer.Option(help="Base YAML settings file")] = DEFAULT_CONFIG,
    dataset: Annotated[
        Path, typer.Option(help="Evaluation dataset that calibration data must not overlap")
    ] = DEFAULT_DATASET,
    output_config: Annotated[Path, typer.Option(help="Calibrated settings YAML")] = Path(
        "artifacts/settings.calibrated.yaml"
    ),
    report: Annotated[Path, typer.Option(help="Text-free calibration evidence JSON")] = Path(
        "artifacts/routing_calibration_report.json"
    ),
    max_under_routing_rate: Annotated[
        float, typer.Option(help="kNN ceiling for large-labeled examples routed to small")
    ] = 0.05,
    max_small_risk: Annotated[
        float, typer.Option(help="Cascade: escalate scenarios whose large share exceeds this")
    ] = 0.2,
    min_scenario_examples: Annotated[
        int, typer.Option(help="Cascade: escalate scenarios with fewer development examples")
    ] = 3,
) -> None:
    """Calibrate kNN/Cascade on development data only; offline, no network."""
    from llm_routing_eval.cli.calibration import (
        apply_calibration,
        atomic_write,
        calibration_report,
        dump_settings,
        enforce_calibration_isolation,
        read_calibration_dataset,
    )
    from llm_routing_eval.cli.configuration import routing_policy_digest
    from llm_routing_eval.routing import HashingEmbedding
    from llm_routing_eval.routing.calibration import calibrate_cascade, calibrate_knn

    try:
        settings = read_settings(config)
        calibration = read_calibration_dataset(examples)
        _, cases = _load_demo_cases(dataset)
        # F4 must run before calibration computations or either output write,
        # including the infeasible-result path that writes a report.
        enforce_calibration_isolation(settings, calibration, cases)
        calibration_examples = calibration.calibration_examples()
        knn = asyncio.run(
            calibrate_knn(
                calibration_examples,
                # Same embedder and dimensions as build_offline_router uses for kNN.
                HashingEmbedding(dimensions=settings.routing.knn.embedding_dimensions),
                max_under_routing_rate=max_under_routing_rate,
            )
        )
        cascade = calibrate_cascade(
            calibration_examples,
            max_small_risk=max_small_risk,
            min_scenario_examples=min_scenario_examples,
            known_scenarios=settings.routing.cascade.escalate_scenarios,
        )
        evidence = calibration_report(calibration, knn, cascade)
        evidence["base_policy_digests"] = {
            strategy.value: routing_policy_digest(settings, strategy)
            for strategy in (StrategyId.KNN, StrategyId.CASCADE)
        }
        if knn.selected is None:
            atomic_write(report, json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
            typer.echo("KNN_CALIBRATION_INFEASIBLE: no grid point meets the ceiling", err=True)
            typer.echo(f"REPORT: {report}")
            raise typer.Exit(code=3)
        calibrated = apply_calibration(settings, calibration, knn, cascade)
        # Same guards as `run`, before anything is written: F4 isolation against
        # the evaluation dataset, and both calibrated routers must build.
        enforce_development_isolation(calibrated, cases)
        for strategy in (StrategyId.KNN, StrategyId.CASCADE):
            asyncio.run(build_offline_router(calibrated, strategy))
        evidence["calibrated_policy_digests"] = {
            strategy.value: routing_policy_digest(calibrated, strategy)
            for strategy in (StrategyId.KNN, StrategyId.CASCADE)
        }
        atomic_write(report, json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
        atomic_write(output_config, dump_settings(calibrated))
        selected = knn.selected
        typer.echo("MODE: DEVELOPMENT_ONLY_CALIBRATION (NOT a held-out quality result)")
        typer.echo(
            f"KNN: k={selected.k} minimum_similarity={selected.minimum_similarity:.2f} "
            f"accuracy={selected.accuracy:.3f} under_routing={selected.under_routing_rate:.3f}"
        )
        typer.echo("CASCADE_ESCALATE: " + (",".join(cascade.escalate_scenarios) or "<none>"))
        typer.echo(f"CONFIG: {output_config}")
        typer.echo(f"REPORT: {report}")
    except BenchmarkInputError as exc:
        typer.echo(f"CALIBRATION_FAILED: {exc}", err=True)
        raise typer.Exit(code=2) from None
    except (ValueError, ValidationError, OSError):
        typer.echo("CALIBRATION_FAILED: CALIBRATION_INPUT_INVALID", err=True)
        raise typer.Exit(code=2) from None


@app.command("dataset-check")
def dataset_check(
    development: Annotated[
        Path, typer.Option(help="Development (routing calibration) split JSON")
    ] = Path("data/development/turkish_banking_dev_v0.1.json"),
    golden: Annotated[Path, typer.Option(help="Held-out golden split JSON")] = Path(
        "data/golden/turkish_banking_golden_v0.1.json"
    ),
    rubric_calibration: Annotated[
        Path, typer.Option(help="Graded rubric calibration examples JSON")
    ] = Path("data/development/turkish_banking_rubric_calibration_v0.1.json"),
    export_cases: Annotated[
        Path | None,
        typer.Option(help="Also write the router-safe held-out cases (no references)"),
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print machine-readable JSON")
    ] = False,
) -> None:
    """Validate the banking datasets offline: schema, leakage, rubric reproducibility.

    Exit code 0 means OK, 2 means a leakage finding or a non-reproduced grade,
    3 means a file is missing or invalid.
    """
    from llm_routing_eval.cli.calibration import atomic_write
    from llm_routing_eval.cli.dataset_check import (
        check_datasets,
        format_report,
        router_safe_cases_json,
    )
    from llm_routing_eval.domains.turkish_banking import DatasetError, load_golden

    try:
        report = check_datasets(development, golden, rubric_calibration)
        if export_cases is not None and report.ok:
            atomic_write(export_cases, router_safe_cases_json(load_golden(golden)))
    except (DatasetError, BenchmarkInputError, OSError) as exc:
        code = str(exc) if isinstance(exc, DatasetError | BenchmarkInputError) else "WRITE_FAILED"
        typer.echo(f"DATASET_CHECK_INVALID: {code}", err=True)
        raise typer.Exit(code=3) from None
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        for line in format_report(report):
            typer.echo(line)
        if export_cases is not None and report.ok:
            typer.echo(f"CASES_EXPORTED: {export_cases}")
    if not report.ok:
        raise typer.Exit(code=2)


if __name__ == "__main__":
    app()
