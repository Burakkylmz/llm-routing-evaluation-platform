"""`run --live`: every gate fails closed before an HTTP client exists.

Offline only. Sockets are refused; the happy path runs against an HTTPX
MockTransport with a test-only authorizer injected by monkeypatch.
"""

from __future__ import annotations

import json
import socket
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from llm_routing_eval.adapters.providers.httpx_transport import managed_httpx_client
from llm_routing_eval.cli import live
from llm_routing_eval.cli.app import app
from llm_routing_eval.cli.groq_preflight import EXTERNAL_BLOCKERS

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "settings.yaml"
PROVIDERS = ROOT / "config" / "providers.yaml"
DATASET = ROOT / "examples" / "offline_demo_cases.json"
SECRET = "SYNTHETIC_LIVE_SECRET_DO_NOT_PRINT"
REPLY = "SYNTHETIC_MOCK_GROQ_REPLY"
runner = CliRunner()


class AllowAllForTests:
    """Test-only authorizer. Never compose it outside offline tests."""

    def authorize(self, request: object) -> bool:
        return True


class DenyAllForTests:
    def authorize(self, request: object) -> bool:
        return False


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("live path tests must never open a network connection")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    # CI exports BENCHMARK_MODE=offline; tests set the mode through their own files.
    monkeypatch.delenv("BENCHMARK_MODE", raising=False)


def _configs(
    tmp_path: Path, *, groq_enabled: bool = True, aligned: bool = True
) -> tuple[Path, Path]:
    providers = yaml.safe_load(PROVIDERS.read_text(encoding="utf-8"))
    providers["providers"]["groq"]["enabled"] = groq_enabled
    models = providers["providers"]["groq"]["candidate_models"]
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings["execution"].update(mode="live", live_enabled=True)
    settings["routing"]["models"] = (
        {"small": models["small"], "large": models["large"]}
        if aligned
        else {"small": "offline-small", "large": "offline-large"}
    )
    settings_path = tmp_path / "settings.yaml"
    providers_path = tmp_path / "providers.yaml"
    settings_path.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
    providers_path.write_text(yaml.safe_dump(providers), encoding="utf-8")
    return settings_path, providers_path


def _invoke(settings: Path, providers: Path, output: Path, *extra: str) -> Any:
    return runner.invoke(
        app,
        [
            "run",
            "--live",
            "--config",
            str(settings),
            "--providers",
            str(providers),
            "--dataset",
            str(DATASET),
            "--output",
            str(output),
            *extra,
        ],
    )


def _no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(**_: object) -> None:
        raise AssertionError("no HTTP client may exist before every gate passed")

    monkeypatch.setattr(live, "managed_httpx_client", forbidden)


def _mock_groq(
    monkeypatch: pytest.MonkeyPatch,
    seen: list[dict[str, Any]],
    authorizer: object,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"auth": request.headers.get("Authorization"), "model": body["model"]})
        return httpx.Response(
            200,
            json={
                "id": f"req-{len(seen)}",
                "model": body["model"],
                "choices": [{"message": {"content": REPLY}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
        )

    def factory(**kwargs: Any) -> AbstractAsyncContextManager[httpx.AsyncClient]:
        return managed_httpx_client(mock_transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(live, "managed_httpx_client", factory)
    monkeypatch.setattr(live, "reviewed_outbound_authorization", lambda: authorizer)


# ------------------------------------------------------------------ gates


def test_offline_or_ci_mode_blocks_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_client(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    settings, providers = _configs(tmp_path)
    monkeypatch.setenv("BENCHMARK_MODE", "offline")  # what CI exports
    result = _invoke(settings, providers, tmp_path / "out.jsonl")
    assert result.exit_code == 2
    assert "LIVE_MODE_NOT_ENABLED" in result.output


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"groq_enabled": False}, "LIVE_PROVIDER_DISABLED"),
        ({"aligned": False}, "LIVE_MODEL_CONFIGURATION_MISMATCH"),
    ],
)
def test_provider_manifest_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, bool], code: str
) -> None:
    _no_client(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    settings, providers = _configs(tmp_path, **kwargs)
    result = _invoke(settings, providers, tmp_path / "out.jsonl")
    assert result.exit_code == 2
    assert code in result.output


def test_missing_credential_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_client(monkeypatch)
    settings, providers = _configs(tmp_path)
    result = _invoke(settings, providers, tmp_path / "out.jsonl")
    assert result.exit_code == 2
    assert "LIVE_CREDENTIAL_NOT_CONFIGURED" in result.output


def test_repository_default_has_no_authorizer_so_live_stays_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every local gate open + key present: still blocked until Member 04 composes one."""
    _no_client(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    settings, providers = _configs(tmp_path)
    output = tmp_path / "out.jsonl"
    result = _invoke(settings, providers, output)
    assert result.exit_code == 2
    assert "LIVE_OUTBOUND_AUTHORIZATION_NOT_APPROVED" in result.output
    assert SECRET not in result.output
    assert not output.exists()
    assert live.reviewed_outbound_authorization() is None


def test_preflight_no_longer_lists_live_cli_path_as_blocker() -> None:
    assert "LIVE_CLI_PATH_NOT_IMPLEMENTED" not in dict(EXTERNAL_BLOCKERS)


# ------------------------------------------------------------- mocked runs


@pytest.mark.parametrize("strategy", ["always_large", "rule_based", "knn", "cascade"])
def test_live_path_runs_all_strategies_against_mock_groq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strategy: str
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    seen: list[dict[str, Any]] = []
    _mock_groq(monkeypatch, seen, AllowAllForTests())
    settings, providers = _configs(tmp_path)
    output = tmp_path / "live.jsonl"
    result = _invoke(settings, providers, output, "--strategy", strategy)
    assert result.exit_code == 0, result.output
    assert "MODE: LIVE_GROQ" in result.output
    assert "SUCCESS: 2" in result.output

    assert seen and all(item["auth"] == f"Bearer {SECRET}" for item in seen)
    if strategy == "always_large":
        assert {item["model"] for item in seen} == {"openai/gpt-oss-120b"}

    text = output.read_text(encoding="utf-8")
    for leaked in (SECRET, REPLY, "Banka kartı", "Banka hesabı"):
        assert leaked not in text
    records = [json.loads(line) for line in text.splitlines()]
    attempts = [
        step
        for record in records
        if record["record_type"] == "trace"
        for step in record["payload"]["steps"]
        if step["kind"] == "PROVIDER_ATTEMPT"
    ]
    assert len(attempts) == len(seen)
    assert {step["provider"] for step in attempts} == {"groq"}
    assert {step["metric_origin"] for step in attempts} == {"OBSERVED"}
    evaluations = [r["payload"] for r in records if r["record_type"] == "evaluation"]
    assert {e["status"] for e in evaluations} == {"NOT_EVALUATED"}
    assert {e["evaluation_method"] for e in evaluations} == {"live_evaluation_pending"}
    report = next(r["payload"] for r in records if r["record_type"] == "report")
    assert report["strategy_metrics"][strategy]["cost_amount"] is None


def test_authorizer_denial_sends_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    seen: list[dict[str, Any]] = []
    _mock_groq(monkeypatch, seen, DenyAllForTests())
    settings, providers = _configs(tmp_path)
    output = tmp_path / "live.jsonl"
    result = _invoke(settings, providers, output)
    assert result.exit_code == 0, result.output
    assert "SUCCESS: 0" in result.output
    assert seen == []
    assert "GROQ_OUTBOUND_NOT_AUTHORIZED" in output.read_text(encoding="utf-8")


def test_non_allowlisted_prompt_never_reaches_groq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    seen: list[dict[str, Any]] = []
    _mock_groq(monkeypatch, seen, AllowAllForTests())
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    data["cases"][0]["input_text"] = "Sentetik ama allowlist dışı bir soru"
    dataset = tmp_path / "cases.json"
    dataset.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    settings, providers = _configs(tmp_path)
    result = runner.invoke(
        app,
        [
            "run",
            "--live",
            "--config",
            str(settings),
            "--providers",
            str(providers),
            "--dataset",
            str(dataset),
            "--output",
            str(tmp_path / "live.jsonl"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "BLOCKED: 1" in result.output
    assert len(seen) == 1
