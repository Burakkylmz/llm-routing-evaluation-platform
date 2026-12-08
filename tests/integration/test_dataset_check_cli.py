"""Member 03: ``dataset-check`` CLI (offline, text-free output)."""

import json
from pathlib import Path

from typer.testing import CliRunner

from llm_routing_eval.cli.app import app

ROOT = Path(__file__).resolve().parents[2]
DEVELOPMENT = ROOT / "data/development/turkish_banking_dev_v0.1.json"
GOLDEN = ROOT / "data/golden/turkish_banking_golden_v0.1.json"
RUBRIC = ROOT / "data/development/turkish_banking_rubric_calibration_v0.1.json"
runner = CliRunner()


def invoke(*extra: str, development: Path = DEVELOPMENT) -> object:
    return runner.invoke(
        app,
        [
            "dataset-check",
            "--development",
            str(development),
            "--golden",
            str(GOLDEN),
            "--rubric-calibration",
            str(RUBRIC),
            *extra,
        ],
    )


def test_committed_datasets_pass() -> None:
    result = invoke()
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    output = result.output  # type: ignore[attr-defined]
    assert "DATASET_CHECK: OK" in output
    assert "LEAKAGE: NONE" in output
    assert "RUBRIC_CALIBRATION: 12/12" in output
    assert "UNVALIDATED" in output and "not banking-grade evidence" in output
    golden_text = GOLDEN.read_text(encoding="utf-8")
    assert "Kredi" not in output and "ihtiyaç kredisi" in golden_text  # no case text echoed


def test_json_report() -> None:
    result = invoke("--json")
    report = json.loads(result.output)  # type: ignore[attr-defined]
    assert report["ok"] is True
    assert report["golden_verification"] == {"UNREVIEWED": 16}
    assert set(report["golden_groups"]) == {
        "loans_interest",
        "credit_cards",
        "account_transactions",
        "banking_fees",
    }


def test_export_contains_only_router_safe_case_fields(tmp_path: Path) -> None:
    target = tmp_path / "cases.json"
    result = invoke("--export-cases", str(target))
    assert result.exit_code == 0  # type: ignore[attr-defined]
    exported = json.loads(target.read_text(encoding="utf-8"))
    assert len(exported["cases"]) == 16
    text = target.read_text(encoding="utf-8")
    for forbidden in ("expected_facts", "checks", "reviews", "severity", "verification_status"):
        assert forbidden not in text
    # The export is the format `run` and `calibrate-routing --dataset` accept.
    assert {"case_id", "input_text", "scenario_type", "metadata"} <= set(exported["cases"][0])


def test_leaking_development_set_exits_2_without_exporting(tmp_path: Path) -> None:
    payload = json.loads(DEVELOPMENT.read_text(encoding="utf-8"))
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    payload["examples"][0]["input_text"] = golden["cases"][0]["case"]["input_text"]
    leaking = tmp_path / "dev.json"
    leaking.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    target = tmp_path / "cases.json"
    result = invoke("--export-cases", str(target), development=leaking)
    assert result.exit_code == 2  # type: ignore[attr-defined]
    assert "EXACT_TEXT:dev-loan-01->gold-loan-001" in result.output  # type: ignore[attr-defined]
    assert not target.exists()


def test_invalid_file_exits_3(tmp_path: Path) -> None:
    broken = tmp_path / "dev.json"
    broken.write_text("{}", encoding="utf-8")
    result = invoke(development=broken)
    assert result.exit_code == 3  # type: ignore[attr-defined]
    assert "DEVELOPMENT_DATASET_INVALID" in result.output  # type: ignore[attr-defined]
