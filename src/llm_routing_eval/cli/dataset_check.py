"""Offline validation of the Member 03 banking datasets (composition only).

Loads the development, held-out golden and rubric-calibration files, checks
cross-split leakage, re-grades the rubric calibration examples and summarises
coverage and review status. Output contains identifiers and counts, never text.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from llm_routing_eval.domains.turkish_banking import (
    DRAFT_QUALITY_GATE,
    RUBRIC_VERSION,
    GoldenDataset,
    group_of,
    load_development,
    load_golden,
    load_rubric_calibration,
    reproduce_rubric_calibration,
    split_leakage,
)

DEFAULT_DEVELOPMENT = Path("data/development/turkish_banking_dev_v0.1.json")
DEFAULT_GOLDEN = Path("data/golden/turkish_banking_golden_v0.1.json")
DEFAULT_RUBRIC_CALIBRATION = Path("data/development/turkish_banking_rubric_calibration_v0.1.json")


class DatasetCheckReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: bool
    rubric_version: str
    development_version: str
    development_examples: int
    development_fingerprint: str
    development_tiers: dict[str, int]
    golden_version: str
    golden_status: str
    golden_cases: int
    golden_fingerprint: str
    golden_groups: dict[str, int]
    golden_behaviors: dict[str, int]
    golden_severities: dict[str, int]
    golden_verification: dict[str, int]
    leakage: list[dict[str, str]]
    rubric_examples: int
    rubric_examples_reproduced: int
    rubric_mismatches: list[str]
    quality_gate: str
    quality_gate_validated: bool


def _counts(values: list[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def check_datasets(development: Path, golden: Path, rubric_calibration: Path) -> DatasetCheckReport:
    dev = load_development(development)
    gold = load_golden(golden)
    calibration = load_rubric_calibration(rubric_calibration)
    leaks = split_leakage(gold, dev, calibration)
    reproductions = asyncio.run(reproduce_rubric_calibration(calibration))
    mismatches = [r.response_id for r in reproductions if not r.reproduced]
    return DatasetCheckReport(
        ok=not leaks and not mismatches,
        rubric_version=RUBRIC_VERSION,
        development_version=dev.dataset_version,
        development_examples=len(dev.examples),
        development_fingerprint=dev.fingerprint(),
        development_tiers=_counts([e.tier for e in dev.examples]),
        golden_version=gold.dataset_version,
        golden_status=gold.status,
        golden_cases=len(gold.cases),
        golden_fingerprint=gold.fingerprint(),
        golden_groups=_counts([group_of(r.case.scenario_type).value for r in gold.cases]),
        golden_behaviors=_counts([r.expected_behavior.value for r in gold.cases]),
        golden_severities=_counts([r.severity.value for r in gold.cases]),
        golden_verification=_counts([r.reference.verification_status.value for r in gold.cases]),
        leakage=[
            {"development_id": f.development_id, "held_out_id": f.held_out_id, "kind": f.kind}
            for f in leaks
        ],
        rubric_examples=len(reproductions),
        rubric_examples_reproduced=len(reproductions) - len(mismatches),
        rubric_mismatches=mismatches,
        quality_gate=DRAFT_QUALITY_GATE.version,
        quality_gate_validated=DRAFT_QUALITY_GATE.validated,
    )


def router_safe_cases_json(golden: GoldenDataset) -> str:
    """Held-out cases only (no references, checks or reviews), in the ``--dataset`` format."""
    payload = {
        "dataset_version": golden.dataset_version,
        "cases": [case.model_dump(mode="json") for case in golden.benchmark_cases()],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def format_report(report: DatasetCheckReport) -> list[str]:
    def pairs(values: dict[str, int]) -> str:
        return ", ".join(f"{k}={v}" for k, v in values.items()) or "<none>"

    lines = [
        f"DATASET_CHECK: {'OK' if report.ok else 'FAILED'}",
        f"RUBRIC: {report.rubric_version}",
        f"DEVELOPMENT: {report.development_version} examples={report.development_examples} "
        f"tiers[{pairs(report.development_tiers)}]",
        f"  fingerprint={report.development_fingerprint}",
        f"GOLDEN: {report.golden_version} status={report.golden_status} "
        f"cases={report.golden_cases}",
        f"  fingerprint={report.golden_fingerprint}",
        f"  groups[{pairs(report.golden_groups)}]",
        f"  behaviors[{pairs(report.golden_behaviors)}]",
        f"  severities[{pairs(report.golden_severities)}]",
        f"  verification[{pairs(report.golden_verification)}]",
        "LEAKAGE: "
        + (
            "NONE"
            if not report.leakage
            else "; ".join(
                f"{f['kind']}:{f['development_id']}->{f['held_out_id']}" for f in report.leakage
            )
        ),
        f"RUBRIC_CALIBRATION: {report.rubric_examples_reproduced}/{report.rubric_examples} "
        "example grades reproduced"
        + (
            f" (mismatch: {', '.join(report.rubric_mismatches)})"
            if report.rubric_mismatches
            else ""
        ),
        f"QUALITY_GATE: {report.quality_gate} "
        + ("(validated)" if report.quality_gate_validated else "(UNVALIDATED: descriptive only)"),
    ]
    if "EXPERT_VERIFIED" not in report.golden_verification:
        lines.append("NOTE: no case is expert-verified; results are not banking-grade evidence.")
    return lines
