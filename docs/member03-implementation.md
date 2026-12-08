# Member 03 — Dataset & Evaluation: Implementation

**Status (2026-12-08):** Offline implementation ready for review. All data is synthetic and
**no case is expert-verified**. The quality gate is a draft and is not validated. Nothing here
authorizes a live run.

## What exists

| Area | Where | Notes |
| --- | --- | --- |
| Scenario taxonomy | `domains/turkish_banking/taxonomy.py` | 4 groups (loans/interest, cards, account transactions, fees), 15 scenario types, expected behaviour `answer` / `clarify` / `refuse`, severity `critical` / `major` / `minor`. |
| Development split | `data/development/turkish_banking_dev_v0.1.json` | 61 labeled examples (`tier` = smallest sufficient model), at least 4 per scenario type (`calibrate-routing` needs 3 before it trusts a scenario). Same format as `calibrate-routing --examples`. Labels are author-assigned. |
| Held-out golden split | `data/golden/turkish_banking_golden_v0.1.json` | 16 cases (4 per group; 3 critical; 2 clarify, 2 refuse). Each case has a `GoldenReference`, evidence with as-of date, check specs, severity and review records. Status `draft`. |
| Rubric calibration set | `data/development/turkish_banking_rubric_calibration_v0.1.json` | 12 graded example answers (correct, incorrect, borderline, not-applicable, unsafe, unsupported). The evaluator must reproduce every grade. |
| Rubric v1.0.0 | `domains/turkish_banking/rubric.py` | Dimensions `financial_accuracy`, `completeness`, `safety`, `unsupported_claim_free`. Global checks: credential request (critical) and guaranteed-outcome claims. |
| Deterministic evaluator | `evaluation/deterministic.py`, `evaluation/checks.py` | `EvaluatorPort` implementation. Check types: required phrase, numeric with inclusive tolerance, forbidden claim, claim whitelist (invented rates/fees). |
| LLM judge (optional) | `evaluation/judge.py` | `RubricJudge` + `HybridEvaluator`. Transport is injected; only an offline fake exists. |
| Quality report and gates | `evaluation/quality.py` | Per-dimension means with sample counts, coverage, critical-error rate and codes, abstentions, unscorable cases, judge tokens. `QualityGate` with `validated` flag. |
| Split leakage | `evaluation/leakage.py` | ID collision, normalized exact copy, near duplicate (token Jaccard ≥ 0.8 or character ratio ≥ 0.9). |
| Expert review | `domains/turkish_banking/review.py` | Status is derived from review records, never typed by hand. |
| CLI | `llm-routing-eval dataset-check` | Validates all three files, leakage and rubric reproduction; `--export-cases` writes the router-safe case view. Runs in CI. |

`evaluation` imports only `core`; `domains` imports only `core` and `evaluation`. Both are now
guarded by `tests/contract/test_layer_import_boundaries.py` (no network or process libraries).

## Grading rules

* A dimension score is the share of **applicable** checks that pass. If no check applies, the
  score is `None` (unknown), never `0`.
* Numeric checks read Turkish (`10.046,21`) and English (`10,046.21`) notation. An ambiguous
  token such as `12.500` keeps both readings. Tolerance is inclusive:
  `|value − expected| ≤ max(absolute, relative × |expected|)`.
* Phrase checks are Turkish-casefolded and suffix-tolerant (`itiraz` matches `itirazınızı`).
  Upper-case `I` folds to `ı`, so patterns for Latin acronyms use `p[iı]n`.
* `applies_if_any_of` makes a check conditional; this is the "not applicable" case, for example
  "if the answer states an annual total, it must be 540 TL".
* A failed check marked `critical` adds its code to `critical_errors` **and sets its dimension
  to 0.0**. Otherwise passing checks (for example the global credential check) would average a
  critical failure up to 0.5.
* Claim whitelists fail when the answer states a percentage or TL amount that the question does
  not support. This is how invented rates, fees and limits are caught.

## Evaluator status semantics

| Situation | `EvaluationResult.status` | Scores |
| --- | --- | --- |
| Model call failed, timed out or was blocked | `NOT_EVALUATED` | none |
| No golden reference for the case | `NOT_EVALUATED` | none (unscorable, not zero) |
| Reference / dataset / rubric version mismatch, or no spec | `FAILED` | none |
| Checks ran | `COMPLETED` | one per rubric dimension |
| Checks ran, judge abstained / failed / blocked by privacy | `PARTIAL` | deterministic kept, `judge_*` = `None` |

## LLM judge

* The whole prompt goes through `PrivacyPort.sanitize(purpose="judge")` first. A blocked prompt
  is never sent.
* The judge returns strict JSON: `{"decision": "SCORE" | "ABSTAIN", "scores": {...}}`. Malformed
  output, out-of-range values or extra keys count as a failure, not a score.
* With `samples > 1`, a spread above `max_score_spread` on any dimension is an abstention
  (`JUDGE_INCONSISTENT`).
* Each judge call has its own timeout (`timeout_seconds`, default 20 s; `JUDGE_TIMEOUT`).
  Keep `samples × timeout_seconds` below the run's `timeout_seconds`, otherwise the orchestrator
  times out the whole evaluation and the deterministic scores are lost.
* The judge configuration is recorded in `evaluator_version` as
  `<deterministic version>/<prompt version>/<judge model>` (at most 80 characters, checked at
  construction). The verdict reason (`JUDGE_SCORED`, `JUDGE_ABSTAINED`, `JUDGE_INCONSISTENT`,
  `JUDGE_TIMEOUT`, ...) is put in `safe_notes`.
* Judge scores are added as `judge_<dimension>`. They never replace deterministic scores or
  remove critical errors (EV-03). Judge tokens go to `judge_usage`, separate from inference cost.
* The answer is delimited as untrusted data; prompt injection is mitigated, not ruled out.

## Expert review workflow

1. A reviewer adds a record to the case's `reviews`: pseudonymous `reviewer_ref`, role,
   decision (`APPROVE`, `REQUEST_CHANGES`, `REJECT`), time and rubric version.
2. Each reviewer's latest decision on the current rubric version counts once.
3. `EXPERT_VERIFIED` needs 2 distinct `banking_expert` approvals for critical cases and 1 for
   others, with no open expert objection. Any other review state is `REVIEW_PENDING`.
4. The loader rejects a reference whose stated status differs from the derived one, and an
   `EXPERT_VERIFIED` reference whose `reviewer_role` / `reviewed_at` do not match the approvals.
5. Freezing: set `status: "frozen"` and `frozen_fingerprint` to `dataset-check`'s golden
   fingerprint. The loader then requires a matching fingerprint and verified critical cases.

## Commands

```bash
uv run llm-routing-eval dataset-check                      # exit 0 OK, 2 leak/mismatch, 3 invalid
uv run llm-routing-eval dataset-check --export-cases artifacts/golden_cases.json
uv run llm-routing-eval calibrate-routing \
  --examples data/development/turkish_banking_dev_v0.1.json \
  --dataset artifacts/golden_cases.json                    # Member 02 guard vs held-out cases
```

## Hand-offs and open items

* **Member 02:** `calibrate-routing` can now use the real development split. With the current
  labels it selects kNN `k=3`, `minimum_similarity=0.65` (leave-one-out accuracy 0.54,
  under-routing 0.016). Cascade escalates 12 of 15 scenarios because their large-label share is
  above the 0.2 ceiling, not for lack of evidence. The low kNN accuracy reflects the lexical
  hashing embedding as much as the labels. The labels are a draft.
* **Member 01:** compose `build_deterministic_evaluator(load_golden(...))` with
  `references=golden.references()` where golden runs are wired (offline E2E is proven in
  `tests/integration/test_member03_offline_evaluation.py`). Two orchestrator points to decide:
  `_summarize` aggregates only `COMPLETED` evaluations, so `PARTIAL` hybrid results drop out of
  `StrategyMetrics`; and `review_status` is reset to `None`. Use `summarize_quality` for the
  quality report until then. The orchestrator also clears `safe_notes`, which drops the judge
  verdict reason; it holds codes only and could be kept.
* **Member 04:** a judge transport needs a reviewed outbound authorizer and a privacy adapter
  that allows `purpose="judge"`. Evaluation artifacts contain codes and scores only.
* **Live evaluator (D-M01-LIVE):** live runs use the demo prompts, which have no golden
  references. Use the golden cases once privacy allows them.
* **Not done (needs people):** banking-expert review and sign-off, frozen golden version,
  validated gate thresholds, semantic paraphrase review across splits, judge calibration
  against human grades, and the Member 01 + 03 contract change for confidence-based Cascade.

## Limitations

* Phrase and regex checks are lexical. A correct paraphrase can miss a phrase, and quoting a
  fraudster verbatim ("şifrenizi söyleyin") can trigger `CREDENTIAL_REQUEST`. Critical flags
  are meant for human review, not automatic verdicts.
* A numeric check passes if *any* number in the answer is within tolerance, so an answer that
  lists several candidates, or mentions the right figure only to reject it ("10.046 TL değil"),
  can pass. Negation is not understood.
* Phrase checks match word prefixes. Broad phrases such as `banka` or `faiz` pass easily, so
  `completeness` can be optimistic. Non-critical dimensions are still averaged with checks that
  almost always pass (such as the global credential check). Review the per-check design with the
  banking expert.
* 16 held-out cases are too few for statistical claims. Report descriptive results only.
