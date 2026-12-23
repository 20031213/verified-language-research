"""P0-H: 16-task five-arm dress rehearsal (section 7.4).

The rehearsal is a *executability and scenario* run, never effect evidence:

* 16 independent tasks x 5 arms x 3 repeats = 240 units;
* every unit goes through the frozen runner, state machine and result store;
* the LLM and Lean sides are the deterministic fakes from ``r5_fakes``;
* units are written with ``split == "dress_rehearsal"`` so the confirmatory
  analysis rejects them outright (``r5_analysis.EXCLUDED_SPLITS``).

The only numbers the rehearsal hands to the power simulation are the task-level
score distribution and the task-level paired difference spread; the public
report never turns them into a p-value or an effect claim.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Mapping, Sequence

from .arm_contract import BLINDED_ARM_CODES, FIVE_ARM_NAMES, get_arm_spec
from .r5_analysis import UnitResult, success_metrics, task_scores
from .r5_fakes import FakeLeanVerifier, ScriptedLLM
from .r5_runner import execute_unit
from .result_store import ResultStore

__all__ = [
    "ARM_SCORE_OFFSET",
    "DR_REPEATS",
    "DR_RUN_ID",
    "DR_SEED",
    "DR_TASK_COUNT",
    "DressRehearsalError",
    "build_plan",
    "run_dress_rehearsal",
    "summarize",
    "to_unit_results",
]

DR_TASK_COUNT = 16
DR_REPEATS = 3
DR_SEED = 20261210
DR_RUN_ID = "P0H-DRESS-REHEARSAL"
EXPERIMENT_ID = "MECH-V1.5-R5"
DATASET_TAG = "dress_rehearsal:16"

# Deliberately labelled as fake-endpoint scenario offsets, not measured effects.
ARM_SCORE_OFFSET: dict[str, float] = {
    "C1_RAW_ERROR": 0.00,
    "C2_DIAG_ROUTED": 0.10,
    "C2C_DIAG_FORCED_C": 0.08,
    "C2V_DIAG_PLACEBO": 0.02,
    "C2R_DIAG_SAME_ITEM_RANDOM": 0.03,
}

_MAX_ATTEMPTS = 3


class DressRehearsalError(RuntimeError):
    """The rehearsal plan or its outcome violates the frozen shape."""


def _task_source(index: int) -> tuple[str, str, str]:
    stem = f"dr{index:02d}"
    frozen = f"theorem {stem} (x : ℕ) : x = x := by sorry"
    candidate = f"import Mathlib\ntheorem {stem} (x : ℕ) : x = x := by rfl\n"
    informal = f"for every natural number x, x equals x (dress rehearsal item {index})"
    return stem, frozen, candidate


def build_plan(seed: int = DR_SEED) -> dict[str, Any]:
    """Deterministic 16 x 5 x 3 plan with a fixed lattice-valued outcome ladder.

    The plan is a pure function of ``seed``: the same seed always yields the
    same task list, the same per-unit success ladder and the same scripted
    fake responses.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise DressRehearsalError("seed must be an integer")
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for index in range(1, DR_TASK_COUNT + 1):
        stem, frozen, candidate = _task_source(index)
        tasks.append(
            {
                "task_id": f"DR-{index:02d}",
                "stem": stem,
                "informal_statement": f"for every natural number x, x equals x (item {index})",
                "formal_statement": frozen,
                "candidate_source": candidate,
                # Fake-endpoint base rate: skewed low but spanning [0.05, 0.95]
                # so the task scores cover the whole 0 / 1/3 / 2/3 / 1 lattice.
                # Never a real estimate.
                "base_rate": round(0.05 + 0.90 * rng.random() ** 1.5, 6),
            }
        )

    units: list[dict[str, Any]] = []
    for task in tasks:
        for arm in FIVE_ARM_NAMES:
            probability = max(
                0.0, min(1.0, task["base_rate"] + ARM_SCORE_OFFSET[arm])
            )
            # Deterministic lattice realisation: the task score is the design
            # rate snapped to thirds, and the three repeats realise it exactly.
            # This keeps the fixture free of Monte-Carlo noise; the scenario
            # spread then comes from task heterogeneity, and the conservative
            # grid widens it on purpose.
            successes = int(math.floor(probability * 3 + 0.5))
            for repeat in range(DR_REPEATS):
                units.append(
                    {
                        "task_id": task["task_id"],
                        "arm_spec_id": arm,
                        "repeat": repeat,
                        "probability": round(probability, 6),
                        "planned_score": successes / 3,
                        "succeeded": repeat < successes,
                    }
                )
    return {"seed": seed, "tasks": tasks, "units": units}


def _blinded_codes() -> dict[str, str]:
    return {
        arm: BLINDED_ARM_CODES[index % len(BLINDED_ARM_CODES)]
        for index, arm in enumerate(FIVE_ARM_NAMES)
    }


def run_dress_rehearsal(
    out_dir: str | Path,
    *,
    seed: int = DR_SEED,
    db_name: str = "dress-rehearsal.db",
) -> dict[str, Any]:
    """Execute the 240 fake units and return the persisted artifact body."""

    plan = build_plan(seed)
    codes = _blinded_codes()
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    task_by_id = {task["task_id"]: task for task in plan["tasks"]}

    executions: list[dict[str, Any]] = []
    with ResultStore(target / db_name) as store:
        store.create_run(
            DR_RUN_ID,
            config={
                "experiment_id": EXPERIMENT_ID,
                "phase": "dress_rehearsal",
                "seed": seed,
                "endpoint": "fake",
                "arms": list(FIVE_ARM_NAMES),
                "repeats": DR_REPEATS,
                "tasks": DR_TASK_COUNT,
            },
            dataset_sha256=DATASET_TAG,
        )
        for unit in plan["units"]:
            store.register_unit(
                DR_RUN_ID,
                task_id=unit["task_id"],
                arm_spec_id=unit["arm_spec_id"],
                blinded_arm_code=codes[unit["arm_spec_id"]],
                repeat=unit["repeat"],
                payload={
                    "informal_statement": task_by_id[unit["task_id"]][
                        "informal_statement"
                    ]
                },
            )

        for unit in plan["units"]:
            task = task_by_id[unit["task_id"]]
            problem = {
                "name": task["stem"],
                "informal_statement": task["informal_statement"],
                "formal_statement": task["formal_statement"],
            }
            if unit["succeeded"]:
                provider = ScriptedLLM([task["candidate_source"]])
                verifier = FakeLeanVerifier([True] * _MAX_ATTEMPTS)
            else:
                provider = ScriptedLLM([task["candidate_source"]] * _MAX_ATTEMPTS)
                verifier = FakeLeanVerifier([False] * (_MAX_ATTEMPTS * 2))
            outcome = execute_unit(
                store,
                run_id=DR_RUN_ID,
                task_id=unit["task_id"],
                arm_spec_id=unit["arm_spec_id"],
                repeat=unit["repeat"],
                problem=problem,
                provider=provider,
                verifier=verifier,
                worker_id="dr-worker",
                max_attempts=_MAX_ATTEMPTS,
                seed=seed + unit["repeat"],
                experiment_id=EXPERIMENT_ID,
            )
            if outcome.status in {"not_queued", "budget_stopped"}:
                raise DressRehearsalError(
                    f"unit not executed: {unit['task_id']}/{unit['arm_spec_id']}"
                    f"/{unit['repeat']} -> {outcome.status}"
                )
            executions.append(
                {
                    "task_id": unit["task_id"],
                    "arm_spec_id": unit["arm_spec_id"],
                    "repeat": unit["repeat"],
                    "planned_success": unit["succeeded"],
                    "status": outcome.status,
                    "first_pass_success": outcome.first_pass_success,
                    "pass_at_3": outcome.pass_at_3,
                    "terminal_success": outcome.terminal_success,
                }
            )

        rows = store.list_units(DR_RUN_ID)
        integrity = store.integrity_check()

    units = list(rows)
    artifact = summarize(units, seed=seed, integrity=integrity, plan=plan)
    artifact["unit_rows"] = [
        {
            "task_id": row["task_id"],
            "arm_spec_id": row["arm_spec_id"],
            "repeat": row["repeat"],
            "status": row["status"],
            "first_pass_success": bool(row["first_pass_success"]),
            "pass_at_3": bool(row["pass_at_3"]),
            "terminal_success": bool(row["terminal_success"]),
            "attempt_count": row["attempt_count"],
        }
        for row in units
    ]
    artifact["executions"] = executions
    return artifact


def to_unit_results(units: Sequence[Mapping[str, Any]]) -> list[UnitResult]:
    """Convert stored unit rows into analysis rows tagged as dress rehearsal."""

    results: list[UnitResult] = []
    for row in units:
        results.append(
            UnitResult(
                task_id=str(row["task_id"]),
                arm_spec_id=str(row["arm_spec_id"]),
                repeat=int(row["repeat"]),
                stratum="repair_opportunity",
                first_pass_success=bool(row["first_pass_success"]),
                pass_at_3=bool(row["pass_at_3"]),
                terminal_success=bool(row["terminal_success"]),
                split="dress_rehearsal",
                attempts=max(1, int(row.get("attempt_count", 1) or 1)),
                source="p0h_dress_rehearsal",
            )
        )
    return results


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pearson correlation; 0.0 when either side has no spread."""

    n = len(xs)
    if n != len(ys) or n < 2:
        return 0.0
    mx = mean(xs)
    my = mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / (sxx**0.5 * syy**0.5)


def _activation(units: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Structured-diagnosis activation, measured from persisted attempt logs."""

    per_arm: dict[str, dict[str, int]] = {}
    for row in units:
        arm = str(row["arm_spec_id"])
        bucket = per_arm.setdefault(arm, {"eligible": 0, "activated": 0})
        record = row.get("final_record") or {}
        attempts = record.get("attempts") or []
        for index, attempt in enumerate(attempts[:-1]):
            diagnosis = attempt.get("diagnosis") or {}
            block = diagnosis.get("block")
            bucket["eligible"] += 1
            if isinstance(block, str) and block.strip() and attempts[index + 1]:
                bucket["activated"] += 1
    summary: dict[str, Any] = {}
    for arm, bucket in per_arm.items():
        eligible = bucket["eligible"]
        structured = get_arm_spec(arm).has_structured_diagnosis
        summary[arm] = {
            "eligible_repair_attempts": eligible,
            "activated": bucket["activated"],
            "activation_rate": (bucket["activated"] / eligible) if eligible else None,
            "has_structured_diagnosis": structured,
            "note": (
                "structured block emitted and consumed by the next attempt"
                if structured
                else "by design: C1 carries the raw error only, never a block"
            ),
        }
    return summary


def summarize(
    units: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    integrity: str,
    plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Arm-level rates, task-level scores and scenario differences (no p-values)."""

    results = to_unit_results(units)
    if len(results) != DR_TASK_COUNT * len(FIVE_ARM_NAMES) * DR_REPEATS:
        raise DressRehearsalError(f"unexpected unit count: {len(results)}")

    scores: dict[str, dict[str, float]] = {}
    for arm in FIVE_ARM_NAMES:
        scores[arm] = task_scores(
            results, arm, stratum="repair_opportunity", field_name="terminal_success"
        )

    baseline = scores["C1_RAW_ERROR"]
    differences: dict[str, Any] = {}
    for arm in FIVE_ARM_NAMES:
        if arm == "C1_RAW_ERROR":
            continue
        diffs = [scores[arm][task] - baseline[task] for task in sorted(baseline)]
        differences[f"{arm}_minus_C1_RAW_ERROR"] = {
            "n_tasks": len(diffs),
            "mean_diff": round(mean(diffs), 6),
            "sd_diff": round(pstdev(diffs), 6) if len(diffs) > 1 else 0.0,
            "task_diffs": {
                task: round(scores[arm][task] - baseline[task], 6)
                for task in sorted(baseline)
            },
            "note": "scenario estimate for the power grid; not effect evidence",
        }

    lattice = sorted({score for arm in scores.values() for score in arm.values()})
    correlations: dict[str, float] = {}
    for arm in FIVE_ARM_NAMES:
        if arm == "C1_RAW_ERROR":
            continue
        correlations[f"{arm}_vs_C1_RAW_ERROR"] = round(
            _pearson(
                [baseline[task] for task in sorted(baseline)],
                [scores[arm][task] for task in sorted(baseline)],
            ),
            6,
        )
    return {
        "experiment_id": EXPERIMENT_ID,
        "oi": "OI-M2-009",
        "phase": "dress_rehearsal",
        "seed": seed,
        "tasks": DR_TASK_COUNT,
        "arms": len(FIVE_ARM_NAMES),
        "repeats": DR_REPEATS,
        "units": len(results),
        "split": "dress_rehearsal",
        "excluded_from_confirmatory": True,
        "endpoint": "fake",
        "dataset_tag": DATASET_TAG,
        "integrity_check": integrity,
        "task_scores": {arm: {t: round(v, 6) for t, v in s.items()} for arm, s in scores.items()},
        "observed_score_lattice": lattice,
        "arm_metrics": success_metrics(results, stratum="repair_opportunity"),
        "paired_differences": differences,
        "cross_arm_correlation": correlations,
        "activation": _activation(units),
        "plan_sha256_input": {
            "seed": seed,
            "units": len(plan["units"]) if plan else None,
        },
    }


def dumps(artifact: Mapping[str, Any]) -> str:
    return json.dumps(artifact, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
