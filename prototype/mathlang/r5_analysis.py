"""Task-level confirmatory analysis for MECH-V1.5-R5 (M2-4).

Implements the frozen primary analysis:

* one paired difference per task, averaged over the three repeats;
* task-level paired permutation as the primary test;
* task-level paired percentile bootstrap 95% CI;
* Holm gatekeeping across H1/H2;
* a separate +/-5pp TOST on the same task-level differences;
* repair-opportunity and ceiling strata are never pooled, and ceiling units
  never enter H1/H2, Holm or TOST.

Only the five R5 arms are accepted.  Legacy arm labels and pilot / phase-A
derived rows raise instead of being silently analysed.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from .arm_contract import FIVE_ARM_NAMES

# stats_analysis lives at the prototype root so the existing statistical
# layer keeps a single implementation; tests and runners start from that root.
from stats_analysis import holm_adjust

__all__ = [
    "UnitResult",
    "analyze_ceiling_control",
    "analyze_primary",
    "assert_confirmatory_units",
    "enforce_task_strata",
    "paired_permutation",
    "paired_bootstrap_ci",
    "repair_opportunity_tasks",
    "success_metrics",
    "task_scores",
    "tost_bootstrap",
]

_REPEATS_PER_TASK = 3
UNIT_STRATA = {"repair_opportunity", "ceiling"}
EXCLUDED_SPLITS = {
    "pilot",
    "phase_a",
    "phase_a_derived",
    "derived",
    "synthetic",
    "dress_rehearsal",
}


class ConfirmatoryDataError(ValueError):
    """Rows are not valid confirmatory R5 units."""


def _require_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ConfirmatoryDataError(f"{name} must be boolean")


@dataclass(frozen=True)
class UnitResult:
    task_id: str
    arm_spec_id: str
    repeat: int
    stratum: str
    first_pass_success: bool
    pass_at_3: bool
    terminal_success: bool
    ever_valid_across_repeats: bool | None = None
    terminal_missed_valid: bool | None = None
    split: str = "valid"
    attempts: int = 1
    source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ConfirmatoryDataError("unit requires a task_id")
        if self.arm_spec_id not in FIVE_ARM_NAMES:
            raise ConfirmatoryDataError(
                f"confirmatory analysis accepts only R5 arms: {self.arm_spec_id}"
            )
        if isinstance(self.repeat, bool) or not isinstance(self.repeat, int):
            raise ConfirmatoryDataError("repeat must be an integer")
        if self.stratum not in UNIT_STRATA:
            raise ConfirmatoryDataError(f"unknown stratum: {self.stratum}")
        _require_bool("first_pass_success", self.first_pass_success)
        _require_bool("pass_at_3", self.pass_at_3)
        _require_bool("terminal_success", self.terminal_success)
        if self.terminal_success and not self.pass_at_3:
            raise ConfirmatoryDataError("terminal_success implies pass_at_3")
        if self.ever_valid_across_repeats is None:
            object.__setattr__(self, "ever_valid_across_repeats", self.pass_at_3)
        else:
            _require_bool("ever_valid_across_repeats", self.ever_valid_across_repeats)
        if self.terminal_missed_valid is None:
            object.__setattr__(
                self, "terminal_missed_valid", self.pass_at_3 and not self.terminal_success
            )
        else:
            _require_bool("terminal_missed_valid", self.terminal_missed_valid)
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int) or self.attempts < 1:
            raise ConfirmatoryDataError("attempts must be an integer >= 1")

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "UnitResult":
        return cls(
            task_id=str(row.get("task_id", "")),
            arm_spec_id=str(row.get("arm_spec_id", "")),
            repeat=row.get("repeat", -1),
            stratum=str(row.get("stratum", "")),
            first_pass_success=row.get("first_pass_success"),
            pass_at_3=row.get("pass_at_3"),
            terminal_success=row.get("terminal_success"),
            ever_valid_across_repeats=row.get("ever_valid_across_repeats"),
            terminal_missed_valid=row.get("terminal_missed_valid"),
            split=str(row.get("split", "valid")),
            attempts=row.get("attempts", 1),
            source=str(row.get("source", "")),
        )


def assert_confirmatory_units(units: Sequence[UnitResult]) -> None:
    """Reject exclusions, duplicates and incomplete repeat sets."""

    if not units:
        raise ConfirmatoryDataError("no units supplied")
    seen: set[tuple[str, str, int]] = set()
    per_task_arm: dict[tuple[str, str], set[int]] = {}
    for unit in units:
        if unit.split in EXCLUDED_SPLITS:
            raise ConfirmatoryDataError(
                f"excluded split {unit.split!r} cannot enter confirmatory analysis"
            )
        key = (unit.task_id, unit.arm_spec_id)
        unit_key = (unit.task_id, unit.arm_spec_id, unit.repeat)
        if unit_key in seen:
            raise ConfirmatoryDataError(f"duplicate unit: {unit_key}")
        seen.add(unit_key)
        per_task_arm.setdefault(key, set()).add(unit.repeat)
    for key, repeats in per_task_arm.items():
        if len(repeats) != _REPEATS_PER_TASK:
            raise ConfirmatoryDataError(
                f"{key} must have exactly {_REPEATS_PER_TASK} repeats, got {sorted(repeats)}"
            )


def repair_opportunity_tasks(
    units: Sequence[UnitResult], *, baseline: str = "C1_RAW_ERROR"
) -> dict[str, str]:
    """Assign each task to the frozen repair-opportunity or ceiling stratum.

    A task is a ceiling-control task only when the baseline arm succeeds first
    pass in all three repeats; any baseline first-pass failure makes the task a
    repair-opportunity task.  The assignment never looks at the treatment arms.
    """

    if baseline not in FIVE_ARM_NAMES:
        raise ConfirmatoryDataError(f"unknown baseline arm: {baseline}")
    grouped: dict[str, list[UnitResult]] = {}
    for unit in units:
        if unit.arm_spec_id == baseline:
            grouped.setdefault(unit.task_id, []).append(unit)
    if not grouped:
        raise ConfirmatoryDataError(f"no baseline units for {baseline}")
    strata: dict[str, str] = {}
    for task_id, rows in grouped.items():
        if len(rows) != _REPEATS_PER_TASK:
            raise ConfirmatoryDataError(f"{task_id}/{baseline} has {len(rows)} repeats")
        ceiling = all(unit.first_pass_success for unit in rows)
        strata[task_id] = "ceiling" if ceiling else "repair_opportunity"
    return dict(sorted(strata.items()))


def enforce_task_strata(
    units: Sequence[UnitResult], *, baseline: str = "C1_RAW_ERROR"
) -> dict[str, str]:
    """Raise if a declared stratum disagrees with the baseline outcomes."""

    expected = repair_opportunity_tasks(units, baseline=baseline)
    for unit in units:
        declared = unit.stratum
        wanted = expected.get(unit.task_id)
        if wanted is not None and declared != wanted:
            raise ConfirmatoryDataError(
                f"task {unit.task_id} is declared {declared!r} but baseline "
                f"outcomes assign {wanted!r}"
            )
    return expected


def _filtered(
    units: Iterable[UnitResult], *, stratum: str | None = None, arm: str | None = None
) -> list[UnitResult]:
    selected = []
    for unit in units:
        if stratum is not None and unit.stratum != stratum:
            continue
        if arm is not None and unit.arm_spec_id != arm:
            continue
        selected.append(unit)
    return selected


def task_scores(
    units: Sequence[UnitResult],
    arm_spec_id: str,
    *,
    stratum: str = "repair_opportunity",
    field_name: str = "terminal_success",
) -> dict[str, float]:
    """One score per task: the mean of the three repeats."""

    if arm_spec_id not in FIVE_ARM_NAMES:
        raise ConfirmatoryDataError(f"unknown arm: {arm_spec_id}")
    grouped: dict[str, list[float]] = {}
    for unit in _filtered(units, stratum=stratum, arm=arm_spec_id):
        value = getattr(unit, field_name)
        if value is None:
            raise ConfirmatoryDataError(f"{field_name} is missing for {unit.task_id}")
        grouped.setdefault(unit.task_id, []).append(1.0 if value is True else 0.0)
    if not grouped:
        raise ConfirmatoryDataError("no units for arm/stratum")
    for task_id, values in grouped.items():
        if len(values) != _REPEATS_PER_TASK:
            raise ConfirmatoryDataError(
                f"{task_id}/{arm_spec_id} has {len(values)} repeats"
            )
    return {task_id: mean(values) for task_id, values in sorted(grouped.items())}


def _paired_diffs(
    left: Mapping[str, float], right: Mapping[str, float]
) -> dict[str, float]:
    if set(left) != set(right):
        raise ConfirmatoryDataError("paired arms must cover the same tasks")
    return {task_id: left[task_id] - right[task_id] for task_id in sorted(left)}


def paired_permutation(
    diffs: Sequence[float],
    *,
    iterations: int = 10_000,
    seed: int = 20261202,
    exact: bool | None = None,
) -> dict[str, Any]:
    """Two-sided sign-flip permutation test on paired differences."""

    if not diffs:
        raise ConfirmatoryDataError("cannot permute an empty sample")
    if iterations < 1:
        raise ConfirmatoryDataError("iterations must be >= 1")
    values = [float(value) for value in diffs]
    n = len(values)
    observed = sum(values) / n
    tolerance = 1e-12
    if exact is None:
        exact = n <= 20
    if exact:
        count = 0
        total = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            permuted = sum(sign * value for sign, value in zip(signs, values)) / n
            total += 1
            if abs(permuted) >= abs(observed) - tolerance:
                count += 1
        p_value = count / total
        method = "exact_sign_flip"
        used_iterations = total
    else:
        rng = random.Random(seed)
        count = 0
        for _ in range(iterations):
            permuted = sum(
                value if rng.random() < 0.5 else -value for value in values
            ) / n
            if abs(permuted) >= abs(observed) - tolerance:
                count += 1
        p_value = (count + 1) / (iterations + 1)
        method = "monte_carlo_sign_flip"
        used_iterations = iterations
    return {
        "observed_diff": observed,
        "p_value": p_value,
        "n_tasks": n,
        "method": method,
        "iterations": used_iterations,
        "seed": seed,
    }


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ConfirmatoryDataError("cannot take a quantile of an empty sample")
    position = (len(sorted_values) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[low]
    return sorted_values[low] * (high - position) + sorted_values[high] * (position - low)


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Task-level paired percentile bootstrap CI."""

    if not diffs:
        raise ConfirmatoryDataError("cannot bootstrap an empty sample")
    if not 0 < alpha < 1:
        raise ConfirmatoryDataError("alpha must be in (0, 1)")
    if n_resamples < 1:
        raise ConfirmatoryDataError("n_resamples must be >= 1")
    values = [float(value) for value in diffs]
    n = len(values)
    rng = random.Random(seed)
    boot = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        boot.append(total / n)
    boot.sort()
    low = _quantile(boot, alpha / 2)
    high = _quantile(boot, 1 - alpha / 2)
    return {
        "observed_diff": sum(values) / n,
        "ci_level": 1 - alpha,
        "low": low,
        "high": high,
        "excludes_zero": low > 0 or high < 0,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def tost_bootstrap(
    diffs: Sequence[float],
    *,
    margin: float = 0.05,
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Paired percentile-bootstrap TOST for the frozen +/-5pp margin."""

    if margin <= 0:
        raise ConfirmatoryDataError("margin must be positive")
    if not 0 < alpha < 0.5:
        raise ConfirmatoryDataError("alpha must be in (0, 0.5)")
    if not diffs:
        raise ConfirmatoryDataError("cannot run TOST on an empty sample")
    values = [float(value) for value in diffs]
    n = len(values)
    rng = random.Random(seed)
    boot = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        boot.append(total / n)
    boot.sort()
    low = _quantile(boot, alpha)
    high = _quantile(boot, 1 - alpha)
    p_lower = (sum(1 for value in boot if value <= -margin) + 1) / (n_resamples + 1)
    p_upper = (sum(1 for value in boot if value >= margin) + 1) / (n_resamples + 1)
    p_tost = max(p_lower, p_upper)
    equivalent = low > -margin and high < margin and p_tost < alpha
    return {
        "margin": margin,
        "alpha": alpha,
        "ci_level": 1 - 2 * alpha,
        "low": low,
        "high": high,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "equivalent": equivalent,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def compare_stratum(
    units: Sequence[UnitResult],
    treatment: str,
    baseline: str,
    *,
    stratum: str = "repair_opportunity",
    iterations: int = 10_000,
    n_resamples: int = 10_000,
    seed: int = 20261202,
    tost_margin: float = 0.05,
) -> dict[str, Any]:
    """Compare one arm pair inside one stratum (never pooled)."""

    if stratum != "repair_opportunity":
        raise ConfirmatoryDataError(
            "H1/H2 and TOST are estimated only in the repair-opportunity stratum"
        )
    assert_confirmatory_units(units)
    treatment_scores = task_scores(units, treatment, stratum=stratum)
    baseline_scores = task_scores(units, baseline, stratum=stratum)
    diffs_map = _paired_diffs(treatment_scores, baseline_scores)
    diffs = list(diffs_map.values())
    return {
        "treatment": treatment,
        "baseline": baseline,
        "stratum": stratum,
        "n_tasks": len(diffs),
        "task_diffs": diffs_map,
        "permutation": paired_permutation(diffs, iterations=iterations, seed=seed),
        "bootstrap_ci": paired_bootstrap_ci(
            diffs, n_resamples=n_resamples, seed=seed
        ),
        "tost": tost_bootstrap(
            diffs,
            margin=tost_margin,
            n_resamples=n_resamples,
            seed=seed,
        ),
    }


def analyze_primary(
    units: Sequence[UnitResult],
    comparisons: Sequence[tuple[str, str]] = (
        ("C2_DIAG_ROUTED", "C1_RAW_ERROR"),
        ("C2C_DIAG_FORCED_C", "C1_RAW_ERROR"),
    ),
    *,
    iterations: int = 10_000,
    n_resamples: int = 10_000,
    seed: int = 20261202,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run H1/H2 with Holm gatekeeping on the repair-opportunity stratum."""

    if len(comparisons) != 2:
        raise ConfirmatoryDataError("H1/H2 require exactly two comparisons")
    assert_confirmatory_units(units)
    enforce_task_strata(units)
    results: dict[str, dict[str, Any]] = {}
    raw_p: dict[str, float] = {}
    for treatment, baseline in comparisons:
        name = f"{treatment}_vs_{baseline}"
        result = compare_stratum(
            units,
            treatment,
            baseline,
            iterations=iterations,
            n_resamples=n_resamples,
            seed=seed,
        )
        results[name] = result
        raw_p[name] = result["permutation"]["p_value"]
    adjusted = holm_adjust(raw_p, alpha=alpha)
    for name, result in results.items():
        result["holm"] = adjusted[name]
    return {
        "stratum": "repair_opportunity",
        "comparisons": results,
        "holm": adjusted,
        "alpha": alpha,
    }


def analyze_ceiling_control(units: Sequence[UnitResult]) -> dict[str, Any]:
    """Describe the negative-control stratum without any primary inference."""

    ceiling = _filtered(units, stratum="ceiling")
    if not ceiling:
        raise ConfirmatoryDataError("no ceiling units supplied")
    metrics = success_metrics(ceiling, stratum="ceiling")
    deviations = [
        unit
        for unit in ceiling
        if (not unit.first_pass_success) or unit.attempts > 1
    ]
    return {
        "stratum": "ceiling",
        "metrics": metrics,
        "deviation_count": len(deviations),
        "deviations": [
            {
                "task_id": unit.task_id,
                "arm_spec_id": unit.arm_spec_id,
                "repeat": unit.repeat,
                "first_pass_success": unit.first_pass_success,
                "attempts": unit.attempts,
            }
            for unit in deviations
        ],
        "note": "negative control only; excluded from H1/H2, Holm and TOST",
    }


def success_metrics(
    units: Sequence[UnitResult], *, stratum: str | None = None
) -> dict[str, dict[str, Any]]:
    """Per-arm first-pass / pass@3 / ever-valid / terminal rates."""

    selected = _filtered(units, stratum=stratum)
    if not selected:
        raise ConfirmatoryDataError("no units supplied")
    metrics: dict[str, dict[str, Any]] = {}
    for arm in FIVE_ARM_NAMES:
        rows = [unit for unit in selected if unit.arm_spec_id == arm]
        if not rows:
            continue
        n = len(rows)
        metrics[arm] = {
            "n_units": n,
            "first_pass_rate": sum(unit.first_pass_success for unit in rows) / n,
            "pass_at_3_rate": sum(unit.pass_at_3 for unit in rows) / n,
            "ever_valid_rate": sum(
                bool(unit.ever_valid_across_repeats) for unit in rows
            ) / n,
            "terminal_success_rate": sum(unit.terminal_success for unit in rows) / n,
            "terminal_missed_rate": sum(
                bool(unit.terminal_missed_valid) for unit in rows
            ) / n,
        }
    return metrics
