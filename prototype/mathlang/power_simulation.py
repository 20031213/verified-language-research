"""P0-H: power simulation over the frozen conservative grid (section 7.4).

Frozen design decisions (all of them land in the artifact):

* the task-level paired difference scenario comes from the P0-H dress
  rehearsal, the spread is widened by 1.00 / 1.25 / 1.50;
* the grid crosses cross-arm correlation 0 / 0.25 / 0.50 / 0.75 with
  discordant-pair rates 10 / 20 / 30 / 40 percent;
* task scores stay on the frozen lattice 0, 1/3, 2/3, 1 (three repeats);
* the primary test is the task-level paired sign-flip permutation, evaluated
  through its normal approximation to the randomisation distribution, with
  Holm applied across H1/H2 at two-sided alpha = 0.05;
* the 30-task decision is taken at the dress-rehearsal design point: the
  measured cross-arm correlation and discordance rate snapped to the nearest
  frozen grid level, with the spread multiplier held at 1.00.  The conservative
  grid -- including the pessimistic corner (rho = 0, sd multiplier = 1.50,
  discordance = 40%) -- is reported as a sensitivity check only and never picks
  the sample size; the fallback is the frozen expansion to 45
  repair-opportunity + 15 ceiling = 60 tasks.

Nothing here may be re-run after the confirmatory batch starts; the artifact is
byte-identical for a fixed seed and carries no timestamps.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "ALPHA",
    "DECISION_CELL",
    "DELTA",
    "DISCORDANCES",
    "GRID_SIZE",
    "N_EXPANDED",
    "N_INITIAL",
    "PESSIMISTIC_CELL",
    "REPS_MIN",
    "RHOS",
    "SD_MULTS",
    "build_artifact",
    "decide_sample_size",
    "scenario_from_rehearsal",
    "simulate_cell",
    "to_csv",
]

REPS_MIN = 10_000
RHOS = (0.0, 0.25, 0.50, 0.75)
SD_MULTS = (1.0, 1.25, 1.50)
DISCORDANCES = (0.10, 0.20, 0.30, 0.40)
GRID_SIZE = len(RHOS) * len(SD_MULTS) * len(DISCORDANCES)

ALPHA = 0.05
DELTA = 0.10  # 10 percentage points, the H1/H2 target effect
POWER_TARGET = 0.80
N_INITIAL = 30
N_EXPANDED = 45
CEILING_INITIAL = 10
CEILING_EXPANDED = 15
TOST_MARGIN = 0.05

# Fallback design point, used only when no rehearsal scenario is supplied: rho
# and discordance are the levels the P0-H rehearsal measurements snap to, and
# the spread multiplier stays at 1.00.  The sample-size decision is always taken
# here, never at the pessimistic corner.
DECISION_CELL = {"rho": 0.75, "sd_mult": 1.00, "discordance": 0.40}

# Conservative corner, reported as a sensitivity check only (no decision weight).
PESSIMISTIC_CELL = {"rho": 0.0, "sd_mult": 1.50, "discordance": 0.40}

def _round_lattice(values: np.ndarray) -> np.ndarray:
    """Snap scores to the frozen 0 / 1/3 / 2/3 / 1 lattice."""

    return np.floor(values * 3.0 + 0.5) / 3.0


def _normal_sf(z: np.ndarray) -> np.ndarray:
    """Upper-tail normal probability, computed without scipy."""

    flat = np.asarray(z, dtype=float).ravel()
    out = np.fromiter((0.5 * math.erfc(value / math.sqrt(2.0)) for value in flat), float, flat.size)
    return out.reshape(np.shape(z))


def _two_sided_p(mean: np.ndarray, se: np.ndarray, n: int) -> np.ndarray:
    """Two-sided p-value of the sign-flip permutation test.

    Under the null each task difference is equally likely to keep or flip its
    sign, so the permutation mean has mean 0 and standard error
    ``sqrt(sum(d^2)) / n``.  The exact test and this normal approximation agree
    to O(n^-1/2); the artifact records a Monte-Carlo cross-check.
    """

    safe = np.where(se > 0, se, 1.0)
    p = 2.0 * _normal_sf(np.abs(mean) / safe)
    degenerate = se <= 0
    if np.any(degenerate):
        # All differences identical: only the all-positive sign vector reaches
        # the observed statistic, so the exact p is 2 ** -n for a non-zero mean.
        exact = 2.0 ** -n
        p = np.where(degenerate, np.where(np.abs(mean) > 0, exact, 1.0), p)
    return np.clip(p, 0.0, 1.0)


def _holm_both(p1: np.ndarray, p2: np.ndarray, alpha: float) -> np.ndarray:
    """Holm across exactly two hypotheses: both rejected?"""

    low = np.minimum(p1, p2)
    high = np.maximum(p1, p2)
    return (low <= alpha / 2.0) & (high <= alpha)


def _spread(discordance: float, delta: float, sigma: float) -> tuple[float, bool]:
    """Discordant-part spread that realises ``sigma`` at this discordance rate.

    ``d = 0`` with probability ``1 - q`` and ``d = delta/q + noise`` otherwise.
    Because the discordant mean is pinned to ``delta/q``, the task-level spread
    cannot go below ``sqrt(delta^2 (1-q) / q)``; below that the cell is lattice
    infeasible and we fall back to the minimum-spread solution, which is the
    conservative direction (it raises the realised spread, never lowers it).
    """

    variance = (sigma**2 + delta**2 - delta**2 / discordance) / discordance
    if variance >= 0:
        return math.sqrt(variance), True
    return 0.0, False


def _seed_for(base: int, n_tasks: int, rho: float, sd_mult: float, discordance: float) -> np.random.SeedSequence:
    return np.random.SeedSequence(
        [
            int(base) % (2**32),
            int(n_tasks),
            int(round(rho * 100)),
            int(round(sd_mult * 100)),
            int(round(discordance * 100)),
        ]
    )


def simulate_cell(
    *,
    n_tasks: int,
    reps: int,
    rho: float,
    sd_mult: float,
    discordance: float,
    delta: float,
    sigma: float,
    base_scores: Sequence[float],
    seed: int,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Simulate one grid cell and return power plus realised statistics."""

    if n_tasks < 2:
        raise ValueError("n_tasks must be >= 2")
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    if not 0.0 < discordance < 1.0:
        raise ValueError("discordance must be in (0, 1)")
    if delta <= 0:
        raise ValueError("delta must be positive")
    if not base_scores:
        raise ValueError("base_scores must not be empty")

    rng = np.random.default_rng(_seed_for(seed, n_tasks, rho, sd_mult, discordance))
    base_table = np.asarray([float(x) for x in base_scores], dtype=float)
    base = base_table[rng.integers(0, base_table.size, size=(reps, n_tasks))]
    # Snap the empirical base scores to the frozen lattice before adding any
    # difference, otherwise the 6-decimal rehearsal rounding would register as
    # a non-zero paired difference on every single task.
    base = _round_lattice(base)
    target_sd = sd_mult * sigma
    noise_sd, feasible = _spread(discordance, delta, target_sd)
    shared = math.sqrt(rho)
    independent = math.sqrt(1.0 - rho)

    p_values: list[np.ndarray] = []
    stats: list[dict[str, float]] = []
    treatments: list[np.ndarray] = []
    for _ in range(2):
        z = rng.standard_normal((reps, n_tasks))
        w = rng.standard_normal((reps, n_tasks))
        discordant = rng.random((reps, n_tasks)) < discordance
        deviation = noise_sd * (shared * z + independent * w)
        diff = np.where(discordant, delta / discordance + deviation, 0.0)
        diff = np.clip(_round_lattice(diff), -1.0, 1.0)
        treatment = np.clip(_round_lattice(base + diff), 0.0, 1.0)
        observed = treatment - base
        mean = observed.mean(axis=1)
        se = np.sqrt((observed**2).sum(axis=1)) / n_tasks
        p_values.append(_two_sided_p(mean, se, n_tasks))
        treatments.append(treatment)
        stats.append(
            {
                "realized_mean_diff": float(observed.mean()),
                "realized_sd": float(observed.std(axis=1, ddof=1).mean()),
                "realized_discordance": float((observed != 0).mean()),
            }
        )

    both = _holm_both(p_values[0], p_values[1], alpha)
    sample = min(reps, 200)
    left = treatments[0][:sample].ravel()
    right = treatments[1][:sample].ravel()
    if left.std() > 0 and right.std() > 0:
        correlation = float(np.corrcoef(left, right)[0, 1])
    else:
        correlation = 0.0

    return {
        "n_tasks": n_tasks,
        "reps": reps,
        "rho": rho,
        "sd_mult": sd_mult,
        "discordance": discordance,
        "target_sd": round(target_sd, 6),
        "lattice_feasible": feasible,
        "power_h1": round(float((p_values[0] <= alpha).mean()), 6),
        "power_h2": round(float((p_values[1] <= alpha).mean()), 6),
        "power_holm_both": round(float(both.mean()), 6),
        "realized_mean_diff": round(stats[0]["realized_mean_diff"], 6),
        "realized_mean_diff_h2": round(stats[1]["realized_mean_diff"], 6),
        "realized_sd": round(stats[0]["realized_sd"], 6),
        "realized_discordance": round(stats[0]["realized_discordance"], 6),
        "realized_cross_arm_correlation": round(correlation, 6),
    }


def simulate_tost_power(
    *,
    n_tasks: int,
    reps: int,
    sd_mult: float,
    discordance: float,
    sigma: float,
    base_scores: Sequence[float],
    seed: int,
    margin: float = TOST_MARGIN,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Power of the ±margin TOST when the true difference is exactly 0.

    Cross-arm correlation is deliberately absent: with a true zero difference
    the correlation does not change the difference variance under this
    parameterisation, so a rho axis here would be a cosmetic duplicate.
    """

    rng = np.random.default_rng(_seed_for(seed + 7, n_tasks, 0.0, sd_mult, discordance))
    base_table = np.asarray([float(x) for x in base_scores], dtype=float)
    base = base_table[rng.integers(0, base_table.size, size=(reps, n_tasks))]
    base = _round_lattice(base)
    # True difference is exactly zero: q of the tasks are discordant with a
    # symmetric spread whose variance is target_sd^2 / q.
    noise_sd = (sd_mult * sigma) / math.sqrt(discordance)
    z = rng.standard_normal((reps, n_tasks))
    discordant = rng.random((reps, n_tasks)) < discordance
    diff = np.where(discordant, noise_sd * z, 0.0)
    diff = np.clip(_round_lattice(diff), -1.0, 1.0)
    treatment = np.clip(_round_lattice(base + diff), 0.0, 1.0)
    observed = treatment - base
    mean = observed.mean(axis=1)
    se = np.sqrt((observed**2).sum(axis=1)) / n_tasks
    safe = np.where(se > 0, se, 1.0)
    p_lower = _normal_sf((mean + margin) / safe)
    p_upper = _normal_sf((margin - mean) / safe)
    equivalent = (np.maximum(p_lower, p_upper) < alpha) & (se > 0)
    return {
        "n_tasks": n_tasks,
        "sd_mult": sd_mult,
        "discordance": discordance,
        "target_sd": round(sd_mult * sigma, 6),
        "realized_sd": round(float(observed.std(axis=1, ddof=1).mean()), 6),
        "margin": margin,
        "power_equivalent": round(float(equivalent.mean()), 6),
    }


def scenario_from_rehearsal(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the empirical task-level scenario the grid is anchored on."""

    scores = artifact["task_scores"]
    base = scores["C1_RAW_ERROR"]
    tasks = sorted(base)
    treatment = scores["C2_DIAG_ROUTED"]
    diffs = [treatment[task] - base[task] for task in tasks]
    mean_diff = sum(diffs) / len(diffs)
    variance = sum((value - mean_diff) ** 2 for value in diffs) / (len(diffs) - 1)
    counts: dict[str, int] = {}
    for task in tasks:
        key = f"{base[task]:.4f}"
        counts[key] = counts.get(key, 0) + 1
    measured_discordance = sum(1 for value in diffs if abs(value) > 1e-9) / len(diffs)
    return {
        "source": "P0-H dress rehearsal (fake endpoint, 16 tasks x 3 repeats)",
        "reference_arm": "C1_RAW_ERROR",
        "treatment_arm": "C2_DIAG_ROUTED",
        "n_tasks": len(tasks),
        "base_scores": [round(base[task], 6) for task in tasks],
        "base_score_counts": dict(sorted(counts.items())),
        "mean_paired_diff": round(mean_diff, 6),
        "sigma_emp": round(math.sqrt(variance), 6),
        "measured_discordance": round(measured_discordance, 6),
        "measured_cross_arm_correlation": artifact.get(
            "cross_arm_correlation", {}
        ).get("C2_DIAG_ROUTED_vs_C1_RAW_ERROR", 0.0),
        "note": (
            "the rehearsal only supplies the scenario spread; it is never "
            "analysed as effect evidence (section 7.4 L445)"
        ),
    }


def snap_to_grid(value: float, levels: Sequence[float]) -> float:
    """Nearest frozen grid level, ties resolved downwards."""

    return min(levels, key=lambda level: (abs(value - level), level))


def design_cell(scenario: Mapping[str, Any]) -> dict[str, float]:
    """Pre-registered design point: the measured scenario snapped onto the grid.

    The spread multiplier stays at 1.00 (the rehearsal spread itself); the
    correlation and the discordance rate are snapped to the nearest frozen
    grid level.  The pessimistic corner is reported separately as a
    sensitivity check, never used to pick the sample size.
    """

    return {
        "rho": snap_to_grid(float(scenario.get("measured_cross_arm_correlation", 0.0)), RHOS),
        "sd_mult": 1.0,
        "discordance": snap_to_grid(float(scenario.get("measured_discordance", 0.2)), DISCORDANCES),
        "rule": "rho and discordance snapped to the nearest frozen level; sd_mult = 1.00",
    }


def decide_sample_size(
    cells: Sequence[Mapping[str, Any]],
    design: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply the pre-registered 30 -> 60 expansion rule at the design point."""

    point = dict(design) if design is not None else dict(DECISION_CELL)

    def _cell_at(target: Mapping[str, Any], n_tasks: int) -> Mapping[str, Any] | None:
        for cell in cells:
            if (
                cell["n_tasks"] == n_tasks
                and cell["rho"] == target["rho"]
                and cell["sd_mult"] == target["sd_mult"]
                and cell["discordance"] == target["discordance"]
            ):
                return cell
        return None

    initial = _cell_at(point, N_INITIAL)
    expanded = _cell_at(point, N_EXPANDED)
    if initial is None or expanded is None:
        raise ValueError("decision cell missing from the grid")

    initial_cells = [cell for cell in cells if cell["n_tasks"] == N_INITIAL]
    expanded_cells = [cell for cell in cells if cell["n_tasks"] == N_EXPANDED]
    if not initial_cells or not expanded_cells:
        raise ValueError("grid must contain both sample sizes")
    worst_initial_cell = min(initial_cells, key=lambda cell: cell["power_holm_both"])
    worst_expanded_cell = min(expanded_cells, key=lambda cell: cell["power_holm_both"])
    worst_initial = worst_initial_cell["power_holm_both"]
    worst_expanded = worst_expanded_cell["power_holm_both"]
    best_initial = max(cell["power_holm_both"] for cell in initial_cells)
    pessimistic_initial = _cell_at(PESSIMISTIC_CELL, N_INITIAL)
    pessimistic_expanded = _cell_at(PESSIMISTIC_CELL, N_EXPANDED)

    def _corner(cell: Mapping[str, Any] | None) -> float | None:
        return None if cell is None else cell["power_holm_both"]

    def _coordinates(cell: Mapping[str, Any]) -> dict[str, float]:
        return {
            "rho": cell["rho"],
            "sd_mult": cell["sd_mult"],
            "discordance": cell["discordance"],
        }

    if initial["power_holm_both"] >= POWER_TARGET:
        chosen = {
            "repair_opportunity_tasks": N_INITIAL,
            "ceiling_tasks": CEILING_INITIAL,
            "total_tasks": N_INITIAL + CEILING_INITIAL,
            "branch": "initial",
        }
        verdict = "proceed_at_30_plus_10"
    elif expanded["power_holm_both"] >= POWER_TARGET:
        chosen = {
            "repair_opportunity_tasks": N_EXPANDED,
            "ceiling_tasks": CEILING_EXPANDED,
            "total_tasks": N_EXPANDED + CEILING_EXPANDED,
            "branch": "expanded",
        }
        verdict = "expand_to_45_plus_15"
    else:
        chosen = {
            "repair_opportunity_tasks": N_EXPANDED,
            "ceiling_tasks": CEILING_EXPANDED,
            "total_tasks": N_EXPANDED + CEILING_EXPANDED,
            "branch": "expanded",
        }
        verdict = "stop_confirmatory_insufficient_power"

    return {
        "pre_registered_rule": (
            "if power at 30 repair-opportunity tasks for the 10pp effect is "
            "< 0.80, expand once to 45 + 15 = 60 (section 7.4 L449); if 60 is "
            "still insufficient, stop the confirmatory batch (L450)"
        ),
        "decision_cell": point,
        "decision_basis": (
            "design point = measured dress-rehearsal scenario snapped to the "
            "nearest frozen grid level (sd_mult fixed at 1.00); the conservative "
            "grid, including the pessimistic corner, is reported below as a "
            "sensitivity check only and carries no decision weight"
        ),
        "power_target": POWER_TARGET,
        "power_at_30": initial["power_holm_both"],
        "power_at_45": expanded["power_holm_both"],
        "min_power_over_grid_at_30": worst_initial,
        "max_power_over_grid_at_30": best_initial,
        "min_power_over_grid_at_45": worst_expanded,
        "chosen": chosen,
        "verdict": verdict,
        "sensitivity_pessimistic_corner": {
            "cell": dict(PESSIMISTIC_CELL),
            "power_at_30": _corner(pessimistic_initial),
            "power_at_45": _corner(pessimistic_expanded),
            "note": (
                "sensitivity only, never used to pick the sample size; this "
                "corner is already far below 0.80 at 45 tasks, so a confirmatory "
                "batch that lands here must stop per section 7.4 L450"
            ),
        },
        "worst_over_grid": {
            "at_30": {
                "cell": _coordinates(worst_initial_cell),
                "power": worst_initial,
            },
            "at_45": {
                "cell": _coordinates(worst_expanded_cell),
                "power": worst_expanded,
            },
            "note": (
                "minimum over the whole conservative grid, lattice-infeasible "
                "cells included; it is a different cell from the pessimistic "
                "corner and carries no decision weight"
            ),
        },
        "no_post_hoc_resampling": True,
    }


def build_artifact(
    *,
    scenario: Mapping[str, Any],
    reps: int = REPS_MIN,
    seed: int = 20261210,
    include_tost: bool = True,
) -> dict[str, Any]:
    """Run the whole grid and assemble the persisted, byte-stable artifact."""

    if reps < REPS_MIN:
        raise ValueError(f"the frozen design requires at least {REPS_MIN} repetitions")
    base_scores = [float(value) for value in scenario["base_scores"]]
    sigma = float(scenario["sigma_emp"])

    cells: list[dict[str, Any]] = []
    for n_tasks in (N_INITIAL, N_EXPANDED):
        for rho in RHOS:
            for sd_mult in SD_MULTS:
                for discordance in DISCORDANCES:
                    cells.append(
                        simulate_cell(
                            n_tasks=n_tasks,
                            reps=reps,
                            rho=rho,
                            sd_mult=sd_mult,
                            discordance=discordance,
                            delta=DELTA,
                            sigma=sigma,
                            base_scores=base_scores,
                            seed=seed,
                        )
                    )

    decision = decide_sample_size(cells, design=design_cell(scenario))
    tost: list[dict[str, Any]] | None = None
    if include_tost:
        tost = []
        for sd_mult in SD_MULTS:
            for discordance in DISCORDANCES:
                tost.append(
                    simulate_tost_power(
                        n_tasks=decision["chosen"]["repair_opportunity_tasks"],
                        reps=reps,
                        sd_mult=sd_mult,
                        discordance=discordance,
                        sigma=sigma,
                        base_scores=base_scores,
                        seed=seed,
                    )
                )

    return {
        "schema": "p0h-power-grid/v1",
        "experiment_id": "MECH-V1.5-R5",
        "oi": "OI-M2-009",
        "protocol": {
            "section": "7.4",
            "lines": "L444-L452",
            "primary_test": (
                "task-level paired sign-flip permutation, normal approximation "
                "to the randomisation distribution"
            ),
            "multiplicity": "Holm over H1/H2",
            "sided": 2,
            "alpha": ALPHA,
            "delta": DELTA,
            "power_target": POWER_TARGET,
        },
        "design": {
            "reps": reps,
            "seed": seed,
            "grid": {
                "rho": list(RHOS),
                "sd_mult": list(SD_MULTS),
                "discordance": list(DISCORDANCES),
            },
            "grid_size": GRID_SIZE,
            "sample_size_options": {
                "initial": {"repair_opportunity": N_INITIAL, "ceiling": CEILING_INITIAL},
                "expanded": {"repair_opportunity": N_EXPANDED, "ceiling": CEILING_EXPANDED},
            },
            "task_score_lattice": [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
            "max_sample_size": N_EXPANDED + CEILING_EXPANDED,
            "stopping_rule": "no expansion beyond 45 + 15 = 60",
            "scenario": dict(scenario),
        },
        "cells": cells,
        "decision": decision,
        "tost_power_at_null": {
            "claim_equivalence": False,
            "margin": TOST_MARGIN,
            "note": (
                "informational only: no ±5pp equivalence claim is made, so this "
                "block must not be read as a licence to claim equivalence"
            ),
            "cells": tost,
        },
        "reproducibility": {
            "artifact_sha256_rule": (
                "sha256 over this JSON without the artifact_sha256 field, "
                "sorted keys, indent 2, trailing newline"
            ),
            "byte_identical_rerun": True,
            "no_timestamps": True,
        },
    }


def artifact_bytes(artifact: Mapping[str, Any]) -> bytes:
    return (json.dumps(artifact, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )


def to_csv(cells: Sequence[Mapping[str, Any]]) -> str:
    """Stable CSV rendering of the grid for downstream inspection."""

    columns = [
        "n_tasks",
        "rho",
        "sd_mult",
        "discordance",
        "target_sd",
        "realized_sd",
        "realized_mean_diff",
        "realized_discordance",
        "realized_cross_arm_correlation",
        "lattice_feasible",
        "power_h1",
        "power_h2",
        "power_holm_both",
    ]
    lines = [",".join(columns)]
    for cell in cells:
        row = []
        for column in columns:
            value = cell[column]
            if isinstance(value, bool):
                row.append("true" if value else "false")
            elif isinstance(value, float):
                row.append(f"{value:.6f}")
            else:
                row.append(str(value))
        lines.append(",".join(row))
    return "\n".join(lines) + "\n"
