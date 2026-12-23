from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mathlang.arm_contract import FIVE_ARM_NAMES
from mathlang.dress_rehearsal import (
    DR_REPEATS,
    DR_TASK_COUNT,
    build_plan,
    dumps,
    run_dress_rehearsal,
    to_unit_results,
)
from mathlang.power_cli import main as cli_main
from mathlang.power_simulation import (
    ALPHA,
    DECISION_CELL,
    DELTA,
    DISCORDANCES,
    GRID_SIZE,
    N_EXPANDED,
    N_INITIAL,
    PESSIMISTIC_CELL,
    RHOS,
    SD_MULTS,
    _holm_both,
    _two_sided_p,
    artifact_bytes,
    build_artifact,
    decide_sample_size,
    design_cell,
    scenario_from_rehearsal,
    simulate_cell,
    to_csv,
)
from mathlang.r5_analysis import ConfirmatoryDataError, assert_confirmatory_units, paired_permutation

TMP_ROOT = Path("F:/wb_tmp")
LATTICE = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)


def _run_rehearsal(tmp: str) -> dict:
    return run_dress_rehearsal(Path(tmp) / "rehearsal")


class DressRehearsalPlanTests(unittest.TestCase):
    def test_plan_is_deterministic_and_complete(self) -> None:
        first = build_plan(20261210)
        second = build_plan(20261210)
        self.assertEqual(first, second)
        self.assertEqual(len(first["tasks"]), DR_TASK_COUNT)
        expected = DR_TASK_COUNT * len(FIVE_ARM_NAMES) * DR_REPEATS
        self.assertEqual(len(first["units"]), expected)
        self.assertEqual(len({unit["task_id"] for unit in first["units"]}), DR_TASK_COUNT)
        for unit in first["units"]:
            self.assertIn(unit["arm_spec_id"], FIVE_ARM_NAMES)
            self.assertIn(unit["repeat"], (0, 1, 2))
        for task in first["tasks"]:
            self.assertGreaterEqual(task["base_rate"], 0.05)
            self.assertLessEqual(task["base_rate"], 0.95)

    def test_plan_changes_with_seed(self) -> None:
        self.assertNotEqual(build_plan(1)["units"], build_plan(2)["units"])


class DressRehearsalRunTests(unittest.TestCase):
    def test_all_units_terminal_on_the_lattice_and_runs_are_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            first = _run_rehearsal(tmp)
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as other:
            second = _run_rehearsal(other)

        self.assertEqual(first["units"], DR_TASK_COUNT * len(FIVE_ARM_NAMES) * DR_REPEATS)
        self.assertEqual(first["integrity_check"], "ok")
        self.assertTrue(first["excluded_from_confirmatory"])
        self.assertEqual(first["endpoint"], "fake")
        self.assertEqual(len(first["unit_rows"]), first["units"])
        self.assertEqual(len(first["unit_rows"]), len(first["executions"]))
        for row in first["unit_rows"]:
            self.assertEqual(row["status"], "terminal")
        for value in first["observed_score_lattice"]:
            self.assertTrue(
                any(abs(value - lattice) < 1e-9 for lattice in LATTICE), value
            )
        # Per-arm counts must be complete, otherwise task_scores would have raised.
        for arm, metrics in first["arm_metrics"].items():
            self.assertEqual(metrics["n_units"], DR_TASK_COUNT * DR_REPEATS, arm)
        self.assertEqual(dumps(first).encode("utf-8"), dumps(second).encode("utf-8"))

    def test_rehearsal_rows_never_enter_the_confirmatory_analysis(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            artifact = _run_rehearsal(tmp)
        rows = to_unit_results(artifact["unit_rows"])
        self.assertTrue(all(row.split == "dress_rehearsal" for row in rows))
        with self.assertRaises(ConfirmatoryDataError):
            assert_confirmatory_units(rows)

    def test_structured_activation_is_measured_and_c1_has_no_block(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            artifact = _run_rehearsal(tmp)
        activation = artifact["activation"]
        self.assertFalse(activation["C1_RAW_ERROR"]["has_structured_diagnosis"])
        self.assertEqual(activation["C1_RAW_ERROR"]["activated"], 0)
        for arm in FIVE_ARM_NAMES:
            if arm == "C1_RAW_ERROR":
                continue
            entry = activation[arm]
            self.assertTrue(entry["has_structured_diagnosis"])
            self.assertGreater(entry["eligible_repair_attempts"], 0)
            self.assertAlmostEqual(entry["activation_rate"], 1.0)

    def test_scenario_uses_the_rehearsal_spread(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            artifact = _run_rehearsal(tmp)
        scenario = scenario_from_rehearsal(artifact)
        self.assertEqual(scenario["n_tasks"], DR_TASK_COUNT)
        self.assertEqual(sum(scenario["base_score_counts"].values()), DR_TASK_COUNT)
        self.assertGreater(scenario["sigma_emp"], 0)
        self.assertGreater(scenario["measured_cross_arm_correlation"], 0)
        self.assertIn("never", scenario["note"])


class PowerCellTests(unittest.TestCase):
    BASE = [0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 0.0]

    def test_cell_is_deterministic_and_keeps_the_lattice(self) -> None:
        first = simulate_cell(
            n_tasks=30,
            reps=500,
            rho=0.5,
            sd_mult=1.0,
            discordance=0.2,
            delta=DELTA,
            sigma=0.2,
            base_scores=self.BASE,
            seed=7,
        )
        second = simulate_cell(
            n_tasks=30,
            reps=500,
            rho=0.5,
            sd_mult=1.0,
            discordance=0.2,
            delta=DELTA,
            sigma=0.2,
            base_scores=self.BASE,
            seed=7,
        )
        self.assertEqual(first, second)
        self.assertLessEqual(first["realized_discordance"], 0.2 + 1e-9)
        self.assertGreater(first["realized_sd"], 0.0)
        self.assertLessEqual(first["power_holm_both"], first["power_h1"] + 1e-9)
        self.assertLessEqual(first["power_holm_both"], first["power_h2"] + 1e-9)

    def test_power_grows_with_more_tasks(self) -> None:
        common = dict(
            reps=800,
            rho=0.75,
            sd_mult=1.0,
            discordance=0.3,
            delta=DELTA,
            sigma=0.2,
            base_scores=self.BASE,
            seed=11,
        )
        small = simulate_cell(n_tasks=30, **common)
        large = simulate_cell(n_tasks=45, **common)
        self.assertGreaterEqual(large["power_holm_both"], small["power_holm_both"])

    def test_power_falls_as_the_spread_widens(self) -> None:
        common = dict(
            n_tasks=30,
            reps=800,
            rho=0.5,
            discordance=0.3,
            delta=DELTA,
            sigma=0.2,
            base_scores=self.BASE,
            seed=13,
        )
        tight = simulate_cell(sd_mult=1.0, **common)
        wide = simulate_cell(sd_mult=1.5, **common)
        self.assertGreaterEqual(tight["power_holm_both"], wide["power_holm_both"])

    def test_infeasible_lattice_cells_are_flagged(self) -> None:
        cell = simulate_cell(
            n_tasks=30,
            reps=200,
            rho=0.0,
            sd_mult=1.0,
            discordance=0.1,
            delta=DELTA,
            sigma=0.2,
            base_scores=self.BASE,
            seed=17,
        )
        # 10% discordance with a 10pp shift forces every discordant diff to +1,
        # so a spread of 0.20 is not reachable on the lattice.
        self.assertFalse(cell["lattice_feasible"])
        self.assertGreater(cell["realized_sd"], 0.2 * 1.0)

    def test_analytic_p_matches_monte_carlo_permutation(self) -> None:
        diffs = [1.0] * 4 + [1.0 / 3.0] * 3 + [0.0] * 12 + [-1.0 / 3.0] * 2
        n = len(diffs)
        mean = np.array([sum(diffs) / n])
        se = np.array([(sum(value**2 for value in diffs) ** 0.5) / n])
        analytic = float(_two_sided_p(mean, se, n)[0])
        monte_carlo = paired_permutation(diffs, iterations=20_000, seed=5, exact=False)
        self.assertAlmostEqual(analytic, monte_carlo["p_value"], delta=0.03)

    def test_holm_needs_both_hypotheses(self) -> None:
        both = _holm_both(np.array([0.01]), np.array([0.04]), ALPHA)
        self.assertTrue(bool(both[0]))
        borderline = _holm_both(np.array([0.03]), np.array([0.04]), ALPHA)
        self.assertFalse(bool(borderline[0]))
        neither = _holm_both(np.array([0.2]), np.array([0.3]), ALPHA)
        self.assertFalse(bool(neither[0]))


class PowerGridTests(unittest.TestCase):
    def test_decision_branches(self) -> None:
        def cells(power30: float, power45: float) -> list[dict]:
            template = {
                "rho": DECISION_CELL["rho"],
                "sd_mult": DECISION_CELL["sd_mult"],
                "discordance": DECISION_CELL["discordance"],
                "power_h1": 0.0,
                "power_h2": 0.0,
            }
            return [
                dict(template, n_tasks=N_INITIAL, power_holm_both=power30),
                dict(template, n_tasks=N_EXPANDED, power_holm_both=power45),
            ]

        keep = decide_sample_size(cells(0.85, 0.95))
        self.assertEqual(keep["verdict"], "proceed_at_30_plus_10")
        self.assertEqual(keep["chosen"]["total_tasks"], 40)

        expand = decide_sample_size(cells(0.60, 0.90))
        self.assertEqual(expand["verdict"], "expand_to_45_plus_15")
        self.assertEqual(expand["chosen"]["total_tasks"], 60)

        stop = decide_sample_size(cells(0.30, 0.55))
        self.assertEqual(stop["verdict"], "stop_confirmatory_insufficient_power")
        self.assertTrue(stop["no_post_hoc_resampling"])

    def test_grid_covers_every_combination_and_is_byte_stable(self) -> None:
        scenario = {
            "base_scores": [0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 0.0],
            "sigma_emp": 0.2,
            "measured_discordance": 0.3,
            "measured_cross_arm_correlation": 0.6,
        }
        artifact = build_artifact(scenario=scenario, seed=20261210)
        self.assertEqual(len(artifact["cells"]), GRID_SIZE * 2)
        combos = {(cell["rho"], cell["sd_mult"], cell["discordance"]) for cell in artifact["cells"]}
        self.assertEqual(len(combos), GRID_SIZE)
        self.assertEqual({cell["rho"] for cell in artifact["cells"]}, set(RHOS))
        self.assertEqual({cell["sd_mult"] for cell in artifact["cells"]}, set(SD_MULTS))
        self.assertEqual({cell["discordance"] for cell in artifact["cells"]}, set(DISCORDANCES))
        self.assertEqual(artifact["design"]["reps"], 10_000)
        self.assertEqual(artifact["design"]["max_sample_size"], 60)
        decision = artifact["decision"]
        self.assertIn(
            decision["verdict"],
            {
                "proceed_at_30_plus_10",
                "expand_to_45_plus_15",
                "stop_confirmatory_insufficient_power",
            },
        )
        # P0-K SOFT-C: docstring, constant, decision and output must agree.  The
        # decision sits at the rehearsal design point; the pessimistic corner is
        # a sensitivity cell with its own powers, not the whole-grid minimum.
        self.assertEqual(
            {key: decision["decision_cell"][key] for key in ("rho", "sd_mult", "discordance")},
            {key: design_cell(scenario)[key] for key in ("rho", "sd_mult", "discordance")},
        )
        self.assertEqual(
            (DECISION_CELL["rho"], DECISION_CELL["sd_mult"], DECISION_CELL["discordance"]),
            (0.75, 1.00, 0.40),
        )
        corner = next(
            cell
            for cell in artifact["cells"]
            if cell["n_tasks"] == N_INITIAL
            and cell["rho"] == PESSIMISTIC_CELL["rho"]
            and cell["sd_mult"] == PESSIMISTIC_CELL["sd_mult"]
            and cell["discordance"] == PESSIMISTIC_CELL["discordance"]
        )
        self.assertEqual(
            decision["sensitivity_pessimistic_corner"]["power_at_30"],
            corner["power_holm_both"],
        )
        self.assertNotEqual(
            decision["sensitivity_pessimistic_corner"]["power_at_30"],
            decision["min_power_over_grid_at_30"],
        )
        worst = min(
            (cell for cell in artifact["cells"] if cell["n_tasks"] == N_INITIAL),
            key=lambda cell: cell["power_holm_both"],
        )
        self.assertEqual(
            decision["worst_over_grid"]["at_30"]["cell"],
            {"rho": worst["rho"], "sd_mult": worst["sd_mult"], "discordance": worst["discordance"]},
        )
        self.assertEqual(decision["worst_over_grid"]["at_30"]["power"], worst["power_holm_both"])
        csv = to_csv(artifact["cells"])
        self.assertEqual(len(csv.strip().splitlines()), GRID_SIZE * 2 + 1)
        payload = artifact_bytes(artifact)
        # Round-trip through the serialised form: catches non-deterministic key
        # ordering or float rendering, instead of comparing an object to itself
        # (P0-H SOFT-D, closed in P0-K).
        self.assertEqual(payload, artifact_bytes(json.loads(payload)))
        forbidden = {"created_at", "updated_at", "generated_at", "timestamp"}

        def _keys(node) -> set[str]:
            if isinstance(node, dict):
                found = set(node)
                for value in node.values():
                    found |= _keys(value)
                return found
            if isinstance(node, list):
                found: set[str] = set()
                for item in node:
                    found |= _keys(item)
                return found
            return set()

        self.assertEqual(_keys(json.loads(payload)) & forbidden, set())
        self.assertFalse(artifact["tost_power_at_null"]["claim_equivalence"])


class PowerCliTests(unittest.TestCase):
    def test_cli_writes_both_artifacts(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.assertEqual(cli_main(["dress-rehearsal", "--out", tmp]), 0)
                self.assertEqual(cli_main(["power", "--out", tmp]), 0)
            output = buffer.getvalue()
            self.assertIn("dress-rehearsal", output)
            self.assertIn("verdict=", output)
            rehearsal = Path(tmp) / "dress-rehearsal.json"
            grid = Path(tmp) / "power-grid.json"
            self.assertTrue(rehearsal.exists())
            self.assertTrue(grid.exists())
            self.assertTrue((Path(tmp) / "power-grid.csv").exists())
            payload = json.loads(grid.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["cells"]), GRID_SIZE * 2)


if __name__ == "__main__":
    unittest.main()
