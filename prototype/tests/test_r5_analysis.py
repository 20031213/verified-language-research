from __future__ import annotations

import unittest

from mathlang.r5_analysis import (
    ConfirmatoryDataError,
    UnitResult,
    analyze_ceiling_control,
    analyze_primary,
    assert_confirmatory_units,
    enforce_task_strata,
    paired_bootstrap_ci,
    paired_permutation,
    repair_opportunity_tasks,
    success_metrics,
    task_scores,
    tost_bootstrap,
)


def make_units(
    task_results: dict[str, tuple[bool, bool, bool]],
    arm: str,
    *,
    stratum: str = "repair_opportunity",
    first_pass: bool | None = None,
) -> list[UnitResult]:
    units = []
    for task_id, outcomes in task_results.items():
        for repeat, outcome in enumerate(outcomes):
            units.append(
                UnitResult(
                    task_id=task_id,
                    arm_spec_id=arm,
                    repeat=repeat,
                    stratum=stratum,
                    first_pass_success=outcome if first_pass is None else first_pass,
                    pass_at_3=outcome,
                    terminal_success=outcome,
                )
            )
    return units


TASKS = {
    "t1": (True, True, True),
    "t2": (True, True, False),
    "t3": (True, False, False),
    "t4": (False, False, False),
}
ZERO = {task: (False, False, False) for task in TASKS}
C2C = {
    "t1": (True, True, True),
    "t2": (True, False, False),
    "t3": (False, False, False),
    "t4": (False, False, False),
}


class PairedPermutationTests(unittest.TestCase):
    def test_exact_all_positive_four_tasks(self) -> None:
        result = paired_permutation([1.0, 1.0, 1.0, 1.0])
        self.assertEqual(result["method"], "exact_sign_flip")
        self.assertAlmostEqual(result["observed_diff"], 1.0)
        self.assertAlmostEqual(result["p_value"], 2 / 16)

    def test_exact_zero_mean_is_never_significant(self) -> None:
        result = paired_permutation([1.0, -1.0, 1.0, -1.0])
        self.assertAlmostEqual(result["observed_diff"], 0.0)
        self.assertEqual(result["p_value"], 1.0)

    def test_exact_hand_computed_mixed_sample(self) -> None:
        result = paired_permutation([1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(result["observed_diff"], 0.5)
        self.assertAlmostEqual(result["p_value"], 8 / 16)

    def test_monte_carlo_is_bounded(self) -> None:
        result = paired_permutation(
            [0.3, 0.1, 0.2, 0.0, 0.25], exact=False, iterations=500, seed=7
        )
        self.assertEqual(result["method"], "monte_carlo_sign_flip")
        self.assertGreaterEqual(result["p_value"], 0.0)
        self.assertLessEqual(result["p_value"], 1.0)

    def test_empty_sample_rejected(self) -> None:
        with self.assertRaises(ConfirmatoryDataError):
            paired_permutation([])


class BootstrapAndTostTests(unittest.TestCase):
    def test_constant_diffs_give_degenerate_ci(self) -> None:
        result = paired_bootstrap_ci([0.1, 0.1, 0.1], n_resamples=200, seed=1)
        self.assertAlmostEqual(result["low"], 0.1)
        self.assertAlmostEqual(result["high"], 0.1)
        self.assertTrue(result["excludes_zero"])

    def test_tost_passes_inside_margin(self) -> None:
        result = tost_bootstrap(
            [0.02, 0.01, 0.03, 0.0], margin=0.05, n_resamples=500, seed=2
        )
        self.assertTrue(result["equivalent"])
        self.assertLess(result["p_tost"], 0.05)

    def test_tost_fails_outside_margin(self) -> None:
        result = tost_bootstrap(
            [0.2, 0.2, 0.2, 0.2], margin=0.05, n_resamples=500, seed=3
        )
        self.assertFalse(result["equivalent"])
        self.assertEqual(result["p_upper"], 1.0)

    def test_invalid_margin_rejected(self) -> None:
        with self.assertRaises(ConfirmatoryDataError):
            tost_bootstrap([0.0], margin=0.0)


class UnitValidationTests(unittest.TestCase):
    def test_legacy_arm_rejected(self) -> None:
        with self.assertRaisesRegex(ConfirmatoryDataError, "R5 arms"):
            UnitResult("t1", "A1", 0, "repair_opportunity", True, True, True)

    def test_terminal_requires_pass_at_3(self) -> None:
        with self.assertRaisesRegex(ConfirmatoryDataError, "implies pass_at_3"):
            UnitResult("t1", "C1_RAW_ERROR", 0, "repair_opportunity", False, False, True)

    def test_excluded_split_rejected(self) -> None:
        units = make_units(TASKS, "C2_DIAG_ROUTED")
        polluted = [
            UnitResult(
                "p1", "C2_DIAG_ROUTED", 0, "repair_opportunity", True, True, True,
                split="pilot",
            )
        ]
        with self.assertRaisesRegex(ConfirmatoryDataError, "excluded split"):
            assert_confirmatory_units(units + polluted)

    def test_incomplete_repeat_set_rejected(self) -> None:
        units = [
            UnitResult("t1", "C1_RAW_ERROR", repeat, "repair_opportunity", False, False, False)
            for repeat in (0, 1)
        ]
        with self.assertRaisesRegex(ConfirmatoryDataError, "exactly 3 repeats"):
            assert_confirmatory_units(units)

    def test_duplicate_unit_rejected(self) -> None:
        units = make_units({"t1": (False, False, False)}, "C1_RAW_ERROR")
        with self.assertRaisesRegex(ConfirmatoryDataError, "duplicate unit"):
            assert_confirmatory_units(units + [units[0]])

    def test_task_score_is_repeat_mean(self) -> None:
        units = make_units(TASKS, "C2_DIAG_ROUTED")
        scores = task_scores(units, "C2_DIAG_ROUTED")
        self.assertAlmostEqual(scores["t1"], 1.0)
        self.assertAlmostEqual(scores["t2"], 2 / 3)
        self.assertAlmostEqual(scores["t3"], 1 / 3)
        self.assertAlmostEqual(scores["t4"], 0.0)


class PrimaryAnalysisTests(unittest.TestCase):
    def _units(self) -> list[UnitResult]:
        return (
            make_units(TASKS, "C2_DIAG_ROUTED")
            + make_units(ZERO, "C1_RAW_ERROR")
            + make_units(C2C, "C2C_DIAG_FORCED_C")
        )

    def test_primary_attaches_holm_for_both_hypotheses(self) -> None:
        result = analyze_primary(self._units(), iterations=200, n_resamples=200)
        self.assertEqual(result["stratum"], "repair_opportunity")
        names = set(result["comparisons"])
        self.assertEqual(
            names,
            {
                "C2_DIAG_ROUTED_vs_C1_RAW_ERROR",
                "C2C_DIAG_FORCED_C_vs_C1_RAW_ERROR",
            },
        )
        for name, comparison in result["comparisons"].items():
            self.assertIn("holm", comparison)
            self.assertEqual(comparison["holm"]["p"], result["holm"][name]["p"])
            self.assertIn("tost", comparison)
            self.assertIn("bootstrap_ci", comparison)

    def test_primary_rejects_ceiling_stratum(self) -> None:
        units = (
            make_units(TASKS, "C2_DIAG_ROUTED")
            + make_units(ZERO, "C1_RAW_ERROR")
            + make_units(C2C, "C2C_DIAG_FORCED_C")
        )
        from mathlang.r5_analysis import compare_stratum

        with self.assertRaisesRegex(ConfirmatoryDataError, "repair-opportunity"):
            compare_stratum(units, "C2_DIAG_ROUTED", "C1_RAW_ERROR", stratum="ceiling")

    def test_primary_requires_two_comparisons(self) -> None:
        with self.assertRaises(ConfirmatoryDataError):
            analyze_primary(self._units(), comparisons=(("C2_DIAG_ROUTED", "C1_RAW_ERROR"),))

    def test_missing_task_breaks_pairing(self) -> None:
        units = (
            make_units(TASKS, "C2_DIAG_ROUTED")
            + make_units({task: ZERO[task] for task in ("t1", "t2", "t3")}, "C1_RAW_ERROR")
        )
        with self.assertRaisesRegex(ConfirmatoryDataError, "same tasks"):
            analyze_primary(
                units,
                comparisons=(
                    ("C2_DIAG_ROUTED", "C1_RAW_ERROR"),
                    ("C2_DIAG_ROUTED", "C1_RAW_ERROR"),
                ),
            )


class TaskStratumTests(unittest.TestCase):
    def _baseline(self, task_id: str, first_pass: tuple[bool, bool, bool],
                  terminal: tuple[bool, bool, bool]) -> list[UnitResult]:
        return [
            UnitResult(
                task_id,
                "C1_RAW_ERROR",
                repeat,
                "repair_opportunity",
                first_pass_success=first_pass[repeat],
                pass_at_3=terminal[repeat],
                terminal_success=terminal[repeat],
            )
            for repeat in range(3)
        ]

    def test_ceiling_requires_first_pass_success_in_all_repeats(self) -> None:
        units = (
            self._baseline("clear", (True, True, True), (True, True, True))
            + self._baseline("repair", (False, True, True), (True, True, True))
        )
        strata = repair_opportunity_tasks(units)
        self.assertEqual(strata["clear"], "ceiling")
        self.assertEqual(strata["repair"], "repair_opportunity")

    def test_declared_stratum_mismatch_is_rejected(self) -> None:
        units = self._baseline("clear", (True, True, True), (True, True, True))
        with self.assertRaisesRegex(ConfirmatoryDataError, "baseline outcomes"):
            enforce_task_strata(units)

    def test_primary_rejects_mislabelled_ceiling_task(self) -> None:
        base = self._baseline("clear", (True, True, True), (True, True, True))
        treated = [
            UnitResult(
                "clear",
                "C2_DIAG_ROUTED",
                repeat,
                "repair_opportunity",
                True,
                True,
                True,
            )
            for repeat in range(3)
        ]
        forced = [
            UnitResult(
                "clear",
                "C2C_DIAG_FORCED_C",
                repeat,
                "repair_opportunity",
                True,
                True,
                True,
            )
            for repeat in range(3)
        ]
        with self.assertRaisesRegex(ConfirmatoryDataError, "baseline outcomes"):
            analyze_primary(base + treated + forced, iterations=10, n_resamples=10)


class CeilingAndMetricsTests(unittest.TestCase):
    def test_ceiling_control_reports_deviations(self) -> None:
        units = [
            UnitResult(
                task_id=f"c{index}",
                arm_spec_id=arm,
                repeat=repeat,
                stratum="ceiling",
                first_pass_success=(index != 1),
                pass_at_3=True,
                terminal_success=True,
                attempts=2 if index == 1 else 1,
            )
            for index in range(3)
            for arm in ("C1_RAW_ERROR", "C2_DIAG_ROUTED")
            for repeat in (0, 1, 2)
        ]
        result = analyze_ceiling_control(units)
        self.assertEqual(result["deviation_count"], 6)
        self.assertEqual(
            {row["task_id"] for row in result["deviations"]}, {"c1"}
        )

    def test_success_metrics_hand_values(self) -> None:
        units = make_units(TASKS, "C2_DIAG_ROUTED")
        metrics = success_metrics(units)["C2_DIAG_ROUTED"]
        self.assertEqual(metrics["n_units"], 12)
        self.assertAlmostEqual(metrics["pass_at_3_rate"], 6 / 12)
        self.assertAlmostEqual(metrics["first_pass_rate"], 6 / 12)
        self.assertAlmostEqual(metrics["terminal_success_rate"], 6 / 12)
        self.assertAlmostEqual(metrics["terminal_missed_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
