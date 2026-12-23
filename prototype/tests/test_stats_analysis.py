"""Tests for the paired significance layer (stats_analysis)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import stats_analysis as sa


class TestMcNemarExact(unittest.TestCase):
    def test_known_values(self) -> None:
        # 2*(1/2)^n 当 min(b,c)=0
        self.assertAlmostEqual(sa.mcnemar_exact(2, 0), 0.5, places=10)
        self.assertAlmostEqual(sa.mcnemar_exact(5, 0), 0.0625, places=10)
        self.assertAlmostEqual(sa.mcnemar_exact(6, 0), 0.03125, places=10)
        self.assertAlmostEqual(sa.mcnemar_exact(9, 0), 0.00390625, places=10)

    def test_no_discordant_pairs_is_one(self) -> None:
        self.assertEqual(sa.mcnemar_exact(0, 0), 1.0)

    def test_symmetric(self) -> None:
        self.assertAlmostEqual(sa.mcnemar_exact(7, 1), sa.mcnemar_exact(1, 7))

    def test_p_bounded_and_monotonic(self) -> None:
        p_prev = 1.0
        for b in range(1, 15):
            p = sa.mcnemar_exact(b, 0)
            self.assertLessEqual(p, p_prev)
            self.assertGreaterEqual(p, 0.0)
            p_prev = p

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            sa.mcnemar_exact(-1, 3)


class TestDiscordantCounts(unittest.TestCase):
    def test_counts(self) -> None:
        # 题:   1     2     3     4
        a = [False, False, True, True]
        b = [True, False, False, True]
        # b(救回)=题1, c(毁掉)=题3
        self.assertEqual(sa.discordant_counts(a, b), (1, 1))

    def test_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            sa.discordant_counts([True], [True, False])


class TestBootstrapCI(unittest.TestCase):
    def test_diff_and_ci_structure(self) -> None:
        a = [False] * 5 + [True] * 5
        b = [False] * 3 + [True] * 7
        ci = sa.bootstrap_rate_diff_ci(a, b, n_resamples=2000, seed=1)
        self.assertAlmostEqual(ci["arm_b_minus_arm_a"], 0.2, places=6)
        self.assertLessEqual(ci["low"], ci["arm_b_minus_arm_a"])
        self.assertGreaterEqual(ci["high"], ci["arm_b_minus_arm_a"])
        self.assertTrue(0 <= ci["low"] <= 1)
        self.assertTrue(0 <= ci["high"] <= 1)

    def test_deterministic_with_seed(self) -> None:
        a = [True, False, True, False] * 4
        b = [False, True, True, False] * 4
        r1 = sa.bootstrap_rate_diff_ci(a, b, n_resamples=500, seed=42)
        r2 = sa.bootstrap_rate_diff_ci(a, b, n_resamples=500, seed=42)
        self.assertEqual(r1, r2)

    def test_identical_arms_ci_collapses_to_zero(self) -> None:
        a = [True, False, True, False]
        ci = sa.bootstrap_rate_diff_ci(a, a, n_resamples=1000, seed=7)
        self.assertEqual(ci["arm_b_minus_arm_a"], 0.0)
        self.assertEqual(ci["low"], 0.0)
        self.assertEqual(ci["high"], 0.0)
        self.assertFalse(ci["excludes_zero"])

    def test_validations(self) -> None:
        with self.assertRaises(ValueError):
            sa.bootstrap_rate_diff_ci([], [])
        with self.assertRaises(ValueError):
            sa.bootstrap_rate_diff_ci([True], [True], n_resamples=0)
        with self.assertRaises(ValueError):
            sa.bootstrap_rate_diff_ci([True], [True], alpha=1.0)


class TestHolmAdjust(unittest.TestCase):
    def test_holm_values(self) -> None:
        p = {"a": 0.01, "b": 0.02, "c": 0.03}
        out = sa.holm_adjust(p)
        # 排序 a,b,c -> 0.03,0.04,0.03 -> running 单调: 0.03,0.04,0.04
        self.assertAlmostEqual(out["a"]["p_holm"], 0.03)
        self.assertAlmostEqual(out["b"]["p_holm"], 0.04)
        self.assertAlmostEqual(out["c"]["p_holm"], 0.04)

    def test_significant_flag(self) -> None:
        # m=2: step-down 阈值依次为 0.05/2、0.05；故 0.04 在第 2 位仍显著。
        out = sa.holm_adjust({"strong": 0.001, "weak": 0.04})
        self.assertTrue(out["strong"]["significant"])
        self.assertTrue(out["weak"]["significant"])
        out2 = sa.holm_adjust({"strong": 0.001, "weak": 0.06})
        self.assertTrue(out2["strong"]["significant"])
        self.assertFalse(out2["weak"]["significant"])

    def test_alpha_parameter(self) -> None:
        out = sa.holm_adjust({"x": 0.03}, alpha=0.10)
        self.assertTrue(out["x"]["significant"])

    def test_invalid_p(self) -> None:
        with self.assertRaises(ValueError):
            sa.holm_adjust({"x": 1.5})

    def test_empty(self) -> None:
        self.assertEqual(sa.holm_adjust({}), {})


class TestCompareArms(unittest.TestCase):
    def _doc(self, baseline: list[bool], rollback: list[bool]) -> dict:
        def recs(flags: list[bool]) -> list[dict]:
            return [
                {"name": f"t{i}", "status": "verified" if ok else "failed"}
                for i, ok in enumerate(flags)
            ]
        return {
            "dataset": "synthetic.jsonl",
            "task_results": {"baseline": recs(baseline), "rollback": recs(rollback)},
        }

    def test_end_to_end(self) -> None:
        doc = self._doc(
            [True, False, True, False, True, False],
            [True, True, True, False, False, False],
        )
        out = sa.compare_arms(doc, "baseline", "rollback", n_resamples=1000, seed=3)
        self.assertEqual(out["n_tasks"], 6)
        self.assertEqual(out["b_recovered"], 1)
        self.assertEqual(out["c_lost"], 1)
        self.assertEqual(out["mcnemar"]["p"], 1.0)

    def test_missing_arm(self) -> None:
        with self.assertRaises(ValueError):
            sa.compare_arms(self._doc([True], [True]), "baseline", "full")

    def test_mismatched_task_sets(self) -> None:
        doc = {
            "task_results": {
                "baseline": [{"name": "a", "status": "verified"}],
                "rollback": [{"name": "b", "status": "failed"}],
            }
        }
        with self.assertRaises(ValueError):
            sa.compare_arms(doc, "baseline", "rollback")

    def test_duplicate_name_rejected(self) -> None:
        doc = {
            "task_results": {
                "a": [{"name": "x", "status": "verified"}, {"name": "x", "status": "failed"}],
                "b": [{"name": "x", "status": "failed"}, {"name": "y", "status": "verified"}],
            }
        }
        with self.assertRaises(ValueError):
            sa.compare_arms(doc, "a", "b")


class TestRealResults(unittest.TestCase):
    def test_8192_smoke_result_reproduces_p_half(self) -> None:
        path = Path(__file__).resolve().parent.parent / "results_8192_20261127.json"
        if not path.exists():
            self.skipTest("real results file not present")
        doc = sa.load_document(path)
        out = sa.compare_arms(doc, "baseline", "rollback", n_resamples=2000, seed=9)
        self.assertEqual(out["n_tasks"], 13)
        self.assertEqual((out["b_recovered"], out["c_lost"]), (2, 0))
        self.assertAlmostEqual(out["mcnemar"]["p"], 0.5, places=10)
        self.assertFalse(out["mcnemar"]["significant_at_0_05"])
        self.assertFalse(out["bootstrap_ci"]["excludes_zero"])


class TestFiveArmDirectories(unittest.TestCase):
    def _write_arm(
        self,
        directory: Path,
        arm: str,
        seed: int,
        statuses: list[bool],
    ) -> None:
        document = {
            arm: {
                "arm": arm,
                "seed": seed,
                "compile_pass_rate": f"{sum(statuses) / len(statuses) * 100:.1f}%",
            },
            "task_results": {
                arm: [
                    {"name": f"t{index}", "status": "verified" if ok else "failed"}
                    for index, ok in enumerate(statuses)
                ]
            },
        }
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"seed_{seed}_{arm}.json").write_text(
            json.dumps(document),
            encoding="utf-8",
        )

    def test_dev_report_runs_all_five_arm_paired_tests(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            patterns = {
                "baseline": [False, False],
                "retry_only": [True, False],
                "symbols_only": [True, True],
                "critic_gate_only": [False, True],
                "full": [True, True],
            }
            for arm, statuses in patterns.items():
                self._write_arm(root, arm, 42, statuses)

            report = sa.build_dev_report(root, seed=42, n_resamples=100, bootstrap_seed=7)

        self.assertEqual(report["title"], sa.DEV_NOTE)
        self.assertEqual(report["n_tasks"], 2)
        self.assertEqual(len(report["pairwise"]), 10)
        self.assertEqual(len(report["baseline_comparisons"]), 4)
        full_vs_baseline = report["pairwise"]["full_vs_baseline"]
        self.assertEqual((full_vs_baseline["b_recovered"], full_vs_baseline["c_lost"]), (2, 0))
        self.assertEqual(full_vs_baseline["mcnemar"]["p"], 0.5)
        self.assertEqual(full_vs_baseline["bootstrap_ci"]["n_resamples"], 100)

    def test_smoke_report_computes_mean_and_range_across_three_seeds(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            patterns = {
                "baseline": {
                    42: [False, False],
                    43: [True, False],
                    44: [True, True],
                },
                "retry_only": {
                    42: [True, False],
                    43: [True, False],
                    44: [True, True],
                },
                "symbols_only": {
                    42: [True, True],
                    43: [True, True],
                    44: [True, True],
                },
                "critic_gate_only": {
                    42: [False, True],
                    43: [False, True],
                    44: [True, True],
                },
                "full": {
                    42: [True, False],
                    43: [True, False],
                    44: [True, True],
                },
            }
            for arm, seeded in patterns.items():
                for seed, statuses in seeded.items():
                    self._write_arm(root, arm, seed, statuses)

            report = sa.build_smoke_report(root, seeds=[42, 43, 44])

        self.assertEqual(report["seeds"], [42, 43, 44])
        self.assertAlmostEqual(report["arms"]["baseline"]["mean_pass_rate"], 0.5)
        self.assertAlmostEqual(report["arms"]["baseline"]["pass_rate_range"], 1.0)
        self.assertAlmostEqual(report["arms"]["full"]["mean_pass_rate"], 2 / 3, places=6)
        self.assertAlmostEqual(report["arms"]["full"]["pass_rate_range"], 0.5)

    def test_directory_cli_and_markdown_include_variance_warning(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dev_dir = root / "dev"
            smoke_dir = root / "smoke"
            for arm in sa.FIVE_ARMS:
                self._write_arm(dev_dir, arm, 42, [True, False])
                for seed in (42, 43, 44):
                    self._write_arm(smoke_dir, arm, seed, [True, False])
            output = root / "report.json"
            rc = sa.main(
                [
                    "--dev-dir",
                    str(dev_dir),
                    "--smoke-dir",
                    str(smoke_dir),
                    "--resamples",
                    "100",
                    "--output",
                    str(output),
                ]
            )
            report = json.loads(output.read_text(encoding="utf-8"))
            markdown = sa._markdown_report(report)

        self.assertEqual(rc, 0)
        self.assertIn(sa.DEV_NOTE, report["dev"]["title"])
        self.assertIn(sa.DEV_NOTE, markdown)
        self.assertIn("Smoke 跨 seed", markdown)


    def test_markdown_dev_only_skips_missing_smoke(self) -> None:
        report = {
            "dev": {
                "title": sa.DEV_NOTE,
                "seed": 42,
                "n_resamples": 100,
                "arm_pass_rates": {"baseline": 0.5, "full": 1.0},
                "pairwise": {
                    "full_vs_baseline": {
                        "mcnemar": {"p": 0.5},
                        "bootstrap_ci": {"low": -0.5, "high": 0.5},
                    }
                },
                "holm": {"full_vs_baseline": {"p_holm": 1.0}},
            }
        }

        markdown = sa._markdown_report(report)

        self.assertIn("Dev seed：42", markdown)
        self.assertIn("| full | 100.0% |", markdown)
        self.assertNotIn("# Smoke", markdown)
        self.assertNotIn("| Arm | 各 seed 通过率 |", markdown)

    def test_markdown_smoke_only_skips_missing_dev(self) -> None:
        report = {
            "smoke": {
                "title": "Smoke 跨 seed 通过率均值与极差",
                "arms": {
                    "baseline": {
                        "per_seed_pass_rate": {"42": 0.5, "43": 1.0},
                        "mean_pass_rate": 0.75,
                        "pass_rate_range": 0.5,
                    }
                },
            }
        }

        markdown = sa._markdown_report(report)

        self.assertIn("Smoke 跨 seed", markdown)
        self.assertIn("42: 50.0%, 43: 100.0%", markdown)
        self.assertNotIn("Dev seed", markdown)

    def test_markdown_empty_or_missing_sections_degrade_gracefully(self) -> None:
        for report in ({}, {"dev": {}}, {"smoke": {}}, {"dev": None, "smoke": None}):
            with self.subTest(report=report):
                self.assertEqual(
                    sa._markdown_report(report),
                    "No data available for this suite",
                )

        markdown = sa._markdown_report(
            {
                "dev": {},
                "smoke": {
                    "title": "Smoke 跨 seed 通过率均值与极差",
                    "arms": {
                        "full": {
                            "per_seed_pass_rate": {"42": 1.0},
                            "mean_pass_rate": 1.0,
                            "pass_rate_range": 0.0,
                        }
                    },
                },
            }
        )
        self.assertIn("Smoke 跨 seed", markdown)
        self.assertNotIn("Dev seed", markdown)

    def test_markdown_incomplete_nested_section_does_not_raise_key_error(self) -> None:
        markdown = sa._markdown_report(
            {
                "dev": {"title": "Incomplete Dev"},
                "smoke": {"title": "Incomplete Smoke", "arms": {}},
            }
        )
        self.assertIn("Incomplete Dev", markdown)
        self.assertIn("Incomplete Smoke", markdown)
        self.assertIn("No data available for this suite", markdown)

    def test_cli_markdown_suite_separation(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dev_dir = root / "dev"
            smoke_dir = root / "smoke"
            for arm in sa.FIVE_ARMS:
                self._write_arm(dev_dir, arm, 42, [True, False])
                for seed in (42, 43, 44):
                    self._write_arm(smoke_dir, arm, seed, [True, False])

            dev_output = root / "dev.md"
            smoke_output = root / "smoke.md"
            self.assertEqual(
                sa.main(
                    [
                        "--suite", "dev",
                        "--format", "markdown",
                        "--dev-dir", str(dev_dir),
                        "--smoke-dir", str(smoke_dir),
                        "--resamples", "100",
                        "--output", str(dev_output),
                    ]
                ),
                0,
            )
            self.assertEqual(
                sa.main(
                    [
                        "--suite", "smoke",
                        "--format", "markdown",
                        "--dev-dir", str(dev_dir),
                        "--smoke-dir", str(smoke_dir),
                        "--output", str(smoke_output),
                    ]
                ),
                0,
            )
            dev_markdown = dev_output.read_text(encoding="utf-8")
            smoke_markdown = smoke_output.read_text(encoding="utf-8")

        self.assertIn("Dev seed", dev_markdown)
        self.assertNotIn("# Smoke", dev_markdown)
        self.assertNotIn("| Arm | 各 seed 通过率 |", dev_markdown)
        self.assertIn("Smoke 跨 seed", smoke_markdown)
        self.assertNotIn("Dev seed", smoke_markdown)

    def test_combined_markdown_with_only_dev_data(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dev_dir = root / "dev"
            empty_smoke_dir = root / "missing-smoke"
            for arm in sa.FIVE_ARMS:
                self._write_arm(dev_dir, arm, 42, [True, False])
            output = root / "combined.md"

            rc = sa.main(
                [
                    "--suite", "combined",
                    "--format", "markdown",
                    "--dev-dir", str(dev_dir),
                    "--smoke-dir", str(empty_smoke_dir),
                    "--resamples", "100",
                    "--output", str(output),
                ]
            )
            markdown = output.read_text(encoding="utf-8")

        self.assertEqual(rc, 0)
        self.assertIn("Dev seed", markdown)
        self.assertNotIn("# Smoke", markdown)
        self.assertNotIn("| Arm | 各 seed 通过率 |", markdown)


class TestCLI(unittest.TestCase):
    def test_cli_writes_report(self) -> None:
        doc = {
            "task_results": {
                "baseline": [
                    {"name": "t1", "status": "failed"},
                    {"name": "t2", "status": "verified"},
                ],
                "full": [
                    {"name": "t1", "status": "verified"},
                    {"name": "t2", "status": "verified"},
                ],
            }
        }
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            src = Path(tmp) / "in.json"
            dst = Path(tmp) / "out.json"
            src.write_text(json.dumps(doc), encoding="utf-8")
            rc = sa.main([str(src), "--arm-a", "baseline", "--arm-b", "full",
                          "--resamples", "100", "--output", str(dst)])
            self.assertEqual(rc, 0)
            report = json.loads(dst.read_text(encoding="utf-8"))
            self.assertIn("full_vs_baseline", report["pairwise"])

    def test_cli_all_pairs_with_holm(self) -> None:
        doc = {
            "task_results": {
                "baseline": [{"name": "t1", "status": "failed"}, {"name": "t2", "status": "verified"}],
                "symbols_only": [{"name": "t1", "status": "failed"}, {"name": "t2", "status": "verified"}],
                "full": [{"name": "t1", "status": "verified"}, {"name": "t2", "status": "verified"}],
            }
        }
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            src = Path(tmp) / "in.json"
            dst = Path(tmp) / "out.json"
            src.write_text(json.dumps(doc), encoding="utf-8")
            rc = sa.main([str(src), "--all-pairs", "--resamples", "100", "--output", str(dst)])
            self.assertEqual(rc, 0)
            report = json.loads(dst.read_text(encoding="utf-8"))
            self.assertEqual(len(report["pairwise"]), math.comb(3, 2))
            self.assertEqual(len(report["holm"]), math.comb(3, 2))


if __name__ == "__main__":
    unittest.main()
