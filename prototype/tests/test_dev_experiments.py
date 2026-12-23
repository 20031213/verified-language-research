from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tools.run_dev_experiments import (
    ARM_BUDGET_MS,
    DATASET,
    MAX_TOKENS,
    OUT_DIR,
    ROOT,
    SEEDS,
    WORK_DIR,
    ArmBudgetExceeded,
    aggregate_runs,
    build_command,
    format_markdown,
    main,
    read_run_metrics,
    resolve_dataset,
    run_experiments,
)


class DevExperimentRunnerTests(unittest.TestCase):
    def test_build_command_passes_dataset_arm_seed_and_lean_paths(self) -> None:
        command = build_command(
            dataset=Path("F:/data/dev.jsonl"),
            output=Path("F:/out/seed_42_baseline.json"),
            arm="baseline",
            seed=42,
            project_dir=Path("mathlib-project"),
            toolchain_bin=Path("D:/Lean4/lean-4.36.0-windows/bin"),
        )

        self.assertEqual(
            command,
            [
                sys.executable,
                "-u",
                str(ROOT / "eval_pipeline.py"),
                "--mode",
                "baseline",
                "--seed",
                "42",
                "--dataset",
                "F:/data/dev.jsonl",
                "--output",
                "F:/out/seed_42_baseline.json",
                "--no-overwrite",
                "--project-dir",
                "mathlib-project",
                "--toolchain-bin",
                "D:/Lean4/lean-4.36.0-windows/bin",
                "--work-dir",
                WORK_DIR.as_posix(),
                "--max-tokens",
                "16384",
            ],
        )
        self.assertEqual(MAX_TOKENS, 16384)

    def test_build_command_forwards_explicit_max_tokens(self) -> None:
        command = build_command(
            dataset=Path("F:/data/dev.jsonl"),
            output=Path("F:/out/seed_42_baseline.json"),
            arm="baseline",
            seed=42,
            project_dir=Path("mathlib-project"),
            toolchain_bin=Path("D:/Lean4/lean-4.36.0-windows/bin"),
            max_tokens=8192,
        )

        self.assertEqual(command[command.index("--max-tokens") + 1], "8192")

    def test_default_experiment_paths_stay_inside_workspace(self) -> None:
        self.assertEqual(ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(DATASET, "datasets/minif2f_dev.jsonl")
        self.assertEqual(SEEDS, (42,))
        self.assertEqual(ARM_BUDGET_MS, 7200000)
        self.assertEqual(OUT_DIR, ROOT / "results" / "exp_dev_5arm")
        self.assertEqual(WORK_DIR, ROOT / "results" / "mathlang_lean")

    def test_read_run_metrics_uses_summary_then_record_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            output = root / "seed_42_baseline.json"
            output.write_text(
                json.dumps(
                    {
                        "baseline": {
                            "arm": "baseline",
                            "seed": 42,
                            "compile_pass_rate": "50.0%",
                            "avg_attempts": 1.5,
                            "total_tokens": 120,
                        },
                        "task_results": {
                            "baseline": [
                                {"status": "verified", "elapsed_ms_total": 100},
                                {"status": "failed", "elapsed_ms_total": 200},
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )

            metrics = read_run_metrics(output, arm="baseline", seed=42)

            self.assertEqual(metrics.pass_rate, 0.5)
            self.assertEqual(metrics.total_tokens, 120)
            self.assertEqual(metrics.avg_attempts, 1.5)
            self.assertEqual(metrics.elapsed_ms_total, 300)

            output.write_text(
                json.dumps(
                    {
                        "baseline": {"arm": "baseline", "seed": 42},
                        "task_results": {
                            "baseline": [
                                {
                                    "status": "verified",
                                    "tokens": 10,
                                    "attempts": 1,
                                    "elapsed_ms_total": 40,
                                },
                                {
                                    "status": "verified",
                                    "tokens": 20,
                                    "attempts": 3,
                                    "elapsed_ms_total": 60,
                                },
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )

            fallback = read_run_metrics(output, arm="baseline", seed=42)

            self.assertEqual(fallback.pass_rate, 1.0)
            self.assertEqual(fallback.total_tokens, 30)
            self.assertEqual(fallback.avg_attempts, 2.0)
            self.assertEqual(fallback.elapsed_ms_total, 100)
    def test_existing_output_is_skipped_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "dev.jsonl"
            dataset.write_text('{"name": "one"}\n', encoding="utf-8")
            out_dir = root / "out"
            out_dir.mkdir()
            existing = out_dir / "seed_42_baseline.json"
            original = json.dumps(
                {
                    "baseline": {
                        "arm": "baseline",
                        "seed": 42,
                        "compile_pass_rate": "100.0%",
                        "avg_attempts": 1.0,
                        "total_tokens": 10,
                        "elapsed_ms_total": 100,
                    }
                }
            )
            existing.write_text(original, encoding="utf-8")
            calls: list[list[str]] = []

            def fake_run(
                command: list[str], *, check: bool, capture_output: bool
            ) -> subprocess.CompletedProcess[str]:
                self.assertFalse(check)
                self.assertFalse(capture_output)
                calls.append(command)
                seed = int(command[command.index("--seed") + 1])
                output = Path(command[command.index("--output") + 1])
                output.write_text(
                    json.dumps(
                        {
                            "baseline": {
                                "arm": "baseline",
                                "seed": seed,
                                "compile_pass_rate": "0.0%",
                                "avg_attempts": 2.0,
                                "total_tokens": 20,
                                "elapsed_ms_total": 200,
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(command, 0)

            stdout = StringIO()
            with (
                patch("tools.run_dev_experiments.subprocess.run", side_effect=fake_run),
                redirect_stdout(stdout),
            ):
                run_experiments(
                    dataset=dataset,
                    out_dir=out_dir,
                    project_dir=root / "project",
                    toolchain_bin=root / "toolchain",
                    arms=("baseline",),
                    seeds=(42, 43),
                )

            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][calls[0].index("--seed") + 1], "43")
            self.assertEqual(existing.read_text(encoding="utf-8"), original)
            self.assertIn("SKIP", stdout.getvalue())
            self.assertIn("arm=baseline", stdout.getvalue())
            self.assertIn("seed=43", stdout.getvalue())
            self.assertIn("🚀 开始运行 Arm: baseline | Seed: 43", stdout.getvalue())
            self.assertIn("✅ 完成 Arm: baseline | 耗时:", stdout.getvalue())
            self.assertIn("-" * 50, stdout.getvalue())
            self.assertEqual(calls[0][calls[0].index("--max-tokens") + 1], "16384")

    def test_arm_budget_accumulates_across_seeds_and_stops_later_arms(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            for seed in (42, 43):
                (out_dir / f"seed_{seed}_baseline.json").write_text(
                    json.dumps(
                        {
                            "baseline": {
                                "arm": "baseline",
                                "seed": seed,
                                "compile_pass_rate": "100.0%",
                                "avg_attempts": 1.0,
                                "total_tokens": 10,
                                "elapsed_ms_total": 400,
                            }
                        }
                    ),
                    encoding="utf-8",
                )

            with (
                patch("tools.run_dev_experiments.subprocess.run") as run,
                redirect_stdout(StringIO()),
                self.assertRaisesRegex(ArmBudgetExceeded, "800ms > 700ms"),
            ):
                run_experiments(
                    dataset=root / "dev.jsonl",
                    out_dir=out_dir,
                    project_dir=root / "project",
                    toolchain_bin=root / "toolchain",
                    arms=("baseline", "full"),
                    seeds=(42, 43),
                    arm_budget_ms=700,
                )

            run.assert_not_called()
            self.assertFalse((out_dir / "seed_42_full.json").exists())
    def test_aggregate_runs_prints_markdown_averages_across_seeds(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            out_dir = Path(tmp)
            values = {
                42: ("50.0%", 100, 1.0),
                43: ("100.0%", 200, 3.0),
            }
            for seed, (pass_rate, tokens, attempts) in values.items():
                (out_dir / f"seed_{seed}_baseline.json").write_text(
                    json.dumps(
                        {
                            "baseline": {
                                "arm": "baseline",
                                "seed": seed,
                                "compile_pass_rate": pass_rate,
                                "avg_attempts": attempts,
                                "total_tokens": tokens,
                                "elapsed_ms_total": 10,
                            }
                        }
                    ),
                    encoding="utf-8",
                )

            summaries = aggregate_runs(
                out_dir,
                arms=("baseline",),
                seeds=(42, 43),
            )
            markdown = format_markdown(summaries)

            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0].seed_count, 2)
            self.assertAlmostEqual(summaries[0].avg_pass_rate, 0.75)
            self.assertAlmostEqual(summaries[0].avg_total_tokens, 150.0)
            self.assertAlmostEqual(summaries[0].avg_attempts, 2.0)
            self.assertEqual(
                markdown,
                "| Arm | Seeds | 平均通过率 | 平均 Token 消耗 | 平均尝试次数 |\n"
                "| --- | ---: | ---: | ---: | ---: |\n"
                "| baseline | 2 | 75.0% | 150.0 | 2.000 |",
            )
    def test_aggregate_runs_rejects_mixed_confidence_calibration_configs(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            out_dir = Path(tmp)
            for seed, calibration in (
                (42, None),
                (
                    43,
                    {
                        "method": "theorem_statement_self_consistency",
                        "samples": 3,
                    },
                ),
            ):
                summary = {
                    "arm": "critic_gate_only",
                    "seed": seed,
                    "compile_pass_rate": "100.0%",
                    "avg_attempts": 1.0,
                    "total_tokens": 10,
                    "elapsed_ms_total": 10,
                }
                if calibration is not None:
                    summary["confidence_calibration"] = calibration
                (out_dir / f"seed_{seed}_critic_gate_only.json").write_text(
                    json.dumps({"critic_gate_only": summary}),
                    encoding="utf-8",
                )

            with self.assertRaisesRegex(
                ValueError,
                "inconsistent confidence_calibration.*separate --out-dir",
            ):
                aggregate_runs(
                    out_dir,
                    arms=("critic_gate_only",),
                    seeds=(42, 43),
                )

    def test_resolve_dataset_prefers_requested_name_then_explicit_fallback(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            datasets = root / "datasets"
            datasets.mkdir()
            fallback = datasets / "minif2f_dev.jsonl"
            fallback.write_text('{"name": "one"}\n', encoding="utf-8")
            stdout = StringIO()
            with (
                patch("tools.run_dev_experiments.ROOT", root),
                redirect_stdout(stdout),
            ):
                resolved = resolve_dataset("datasets/minif2f_dev_45.jsonl")

            self.assertEqual(resolved, fallback)
            self.assertIn("WARNING", stdout.getvalue())
            self.assertIn("minif2f_dev.jsonl", stdout.getvalue())

            requested = datasets / "minif2f_dev_45.jsonl"
            requested.write_text('{"name": "one"}\n', encoding="utf-8")
            with patch("tools.run_dev_experiments.ROOT", root):
                self.assertEqual(
                    resolve_dataset("datasets/minif2f_dev_45.jsonl"),
                    requested,
                )
    def test_default_dataset_resolves_without_fallback_warning(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            datasets = root / "datasets"
            datasets.mkdir()
            dataset = datasets / "minif2f_dev.jsonl"
            dataset.write_text('{"name": "one"}\n', encoding="utf-8")
            stdout = StringIO()
            with (
                patch("tools.run_dev_experiments.ROOT", root),
                redirect_stdout(stdout),
            ):
                resolved = resolve_dataset(DATASET)

            self.assertEqual(resolved, dataset)
            self.assertNotIn("WARNING", stdout.getvalue())

    def test_main_passes_seed_list_and_arm_budget_to_runner(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "dev.jsonl"
            dataset.write_text('{"name": "one"}\n', encoding="utf-8")
            project = root / "project"
            project.mkdir()
            toolchain = root / "toolchain"
            toolchain.mkdir()
            (root / "out").mkdir()
            with (
                patch("tools.run_dev_experiments.ARMS", ("baseline", "full")),
                patch("tools.run_dev_experiments.run_experiments") as run,
                patch(
                    "tools.run_dev_experiments.aggregate_runs",
                    return_value=[],
                ),
                redirect_stdout(StringIO()),
            ):
                exit_code = main(
                    [
                        "--dataset",
                        str(dataset),
                        "--out-dir",
                        str(root / "out"),
                        "--project-dir",
                        str(project),
                        "--toolchain-bin",
                        str(toolchain),
                        "--seeds",
                        "42",
                        "43",
                        "--arm-budget-ms",
                        "7200000",
                        "--max-tokens",
                        "16384",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(run.call_args.kwargs["seeds"], [42, 43])
            self.assertEqual(run.call_args.kwargs["arm_budget_ms"], 7200000)
            self.assertEqual(run.call_args.kwargs["max_tokens"], 16384)

    def test_main_writes_and_prints_final_markdown_summary(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "dev.jsonl"
            dataset.write_text('{"name": "one"}\n', encoding="utf-8")
            project = root / "project"
            project.mkdir()
            toolchain = root / "toolchain"
            toolchain.mkdir()
            out_dir = root / "out"
            out_dir.mkdir()
            (out_dir / "seed_42_baseline.json").write_text(
                json.dumps(
                    {
                        "baseline": {
                            "arm": "baseline",
                            "seed": 42,
                            "compile_pass_rate": "100.0%",
                            "avg_attempts": 1.0,
                            "total_tokens": 25,
                            "elapsed_ms_total": 100,
                        }
                    }
                ),
                encoding="utf-8",
            )
            stdout = StringIO()
            with (
                patch("tools.run_dev_experiments.ARMS", ("baseline",)),
                patch("tools.run_dev_experiments.subprocess.run") as run,
                redirect_stdout(stdout),
            ):
                exit_code = main(
                    [
                        "--dataset",
                        str(dataset),
                        "--out-dir",
                        str(out_dir),
                        "--project-dir",
                        str(project),
                        "--toolchain-bin",
                        str(toolchain),
                    ]
                )

            self.assertEqual(exit_code, 0)
            run.assert_not_called()
            summary = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("| baseline | 1 | 100.0% | 25.0 | 1.000 |", summary)
            self.assertIn(summary, stdout.getvalue())
    def test_malformed_results_fail_loudly_instead_of_undercounting_runtime(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            output = Path(tmp) / "seed_42_baseline.json"
            output.write_text(
                json.dumps({"baseline": {"arm": "baseline", "seed": 42}, "task_results": []}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "task_results"):
                read_run_metrics(output, arm="baseline", seed=42)

            output.write_text(
                json.dumps(
                    {
                        "baseline": {"arm": "baseline", "seed": 42},
                        "task_results": {
                            "baseline": [{"status": "verified", "tokens": 1, "attempts": 1}]
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "elapsed_ms_total"):
                read_run_metrics(output, arm="baseline", seed=42)
    def test_aggregate_runs_flags_incomplete_token_usage(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            for seed in (42, 43, 44):
                (root / f"seed_{seed}_baseline.json").write_text(
                    json.dumps(
                        {
                            "baseline": {
                                "arm": "baseline",
                                "seed": seed,
                                "compile_pass_rate": "100.0%",
                                "avg_attempts": 1.0,
                                "total_tokens": 0,
                                "elapsed_ms_total": 1,
                                "token_usage_complete": False,
                            }
                        }
                    ),
                    encoding="utf-8",
                )

            summary = aggregate_runs(root, arms=["baseline"])[0]

        self.assertFalse(summary.token_usage_complete)

    def test_result_without_seed_is_rejected_instead_of_mixing_history(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            output = Path(tmp) / "seed_42_baseline.json"
            output.write_text(
                json.dumps(
                    {
                        "baseline": {
                            "arm": "baseline",
                            "compile_pass_rate": "100.0%",
                            "avg_attempts": 1.0,
                            "total_tokens": 1,
                            "elapsed_ms_total": 1,
                        }
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "seed missing"):
                read_run_metrics(output, arm="baseline", seed=42)


if __name__ == "__main__":
    unittest.main()
