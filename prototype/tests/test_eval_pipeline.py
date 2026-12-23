from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import unittest
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

from eval_pipeline import DEFAULT_WORK_DIR, main, run_evaluation, write_results
from mathlang.autoformalize import Candidate, review_candidate
from mathlang.critic_rollback import RollbackPolicy, rollback
from mathlang.lean_verify import LeanVerificationResult
from mathlang.mathlib_symbols import MathlibSymbolIndex
from mathlang.result_store import ResultStore


def _read_cli_ledger(path: Path, arm: str) -> dict[str, Any]:
    connection = sqlite3.connect(path)
    try:
        row = connection.execute(
            "SELECT run_id, dataset_sha256 FROM runs"
        ).fetchone()
        assert row is not None
        run_id, dataset_sha256 = row
    finally:
        connection.close()
    with ResultStore(path) as store:
        tasks = store.list_tasks(run_id)
        summary = store.get_summary(run_id, arm)
        assert summary is not None
        return {
            "run_id": run_id,
            "dataset_sha256": dataset_sha256,
            "summary": summary,
            "task_results": [task["final_record"] for task in tasks],
        }


class CountingTokenizer:
    tokenizer_id = "stub-tokenizer"
    tokenizer_sha256 = "0" * 64

    def count(self, text: str) -> int:
        return len(text)


class ScriptedProvider:
    name = "scripted_eval_provider"
    model = "scripted_eval_model"
    max_tokens = 16384
    def __init__(self, sources: list[str], tokens_per_generation: int = 0) -> None:
        self.sources = iter(sources)
        self.diagnostics_seen: list[tuple[str, ...]] = []
        self.tokens_per_generation = tokens_per_generation
        self.total_tokens = 0
        self.network_retries = 0

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        self.diagnostics_seen.append(tuple(diagnostics))
        self.total_tokens += self.tokens_per_generation
        return Candidate(next(self.sources), 0.9, self.name)


class ScriptedVerifier:
    def __init__(self, outcomes: list[bool]) -> None:
        self.outcomes = iter(outcomes)
        self.calls: list[tuple[str, str]] = []

    def check_environment(self) -> dict[str, Any]:
        return {"ok": True, "lean": "test-lean", "lake": "test-lake"}

    def find_missing_symbols(self, names: list[str]) -> set[str]:
        return set(names)

    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        self.calls.append((source, stem))
        ok = next(self.outcomes)
        return LeanVerificationResult(
            ok=ok,
            returncode=0 if ok else 1,
            timed_out=False,
            duration_sec=0.01,
            stdout="" if ok else "Candidate.lean:1:1: error: scripted Lean failure",
        )


class ScriptedSemanticCritic:
    model = "scripted_semantic_model"

    def __init__(self, results: list[dict[str, Any]]) -> None:
        self.results = iter(results)
        self.calls: list[tuple[str, str]] = []

    def evaluate_semantics(self, informal_statement: str, lean_code: str) -> dict[str, Any]:
        self.calls.append((informal_statement, lean_code))
        return next(self.results)


class EvaluationTests(unittest.TestCase):
    def test_default_lean_work_directory_is_inside_workspace(self) -> None:
        self.assertEqual(
            DEFAULT_WORK_DIR,
            Path(__file__).resolve().parents[1] / "results" / "mathlang_lean",
        )

    def test_baseline_generates_once_and_verifies_without_critic_or_rollback(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": "Expand 7(3y+2). Show that it is 21y+14.",
        }
        source = (
            "import Mathlib\n\n"
            "theorem mathd_algebra_182 (y : ℂ) :\n"
            "  7 * (3 * y + 2) = 21 * y + 14 := by ring\n"
        )
        provider = ScriptedProvider([source])
        verifier = ScriptedVerifier([True])

        with (
            patch(
                "mathlang.autoformalize.review_candidate",
                side_effect=AssertionError("baseline must not run Critic"),
            ),
            patch(
                "mathlang.autoformalize.rollback",
                side_effect=AssertionError("baseline must not run rollback"),
            ),
        ):
            result = run_evaluation(
                [problem],
                mode="baseline",
                provider=provider,
                verifier=verifier,
            )

        self.assertEqual(result["summary"]["compile_pass_rate"], "100.0%")
        self.assertEqual(result["summary"]["avg_attempts"], 1.0)
        record = result["records"][0]
        self.assertEqual(record["name"], problem["name"])
        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 1)
        self.assertFalse(record["token_usage_reported"])
        self.assertIsNone(record["critic"])
        self.assertEqual(record["mathlib_symbols"]["status"], "disabled")
        self.assertEqual(record["rollback"], [])
        self.assertEqual(record["strategy_counts"], {})
        self.assertEqual(record["focus_node_ids"], [])
        self.assertIsNone(record["critic_confidence_raw"])
        self.assertEqual(record["critic_checks_failed"], [])
        self.assertEqual(record["tokens_per_attempt"], [0])
        self.assertEqual(record["network_retries"], 0)
        self.assertEqual(result["summary"]["max_tokens"], 16384)
        self.assertEqual(verifier.calls, [(source, problem["name"])])
        self.assertEqual(provider.diagnostics_seen, [()])

    def test_progress_logs_include_task_start_status_and_lean_time(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        stdout = StringIO()

        with redirect_stdout(stdout):
            run_evaluation(
                [problem],
                mode="baseline",
                provider=ScriptedProvider([source]),
                verifier=ScriptedVerifier([True]),
            )

        output = stdout.getvalue()
        self.assertIn("[Progress 1/1] 正在处理: identity ...", output)
        self.assertIn("--> 状态: verified | 尝试次数: 1 | Lean耗时: 0.0s", output)

    def test_retry_and_rollback_logs_include_trigger_reasons(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        bad_source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by simp\n"
        good_source = bad_source.replace("by simp", "by rfl")
        retry_stdout = StringIO()

        with redirect_stdout(retry_stdout):
            run_evaluation(
                [problem],
                mode="retry_only",
                provider=ScriptedProvider([bad_source, good_source]),
                verifier=ScriptedVerifier([False, True]),
                max_attempts=2,
            )

        self.assertIn("Lean 报错", retry_stdout.getvalue())
        self.assertIn("触发重试", retry_stdout.getvalue())

        rollback_stdout = StringIO()
        with redirect_stdout(rollback_stdout):
            run_evaluation(
                [problem],
                mode="rollback",
                provider=ScriptedProvider([bad_source, good_source]),
                verifier=ScriptedVerifier([False, True]),
                max_attempts=2,
            )

        self.assertIn("触发策略 C", rollback_stdout.getvalue())
        self.assertIn("targeted re-elaboration", rollback_stdout.getvalue())

    def _run_failing_then_passing(
        self, arm_spec_id: str, tokenizer: Any | None = None
    ):
        problem = {"name": "identity", "informal_statement": "x equals x"}
        bad_source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by simp\n"
        good_source = bad_source.replace("by simp", "by rfl")
        provider = ScriptedProvider([bad_source, good_source])
        result = run_evaluation(
            [problem],
            mode="rollback",
            provider=provider,
            verifier=ScriptedVerifier([False, True]),
            max_attempts=2,
            arm_spec_id=arm_spec_id,
            tokenizer=tokenizer,
        )
        return provider, result

    def test_r5_arm_structured_diagnosis_is_injected_on_retry(self) -> None:
        for arm in (
            "C2_DIAG_ROUTED",
            "C2C_DIAG_FORCED_C",
            "C2V_DIAG_PLACEBO",
            "C2R_DIAG_SAME_ITEM_RANDOM",
        ):
            with self.subTest(arm=arm):
                provider, result = self._run_failing_then_passing(
                    arm, tokenizer=CountingTokenizer()
                )
                retry = provider.diagnostics_seen[1]
                blocks = [
                    item.split("structured_diagnosis: ", 1)[1]
                    for item in retry
                    if item.startswith("structured_diagnosis: ")
                ]
                self.assertEqual(len(blocks), 1, retry)
                block = blocks[0]
                self.assertEqual(len(block), 10)
                self.assertEqual(block[0], "R")
                self.assertEqual(block[3], "/")
                self.assertEqual(block[8], "/")
                self.assertIn(block[9], "ABC")
                if arm == "C2V_DIAG_PLACEBO":
                    self.assertEqual(block, "R00/n000/C")
                if arm == "C2C_DIAG_FORCED_C":
                    self.assertTrue(block.endswith("/C"))
                record = result["records"][0]
                self.assertEqual(record["arm_spec_id"], arm)
                recorded = record["structured_diagnoses"]
                self.assertEqual(len(recorded), 1)
                self.assertEqual(recorded[0]["diagnosis"]["arm_spec_id"], arm)
                attempt = record["attempt_log"][1]
                self.assertEqual(attempt["attempt_no"], 2)
                self.assertEqual(attempt["diagnostic_block"]["text"], block)
                self.assertEqual(attempt["diagnostic_block_tokens"], 10)
                self.assertEqual(attempt["diagnosis_arm_spec_id"], arm)
                if arm == "C2R_DIAG_SAME_ITEM_RANDOM":
                    self.assertEqual(
                        recorded[0]["diagnosis"]["candidate_source"],
                        "same_item_valid",
                    )
                    self.assertEqual(
                        attempt["candidate_source"], "same_item_valid"
                    )
                    self.assertIsNotNone(attempt["node_pool_size"])
                    self.assertIsNotNone(attempt["joint_pair_pool_size"])
                self.assertEqual(
                    result["summary"]["tokenizer_id"], "stub-tokenizer"
                )
                self.assertEqual(
                    result["summary"]["tokenizer_sha256"], "0" * 64
                )

    def test_c1_injects_no_structured_block(self) -> None:
        provider, result = self._run_failing_then_passing(
            "C1_RAW_ERROR", tokenizer=CountingTokenizer()
        )
        retry = provider.diagnostics_seen[1]
        self.assertFalse(
            any(item.startswith("structured_diagnosis: ") for item in retry)
        )
        recorded = result["records"][0]["structured_diagnoses"]
        self.assertEqual(recorded[0]["diagnosis"]["block"], None)
        self.assertNotIn("diagnostic_block", result["records"][0]["attempt_log"][1])

    def test_unknown_arm_spec_id_is_rejected(self) -> None:
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        with self.assertRaises(ValueError):
            run_evaluation(
                [{"name": "identity", "informal_statement": "x equals x"}],
                mode="baseline",
                provider=ScriptedProvider([source]),
                verifier=ScriptedVerifier([True]),
                arm_spec_id="A3",
            )

    def test_seed_is_recorded_in_summary_and_every_record(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"

        result = run_evaluation(
            [problem],
            mode="baseline",
            provider=ScriptedProvider([source]),
            verifier=ScriptedVerifier([True]),
            seed=44,
        )

        self.assertEqual(result["summary"]["seed"], 44)
        self.assertEqual(result["records"][0]["seed"], 44)
        self.assertIsInstance(result["summary"]["elapsed_ms_total"], int)
        self.assertGreaterEqual(result["summary"]["elapsed_ms_total"], 0)

    def test_network_retries_are_recorded_without_increasing_attempts(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"

        class RetryingProvider(ScriptedProvider):
            def generate(
                self,
                problem: dict[str, Any],
                diagnostics: Sequence[str] = (),
            ) -> Candidate:
                self.network_retries += 1
                return super().generate(problem, diagnostics)

        result = run_evaluation(
            [problem],
            mode="baseline",
            provider=RetryingProvider([source]),
            verifier=ScriptedVerifier([True]),
        )

        record = result["records"][0]
        self.assertEqual(record["network_retries"], 1)
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(result["summary"]["avg_attempts"], 1.0)

    def test_seed_must_be_compatible_with_numpy_global_rng(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        for seed in (-1, 2**32):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, "0 <= seed < 2\\*\\*32"):
                    run_evaluation(
                        [problem],
                        mode="baseline",
                        provider=ScriptedProvider([]),
                        verifier=ScriptedVerifier([]),
                        seed=seed,
                    )

    def test_every_arm_record_has_typed_audit_fields(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        modes = ("baseline", "retry_only", "symbols_only", "critic_gate_only", "full")

        for mode in modes:
            with self.subTest(mode=mode):
                result = run_evaluation(
                    [problem],
                    mode=mode,
                    provider=ScriptedProvider([source], tokens_per_generation=5),
                    verifier=ScriptedVerifier([True]),
                )
                record = result["records"][0]

                self.assertIsInstance(record["elapsed_ms_total"], int)
                self.assertGreaterEqual(record["elapsed_ms_total"], 0)
                self.assertIsInstance(record["elapsed_ms_lean"], int)
                self.assertEqual(record["elapsed_ms_lean"], 10)
                self.assertIsInstance(record["tokens_per_attempt"], list)
                self.assertEqual(record["tokens_per_attempt"], [5])
                self.assertEqual(record["network_retries"], 0)
                self.assertIsInstance(record["strategy_counts"], dict)
                self.assertEqual(
                    record["strategy_counts"],
                    {} if mode == "baseline" else {"A": 0, "B": 0, "C": 0},
                )
                self.assertIsInstance(record["focus_node_ids"], list)
                self.assertEqual(record["focus_node_ids"], [])
                self.assertIsInstance(record["critic_checks_failed"], list)
                self.assertIsInstance(record["critic_confidence_raw"], (float, type(None)))
                self.assertEqual(record["model_version"], "scripted_eval_model")
                self.assertIsInstance(record["git_commit"], str)
                self.assertEqual(len(record["git_commit"]), 40)

    def test_retry_only_regenerates_from_lean_errors_without_other_components(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        bad_source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by simp\n"
        good_source = bad_source.replace("by simp", "by rfl")
        provider = ScriptedProvider([bad_source, good_source])
        verifier = ScriptedVerifier([False, True])
        with (
            patch(
                "mathlang.autoformalize.review_candidate",
                side_effect=AssertionError("retry_only must not run Critic"),
            ),
            patch(
                "mathlang.autoformalize.rollback",
                side_effect=AssertionError("retry_only must not run rollback"),
            ),
            patch(
                "eval_pipeline.MathlibSymbolIndex",
                side_effect=AssertionError("retry_only must not build a Mathlib index"),
            ),
        ):
            result = run_evaluation(
                [problem],
                mode="retry_only",
                provider=provider,
                verifier=verifier,
                max_attempts=2,
            )

        record = result["records"][0]
        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 2)
        self.assertEqual(len(provider.diagnostics_seen), 2)
        regeneration_context = "\n".join(provider.diagnostics_seen[1])
        self.assertIn("scripted Lean failure", regeneration_context)
        self.assertEqual(record["arm"], "retry_only")
        self.assertIsNone(record["attempt_log"][0]["critic"])
        self.assertEqual(record["rollback_trace"], [])
        root = record["final_tree"]["nodes"]["intent.identity"]
        self.assertEqual(root["metadata"]["critic_mode"], "disabled")
        obligations = {item["kind"]: item for item in root["obligations"]}
        self.assertEqual(obligations["semantic_equivalence"]["status"], "open")
        self.assertEqual(obligations["definition_mapping"]["status"], "discharged")

    def test_rollback_feeds_lean_error_to_regeneration(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": "Expand 7(3y+2). Show that it is 21y+14.",
        }
        first_source = (
            "import Mathlib\n\n"
            "theorem mathd_algebra_182 (y : ℂ) :\n"
            "  7 * (3 * y + 2) = 21 * y + 14 := by\n"
            "  simp\n"
        )
        repaired_source = first_source.replace("  simp\n", "  ring\n")
        provider = ScriptedProvider([first_source, repaired_source])
        verifier = ScriptedVerifier([False, True])

        result = run_evaluation(
            [problem],
            mode="rollback",
            provider=provider,
            verifier=verifier,
            max_attempts=2,
        )

        record = result["records"][0]
        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 2)
        self.assertEqual(
            record["attempt_log"][0]["lean"]["stdout"],
            "Candidate.lean:1:1: error: scripted Lean failure",
        )
        self.assertEqual(record["attempt_log"][0]["rollback"][0]["strategy"], "C")
        regeneration_context = "\n".join(provider.diagnostics_seen[1])
        self.assertIn("lean_compile_error", regeneration_context)
        self.assertIn("scripted Lean failure", regeneration_context)
        self.assertNotIn("recovered_tasks", result["summary"])

    def test_baseline_does_not_run_mathlib_symbol_prevalidation(self) -> None:
        problem = {"name": "limit", "informal_statement": "The sine slope limit is one."}
        source = (
            "import Mathlib\n\n"
            "theorem limit : True := by\n"
            "  have h := Real.tendsto_sin_div_self\n"
            "  trivial\n"
        )
        provider = ScriptedProvider([source])
        verifier = ScriptedVerifier([True])
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            verifier.project_dir = Path(tmp)
            with patch(
                "eval_pipeline.MathlibSymbolIndex",
                side_effect=AssertionError("baseline must not build a Mathlib index"),
            ):
                result = run_evaluation(
                    [problem],
                    mode="baseline",
                    provider=provider,
                    verifier=verifier,
                )

        self.assertEqual(result["records"][0]["status"], "verified")
        self.assertEqual(verifier.calls, [(source, "limit")])

    def test_symbols_only_adds_prevalidation_without_critic_or_rollback(self) -> None:
        problem = {"name": "limit", "informal_statement": "The sine slope limit is one."}
        bad_source = (
            "import Mathlib\n\ntheorem limit : True := by\n"
            "  have h := Real.tendsto_sin_div_self\n  trivial\n"
        )
        good_source = bad_source.replace(
            "Real.tendsto_sin_div_self", "Real.tendsto_sin_div_nhdsNE_zero"
        )
        provider = ScriptedProvider([bad_source, good_source])
        verifier = ScriptedVerifier([True])
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            declaration = root / "Mathlib" / "Analysis" / "Trig.lean"
            declaration.parent.mkdir(parents=True)
            declaration.write_text(
                "namespace Real\n"
                "theorem tendsto_sin_div_nhdsNE_zero : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            verifier.project_dir = root
            with (
                patch(
                    "mathlang.autoformalize.review_candidate",
                    side_effect=AssertionError("symbols_only must not run Critic"),
                ),
                patch(
                    "mathlang.autoformalize.rollback",
                    side_effect=AssertionError("symbols_only must not run rollback"),
                ),
                patch(
                    "eval_pipeline.MathlibSymbolIndex", wraps=MathlibSymbolIndex
                ) as index_constructor,
                patch.object(
                    MathlibSymbolIndex,
                    "validate",
                    autospec=True,
                    side_effect=MathlibSymbolIndex.validate,
                ) as validate,
            ):
                result = run_evaluation(
                    [problem],
                    mode="symbols_only",
                    provider=provider,
                    verifier=verifier,
                    max_attempts=2,
                )

        index_constructor.assert_called_once_with(root / "Mathlib")
        self.assertEqual(validate.call_count, 2)
        record = result["records"][0]
        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 2)
        self.assertEqual(verifier.calls, [(good_source, "limit")])
        self.assertFalse(record["attempt_log"][0]["mathlib_symbols"]["ok"])
        self.assertIn(
            "Real.tendsto_sin_div_nhdsNE_zero",
            "\n".join(provider.diagnostics_seen[1]),
        )
        self.assertEqual(record["arm"], "symbols_only")

    def test_critic_gate_only_ignores_provider_confidence_and_adds_symbols(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"

        class ConfidenceProvider(ScriptedProvider):
            def generate(
                self,
                problem: dict[str, Any],
                diagnostics: Sequence[str] = (),
            ) -> Candidate:
                candidate = super().generate(problem, diagnostics)
                confidence = 0.1 if len(self.diagnostics_seen) == 1 else 0.9
                return Candidate(candidate.source, confidence, self.name)

        provider = ConfidenceProvider([source, source])
        verifier = ScriptedVerifier([True])
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            (root / "Mathlib").mkdir()
            verifier.project_dir = root
            with (
                patch(
                    "mathlang.autoformalize.review_candidate", wraps=review_candidate
                ) as critic,
                patch(
                    "mathlang.autoformalize.rollback",
                    side_effect=AssertionError("critic_gate_only must not run rollback"),
                ),
                patch(
                    "eval_pipeline.MathlibSymbolIndex", wraps=MathlibSymbolIndex
                ) as index_constructor,
                patch.object(
                    MathlibSymbolIndex,
                    "validate",
                    autospec=True,
                    side_effect=MathlibSymbolIndex.validate,
                ) as validate,
            ):
                result = run_evaluation(
                    [problem],
                    mode="critic_gate_only",
                    provider=provider,
                    verifier=verifier,
                    max_attempts=2,
                )

        self.assertEqual(critic.call_count, 1)
        index_constructor.assert_called_once_with(root / "Mathlib")
        self.assertEqual(validate.call_count, 1)
        record = result["records"][0]
        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(verifier.calls, [(source, "identity")])
        self.assertIsNotNone(record["attempt_log"][0]["lean"])
        self.assertTrue(record["attempt_log"][0]["mathlib_symbols"]["ok"])
        self.assertTrue(record["attempt_log"][0]["critic"]["passed"])
        self.assertEqual(record["rollback_trace"], [])
        self.assertEqual(record["arm"], "critic_gate_only")
        self.assertEqual(record["critic_confidence_raw"], 0.1)
        self.assertEqual(record["critic_checks_failed"], [])

    def test_full_runs_critic_symbol_index_and_rollback(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        bad_source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by simp\n"
        good_source = bad_source.replace("by simp", "by rfl")
        provider = ScriptedProvider([bad_source, good_source], tokens_per_generation=7)
        verifier = ScriptedVerifier([False, True])
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            (root / "Mathlib").mkdir()
            verifier.project_dir = root
            with (
                patch(
                    "mathlang.autoformalize.review_candidate", wraps=review_candidate
                ) as critic,
                patch("mathlang.autoformalize.rollback", wraps=rollback) as rollback_engine,
                patch(
                    "eval_pipeline.MathlibSymbolIndex", wraps=MathlibSymbolIndex
                ) as index_constructor,
                patch.object(
                    MathlibSymbolIndex,
                    "validate",
                    autospec=True,
                    side_effect=MathlibSymbolIndex.validate,
                ) as validate,
            ):
                result = run_evaluation(
                    [problem],
                    mode="full",
                    provider=provider,
                    verifier=verifier,
                    max_attempts=2,
                )

        self.assertEqual(len(provider.diagnostics_seen), 2)
        self.assertEqual(critic.call_count, 2)
        self.assertEqual(rollback_engine.call_count, 1)
        index_constructor.assert_called_once_with(root / "Mathlib")
        self.assertEqual(validate.call_count, 2)
        record = result["records"][0]
        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 2)
        self.assertEqual(record["arm"], "full")
        self.assertEqual(record["attempt_log"][0]["rollback"][0]["strategy"], "C")
        self.assertEqual(record["elapsed_ms_lean"], 20)
        self.assertEqual(record["tokens_per_attempt"], [7, 7])
        self.assertEqual(record["strategy_counts"], {"A": 0, "B": 0, "C": 1})
        self.assertEqual(record["focus_node_ids"], ["intent.identity"])

    def test_semantic_critic_arm_runs_independent_review_and_records_model(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        semantic_result = {
            "semantic_equivalent": True,
            "confidence": 0.9,
            "differences": [],
        }
        critic = ScriptedSemanticCritic([semantic_result])

        result = run_evaluation(
            [problem],
            mode="semantic_critic",
            provider=ScriptedProvider([source]),
            verifier=ScriptedVerifier([True]),
            semantic_critic=critic,
        )

        record = result["records"][0]
        self.assertEqual(record["arm"], "semantic_critic")
        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempt_log"][0]["semantic_critic"], semantic_result)
        self.assertEqual(critic.calls, [(problem["informal_statement"], source)])
        self.assertEqual(
            result["summary"]["semantic_critic"],
            {"enabled": True, "model": "scripted_semantic_model"},
        )

    def test_semantic_critic_arm_requires_a_reviewer(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires a semantic critic"):
            run_evaluation(
                [{"name": "identity", "informal_statement": "x equals x"}],
                mode="semantic_critic",
                provider=ScriptedProvider([]),
                verifier=ScriptedVerifier([]),
            )

    def test_rollback_alias_preserves_full_numeric_semantics(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        bad_source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by simp\n"
        good_source = bad_source.replace("by simp", "by rfl")

        def evaluate(mode: str) -> dict[str, Any]:
            return run_evaluation(
                [problem],
                mode=mode,
                provider=ScriptedProvider([bad_source, good_source], tokens_per_generation=7),
                verifier=ScriptedVerifier([False, True]),
                max_attempts=2,
            )

        full = evaluate("full")
        legacy = evaluate("rollback")
        # Wall-clock totals are observational; all deterministic numeric semantics match.
        full["records"][0]["elapsed_ms_total"] = 0
        legacy["records"][0]["elapsed_ms_total"] = 0
        full["summary"]["elapsed_ms_total"] = 0
        legacy["summary"]["elapsed_ms_total"] = 0
        self.assertEqual(full, legacy)
        self.assertEqual(legacy["summary"]["compile_pass_rate"], "100.0%")
        self.assertEqual(legacy["summary"]["avg_attempts"], 2.0)
        self.assertEqual(legacy["summary"]["total_tokens"], 14)
        self.assertEqual(legacy["records"][0]["arm"], "full")

    def test_custom_policy_reaches_rollback_and_is_recorded_in_summary(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        bad_source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by simp\n"
        good_source = bad_source.replace("by simp", "by rfl")
        policy = RollbackPolicy(
            threshold=0.7,
            allow_parent_rollback=False,
            allow_decomposition=False,
            allow_reelaboration=True,
            max_steps=4,
            max_reelaboration_attempts=1,
        )
        with patch("mathlang.autoformalize.rollback", wraps=rollback) as engine:
            result = run_evaluation(
                [problem],
                mode="full",
                provider=ScriptedProvider([bad_source, good_source]),
                verifier=ScriptedVerifier([False, True]),
                max_attempts=2,
                policy=policy,
            )

        engine.assert_called_once()
        self.assertIs(engine.call_args.kwargs["policy"], policy)
        self.assertEqual(result["summary"]["arm"], "full")
        self.assertEqual(result["summary"]["policy"], asdict(policy))
        self.assertEqual(result["summary"]["model"], "scripted_eval_model")
        self.assertEqual(result["summary"]["max_attempts"], 2)
        self.assertEqual(result["records"][0]["arm"], "full")

    def test_rollback_prevalidates_mathlib_symbols_before_full_compile(self) -> None:
        problem = {"name": "limit", "informal_statement": "The sine slope limit is one."}
        bad_source = (
            "import Mathlib\n\n"
            "theorem limit : True := by\n"
            "  have h := Real.tendsto_sin_div_self\n"
            "  trivial\n"
        )
        good_source = bad_source.replace(
            "Real.tendsto_sin_div_self", "Real.tendsto_sin_div_nhdsNE_zero"
        )
        provider = ScriptedProvider([bad_source, good_source])
        verifier = ScriptedVerifier([True])
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem tendsto_sin_div_nhdsNE_zero : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            verifier.project_dir = root

            result = run_evaluation(
                [problem],
                mode="rollback",
                provider=provider,
                verifier=verifier,
                max_attempts=2,
            )

        record = result["records"][0]
        self.assertEqual(record["status"], "verified")
        self.assertEqual(verifier.calls, [(good_source, "limit")])
        self.assertFalse(record["attempt_log"][0]["mathlib_symbols"]["ok"])
        self.assertIn(
            "Real.tendsto_sin_div_nhdsNE_zero",
            "\n".join(provider.diagnostics_seen[1]),
        )

    def test_summary_aggregates_pass_rate_attempts_and_reported_tokens(self) -> None:
        problems = [
            {"name": "first", "informal_statement": "first statement"},
            {"name": "second", "informal_statement": "second statement"},
        ]
        source = "import Mathlib\n\ntheorem first : True := by trivial\n"
        provider = ScriptedProvider([source, source], tokens_per_generation=12)
        verifier = ScriptedVerifier([True, False])

        result = run_evaluation(
            problems,
            mode="baseline",
            provider=provider,
            verifier=verifier,
        )

        self.assertEqual(result["summary"]["compile_pass_rate"], "50.0%")
        self.assertEqual(result["summary"]["avg_attempts"], 1.0)
        self.assertEqual(result["summary"]["total_tokens"], 24)
        self.assertEqual([record["tokens"] for record in result["records"]], [12, 12])
        self.assertEqual(
            [record["token_usage_reported"] for record in result["records"]],
            [True, True],
        )

    def test_batch_continues_after_one_provider_failure(self) -> None:
        problems = [
            {"name": "first", "informal_statement": "first statement"},
            {"name": "second", "informal_statement": "second statement"},
        ]
        source = "import Mathlib\n\ntheorem first : True := by trivial\n"

        class FailingSecondProvider(ScriptedProvider):
            def generate(
                self,
                problem: dict[str, Any],
                diagnostics: Sequence[str] = (),
            ) -> Candidate:
                if problem["name"] == "second":
                    raise RuntimeError("scripted provider failure")
                return super().generate(problem, diagnostics)

        result = run_evaluation(
            problems,
            mode="baseline",
            provider=FailingSecondProvider([source]),
            verifier=ScriptedVerifier([True]),
        )

        self.assertEqual([record["status"] for record in result["records"]], ["verified", "error"])
        self.assertEqual(result["records"][1]["attempts"], 1)
        self.assertIsNone(result["records"][1]["lean"])
        self.assertIn("scripted provider failure", result["records"][1]["error"])
        self.assertEqual(result["summary"]["compile_pass_rate"], "50.0%")

    def test_write_results_can_exclusively_create_without_overwriting(self) -> None:
        evaluation = {
            "summary": {"compile_pass_rate": "100.0%"},
            "records": [{"name": "first", "status": "verified", "attempts": 1}],
        }
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "dataset.jsonl"
            dataset.write_text('{"name": "first"}\n', encoding="utf-8")
            output = root / "results.json"
            output.write_text("historical data\n", encoding="utf-8")
            original = output.read_bytes()

            with self.assertRaises(FileExistsError):
                write_results(
                    output,
                    mode="baseline",
                    evaluation=evaluation,
                    dataset_path=dataset,
                    allow_overwrite=False,
                )

            self.assertEqual(output.read_bytes(), original)

    def test_results_file_merges_baseline_and_rollback_runs(self) -> None:
        baseline = {
            "summary": {
                "compile_pass_rate": "50.0%",
                "avg_attempts": 1.0,
                "total_tokens": 20,
            },
            "records": [{"name": "first", "status": "verified", "attempts": 1}],
        }
        rollback = {
            "summary": {
                "compile_pass_rate": "100.0%",
                "avg_attempts": 2.0,
                "total_tokens": 35,
                "recovered_tasks": ["first"],
            },
            "records": [{"name": "first", "status": "verified", "attempts": 2}],
        }
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            output = Path(tmp) / "results.json"
            write_results(
                output,
                mode="baseline",
                evaluation=baseline,
                dataset_path="datasets/minif2f_smoke.jsonl",
            )
            write_results(
                output,
                mode="rollback",
                evaluation=rollback,
                dataset_path="datasets/minif2f_smoke.jsonl",
            )
            saved = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(saved["total_tasks"], 1)
        self.assertEqual(saved["baseline"], baseline["summary"])
        self.assertEqual(saved["rollback"], {**rollback["summary"], "recovered_tasks": []})
        self.assertEqual(saved["task_results"]["baseline"], baseline["records"])
        self.assertEqual(saved["task_results"]["rollback"], rollback["records"])
        self.assertEqual(saved["dataset"], "datasets/minif2f_smoke.jsonl")
        expected_hash = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "datasets" / "minif2f_smoke.jsonl").read_bytes()
        ).hexdigest()
        self.assertEqual(saved["dataset_sha256"], expected_hash)
        self.assertEqual(saved["baseline"]["dataset_sha256"], expected_hash)
        self.assertEqual(saved["rollback"]["dataset_sha256"], expected_hash)

    def test_results_file_merges_all_five_arms_and_preserves_full_recovery(self) -> None:
        modes = ("baseline", "retry_only", "symbols_only", "critic_gate_only", "full")
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            output = Path(tmp) / "results.json"
            for mode in modes:
                arm = mode
                status = "failed" if mode == "baseline" else "verified"
                evaluation = {
                    "summary": {
                        "arm": arm,
                        "compile_pass_rate": "0.0%" if mode == "baseline" else "100.0%",
                    },
                    "records": [
                        {"name": "first", "status": status, "attempts": 1, "arm": arm}
                    ],
                }
                write_results(
                    output,
                    mode=mode,
                    evaluation=evaluation,
                    dataset_path="datasets/minif2f_smoke.jsonl",
                )
            saved = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(set(saved["task_results"]), set(modes))
        self.assertEqual(saved["total_tasks"], 1)
        self.assertEqual(saved["full"]["recovered_tasks"], ["first"])
        for mode in modes:
            self.assertEqual(saved[mode]["arm"], mode)
            self.assertEqual(saved["task_results"][mode][0]["arm"], mode)
        for mode in modes[1:-1]:
            self.assertNotIn("recovered_tasks", saved[mode])

    def test_recovered_tasks_compares_baseline_and_rollback_by_task_name(self) -> None:
        baseline = {
            "summary": {"compile_pass_rate": "25.0%"},
            "records": [
                {"name": "recovered_first_try", "status": "failed"},
                {"name": "already_verified", "status": "verified"},
                {"name": "recovered_after_error", "status": "error"},
                {"name": "still_failed", "status": "failed"},
            ],
        }
        rollback = {
            "summary": {"compile_pass_rate": "75.0%"},
            "records": [
                {"name": "recovered_first_try", "status": "verified", "attempts": 1},
                {"name": "already_verified", "status": "verified", "attempts": 2},
                {"name": "recovered_after_error", "status": "verified", "attempts": 2},
                {"name": "still_failed", "status": "exhausted", "attempts": 3},
            ],
        }
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            output = Path(tmp) / "results.json"
            write_results(
                output,
                mode="rollback",
                evaluation=rollback,
                dataset_path="datasets/minif2f_smoke.jsonl",
            )
            write_results(
                output,
                mode="baseline",
                evaluation=baseline,
                dataset_path="datasets/minif2f_smoke.jsonl",
            )
            saved = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(
            saved["rollback"]["recovered_tasks"],
            ["recovered_first_try", "recovered_after_error"],
        )

    def test_retry_provider_exception_preserves_actual_attempt_count(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"

        class FailingRetryProvider(ScriptedProvider):
            def generate(
                self,
                problem: dict[str, Any],
                diagnostics: Sequence[str] = (),
            ) -> Candidate:
                if self.diagnostics_seen:
                    self.diagnostics_seen.append(tuple(diagnostics))
                    raise RuntimeError("scripted retry failure")
                return super().generate(problem, diagnostics)

        result = run_evaluation(
            [problem],
            mode="rollback",
            provider=FailingRetryProvider([source]),
            verifier=ScriptedVerifier([False]),
            max_attempts=3,
        )

        record = result["records"][0]
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["attempts"], 2)
        self.assertEqual(result["summary"]["avg_attempts"], 2.0)
        self.assertIn("scripted retry failure", record["error"])

    def test_mixed_usage_reporting_marks_token_total_as_incomplete(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"

        class IntermittentUsageProvider(ScriptedProvider):
            def __init__(self) -> None:
                super().__init__([source, source])
                self.last_usage_reported = True

            def generate(
                self,
                problem: dict[str, Any],
                diagnostics: Sequence[str] = (),
            ) -> Candidate:
                candidate = super().generate(problem, diagnostics)
                self.last_usage_reported = len(self.diagnostics_seen) == 1
                self.total_tokens += 10 if self.last_usage_reported else 0
                return candidate

        result = run_evaluation(
            [problem],
            mode="rollback",
            provider=IntermittentUsageProvider(),
            verifier=ScriptedVerifier([False, True]),
            max_attempts=2,
        )

        self.assertEqual(result["summary"]["total_tokens"], 10)
        self.assertFalse(result["summary"]["token_usage_complete"])
        self.assertEqual(result["records"][0]["attempts"], 2)
        self.assertFalse(result["records"][0]["token_usage_complete"])

    def test_results_file_rejects_incompatible_dataset_or_task_set(self) -> None:
        evaluation = {
            "summary": {"compile_pass_rate": "100.0%"},
            "records": [{"name": "first", "status": "verified", "attempts": 1}],
        }
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset_a = root / "dataset_a.jsonl"
            dataset_b = root / "dataset_b.jsonl"
            dataset_a.write_text('{"name": "first"}\n', encoding="utf-8")
            dataset_b.write_text('{"name": "second"}\n', encoding="utf-8")
            output = root / "results.json"
            write_results(
                output,
                mode="baseline",
                evaluation=evaluation,
                dataset_path=dataset_a,
            )
            original = output.read_bytes()

            with self.assertRaisesRegex(ValueError, "different dataset"):
                write_results(
                    output,
                    mode="rollback",
                    evaluation=evaluation,
                    dataset_path=dataset_b,
                )
            self.assertEqual(output.read_bytes(), original)

            incompatible = {
                **evaluation,
                "records": [{"name": "second", "status": "verified", "attempts": 1}],
            }
            with self.assertRaisesRegex(ValueError, "different task set"):
                write_results(
                    output,
                    mode="rollback",
                    evaluation=incompatible,
                    dataset_path=dataset_a,
                )
            self.assertEqual(output.read_bytes(), original)

    def test_cli_exposes_all_rollback_policy_parameters(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "problems.jsonl"
            dataset.write_text(json.dumps(problem) + "\n", encoding="utf-8")
            output = root / "results.db"
            provider = ScriptedProvider([source])
            provider.max_tokens = 12288
            with (
                patch.dict(os.environ, {"MAX_TOKENS": "8192"}),
                patch(
                    "eval_pipeline.LLMProvider",
                    return_value=provider,
                ) as provider_factory,
                patch("eval_pipeline.LeanVerifier", return_value=ScriptedVerifier([True])),
            ):
                exit_code = main(
                    [
                        "--mode",
                        "full",
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--project-dir",
                        str(root / "project"),
                        "--work-dir",
                        str(root / "lean"),
                        "--max-attempts",
                        "4",
                        "--max-tokens",
                        "12288",
                        "--rollback-threshold",
                        "0.72",
                        "--no-allow-parent-rollback",
                        "--allow-decomposition",
                        "--no-allow-reelaboration",
                        "--max-steps",
                        "5",
                        "--max-reelaboration-attempts",
                        "1",
                    ]
                )
            saved = _read_cli_ledger(output, "full")

        self.assertEqual(exit_code, 0)
        provider_factory.assert_called_once_with(
            model=None,
            base_url=None,
            timeout=300.0,
            max_tokens=12288,
            seed=42,
            network_retry_limit=0,
        )
        self.assertEqual(saved["summary"]["arm"], "full")
        self.assertEqual(saved["summary"]["model"], "scripted_eval_model")
        self.assertEqual(saved["summary"]["max_tokens"], 12288)
        self.assertEqual(saved["summary"]["dataset_sha256"], saved["dataset_sha256"])
        self.assertEqual(saved["summary"]["max_attempts"], 4)
        self.assertEqual(
            saved["summary"]["policy"],
            {
                "threshold": 0.72,
                "max_reelaboration_attempts": 1,
                "max_steps": 5,
                "allow_parent_rollback": False,
                "allow_decomposition": True,
                "allow_reelaboration": False,
            },
        )

    def test_cli_resume_rejects_changed_provider_model(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "problems.jsonl"
            dataset.write_text(json.dumps(problem) + "\n", encoding="utf-8")
            output = root / "results.db"
            common_args = [
                "--mode", "baseline", "--dataset", str(dataset),
                "--output", str(output), "--project-dir", str(root / "project"),
                "--work-dir", str(root / "lean"),
            ]
            with (
                patch("eval_pipeline.LLMProvider", return_value=ScriptedProvider([source])),
                patch("eval_pipeline.LeanVerifier", return_value=ScriptedVerifier([True])),
            ):
                self.assertEqual(main(common_args), 0)
                saved = _read_cli_ledger(output, "baseline")
                changed_provider = ScriptedProvider([source])
                changed_provider.model = "different_model"
                changed_verifier = ScriptedVerifier([True])
                with (
                    patch("eval_pipeline.LLMProvider", return_value=changed_provider),
                    patch("eval_pipeline.LeanVerifier", return_value=changed_verifier),
                ):
                    exit_code = main(common_args + ["--run-id", saved["run_id"]])

            self.assertEqual(exit_code, 1)
            self.assertEqual(changed_verifier.calls, [])

    def test_cli_resume_rejects_changed_llm_timeout(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "problems.jsonl"
            dataset.write_text(json.dumps(problem) + "\n", encoding="utf-8")
            output = root / "results.db"
            common_args = [
                "--mode", "baseline", "--dataset", str(dataset),
                "--output", str(output), "--project-dir", str(root / "project"),
                "--work-dir", str(root / "lean"),
            ]
            with (
                patch("eval_pipeline.LLMProvider", return_value=ScriptedProvider([source])),
                patch("eval_pipeline.LeanVerifier", return_value=ScriptedVerifier([True])),
            ):
                self.assertEqual(main(common_args), 0)
                saved = _read_cli_ledger(output, "baseline")
                verifier = ScriptedVerifier([True])
                with (
                    patch("eval_pipeline.LLMProvider", return_value=ScriptedProvider([source])),
                    patch("eval_pipeline.LeanVerifier", return_value=verifier),
                ):
                    exit_code = main(
                        common_args + ["--run-id", saved["run_id"], "--llm-timeout", "301"]
                    )

            self.assertEqual(exit_code, 1)
            self.assertEqual(verifier.calls, [])

    def test_cli_runs_selected_mode_and_writes_results(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "problems.jsonl"
            dataset.write_text(json.dumps(problem) + "\n", encoding="utf-8")
            output = root / "results.db"
            with (
                patch.dict(os.environ, {"MAX_TOKENS": "8192"}),
                patch(
                    "eval_pipeline.LLMProvider",
                    return_value=ScriptedProvider([source]),
                ) as provider_factory,
                patch("eval_pipeline.LeanVerifier", return_value=ScriptedVerifier([True])),
            ):
                exit_code = main(
                    [
                        "--mode",
                        "baseline",
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--project-dir",
                        "mathlib-project",
                        "--work-dir",
                        str(root / "lean"),
                    ]
                )
            saved = _read_cli_ledger(output, "baseline")

        self.assertEqual(exit_code, 0)
        provider_factory.assert_called_once_with(
            model=None,
            base_url=None,
            timeout=300.0,
            max_tokens=16384,
            seed=42,
            network_retry_limit=0,
        )
        self.assertEqual(len(saved["task_results"]), 1)
        self.assertEqual(saved["summary"]["compile_pass_rate"], "100.0%")
        self.assertEqual(saved["summary"]["max_tokens"], 16384)
        self.assertEqual(saved["summary"]["dataset_sha256"], saved["dataset_sha256"])
        self.assertEqual(saved["task_results"][0]["name"], "identity")


    def test_cli_seed_initializes_rng_and_reaches_provider_and_results(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "problems.jsonl"
            dataset.write_text(json.dumps(problem) + "\n", encoding="utf-8")
            output = root / "results.db"
            with (
                patch("eval_pipeline.random.seed") as random_seed,
                patch("eval_pipeline.np.random.seed") as numpy_seed,
                patch.dict(os.environ, {"MAX_TOKENS": "8192"}),
                patch(
                    "eval_pipeline.LLMProvider",
                    return_value=ScriptedProvider([source]),
                ) as provider_factory,
                patch("eval_pipeline.LeanVerifier", return_value=ScriptedVerifier([True])),
            ):
                exit_code = main(
                    [
                        "--mode",
                        "baseline",
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--project-dir",
                        str(root / "project"),
                        "--work-dir",
                        str(root / "lean"),
                        "--seed",
                        "43",
                    ]
                )
            saved = _read_cli_ledger(output, "baseline")

        self.assertEqual(exit_code, 0)
        random_seed.assert_called_once_with(43)
        numpy_seed.assert_called_once_with(43)
        self.assertEqual(provider_factory.call_args.kwargs["seed"], 43)
        self.assertEqual(saved["summary"]["seed"], 43)
        self.assertEqual(saved["task_results"][0]["seed"], 43)

    def test_cli_semantic_critic_flags_and_self_bias_warning(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        provider = ScriptedProvider([source])
        provider.model = "shared-model"
        critic = ScriptedSemanticCritic(
            [{"semantic_equivalent": True, "confidence": 0.9, "differences": []}]
        )
        critic.model = "shared-model"
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "problems.jsonl"
            dataset.write_text(json.dumps(problem) + "\n", encoding="utf-8")
            output = root / "results.db"
            stderr = StringIO()
            with (
                patch.dict(os.environ, {"MAX_TOKENS": "8192"}),
                patch("eval_pipeline.LLMProvider", return_value=provider),
                patch("eval_pipeline.create_semantic_critic", return_value=critic) as factory,
                patch("eval_pipeline.LeanVerifier", return_value=ScriptedVerifier([True])),
                redirect_stderr(stderr),
            ):
                exit_code = main(
                    [
                        "--mode",
                        "semantic_critic",
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--project-dir",
                        str(root / "project"),
                        "--work-dir",
                        str(root / "lean"),
                        "--model",
                        "shared-model",
                        "--semantic-critic",
                        "--semantic-model",
                        "shared-model",
                        "--semantic-base-url",
                        "http://127.0.0.1:8000/v1",
                    ]
                )
            saved = _read_cli_ledger(output, "semantic_critic")

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            stderr.getvalue().strip(),
            "WARNING: Semantic critic model is identical to generator model. "
            "This may lead to self-bias.",
        )
        factory.assert_called_once_with(
            model="shared-model",
            base_url="http://127.0.0.1:8000/v1",
            timeout=300.0,
            max_tokens=16384,
            seed=42,
            network_retry_limit=0,
        )
        self.assertEqual(saved["summary"]["arm"], "semantic_critic")
        self.assertEqual(saved["summary"]["semantic_critic"]["model"], "shared-model")


if __name__ == "__main__":
    unittest.main()
