from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

from eval_pipeline import main, run_evaluation
from mathlang.autoformalize import Candidate, review_candidate, run_autoformalization
from mathlang.lean_verify import LeanVerificationResult
from mathlang.result_store import ResultStore
from mathlang.self_consistency import calibrate_candidate


class ScriptedProvider:
    name = "scripted_confidence_test"

    def __init__(self, candidates: list[Candidate]) -> None:
        self.candidates = iter(candidates)
        self.diagnostics_seen: list[tuple[str, ...]] = []

    def generate(
        self,
        problem: dict[str, object],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        self.diagnostics_seen.append(tuple(diagnostics))
        return next(self.candidates)


class RecordingVerifier:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        self.calls.append(source)
        return LeanVerificationResult(
            ok=True,
            returncode=0,
            timed_out=False,
            duration_sec=0.01,
        )


class ConfidenceCalibrationTests(unittest.TestCase):
    def test_unanimous_statement_vote_selects_modal_proof_and_calibrates_to_one(self) -> None:
        statement = "theorem identity (x : ℝ) : x = x"
        candidates = [
            Candidate(
                f"import Mathlib\n\n{statement} := by\n  ring\n",
                0.90,
                "scripted_confidence_test",
            ),
            Candidate(
                f"import Mathlib\n\n{statement} := by\n  simp\n",
                0.90,
                "scripted_confidence_test",
            ),
            Candidate(
                f"import Mathlib\n\n{statement} := by\n  ring\n",
                0.90,
                "scripted_confidence_test",
            ),
        ]

        selected, evidence = calibrate_candidate(
            ScriptedProvider(candidates),
            {"name": "identity", "informal_statement": "x equals x"},
            samples=3,
        )

        self.assertEqual(selected.confidence, 1.0)
        self.assertIn("  ring\n", selected.source)
        self.assertEqual(evidence["method"], "theorem_statement_self_consistency")
        self.assertEqual(evidence["samples"], 3)
        self.assertEqual(evidence["statement_agreement"], 1.0)
        self.assertEqual(evidence["proof_agreement"], 2 / 3)
        self.assertEqual(evidence["selected_sample"], 1)
        self.assertEqual(
            [item["sample"] for item in evidence["sample_fingerprints"]],
            [1, 2, 3],
        )
        self.assertEqual(
            evidence["statement_clusters"],
            [
                {
                    "fingerprint": evidence["statement_fingerprint"],
                    "sample_indices": [1, 2, 3],
                    "size": 3,
                }
            ],
        )

    def test_calibrator_rejects_invalid_sample_counts(self) -> None:
        for samples in (0, 1, True, 1.5):
            with self.subTest(samples=samples):
                with self.assertRaisesRegex(ValueError, "integer >= 2"):
                    calibrate_candidate(
                        ScriptedProvider([]),
                        {"name": "identity", "informal_statement": "x equals x"},
                        samples=samples,
                    )

    def test_calibrator_uses_provider_sampling_hook_when_available(self) -> None:
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"

        class SamplingScriptedProvider(ScriptedProvider):
            def __init__(self, candidates: list[Candidate]) -> None:
                super().__init__(candidates)
                self.sample_indices: list[int] = []

            def generate_sample(
                self,
                problem: dict[str, object],
                diagnostics: Sequence[str] = (),
                *,
                sample_index: int = 0,
            ) -> Candidate:
                self.sample_indices.append(sample_index)
                return super().generate(problem, diagnostics)

        provider = SamplingScriptedProvider(
            [Candidate(source, 0.90, "scripted_confidence_test") for _ in range(3)]
        )

        calibrate_candidate(
            provider,
            {"name": "identity", "informal_statement": "x equals x"},
            samples=3,
        )

        self.assertEqual(provider.sample_indices, [0, 1, 2])

    def test_formatting_only_differences_do_not_reduce_confidence(self) -> None:
        candidates = [
            Candidate(
                "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n",
                0.90,
                "scripted_confidence_test",
            ),
            Candidate(
                "import Mathlib\n\n-- same claim\ntheorem identity (x:ℝ):x=x:=by\n  rfl\n",
                0.90,
                "scripted_confidence_test",
            ),
            Candidate(
                "import Mathlib\n\ntheorem identity ( x : ℝ ) : x = x := by simp\n",
                0.90,
                "scripted_confidence_test",
            ),
        ]

        selected, evidence = calibrate_candidate(
            ScriptedProvider(candidates),
            {"name": "identity", "informal_statement": "x equals x"},
            samples=3,
        )

        self.assertEqual(selected.confidence, 1.0)
        self.assertEqual(evidence["statement_cluster_sizes"], [3])

    def test_lean_strings_nested_comments_and_attributes_do_not_split_statement_cluster(self) -> None:
        candidates = [
            Candidate(
                'import Mathlib\n\n@[simp]\n'
                'theorem identity (x : ℝ) : "a--b" = "a--b" := by rfl\n',
                0.90,
                "scripted_confidence_test",
            ),
            Candidate(
                "import Mathlib\n\n/- outer /- inner -/ still outer -/\n"
                'theorem identity (x : ℝ) : "a--b" = "a--b" := by simp\n',
                0.90,
                "scripted_confidence_test",
            ),
        ]

        selected, evidence = calibrate_candidate(
            ScriptedProvider(candidates),
            {"name": "identity", "informal_statement": "string equality"},
            samples=2,
        )

        self.assertEqual(selected.confidence, 1.0)
        self.assertEqual(evidence["statement_cluster_sizes"], [2])

    def test_disagreeing_samples_are_audit_evidence_not_a_critic_gate(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        good = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        bad = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x + 1 := by ring\n"
        provider = ScriptedProvider(
            [
                Candidate(bad, 0.90, "scripted_confidence_test"),
                Candidate(good, 0.90, "scripted_confidence_test"),
                Candidate(bad, 0.90, "scripted_confidence_test"),
                Candidate(good, 0.90, "scripted_confidence_test"),
                Candidate(good, 0.90, "scripted_confidence_test"),
                Candidate(good, 0.90, "scripted_confidence_test"),
            ]
        )
        verifier = RecordingVerifier()

        record = run_autoformalization(
            problem,
            provider=provider,
            verifier=verifier,
            max_attempts=2,
            enable_rollback=False,
            enable_symbol_prevalidation=False,
            confidence_samples=3,
        )

        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(verifier.calls, [bad])
        first = record["attempt_log"][0]
        self.assertIsNotNone(first["lean"])
        self.assertEqual(first["candidate"]["confidence"], 2 / 3)
        self.assertNotIn("confidence_threshold", first["critic"]["checks"])
        self.assertEqual(first["candidate"]["confidence_evidence"]["samples"], 3)
        self.assertTrue(first["critic"]["passed"])

    def test_sampling_requires_critic_in_autoformalization(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires a Critic-enabled arm"):
            run_autoformalization(
                {"name": "identity", "informal_statement": "x equals x"},
                provider=ScriptedProvider([]),
                verifier=RecordingVerifier(),
                enable_critic=False,
                confidence_samples=3,
            )

    def test_critic_ignores_provider_confidence(self) -> None:
        candidate = Candidate(
            "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n",
            0.70,
            "scripted_confidence_test",
        )
        problem = {"name": "identity", "informal_statement": "x equals x"}

        review = review_candidate(problem, candidate)

        self.assertTrue(review.passed)
        self.assertEqual(review.confidence, 1.0)
        self.assertNotIn("confidence_threshold", review.checks)

    def test_evaluation_counts_one_attempt_and_aggregates_tokens_per_sample_group(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        good = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        bad = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x + 1 := by ring\n"

        class TokenProvider(ScriptedProvider):
            total_tokens = 0
            last_usage_reported = True

            def generate(
                self,
                problem: dict[str, object],
                diagnostics: Sequence[str] = (),
            ) -> Candidate:
                candidate = super().generate(problem, diagnostics)
                self.total_tokens += 7
                return candidate

        provider = TokenProvider(
            [
                Candidate(bad, 0.90, "scripted_confidence_test"),
                Candidate(good, 0.90, "scripted_confidence_test"),
                Candidate(bad, 0.90, "scripted_confidence_test"),
                Candidate(good, 0.90, "scripted_confidence_test"),
                Candidate(good, 0.90, "scripted_confidence_test"),
                Candidate(good, 0.90, "scripted_confidence_test"),
            ]
        )

        result = run_evaluation(
            [problem],
            mode="critic_gate_only",
            provider=provider,
            verifier=RecordingVerifier(),
            max_attempts=2,
            confidence_samples=3,
        )

        record = result["records"][0]
        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(record["tokens"], 21)
        self.assertEqual(record["tokens_per_attempt"], [21])
        self.assertEqual(
            result["summary"]["confidence_calibration"],
            {"method": "theorem_statement_self_consistency", "samples": 3},
        )

    def test_sample_group_requires_usage_from_every_provider_call(self) -> None:
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"

        class PartialUsageProvider(ScriptedProvider):
            total_tokens = 0
            last_usage_reported = True

            def __init__(self, candidates: list[Candidate]) -> None:
                super().__init__(candidates)
                self.calls = 0

            def generate(
                self,
                problem: dict[str, object],
                diagnostics: Sequence[str] = (),
            ) -> Candidate:
                self.calls += 1
                candidate = super().generate(problem, diagnostics)
                self.total_tokens += 7
                self.last_usage_reported = self.calls != 1
                return candidate

        result = run_evaluation(
            [{"name": "identity", "informal_statement": "x equals x"}],
            mode="critic_gate_only",
            provider=PartialUsageProvider(
                [Candidate(source, 0.90, "scripted_confidence_test") for _ in range(3)]
            ),
            verifier=RecordingVerifier(),
            max_attempts=1,
            confidence_samples=3,
        )

        self.assertEqual(result["records"][0]["tokens"], 21)
        self.assertFalse(result["records"][0]["token_usage_complete"])
        self.assertFalse(result["summary"]["token_usage_complete"])

    def test_partial_sample_failure_keeps_completed_samples_auditable(self) -> None:
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"

        class FailingProvider(ScriptedProvider):
            total_tokens = 0
            last_usage_reported = True

            def generate(
                self,
                problem: dict[str, object],
                diagnostics: Sequence[str] = (),
            ) -> Candidate:
                self.total_tokens += 7
                if self.total_tokens > 7:
                    raise RuntimeError("second sample failed")
                return super().generate(problem, diagnostics)

        result = run_evaluation(
            [{"name": "identity", "informal_statement": "x equals x"}],
            mode="critic_gate_only",
            provider=FailingProvider(
                [Candidate(source, 0.90, "scripted_confidence_test")]
            ),
            verifier=RecordingVerifier(),
            max_attempts=1,
            confidence_samples=3,
        )

        record = result["records"][0]
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(record["tokens"], 14)
        self.assertEqual(record["tokens_per_attempt"], [14])
        evidence = record["attempt_log"][0]["confidence_calibration"]
        self.assertEqual(evidence["samples_completed"], 1)
        self.assertEqual(evidence["failed_sample"], 2)
        self.assertEqual(len(evidence["sample_fingerprints"]), 1)
        self.assertFalse(record["token_usage_complete"])

    def test_cli_defaults_a3_to_three_confidence_samples_and_records_them(self) -> None:
        problem = {"name": "identity", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
        provider = ScriptedProvider(
            [Candidate(source, 0.90, "scripted_confidence_test") for _ in range(3)]
        )

        class CliVerifier(RecordingVerifier):
            def check_environment(self) -> dict[str, bool]:
                return {"ok": True}

        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            root = Path(tmp)
            dataset = root / "problems.jsonl"
            dataset.write_text(json.dumps(problem) + "\n", encoding="utf-8")
            output = root / "results.db"
            verifier = CliVerifier()
            verifier.project_dir = root / "project"
            with (
                patch("eval_pipeline.LLMProvider", return_value=provider),
                patch("eval_pipeline.LeanVerifier", return_value=verifier),
            ):
                exit_code = main(
                    [
                        "--mode",
                        "critic_gate_only",
                        "--dataset",
                        str(dataset),
                        "--output",
                        str(output),
                        "--project-dir",
                        str(verifier.project_dir),
                        "--work-dir",
                        str(root / "lean"),
                    ]
                )
            connection = sqlite3.connect(output)
            try:
                run_id = connection.execute("SELECT run_id FROM runs").fetchone()[0]
            finally:
                connection.close()
            with ResultStore(output) as store:
                saved = store.get_summary(run_id, "critic_gate_only")
                task = store.get_task(
                    run_id, "identity", "critic_gate_only", 0,
                    experiment_id="LEGACY-PIPELINE-V1",
                )

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(provider.diagnostics_seen), 3)
        self.assertIsNotNone(saved)
        self.assertEqual(saved["compile_pass_rate"], "100.0%")
        attempt = task["final_record"]["attempt_log"][0]
        self.assertEqual(attempt["candidate"]["confidence"], 1.0)
        self.assertEqual(
            attempt["candidate"]["confidence_evidence"]["samples"],
            3,
        )
        self.assertEqual(
            saved["confidence_calibration"],
            {"method": "theorem_statement_self_consistency", "samples": 3},
        )


if __name__ == "__main__":
    unittest.main()
