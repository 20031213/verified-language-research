from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from mathlang.lean_verify import LeanVerifier
from mathlang.minif2f import candidate_source, load_problems, run_smoke, write_jsonl


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "minif2f_smoke.jsonl"
TMP_ROOT = Path(os.environ.get("MATHLANG_TEST_TMP", "F:/wb_tmp"))
TMP_ROOT.mkdir(parents=True, exist_ok=True)


def make_fake_lake(directory: Path) -> Path:
    script = directory / "fake_lake.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    return script


class MiniF2FTests(unittest.TestCase):
    def test_dataset_has_ten_to_twenty_unique_problems(self) -> None:
        problems = load_problems(DATASET)
        self.assertGreaterEqual(len(problems), 10)
        self.assertLessEqual(len(problems), 20)
        self.assertEqual(len({item["name"] for item in problems}), len(problems))
        self.assertTrue(all(item["reference_lean"] for item in problems))
        self.assertTrue(any("calculus" in item["name"] for item in problems))

    def test_informal_text_has_no_control_characters(self) -> None:
        for problem in load_problems(DATASET):
            for field in ("informal_statement", "informal_proof"):
                with self.subTest(name=problem["name"], field=field):
                    self.assertFalse(
                        any(ord(char) < 32 and char not in "\n\t" for char in problem[field])
                    )

    def test_candidate_source_prefers_reference_lean(self) -> None:
        problem = load_problems(DATASET)[0]
        source = candidate_source(problem)
        self.assertIn("theorem mathd_algebra_182", source)
        self.assertNotIn("open_locale", source)
        self.assertIn("open scoped BigOperators Real Nat Topology", source)
        self.assertNotIn("\nbegin", source)
        self.assertNotIn("ring_nf,", source)
        self.assertFalse(source.rstrip().endswith("end"))

    def test_candidate_source_migrates_current_lean_syntax(self) -> None:
        sources = {
            problem["name"]: candidate_source(problem)
            for problem in load_problems(DATASET)
        }

        algebra_116 = sources["mathd_algebra_116"]
        self.assertIn("Real.sqrt", algebra_116)
        self.assertIn("rw [h₀] at h₁", algebra_116)
        self.assertIn("rw [pow_two]\n  ring_nf", algebra_116)
        self.assertIn("rw [Real.sq_sqrt (by norm_num)]", algebra_116)
        self.assertNotIn("Real.mul_self_sqrt", algebra_116)

        amc = sources["amc12_2001_p9"]
        self.assertIn("\n  calc\n    f 600", amc)
        self.assertIn(":= by congr 1; norm_num", amc)
        self.assertIn("    _ = f 500 / (6 / 5) := by rw [h₀]", amc)
        self.assertIn("    _ = 3 / (6 / 5) := by rw [h₁]", amc)

        algebra_48 = sources["mathd_algebra_48"]
        self.assertIn("Complex.I", algebra_48)
        self.assertIn("rw [h₀, h₁]", algebra_48)
        self.assertIn("Nat.gcd", sources["mathd_numbertheory_188"])

        algebra_422 = sources["mathd_algebra_422"]
        self.assertIn("(σ : Equiv ℝ ℝ)", algebra_422)
        self.assertIn("congr_arg σ.toFun h₁", algebra_422)
        self.assertIn("rw [h₀] at this", algebra_422)
        self.assertIn("\n  symm\n", algebra_422)

        numbertheory_109 = sources["mathd_numbertheory_109"]
        self.assertIn("∑ k ∈ Finset.Icc", numbertheory_109)
        self.assertIn("Finset.Ico", numbertheory_109)
        self.assertIn("Finset.sum_Ico_succ_top", numbertheory_109)
        self.assertIn("have h₁ : Finset.Icc 1 100 = Finset.Ico 1 101 := by exact rfl\n", numbertheory_109)
        self.assertNotIn("exact rfl,", numbertheory_109)
        self.assertIn("rw [h₁]", numbertheory_109)

    def test_smoke_runner_passes_with_fake_lean(self) -> None:
        problems = load_problems(DATASET)
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            verifier = LeanVerifier(root, root / "work", lake_command=[sys.executable, str(make_fake_lake(root))])
            records, summary = run_smoke(problems, verifier)
            expected_total = len(problems)
            self.assertEqual(summary["total"], expected_total)
            self.assertEqual(summary["passed"], expected_total)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(summary["pass_rate"], 1.0)
            self.assertEqual(len(records), expected_total)

            output = root / "results.jsonl"
            write_jsonl(records, output)
            saved = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(saved), expected_total)
            self.assertEqual(saved[0]["name"], problems[0]["name"])
