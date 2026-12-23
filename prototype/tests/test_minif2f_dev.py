from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from mathlang.lean_verify import LeanVerifier
from mathlang.minif2f import candidate_source, load_problems, run_smoke


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "minif2f_dev.jsonl"
TMP_ROOT = Path("F:/wb_tmp")


class MiniF2FDevTests(unittest.TestCase):
    def test_dataset_has_45_unique_categorized_problems(self) -> None:
        problems = load_problems(DATASET)
        self.assertEqual(len(problems), 45)
        self.assertEqual(len({item["name"] for item in problems}), 45)
        self.assertEqual(
            {category: sum(item["category"] == category for item in problems) for category in ("algebra", "number_theory", "calculus")},
            {"algebra": 20, "number_theory": 15, "calculus": 10},
        )

    def test_records_have_complete_provenance_and_proofs(self) -> None:
        problems = load_problems(DATASET)
        required = {
            "name", "split", "category", "source", "informal_source",
            "informal_statement", "informal_proof", "formal_statement",
            "formal_proof", "header", "reference_lean",
        }
        for problem in problems:
            with self.subTest(name=problem["name"]):
                self.assertEqual(problem["split"], "dev")
                self.assertTrue(required <= problem.keys())
                self.assertTrue(all(problem[field] for field in required))
                self.assertNotRegex(problem["reference_lean"], r"\b(?:sorry|admit|sorryAx)\b")
                if problem["category"] == "calculus":
                    self.assertTrue(problem["source"].startswith("custom/"))
                else:
                    self.assertTrue(problem["source"].startswith("facebookresearch/miniF2F@"))
                    self.assertTrue(
                        problem["informal_source"].startswith("facebookresearch/miniF2F@")
                        or problem["informal_source"].startswith("albertqjiang/miniF2F@v2:")
                    )

    def test_informal_text_has_no_control_characters(self) -> None:
        problems = load_problems(DATASET)
        for problem in problems:
            for field in ("informal_statement", "informal_proof"):
                with self.subTest(name=problem["name"], field=field):
                    self.assertFalse(
                        any(ord(char) < 32 and char not in "\n\t" for char in problem[field])
                    )

    def test_repaired_proofs_use_explicit_current_syntax(self) -> None:
        problems = {item["name"]: item for item in load_problems(DATASET)}
        self.assertIn("Filter.atTop", problems["dev_calculus_limit_reciprocal"]["formal_statement"])
        for name in (
            "mathd_algebra_101",
            "mathd_algebra_126",
            "mathd_algebra_327",
            "amc12b_2002_p6",
        ):
            with self.subTest(name=name):
                self.assertNotRegex(problems[name]["formal_proof"], r"(?m)^\s*split\s*[;,]")
        self.assertNotIn(", linarith", problems["mathd_algebra_245"]["formal_proof"])
        self.assertNotIn(", linarith", problems["mathd_algebra_327"]["formal_proof"])
        self.assertNotIn(", linarith", problems["amc12b_2002_p6"]["formal_proof"])

    def test_added_official_records_migrate_legacy_begin_syntax(self) -> None:
        problems = load_problems(DATASET)
        added = next(item for item in problems if item["name"] == "mathd_algebra_101")
        source = candidate_source(added)
        self.assertNotIn("\nbegin", source)
        self.assertFalse(source.rstrip().endswith("end"))

    def test_smoke_runner_covers_all_dev_problems(self) -> None:
        problems = load_problems(DATASET)
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            fake_lake = root / "fake_lake.py"
            fake_lake.write_text("print('ok')\n", encoding="utf-8")
            verifier = LeanVerifier(root, root / "work", lake_command=[sys.executable, str(fake_lake)])
            records, summary = run_smoke(problems, verifier)
            self.assertEqual(summary["total"], 45)
            self.assertEqual(summary["passed"], 45)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(summary["pass_rate"], 1.0)
            self.assertEqual(len(records), 45)
            self.assertEqual(records[-1]["category"], "calculus")
            self.assertEqual(candidate_source(problems[-1]), problems[-1]["reference_lean"])


if __name__ == "__main__":
    unittest.main()
