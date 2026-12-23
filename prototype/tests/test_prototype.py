from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from mathlang import TypeCheckError, compile_source


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = (ROOT / "examples" / "general.math").read_text(encoding="utf-8")


def run_generated(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        check=False,
    )


class PrototypeTests(unittest.TestCase):
    def test_sample_runs_and_produces_expected_output(self) -> None:
        result = compile_source(SAMPLE)
        completed = run_generated(result.code)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "55\n15\n[1, 2, 3, 4]\n")

    def test_general_program_without_math_constructs(self) -> None:
        source = """
        fn classify(n: Int) -> String {
            if n < 0 { "negative" } else { "nonnegative" }
        }
        print(classify(-3))
        print(classify(3))
        """
        result = compile_source(source)
        completed = run_generated(result.code)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "negative\nnonnegative\n")

    def test_if_branch_is_lazy(self) -> None:
        source = """
        fn mark(x: Int) -> Int { print(x) x }
        fn choose(flag: Bool) -> Int {
            if flag { mark(1) } else { mark(2) }
        }
        print(choose(true))
        """
        result = compile_source(source)
        completed = run_generated(result.code)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "1\n1\n")

    def test_trace_links_source_to_generated_lines(self) -> None:
        result = compile_source(SAMPLE)
        generated_lines = result.code.splitlines()
        self.assertGreater(len(result.trace), 10)
        for record in result.trace:
            self.assertGreaterEqual(record["target_line"], 1)
            self.assertLessEqual(record["target_line"], len(generated_lines))
            self.assertEqual(record["source"][0] > 0, True)
            self.assertIn(f"n{record['node_id']}", generated_lines[record["target_line"] - 1])

    def test_lowering_is_deterministic(self) -> None:
        first = compile_source(SAMPLE)
        second = compile_source(SAMPLE)
        self.assertEqual(first.code, second.code)
        self.assertEqual(first.trace, second.trace)

    def test_type_annotation_mismatch_is_rejected(self) -> None:
        with self.assertRaises(TypeCheckError):
            compile_source('let x: Int = "wrong"')

    def test_unknown_variable_is_rejected(self) -> None:
        with self.assertRaises(TypeCheckError):
            compile_source("print(missing)")

    def test_list_element_mismatch_is_rejected(self) -> None:
        with self.assertRaises(TypeCheckError):
            compile_source("let xs = [1, true]")

    def test_float_sum(self) -> None:
        source = """
        fn half_sum(n: Int) -> Float {
            sum(i, 1, n, i / 2.0)
        }
        print(half_sum(4))
        """
        result = compile_source(source)
        completed = run_generated(result.code)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "5.0\n")


if __name__ == "__main__":
    unittest.main()
