from __future__ import annotations

import unittest

from mathlang.paired_analysis import evaluate_paired_blocks


def record(task: str, repeat: int, blocks: list[tuple[int, int, int]]) -> dict:
    attempts = []
    for attempt_no, block_tokens, prompt_tokens in blocks:
        attempts.append(
            {
                "attempt_no": attempt_no,
                "diagnostic_block": {"reason": "type", "node": "n01/08", "strategy": "C"},
                "diagnostic_block_tokens": block_tokens,
                "prompt_tokens": prompt_tokens,
            }
        )
    return {"name": task, "repeat": repeat, "attempt_log": attempts}


class PairedAnalysisTests(unittest.TestCase):
    def test_pairs_by_task_repeat_attempt_and_reports_both_token_differences(self) -> None:
        left = [
            record("a", 0, [(1, 100, 1000), (2, 80, 1100)]),
            record("b", 1, [(1, 90, 900)]),
        ]
        right = [
            record("a", 0, [(1, 108, 1050), (2, 90, 1200)]),
            record("b", 1, [(1, 95, 950)]),
        ]
        result = evaluate_paired_blocks(left, right, left_arm="left", right_arm="right")
        self.assertEqual(result["pairing_coverage"], 1.0)
        self.assertEqual(result["paired_attempts"], 3)
        self.assertEqual(result["gate"], "未通过")
        self.assertEqual(result["max_structural_block_relative_difference"], 0.125)
        self.assertEqual(result["total_prompt_relative_differences"], [0.05, 100 / 1100, 50 / 900])

    def test_low_coverage_is_not_evaluable(self) -> None:
        left = [record("a", 0, [(1, 100, 1000)])]
        right = [record("b", 0, [(1, 100, 1000)])]
        result = evaluate_paired_blocks(left, right, left_arm="left", right_arm="right")
        self.assertEqual(result["paired_attempts"], 0)
        self.assertEqual(result["pairing_coverage"], 0.0)
        self.assertEqual(result["gate"], "无法评估")

    def test_missing_counterpart_is_reported_but_excluded_from_width_denominator(self) -> None:
        left = [record("a", 0, [(1, 100, 1000), (2, 100, 1000)])]
        right = [record("a", 0, [(1, 105, 1000)])]
        result = evaluate_paired_blocks(left, right, left_arm="left", right_arm="right")
        self.assertEqual(result["pairing_coverage"], 0.5)
        self.assertEqual(result["paired_attempts"], 1)
        self.assertEqual(result["unpaired_sequences"], [["a", 0, 2]])
        self.assertEqual(result["structural_block_comparisons"], 1)
        self.assertEqual(result["gate"], "通过")

    def test_missing_token_counts_cannot_pass_the_gate(self) -> None:
        left = [record("a", 0, [(1, 100, 1000)])]
        right = [record("a", 0, [(1, 100, 1000)])]
        del right[0]["attempt_log"][0]["diagnostic_block_tokens"]
        result = evaluate_paired_blocks(left, right, left_arm="left", right_arm="right")
        self.assertEqual(result["pairing_coverage"], 1.0)
        self.assertEqual(result["gate"], "无法评估")
        self.assertFalse(result["token_measurement_complete"])


if __name__ == "__main__":
    unittest.main()
