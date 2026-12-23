from __future__ import annotations

import unittest

from mathlang.blind_audit import (
    AuditCandidate,
    BlindAuditError,
    assert_isolated,
    assess_blinding,
    build_audit_payload,
    candidate_key,
    dedupe_audit_candidates,
    per_arm_error_rates,
    plan_blind_audit,
    wilson_interval,
)


def _candidate(text: str, *, equivalent: bool | None, attempt_no: int) -> dict:
    return {
        "attempt_no": attempt_no,
        "candidate": {"source": f"theorem demo_{attempt_no} : {text} := by rfl"},
        "candidate_statement": f"theorem demo_{attempt_no} : {text} := by",
        "statement": {"statement_equivalent": equivalent},
    }


class PayloadIsolationTests(unittest.TestCase):
    def test_payload_contains_only_the_four_audit_fields(self) -> None:
        payload = build_audit_payload(
            informal_statement="One plus one is two.",
            formal_statement="theorem demo : 1 + 1 = 2 := by",
            candidate_statement="theorem demo : 1 + 1 = 2 := by",
            candidate_lean_source="theorem demo : 1 + 1 = 2 := by norm_num",
        )
        self.assertEqual(
            set(payload.payload),
            {
                "informal_statement",
                "formal_statement",
                "candidate_statement",
                "candidate_lean_source",
            },
        )
        self.assertEqual(len(payload.payload_sha256), 64)
        self.assertEqual(len(payload.candidate_key), 64)
        assert_isolated(payload.payload)

    def test_identity_fields_are_rejected(self) -> None:
        for leaked in (
            {"arm_spec_id": "C2_DIAG_ROUTED"},
            {"diagnostic_block": "R03/n001/C"},
            {"attempt_no": 2},
            {"total_tokens": 123},
            {"rollback_trace": []},
            {"guessed_arm_code": "X1"},
        ):
            with self.subTest(leaked=leaked):
                with self.assertRaises(BlindAuditError):
                    assert_isolated(
                        {
                            "informal_statement": "i",
                            "formal_statement": "f",
                            "candidate_statement": "c",
                            "candidate_lean_source": "s",
                            **leaked,
                        }
                    )

    def test_empty_fields_are_rejected(self) -> None:
        with self.assertRaises(BlindAuditError):
            build_audit_payload(
                informal_statement="",
                formal_statement="f",
                candidate_statement="c",
                candidate_lean_source="s",
            )

    def test_candidate_key_ignores_arm_level_formatting(self) -> None:
        left = "theorem demo : 1 = 1 := by\n  rfl"
        right = "-- same\nlemma demo : 1 = 1 := by rfl"
        self.assertEqual(candidate_key(left), candidate_key(right))


class DedupeAndPlanTests(unittest.TestCase):
    def test_same_candidate_is_audited_once(self) -> None:
        candidates = [
            AuditCandidate("k1", "s", "source", None, 1),
            AuditCandidate("k1", "s", "source", None, 2),
            AuditCandidate("k2", "s2", "source2", None, 3),
        ]
        unique = dedupe_audit_candidates(candidates)
        self.assertEqual([item.candidate_key for item in unique], ["k1", "k2"])

    def test_terminal_candidate_is_always_selected(self) -> None:
        task = {
            "task_id": "t1",
            "attempts": [
                _candidate("1 = 1", equivalent=False, attempt_no=1),
                _candidate("2 = 2", equivalent=False, attempt_no=2),
            ],
            "pass_at_3": False,
            "terminal_success": False,
        }
        plan = plan_blind_audit(task)
        self.assertEqual(len(plan.entries), 1)
        self.assertEqual(plan.entries[0].attempt_no, 2)
        self.assertTrue(plan.entries[0].terminal)
        self.assertEqual(plan.entries[0].disposition, "deterministic_rejected")

    def test_inconsistent_pass_terminal_adds_the_earlier_valid_candidate(self) -> None:
        task = {
            "task_id": "t2",
            "attempts": [
                _candidate("1 = 1", equivalent=True, attempt_no=1),
                _candidate("2 = 2", equivalent=None, attempt_no=2),
            ],
            "pass_at_3": True,
            "terminal_success": False,
        }
        plan = plan_blind_audit(task)
        self.assertTrue(plan.inconsistent_pass_terminal)
        dispositions = {entry.attempt_no: entry.disposition for entry in plan.entries}
        self.assertEqual(dispositions[1], "deterministic_accepted")
        self.assertEqual(dispositions[2], "llm_audit")
        self.assertEqual(len(plan.llm_candidates), 1)

    def test_llm_cap_moves_excess_to_manual_adjudication(self) -> None:
        task = {
            "task_id": "t3",
            "attempts": [_candidate("1 = 1", equivalent=None, attempt_no=1)],
            "pass_at_3": False,
            "terminal_success": False,
        }
        plan = plan_blind_audit(task, max_llm=0)
        self.assertEqual(plan.entries[0].disposition, "manual_adjudication")
        self.assertEqual(len(plan.manual_candidates), 1)

    def test_terminal_success_without_pass_at_3_is_rejected(self) -> None:
        task = {
            "task_id": "t4",
            "attempts": [_candidate("1 = 1", equivalent=True, attempt_no=1)],
            "pass_at_3": False,
            "terminal_success": True,
        }
        with self.assertRaises(BlindAuditError):
            plan_blind_audit(task)

    def test_missing_terminal_attempt_is_rejected(self) -> None:
        task = {
            "task_id": "t5",
            "attempts": [_candidate("1 = 1", equivalent=True, attempt_no=1)],
            "pass_at_3": True,
            "terminal_success": True,
            "terminal_attempt_no": 9,
        }
        with self.assertRaises(BlindAuditError):
            plan_blind_audit(task)


class BlindingAssessmentTests(unittest.TestCase):
    def test_wilson_interval_matches_reference_values(self) -> None:
        low, high = wilson_interval(10, 20)
        self.assertAlmostEqual(low, 0.2992949144, places=9)
        self.assertAlmostEqual(high, 0.7007050856, places=9)
        low, high = wilson_interval(4, 20)
        self.assertAlmostEqual(low, 0.0806563533, places=9)
        self.assertAlmostEqual(high, 0.4160217220, places=9)
        with self.assertRaises(BlindAuditError):
            wilson_interval(0, 0)

    def test_high_accuracy_with_ci_lower_above_chance_fails_blinding(self) -> None:
        guesses = {f"c{i}": ("X1" if i < 10 else "X2") for i in range(20)}
        truth = {key: "X1" for key in guesses}
        report = assess_blinding(guesses, truth)
        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(report["correct"], 10)
        self.assertGreater(report["wilson_low"], 0.20)
        self.assertTrue(report["blinding_failure"])

    def test_low_accuracy_does_not_fail_blinding(self) -> None:
        guesses = {f"c{i}": ("X1" if i < 4 else "X2") for i in range(20)}
        truth = {key: "X1" for key in guesses}
        report = assess_blinding(guesses, truth)
        self.assertLess(report["wilson_low"], 0.20)
        self.assertFalse(report["blinding_failure"])

    def test_no_guesses_are_not_evaluable(self) -> None:
        report = assess_blinding({}, {})
        self.assertEqual(report["status"], "not_evaluable")
        self.assertFalse(report["blinding_failure"])

    def test_missing_truth_or_bad_code_is_rejected(self) -> None:
        with self.assertRaises(BlindAuditError):
            assess_blinding({"c1": "X1"}, {})
        with self.assertRaises(BlindAuditError):
            assess_blinding({"c1": "C2"}, {"c1": "X1"})

    def test_per_arm_error_rates(self) -> None:
        decisions = {
            "a": "accept",
            "b": "reject",
            "c": "accept",
            "d": "uncertain",
        }
        gold = {
            "a": {"arm": "X1", "equivalent": True},
            "b": {"arm": "X2", "equivalent": True},
            "c": {"arm": "X3", "equivalent": False},
            "d": {"arm": "X1", "equivalent": True},
        }
        rates = per_arm_error_rates(decisions, gold)
        self.assertEqual(rates["X1"]["uncertain"], 1)
        self.assertEqual(rates["X1"]["n"], 2)
        self.assertEqual(rates["X1"]["false_reject"], 0)
        self.assertEqual(rates["X2"]["false_reject_rate"], 1.0)
        self.assertEqual(rates["X3"]["false_accept_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
