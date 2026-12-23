from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from mathlang.arm_contract import BLINDED_ARM_CODES
from mathlang.blind_audit import (
    ALLOWED_AUDIT_KEYS,
    assert_isolated,
    candidate_key,
)
from mathlang.blind_audit_cli import main as cli_main
from mathlang.blind_audit_executor import (
    BlindAuditExecutorError,
    cohen_kappa,
    execute_blind_audit,
)
from mathlang.blind_audit_fakes import (
    fake_adjudicator,
    fake_annotator_a,
    fake_annotator_b,
    fake_batch,
    make_adjudicator,
)
from mathlang.blind_audit import (
    AuditCandidate,
    AuditPlan,
    AuditPlanEntry,
)
from mathlang.blind_audit_executor import BlindAuditExecutorError as ExecutorError


TMP_ROOT = Path("F:/wb_tmp")


def _run(tmp_path: Path, *, size: int = 10, guesses: int = 2, **kwargs):
    tasks, gold, truth = fake_batch(size=size, correct_guesses=guesses)
    return execute_blind_audit(
        run_id="fake-run",
        tasks=tasks,
        gold=gold,
        truth=truth,
        annotator_a=kwargs.pop("annotator_a", fake_annotator_a),
        annotator_b=kwargs.pop("annotator_b", fake_annotator_b),
        adjudicator=kwargs.pop("adjudicator", fake_adjudicator),
        out_path=tmp_path / "artifact.json",
        **kwargs,
    )


def _constant_annotator(decision: str, guess: str = "X1"):
    def annotate(payload, *, guideline_version):
        assert_isolated(payload)
        return {
            "decision": decision,
            "guessed_arm_code": guess,
            "raw": {
                "role": "constant",
                "decision": decision,
                "guideline_version": guideline_version,
                "guessed_arm_code": guess,
            },
        }

    return annotate


class BlindAuditExecutorTests(unittest.TestCase):
    def test_payload_isolation_is_asserted_before_every_call(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            report = _run_report(Path(tmp) / "artifact.json")
            self.assertTrue(report["audits"])
            for audit in report["audits"]:
                self.assertEqual(
                    set(audit["payload"]), set(ALLOWED_AUDIT_KEYS)
                )
                assert_isolated(audit["payload"])
            for round_record in report["annotation_rounds"]:
                for item in round_record["annotations"].values():
                    for role in ("a", "b"):
                        self.assertEqual(
                            item[role]["raw"]["payload_keys"],
                            sorted(ALLOWED_AUDIT_KEYS),
                        )

    def test_cross_arm_dedupe_audits_candidate_once(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            tasks, gold, truth = fake_batch(size=2)
            clone = dict(tasks[0])
            clone["task_id"] = "task-0-clone"
            clone["blinded_arm_code"] = "X4"
            report = execute_blind_audit(
                run_id="dedupe-run",
                tasks=[tasks[0], clone],
                gold=gold,
                truth=truth,
                annotator_a=fake_annotator_a,
                annotator_b=fake_annotator_b,
                adjudicator=fake_adjudicator,
            )
            self.assertEqual(report["dedupe"]["llm_candidates_selected"], 2)
            self.assertEqual(report["dedupe"]["unique_candidates_audited"], 1)
            self.assertEqual(len(report["audits"]), 1)
            self.assertEqual(len(report["dedupe"]["occurrences"][report["audits"][0]["candidate_key"]]), 2)
            self.assertEqual(len(report["annotation_rounds"][-1]["annotations"]), 1)

    def test_three_call_cap_records_excess_for_manual_adjudication(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            tasks, gold, truth = fake_batch(size=5)
            capped = dict(tasks[0])
            capped["task_id"] = "cap-task"
            capped["attempts"] = [dict(task["attempts"][0]) for task in tasks]
            capped["terminal_attempt_no"] = 5
            candidates = []
            entries = []
            for index, attempt in enumerate(capped["attempts"], start=1):
                key = candidate_key(attempt["candidate_statement"])
                candidates.append(
                    AuditCandidate(
                        candidate_key=key,
                        candidate_statement=attempt["candidate_statement"],
                        candidate_lean_source=attempt["candidate"]["source"],
                        statement_equivalent=None,
                        attempt_no=index,
                    )
                )
                entries.append(
                    AuditPlanEntry(
                        candidate_key=key,
                        attempt_no=index,
                        disposition="llm_audit",
                        terminal=False,
                        inconsistent=False,
                    )
                )
            plan = AuditPlan(
                task_id="cap-task",
                pass_at_3=False,
                terminal_success=False,
                inconsistent_pass_terminal=False,
                entries=tuple(entries),
                llm_candidates=tuple(candidates),
            )
            with patch("mathlang.blind_audit_executor.plan_blind_audit", return_value=plan):
                report = execute_blind_audit(
                    run_id="cap-run",
                    tasks=[capped],
                    gold=gold,
                    truth=truth,
                    annotator_a=fake_annotator_a,
                    annotator_b=fake_annotator_b,
                    adjudicator=fake_adjudicator,
                )
            self.assertEqual(report["dedupe"]["unique_candidates_audited"], 3)
            self.assertEqual(len(report["manual_adjudication_queue"]), 2)
            self.assertTrue(all(
                item["reason"] == "llm_cap_exceeded"
                for item in report["manual_adjudication_queue"]
            ))
            self.assertEqual(report["metrics"]["trace_completeness"]["count"], 5)
            self.assertEqual(report["metrics"]["trace_completeness"]["n"], 5)

    def test_double_annotation_kappa_and_third_party_adjudication(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            report = _run_report(Path(tmp) / "r.json")
            self.assertEqual(report["status"], "completed")
            self.assertAlmostEqual(report["kappa"]["final"], 0.8, places=9)
            self.assertFalse(report["kappa"]["revision_triggered"])
            self.assertEqual(len(report["annotation_rounds"]), 1)
            self.assertEqual(len(report["annotation_rounds"][0]["disagreements"]), 1)
            self.assertEqual(len(report["adjudications"]), 1)
            adjudicated_key = report["adjudications"][0]["candidate_key"]
            self.assertEqual(report["final_decisions"][adjudicated_key]["source"], "third_party")
            self.assertEqual(report["metrics"]["overall"]["accuracy"]["count"], 10)

    def test_low_kappa_triggers_guideline_revision_not_label_merge(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            tasks, gold, truth = fake_batch(size=4)

            def a(payload, *, guideline_version):
                decision = (
                    "accept" if "EQUIV_true" in payload["candidate_statement"] else "reject"
                ) if guideline_version >= 2 else "accept"
                return {"decision": decision, "guessed_arm_code": "X1", "raw": {"v": guideline_version}}

            def b(payload, *, guideline_version):
                decision = (
                    "accept" if "EQUIV_true" in payload["candidate_statement"] else "reject"
                ) if guideline_version >= 2 else "reject"
                return {"decision": decision, "guessed_arm_code": "X1", "raw": {"v": guideline_version}}

            report = execute_blind_audit(
                run_id="revision-run",
                tasks=tasks,
                gold=gold,
                truth=truth,
                annotator_a=a,
                annotator_b=b,
                adjudicator=fake_adjudicator,
            )
            self.assertEqual(len(report["annotation_rounds"]), 2)
            self.assertAlmostEqual(report["annotation_rounds"][0]["kappa"], 0.0, places=9)
            self.assertAlmostEqual(report["annotation_rounds"][1]["kappa"], 1.0, places=9)
            self.assertTrue(report["kappa"]["revision_triggered"])
            self.assertEqual(report["kappa"]["accepted_guideline_version"], 2)
            self.assertFalse(report["kappa"]["labels_merged_without_revision"])
            self.assertEqual(len(report["final_decisions"]), 4)

    def test_low_kappa_after_revision_does_not_merge_or_adjudicate(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            tasks, gold, truth = fake_batch(size=4)
            calls: list[Any] = []

            def adjudicator(payload, *, decision_a, decision_b, guideline_version):
                calls.append((decision_a, decision_b, guideline_version))
                return fake_adjudicator(
                    payload,
                    decision_a=decision_a,
                    decision_b=decision_b,
                    guideline_version=guideline_version,
                )

            report = execute_blind_audit(
                run_id="failed-kappa-run",
                tasks=tasks,
                gold=gold,
                truth=truth,
                annotator_a=lambda payload, *, guideline_version: {
                    "decision": "accept", "guessed_arm_code": "X1", "raw": {}
                },
                annotator_b=lambda payload, *, guideline_version: {
                    "decision": "reject", "guessed_arm_code": "X1", "raw": {}
                },
                adjudicator=adjudicator,
            )
            self.assertEqual(report["status"], "kappa_below_threshold")
            self.assertEqual(report["final_decisions"], {})
            self.assertEqual(report["adjudications"], [])
            self.assertEqual(calls, [])
            self.assertFalse(report["kappa"]["labels_merged_without_revision"])

    def test_blinding_failure_when_wilson_lower_bound_exceeds_chance(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            tasks, gold, truth = fake_batch(size=10, correct_guesses=10)
            report = execute_blind_audit(
                run_id="bad-blind-run",
                tasks=tasks,
                gold=gold,
                truth=truth,
                annotator_a=fake_annotator_a,
                annotator_b=fake_annotator_b,
                adjudicator=fake_adjudicator,
            )
            self.assertEqual(report["blinding"]["correct"], 10)
            self.assertGreater(report["blinding"]["wilson_low"], 0.20)
            self.assertTrue(report["blinding"]["blinding_failure"])
            self.assertTrue(report["blinding"]["requires_input_reseal"])

    def test_per_arm_and_overall_rates_carry_counts_and_wilson_ci(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            report = _run_report(Path(tmp) / "r.json")
            accuracy = report["metrics"]["overall"]["accuracy"]
            self.assertEqual((accuracy["count"], accuracy["n"]), (10, 10))
            self.assertEqual(len(accuracy["ci95"]), 2)
            self.assertEqual(
                (report["metrics"]["overall"]["sensitivity"]["count"],
                 report["metrics"]["overall"]["sensitivity"]["n"]),
                (5, 5),
            )
            for arm, bucket in report["metrics"]["per_arm"].items():
                self.assertGreater(bucket["n"], 0)
                for name in ("false_reject", "false_accept", "uncertain"):
                    interval = bucket[f"{name}_interval"]
                    self.assertEqual(interval["n"], bucket["n"])
                    self.assertEqual(len(interval["ci95"]), 2)
                self.assertTrue(arm.startswith("X"))
            self.assertNotEqual(
                report["gates"]["a_confirm"]["basis"],
                report["gates"]["protocol_6_2"]["basis"],
            )
            self.assertEqual(report["gates"]["a_confirm"]["accuracy"]["threshold"], 0.90)
            self.assertEqual(report["gates"]["protocol_6_2"]["accuracy"]["threshold"], 0.85)
            self.assertEqual(report["gates"]["protocol_final_gate"]["accuracy"]["threshold"], 0.85)

    def test_preflight_blocks_candidates_without_deterministic_or_kernel_check(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            tasks, gold, truth = fake_batch(size=2)
            task = dict(tasks[0])
            attempt = dict(task["attempts"][0])
            attempt.pop("proof_kernel_accepted")
            task["attempts"] = [attempt]
            report = execute_blind_audit(
                run_id="blocked-run",
                tasks=[task],
                gold=gold,
                truth=truth,
                annotator_a=fake_annotator_a,
                annotator_b=fake_annotator_b,
                adjudicator=fake_adjudicator,
            )
            self.assertEqual(report["status"], "no_auditable_candidates")
            self.assertEqual(report["dedupe"]["unique_candidates_audited"], 0)
            self.assertEqual(len(report["preflight"]["blocked_before_audit"]), 1)
            self.assertEqual(
                report["preflight"]["blocked_before_audit"][0]["reason"],
                "lean_kernel_acceptance_missing",
            )
            self.assertEqual(report["final_decisions"], {})

    def test_artifact_is_deterministic_across_paths(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            first = _run_report(Path(tmp) / "a.json")
            second = _run_report(Path(tmp) / "b.json")
            self.assertEqual(first["artifact_sha256"], second["artifact_sha256"])
            self.assertEqual(
                (Path(tmp) / "a.json").read_bytes(),
                (Path(tmp) / "b.json").read_bytes(),
            )

    def test_gate_failures_are_reported_not_fabricated(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            tasks, gold, truth = fake_batch(size=10)
            always_reject = lambda payload, *, guideline_version: {
                "decision": "reject", "guessed_arm_code": "X1", "raw": {}
            }
            report = execute_blind_audit(
                run_id="bad-accuracy-run",
                tasks=tasks,
                gold=gold,
                truth=truth,
                annotator_a=always_reject,
                annotator_b=always_reject,
                adjudicator=fake_adjudicator,
            )
            self.assertEqual(report["metrics"]["overall"]["accuracy"]["count"], 5)
            self.assertFalse(report["gates"]["a_confirm"]["accuracy"]["pass"])
            self.assertFalse(report["gates"]["protocol_6_2"]["accuracy"]["pass"])
            self.assertEqual(report["status"], "completed")

    def test_cli_fake_e2e_writes_log_and_uses_utf8_stdout(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = cli_main(["fake-e2e", "--out", str(Path(tmp) / "evidence")])
            self.assertEqual(code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertTrue(payload["zero_api"])
            self.assertTrue(Path(payload["artifact_path"]).exists())
            self.assertTrue(Path(payload["log_path"]).exists())
            self.assertEqual(len(payload["artifact_sha256"]), 64)


def _run_report(out_path: Path) -> dict:
    tasks, gold, truth = fake_batch(size=10)
    return execute_blind_audit(
        run_id="fake-audit-10",
        tasks=tasks,
        gold=gold,
        truth=truth,
        annotator_a=fake_annotator_a,
        annotator_b=fake_annotator_b,
        adjudicator=fake_adjudicator,
        out_path=out_path,
    )


if __name__ == "__main__":
    unittest.main()
