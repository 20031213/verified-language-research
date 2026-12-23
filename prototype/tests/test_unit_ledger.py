from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mathlang.result_store import (
    BATCH_PROMPT_STOP,
    UNIT_TOKEN_CAP,
    BatchBudgetStop,
    InvalidStateError,
    ResultStore,
    UnitBudgetError,
)


TMP_ROOT = Path("F:/wb_tmp")


def _register(store: ResultStore, task_id: str = "task", repeat: int = 0) -> None:
    store.register_unit(
        "run-units",
        task_id=task_id,
        arm_spec_id="C2_DIAG_ROUTED",
        blinded_arm_code="X2",
        repeat=repeat,
        payload={"informal_statement": "i"},
    )


def _claim(store: ResultStore, worker: str = "w1") -> dict:
    unit = store.claim_unit("run-units", worker_id=worker)
    assert unit is not None
    return unit


class UnitStateMachineTests(unittest.TestCase):
    def test_five_arm_units_are_queued_then_reserved(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                unit = store.get_unit("run-units", "task", "C2_DIAG_ROUTED", 0)
                self.assertEqual(unit["status"], "queued")
                self.assertEqual(unit["blinded_arm_code"], "X2")
                self.assertEqual(unit["attempt_count"], 0)
                claimed = _claim(store)
                self.assertEqual(claimed["status"], "reserved")
                self.assertEqual(claimed["worker_id"], "w1")
                self.assertIsNone(store.claim_unit("run-units", worker_id="w2"))

    def test_full_path_to_terminal_records_every_event(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                _claim(store)
                store.transition_unit(
                    "run-units", "task", "C2_DIAG_ROUTED", 0,
                    expected="reserved", target="request_prepared",
                )
                store.transition_unit(
                    "run-units", "task", "C2_DIAG_ROUTED", 0,
                    expected="request_prepared", target="request_sent",
                )
                store.transition_unit(
                    "run-units", "task", "C2_DIAG_ROUTED", 0,
                    expected="request_sent", target="response_recorded",
                )
                store.transition_unit(
                    "run-units", "task", "C2_DIAG_ROUTED", 0,
                    expected="response_recorded", target="verified",
                )
                store.finalize_unit(
                    "run-units", "task", "C2_DIAG_ROUTED", 0,
                    first_pass_success=True,
                    pass_at_3=True,
                    terminal_success=True,
                    final_record={"status": "verified"},
                )
                unit = store.get_unit("run-units", "task", "C2_DIAG_ROUTED", 0)
                self.assertEqual(unit["status"], "terminal")
                self.assertEqual(unit["first_pass_success"], 1)
                self.assertEqual(unit["pass_at_3"], 1)
                self.assertEqual(unit["terminal_success"], 1)
                self.assertEqual(unit["terminal_missed_valid"], 0)
                self.assertIsNone(unit["worker_id"])
                kinds = [event["kind"] for event in store.list_events("run-units")]
                for expected in (
                    "unit_queued",
                    "unit_reserved",
                    "unit_request_prepared",
                    "unit_request_sent",
                    "unit_response_recorded",
                    "unit_verified",
                    "unit_terminal",
                ):
                    self.assertIn(expected, kinds)
                with self.assertRaises(InvalidStateError):
                    store.transition_unit(
                        "run-units", "task", "C2_DIAG_ROUTED", 0,
                        expected="terminal", target="reserved",
                    )

    def test_illegal_skip_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                with self.assertRaises(InvalidStateError):
                    store.transition_unit(
                        "run-units", "task", "C2_DIAG_ROUTED", 0,
                        expected="queued", target="request_sent",
                    )

    def test_duplicate_registration_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                with self.assertRaises(InvalidStateError):
                    _register(store)


class UnitBudgetTests(unittest.TestCase):
    def test_unit_cap_is_three_full_attempts(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                _claim(store)
                for attempt in (1, 2, 3):
                    result = store.reserve_unit_budget(
                        "run-units", "task", "C2_DIAG_ROUTED", 0,
                        prompt_tokens=4096,
                        completion_tokens=16384,
                        attempt_no=attempt,
                    )
                self.assertEqual(result["unit_total_after"], UNIT_TOKEN_CAP)
                self.assertEqual(result["unit_remaining"], 0)
                with self.assertRaises(UnitBudgetError):
                    store.reserve_unit_budget(
                        "run-units", "task", "C2_DIAG_ROUTED", 0,
                        prompt_tokens=4096,
                        completion_tokens=16384,
                        attempt_no=4,
                    )
                self.assertEqual(
                    store.get_unit("run-units", "task", "C2_DIAG_ROUTED", 0)[
                        "attempt_count"
                    ],
                    3,
                )

    def test_settlement_releases_reservation_and_records_actuals(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                _claim(store)
                store.reserve_unit_budget(
                    "run-units", "task", "C2_DIAG_ROUTED", 0,
                    prompt_tokens=4096, completion_tokens=16384, attempt_no=1,
                )
                result = store.settle_unit_budget(
                    "run-units", "task", "C2_DIAG_ROUTED", 0,
                    prompt_reserved=4096,
                    completion_reserved=16384,
                    actual_prompt=500,
                    actual_completion=2000,
                    attempt_no=1,
                )
                self.assertFalse(result["budget_violation"])
                unit = store.get_unit("run-units", "task", "C2_DIAG_ROUTED", 0)
                self.assertEqual(unit["reserved_prompt"], 0)
                self.assertEqual(unit["reserved_completion"], 0)
                self.assertEqual(unit["settled_prompt"], 500)
                self.assertEqual(unit["settled_completion"], 2000)
                status = store.batch_budget_status("run-units")
                self.assertEqual(status["prompt_settled"], 500)
                self.assertEqual(status["completion_settled"], 2000)

    def test_settlement_beyond_reservation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                _claim(store)
                with self.assertRaises(InvalidStateError):
                    store.settle_unit_budget(
                        "run-units", "task", "C2_DIAG_ROUTED", 0,
                        prompt_reserved=1,
                        completion_reserved=1,
                        actual_prompt=1,
                        actual_completion=1,
                    )

    def test_actual_usage_above_unit_cap_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                _claim(store)
                store.reserve_unit_budget(
                    "run-units", "task", "C2_DIAG_ROUTED", 0,
                    prompt_tokens=4096, completion_tokens=16384, attempt_no=1,
                )
                result = store.settle_unit_budget(
                    "run-units", "task", "C2_DIAG_ROUTED", 0,
                    prompt_reserved=4096,
                    completion_reserved=16384,
                    actual_prompt=40000,
                    actual_completion=30000,
                    attempt_no=1,
                )
                self.assertTrue(result["budget_violation"])
                unit = store.get_unit("run-units", "task", "C2_DIAG_ROUTED", 0)
                self.assertTrue(unit["budget_violation"])
                self.assertIn(
                    "budget_violation",
                    [event["kind"] for event in store.list_events("run-units")],
                )

    def test_batch_stop_line_blocks_new_reservation(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                _claim(store)
                with patch("mathlang.result_store.BATCH_PROMPT_STOP", 100):
                    with self.assertRaises(BatchBudgetStop):
                        store.reserve_unit_budget(
                            "run-units", "task", "C2_DIAG_ROUTED", 0,
                            prompt_tokens=101, completion_tokens=1,
                        )
                self.assertGreater(BATCH_PROMPT_STOP, 100)

    def test_eighty_percent_warning_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store)
                _claim(store)
                with (
                    patch("mathlang.result_store.BATCH_PROMPT_STOP", 1000),
                    patch("mathlang.result_store.BATCH_COMPLETION_STOP", 1000),
                ):
                    result = store.reserve_unit_budget(
                        "run-units", "task", "C2_DIAG_ROUTED", 0,
                        prompt_tokens=900, completion_tokens=50,
                    )
                    self.assertTrue(result["warning"])
                self.assertIn(
                    "budget_warning",
                    [event["kind"] for event in store.list_events("run-units")],
                )


class UnitRecoveryTests(unittest.TestCase):
    def test_restart_requeues_unsent_and_flags_sent_units(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "r.db"
            with ResultStore(db_path) as store:
                store.create_run("run-units", config={}, dataset_sha256="d")
                _register(store, task_id="unsent")
                _register(store, task_id="sent")
                _claim(store)
                store.transition_unit(
                    "run-units", "unsent", "C2_DIAG_ROUTED", 0,
                    expected="reserved", target="request_prepared",
                )
                _claim(store)
                store.transition_unit(
                    "run-units", "sent", "C2_DIAG_ROUTED", 0,
                    expected="reserved", target="request_prepared",
                )
                store.transition_unit(
                    "run-units", "sent", "C2_DIAG_ROUTED", 0,
                    expected="request_prepared", target="request_sent",
                )
            with ResultStore(db_path) as store:
                counts = store.recover_units("run-units")
                self.assertEqual(counts["prepared_back_to_queued"], 1)
                self.assertEqual(counts["request_sent_to_reconciliation"], 1)
                unsent = store.get_unit("run-units", "unsent", "C2_DIAG_ROUTED", 0)
                sent = store.get_unit("run-units", "sent", "C2_DIAG_ROUTED", 0)
                self.assertEqual(unsent["status"], "queued")
                self.assertEqual(sent["status"], "needs_reconciliation")


if __name__ == "__main__":
    unittest.main()
