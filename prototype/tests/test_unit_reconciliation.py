from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mathlang.r5_fakes import FakeLeanVerifier, ScriptedLLM, SimulatedCrash
from mathlang.r5_runner import execute_unit
from mathlang.result_store import InvalidStateError, ResultStore


TMP_ROOT = Path("F:/wb_tmp")
RUN_ID = "run-reconciliation"
ARM = "C2_DIAG_ROUTED"
CODE = "X2"
PROMPT_RESERVE = 4096
COMPLETION_RESERVE = 16384
PROBLEM = {
    "name": "foo",
    "informal_statement": "for every natural number x, x equals x",
    "formal_statement": "theorem foo (x : Nat) : x = x := by sorry",
}


def _register(store: ResultStore, task_id: str) -> None:
    store.register_unit(
        RUN_ID,
        task_id=task_id,
        arm_spec_id=ARM,
        blinded_arm_code=CODE,
        repeat=0,
        payload={"informal_statement": PROBLEM["informal_statement"]},
    )


def _needs_reconciliation(
    store: ResultStore,
    task_id: str = "task-1",
    *,
    prompt: int = PROMPT_RESERVE,
    completion: int = COMPLETION_RESERVE,
) -> None:
    """Drain a unit to needs_reconciliation with an outstanding reservation."""

    _register(store, task_id)
    claimed = store.claim_unit(RUN_ID, worker_id="worker-1", task_id=task_id)
    assert claimed is not None
    store.reserve_unit_budget(
        RUN_ID, task_id, ARM, 0,
        prompt_tokens=prompt, completion_tokens=completion,
    )
    for expected, target in (
        ("reserved", "request_prepared"),
        ("request_prepared", "request_sent"),
        ("request_sent", "sent_but_response_unknown"),
        ("sent_but_response_unknown", "needs_reconciliation"),
    ):
        store.transition_unit(
            RUN_ID, task_id, ARM, 0, expected=expected, target=target
        )


def _unit(store: ResultStore, task_id: str = "task-1") -> dict:
    return store.get_unit(RUN_ID, task_id, ARM, 0)


class UnitReconciliationTests(unittest.TestCase):
    def test_settle_releases_reservation_and_closes_unit(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run(RUN_ID, config={}, dataset_sha256="d")
                _needs_reconciliation(store)

                result = store.settle_unit(
                    RUN_ID, "task-1", ARM, 0,
                    reconciliation_id="settle-1",
                    note="provider confirmed processed after manual check",
                    actual_prompt=1200,
                    actual_completion=4800,
                    final_record={"status": "verified_manually"},
                )

                self.assertEqual(result["ruling"], "settle")
                self.assertEqual(result["status"], "terminal")
                unit = _unit(store)
                self.assertEqual(unit["status"], "terminal")
                self.assertEqual(unit["reserved_prompt"], 0)
                self.assertEqual(unit["reserved_completion"], 0)
                self.assertEqual(unit["settled_prompt"], 1200)
                self.assertEqual(unit["settled_completion"], 4800)
                self.assertEqual(unit["first_pass_success"], 0)
                self.assertEqual(unit["final_record"]["ruling"], "settle")
                self.assertEqual(unit["final_record"]["note"],
                                 "provider confirmed processed after manual check")
                ledger = store.batch_budget_status(RUN_ID)
                self.assertEqual(ledger["prompt_reserved"], 0)
                self.assertEqual(ledger["completion_reserved"], 0)
                self.assertEqual(ledger["prompt_settled"], 1200)
                self.assertEqual(ledger["completion_settled"], 4800)

                events = [event["kind"] for event in store.list_events(RUN_ID)]
                self.assertIn("unit_reconciliation", events)
                self.assertIn("budget_settled", events)
                self.assertIn("unit_terminal", events)
                self.assertEqual(events.count("unit_queued"), 1)

    def test_release_closes_unit_without_claiming_usage(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run(RUN_ID, config={}, dataset_sha256="d")
                _needs_reconciliation(store)

                result = store.release_unit(
                    RUN_ID, "task-1", ARM, 0,
                    reconciliation_id="release-1",
                    note="provider confirmed the request never left the queue",
                )

                self.assertEqual(result["ruling"], "release")
                self.assertEqual(result["status"], "terminal")
                unit = _unit(store)
                self.assertEqual(unit["reserved_prompt"], 0)
                self.assertEqual(unit["settled_prompt"], 0)
                self.assertEqual(unit["error"]["kind"], "manual_release")
                self.assertEqual(unit["terminal_success"], 0)

    def test_restart_reconciles_crashed_unit_then_settles(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "r.db"
            with ResultStore(db_path) as store:
                store.create_run(RUN_ID, config={}, dataset_sha256="d")
                _register(store, "task-1")
                with self.assertRaises(SimulatedCrash):
                    execute_unit(
                        store,
                        run_id=RUN_ID,
                        task_id="task-1",
                        arm_spec_id=ARM,
                        repeat=0,
                        problem=PROBLEM,
                        provider=ScriptedLLM([SimulatedCrash("process died")]),
                        verifier=FakeLeanVerifier([]),
                        worker_id="worker-1",
                    )
                self.assertEqual(_unit(store)["status"], "request_sent")

            with ResultStore(db_path) as store:
                counts = store.recover_units(RUN_ID)
                self.assertEqual(counts["request_sent_to_reconciliation"], 1)
                self.assertEqual(_unit(store)["status"], "needs_reconciliation")
                # execute_unit reserves max_attempts × (prompt_reserve + max_tokens)
                # so a unit cannot consume three rounds without the ledger
                # having booked them up front.  Default max_attempts is 3.
                self.assertEqual(
                    _unit(store)["reserved_prompt"],
                    3 * PROMPT_RESERVE,
                )
                store.settle_unit(
                    RUN_ID, "task-1", ARM, 0,
                    reconciliation_id="crash-settle-1",
                    note="restart: provider response recovered from billing record",
                    actual_prompt=2048,
                    actual_completion=8192,
                )

            with ResultStore(db_path) as store:
                unit = _unit(store)
                self.assertEqual(unit["status"], "terminal")
                self.assertEqual(unit["reserved_prompt"], 0)
                self.assertEqual(unit["settled_completion"], 8192)
                self.assertEqual(store.integrity_check(), "ok")
                self.assertEqual(
                    store.recover_units(RUN_ID),
                    {"request_sent_to_reconciliation": 0, "prepared_back_to_queued": 0},
                )

    def test_requeue_releases_reservation_and_returns_to_queue(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "r.db"
            with ResultStore(db_path) as store:
                store.create_run(RUN_ID, config={}, dataset_sha256="d")
                _needs_reconciliation(store)

                result = store.requeue_unit(
                    RUN_ID, "task-1", ARM, 0,
                    reconciliation_id="requeue-1",
                    note="request not processed; safe to retry",
                )

                self.assertEqual(result["ruling"], "requeue")
                self.assertEqual(result["status"], "queued")
                unit = _unit(store)
                self.assertEqual(unit["status"], "queued")
                self.assertIsNone(unit["worker_id"])
                self.assertEqual(unit["reserved_prompt"], 0)
                self.assertEqual(unit["reserved_completion"], 0)
                self.assertEqual(unit["settled_prompt"], 0)
                self.assertEqual(unit["attempt_count"], 1)
                claimed = store.claim_unit(
                    RUN_ID, worker_id="worker-2", task_id="task-1",
                    arm_spec_id=ARM, repeat=0,
                )
                self.assertIsNotNone(claimed)
                self.assertEqual(claimed["status"], "reserved")

            with ResultStore(db_path) as store:
                self.assertEqual(_unit(store)["status"], "reserved")
                self.assertEqual(store.integrity_check(), "ok")
                kinds = [event["kind"] for event in store.list_events(RUN_ID)]
                self.assertEqual(kinds.count("unit_queued"), 2)
                self.assertIn("unit_reconciliation", kinds)

    def test_duplicate_settle_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "r.db"
            with ResultStore(db_path) as store:
                store.create_run(RUN_ID, config={}, dataset_sha256="d")
                _needs_reconciliation(store)
                first = store.settle_unit(
                    RUN_ID, "task-1", ARM, 0,
                    reconciliation_id="settle-dup",
                    note="manual ruling verified",
                    actual_prompt=800,
                    actual_completion=3200,
                )
                second = store.settle_unit(
                    RUN_ID, "task-1", ARM, 0,
                    reconciliation_id="settle-dup",
                    note="manual ruling verified",
                    actual_prompt=800,
                    actual_completion=3200,
                )

                self.assertEqual(first, second)
                self.assertEqual(_unit(store)["settled_prompt"], 800)
                self.assertEqual(store.batch_budget_status(RUN_ID)["prompt_settled"], 800)
                kinds = [event["kind"] for event in store.list_events(RUN_ID)]
                self.assertEqual(kinds.count("unit_reconciliation"), 1)
                self.assertEqual(kinds.count("budget_settled"), 1)
                self.assertEqual(kinds.count("unit_terminal"), 1)
                self.assertEqual(kinds.count("unit_reconciliation_replay"), 1)

            with ResultStore(db_path) as store:
                self.assertEqual(_unit(store)["settled_completion"], 3200)
                self.assertEqual(store.integrity_check(), "ok")

    def test_reconciliation_id_rejects_changed_parameters(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run(RUN_ID, config={}, dataset_sha256="d")
                _needs_reconciliation(store, task_id="task-a")
                _needs_reconciliation(store, task_id="task-b")
                store.settle_unit(
                    RUN_ID, "task-a", ARM, 0,
                    reconciliation_id="fixed-id",
                    note="same id, first unit",
                    actual_prompt=100,
                    actual_completion=100,
                )
                with self.assertRaises(InvalidStateError):
                    store.settle_unit(
                        RUN_ID, "task-b", ARM, 0,
                        reconciliation_id="fixed-id",
                        note="same id, different unit",
                        actual_prompt=100,
                        actual_completion=100,
                    )
                self.assertEqual(_unit(store, "task-b")["status"], "needs_reconciliation")
                self.assertEqual(_unit(store, "task-b")["reserved_prompt"], PROMPT_RESERVE)

    def test_reconcile_is_rejected_outside_needs_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                store.create_run(RUN_ID, config={}, dataset_sha256="d")
                _register(store, "task-1")
                with self.assertRaises(InvalidStateError):
                    store.requeue_unit(
                        RUN_ID, "task-1", ARM, 0,
                        reconciliation_id="invalid-1",
                        note="unit is still queued",
                    )
                with self.assertRaises(ValueError):
                    store.reconcile_unit(
                        RUN_ID, "task-1", ARM, 0,
                        reconciliation_id="invalid-2",
                        note="unknown ruling",
                        ruling="magic",
                    )
                self.assertEqual(_unit(store)["status"], "queued")

    def test_restart_keeps_settled_and_requeued_state_consistent(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "r.db"
            with ResultStore(db_path) as store:
                store.create_run(RUN_ID, config={}, dataset_sha256="d")
                _needs_reconciliation(store, "settled")
                _needs_reconciliation(store, "requeued")
                store.settle_unit(
                    RUN_ID, "settled", ARM, 0,
                    reconciliation_id="restart-settle",
                    note="settle before restart",
                    actual_prompt=512,
                    actual_completion=2048,
                )
                store.requeue_unit(
                    RUN_ID, "requeued", ARM, 0,
                    reconciliation_id="restart-requeue",
                    note="requeue before restart",
                )

            for _ in range(2):
                with ResultStore(db_path) as store:
                    settled = _unit(store, "settled")
                    requeued = _unit(store, "requeued")
                    self.assertEqual(settled["status"], "terminal")
                    self.assertEqual(settled["settled_prompt"], 512)
                    self.assertEqual(requeued["status"], "queued")
                    self.assertEqual(requeued["reserved_prompt"], 0)
                    self.assertEqual(requeued["settled_prompt"], 0)
                    ledger = store.batch_budget_status(RUN_ID)
                    self.assertEqual(ledger["prompt_settled"], 512)
                    self.assertEqual(ledger["completion_settled"], 2048)
                    self.assertEqual(ledger["prompt_reserved"], 0)
                    self.assertEqual(ledger["completion_reserved"], 0)
                    self.assertEqual(store.integrity_check(), "ok")


if __name__ == "__main__":
    unittest.main()
