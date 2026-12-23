from __future__ import annotations

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mathlang.result_store import (
    EXPERIMENT_ID,
    FIVE_ARM_NAMES,
    LEGACY_EXPERIMENT_ID,
    InvalidStateError,
    ResultStore,
)


TMP_ROOT = Path("F:/wb_tmp")


class ResultStoreTests(unittest.TestCase):
    def test_five_arm_identity_is_explicit_and_legacy_labels_are_rejected(self) -> None:
        self.assertEqual(EXPERIMENT_ID, "MECH-V1.5-R5")
        self.assertEqual(
            FIVE_ARM_NAMES,
            (
                "C1_RAW_ERROR",
                "C2_DIAG_ROUTED",
                "C2C_DIAG_FORCED_C",
                "C2V_DIAG_PLACEBO",
                "C2R_DIAG_SAME_ITEM_RANDOM",
            ),
        )
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run("run-identity", config={}, dataset_sha256="dataset")
                for index, arm_spec_id in enumerate(FIVE_ARM_NAMES):
                    store.register_task(
                        "run-identity",
                        task_id="task",
                        arm_spec_id=arm_spec_id,
                        blinded_arm_code=f"X{index + 1}",
                        repeat=0,
                        payload={},
                    )
                for polluted in ("A1", "A2", "A2c", "A2v", "D8", "A3"):
                    with self.subTest(polluted=polluted):
                        with self.assertRaisesRegex(ValueError, "unknown five-arm"):
                            store.register_task(
                                "run-identity",
                                task_id="polluted",
                                arm_spec_id=polluted,
                                blinded_arm_code="X9",
                                repeat=0,
                                payload={},
                            )
                with self.assertRaisesRegex(ValueError, "requires a blinded_arm_code"):
                    store.register_task(
                        "run-identity",
                        task_id="unblinded",
                        arm_spec_id="C1_RAW_ERROR",
                        repeat=0,
                        payload={},
                    )
                task = store.get_task(
                    "run-identity", "task", "C2_DIAG_ROUTED", 0
                )
                self.assertEqual(task["experiment_id"], EXPERIMENT_ID)
                self.assertEqual(task["arm_spec_id"], "C2_DIAG_ROUTED")
                self.assertEqual(task["blinded_arm_code"], "X2")

    def test_restart_reclaims_work_only_when_no_request_is_uncertain(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "results.db"
            with ResultStore(db_path) as store:
                store.create_run("run-recovery", config={}, dataset_sha256="dataset")
                for task_id in ("prepared-task", "responded-task"):
                    store.register_task(
                        "run-recovery", task_id=task_id, arm_spec_id="C2C_DIAG_FORCED_C", repeat=0, blinded_arm_code="X1", payload={}
                    )
                store.claim_task("run-recovery", worker_id="worker")
                store.start_attempt("run-recovery", "prepared-task", "C2C_DIAG_FORCED_C", 0, 1)
                prepared = store.prepare_request(
                    "run-recovery", "prepared-task", "C2C_DIAG_FORCED_C", 0, 1, request={}
                )
                store.claim_task("run-recovery", worker_id="worker")
                store.start_attempt("run-recovery", "responded-task", "C2C_DIAG_FORCED_C", 0, 1)
                responded = store.prepare_request(
                    "run-recovery", "responded-task", "C2C_DIAG_FORCED_C", 0, 1, request={}
                )
                store.mark_request_sent(responded)
                store.record_response(responded, response={"content": "ok"})

            with ResultStore(db_path) as store:
                recovery = store.recover()
                self.assertEqual(recovery["prepared_to_failed_before_send"], 1)
                self.assertEqual(recovery["sent_to_request_unknown"], 0)
                self.assertEqual(store.get_request(prepared)["status"], "failed_before_send")
                self.assertEqual(store.get_request(responded)["status"], "response_received")
                self.assertEqual(
                    store.get_task("run-recovery", "prepared-task", "C2C_DIAG_FORCED_C", 0)["status"],
                    "pending",
                )
                self.assertEqual(
                    store.get_task("run-recovery", "responded-task", "C2C_DIAG_FORCED_C", 0)["status"],
                    "pending",
                )

    def test_recovery_is_scoped_to_the_requested_run(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                request_ids = {}
                for run_id in ("run-a", "run-b"):
                    store.create_run(
                        run_id, config={}, dataset_sha256="dataset",
                        experiment_id=LEGACY_EXPERIMENT_ID,
                    )
                    store.register_task(
                        run_id, task_id="task", arm_spec_id="baseline", repeat=0,
                        payload={}, experiment_id=LEGACY_EXPERIMENT_ID,
                    )
                    store.claim_task(run_id, worker_id="worker")
                    store.start_attempt(
                        run_id, "task", "baseline", 0, 1,
                        experiment_id=LEGACY_EXPERIMENT_ID,
                    )
                    request_ids[run_id] = store.prepare_request(
                        run_id, "task", "baseline", 0, 1, request={},
                        experiment_id=LEGACY_EXPERIMENT_ID,
                    )
                    store.mark_request_sent(request_ids[run_id])

                recovery = store.recover("run-a")

                self.assertEqual(recovery["sent_to_request_unknown"], 1)
                self.assertEqual(store.get_request(request_ids["run-a"])["status"], "request_unknown")
                self.assertEqual(store.get_request(request_ids["run-b"])["status"], "request_sent")
                self.assertEqual(
                    store.get_task(
                        "run-b", "task", "baseline", 0,
                        experiment_id=LEGACY_EXPERIMENT_ID,
                    )["status"],
                    "running",
                )

    def test_backup_contains_committed_wal_results(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "results.db"
            backup_path = Path(tmp) / "backup.db"
            with ResultStore(db_path) as store:
                store.create_run("run-backup", config={}, dataset_sha256="dataset")
                store.register_task(
                    "run-backup", task_id="task", arm_spec_id="C2V_DIAG_PLACEBO", repeat=0, blinded_arm_code="X1", payload={}
                )
                store.claim_task("run-backup", worker_id="worker")
                store.finish_task(
                    "run-backup",
                    "task",
                    "C2V_DIAG_PLACEBO",
                    0,
                    status="completed",
                    first_pass_success=False,
                    terminal_success=True,
                    final_record={"status": "verified"},
                )
                store.backup(backup_path)

            with ResultStore(backup_path) as backup:
                self.assertEqual(backup.integrity_check(), "ok")
                task = backup.get_task("run-backup", "task", "C2V_DIAG_PLACEBO", 0)
                self.assertEqual(task["first_pass_success"], 0)
                self.assertEqual(task["terminal_success"], 1)
                self.assertEqual(task["final_record"], {"status": "verified"})

    def test_batch_registration_is_atomic_and_excludes_a3(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run("run-batch", config={}, dataset_sha256="dataset")
                with self.assertRaisesRegex(ValueError, "unknown five-arm"):
                    store.register_task(
                        "run-batch", task_id="legacy", arm_spec_id="A3", repeat=0, blinded_arm_code="X1", payload={}
                    )
                with self.assertRaisesRegex(InvalidStateError, "duplicate task"):
                    store.register_tasks(
                        "run-batch",
                        [
                            {"task_id": "first", "arm_spec_id": "C1_RAW_ERROR", "blinded_arm_code": "X1", "repeat": 0, "payload": {}},
                            {"task_id": "first", "arm_spec_id": "C2_DIAG_ROUTED", "blinded_arm_code": "X2", "repeat": 0, "payload": {}},
                            {"task_id": "first", "arm_spec_id": "C1_RAW_ERROR", "blinded_arm_code": "X1", "repeat": 0, "payload": {}},
                        ],
                    )
                with self.assertRaises(KeyError):
                    store.get_task("run-batch", "first", "C1_RAW_ERROR", 0)

    def test_concurrent_workers_claim_each_task_once(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "results.db"
            with ResultStore(db_path) as store:
                store.create_run("run-concurrent", config={}, dataset_sha256="dataset")
                store.register_task(
                    "run-concurrent", task_id="only-task", arm_spec_id="C2R_DIAG_SAME_ITEM_RANDOM", repeat=0, blinded_arm_code="X1", payload={}
                )

            barrier = threading.Barrier(2)

            def claim(worker_id: str) -> dict | None:
                with ResultStore(db_path) as worker_store:
                    barrier.wait(timeout=5)
                    return worker_store.claim_task("run-concurrent", worker_id=worker_id)

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(claim, ["worker-1", "worker-2"]))

            claimed = [result for result in results if result is not None]
            self.assertEqual(len(claimed), 1)
            self.assertEqual(claimed[0]["task_id"], "only-task")
            with ResultStore(db_path) as store:
                self.assertEqual(
                    store.get_task("run-concurrent", "only-task", "C2R_DIAG_SAME_ITEM_RANDOM", 0)["status"],
                    "running",
                )

    def test_pre_send_failure_can_retry_without_losing_attempt_history(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run("run-request", config={}, dataset_sha256="dataset")
                store.register_task(
                    "run-request", task_id="task", arm_spec_id="C1_RAW_ERROR", repeat=0, blinded_arm_code="X1", payload={}
                )
                store.claim_task("run-request", worker_id="worker")
                store.start_attempt("run-request", "task", "C1_RAW_ERROR", 0, 1)
                first = store.prepare_request(
                    "run-request", "task", "C1_RAW_ERROR", 0, 1, request={"attempt": 1}
                )
                store.record_pre_send_failure(first, {"code": "dns_failure"})
                self.assertEqual(store.get_request(first)["status"], "failed_before_send")
                self.assertFalse(store.can_send(first))

                second = store.prepare_request(
                    "run-request",
                    "task",
                    "C1_RAW_ERROR",
                    0,
                    1,
                    request_seq=2,
                    request={"attempt": 1},
                )
                store.mark_request_sent(second)
                store.record_response(
                    second,
                    response={"content": "candidate"},
                    usage={"total_tokens": 7},
                    provider_request_id="provider-2",
                )
                self.assertEqual(store.get_request(second)["status"], "response_received")
                self.assertEqual(store.get_request(second)["usage"], {"total_tokens": 7})

    def test_request_sent_crash_requires_explicit_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "results.db"
            store = ResultStore(db_path)
            store.create_run("run-crash", config={}, dataset_sha256="dataset")
            store.register_task(
                "run-crash",
                task_id="task-crash",
                arm_spec_id="C2_DIAG_ROUTED",
                repeat=0,
                blinded_arm_code="X1",
                payload={},
            )
            store.claim_task("run-crash", worker_id="worker-crash")
            store.start_attempt("run-crash", "task-crash", "C2_DIAG_ROUTED", 0, 1)
            request_id = store.prepare_request(
                "run-crash",
                "task-crash",
                "C2_DIAG_ROUTED",
                0,
                1,
                request={"messages": ["possibly billable"]},
                prompt_hash="prompt",
            )
            store.mark_request_sent(request_id)
            store.close()

            restored = ResultStore(db_path)
            recovery = restored.recover()
            request = restored.get_request(request_id)
            task = restored.get_task("run-crash", "task-crash", "C2_DIAG_ROUTED", 0)
            self.assertEqual(recovery["sent_to_request_unknown"], 1)
            self.assertEqual(request["status"], "request_unknown")
            self.assertEqual(task["status"], "needs_reconciliation")
            self.assertFalse(restored.can_send(request_id))
            self.assertIsNone(restored.claim_task("run-crash", worker_id="worker-2"))
            with self.assertRaises(InvalidStateError):
                restored.mark_request_sent(request_id)

            restored.reconcile_request(
                request_id,
                processed=True,
                response={"choices": [{"message": {"content": "recovered"}}]},
                usage={"total_tokens": 12},
                provider_request_id="provider-1",
                note="matched by provider request id",
            )
            self.assertEqual(restored.get_request(request_id)["status"], "response_received")
            self.assertEqual(
                restored.get_task("run-crash", "task-crash", "C2_DIAG_ROUTED", 0)["status"],
                "pending",
            )
            self.assertEqual(
                restored.claim_task("run-crash", worker_id="worker-2")["task_id"],
                "task-crash",
            )
            restored.close()

    def test_reconciliation_waits_for_all_unknown_siblings(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run("run-siblings", config={}, dataset_sha256="dataset")
                store.register_task(
                    "run-siblings", task_id="task", arm_spec_id="C2_DIAG_ROUTED",
                    repeat=0, blinded_arm_code="X1", payload={},
                )
                store.claim_task("run-siblings", worker_id="worker")
                store.start_attempt("run-siblings", "task", "C2_DIAG_ROUTED", 0, 1)
                first = store.prepare_request(
                    "run-siblings", "task", "C2_DIAG_ROUTED", 0, 1,
                    request={"kind": "candidate_generation"},
                )
                second = store.prepare_request(
                    "run-siblings", "task", "C2_DIAG_ROUTED", 0, 1,
                    request_seq=2, request={"kind": "semantic_review"},
                )
                store.mark_request_sent(first)
                store.mark_request_sent(second)
                store.recover("run-siblings")

                store.reconcile_request(
                    first, processed=False,
                    note="provider confirmed first request was not processed",
                )
                self.assertEqual(
                    store.get_task(
                        "run-siblings", "task", "C2_DIAG_ROUTED", 0
                    )["status"],
                    "needs_reconciliation",
                )
                self.assertIsNone(store.claim_task("run-siblings", worker_id="other"))

                store.reconcile_request(
                    second, processed=True,
                    response={"semantic_equivalent": True},
                    note="provider returned second response",
                )
                self.assertEqual(
                    store.get_task(
                        "run-siblings", "task", "C2_DIAG_ROUTED", 0
                    )["status"],
                    "pending",
                )

    def test_results_and_success_flags_survive_restart(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "results.db"
            store = ResultStore(db_path)
            store.create_run(
                "run-1",
                config={"arms": ["C1_RAW_ERROR", "C2_DIAG_ROUTED", "C2C_DIAG_FORCED_C", "C2V_DIAG_PLACEBO", "C2R_DIAG_SAME_ITEM_RANDOM"]},
                dataset_sha256="dataset-hash",
                model="fake-model",
                code_tag="test-code",
                prompt_hash="prompt-hash",
                temperature=0.0,
                max_tokens=16384,
                budget={"generation_tokens": 61440},
                seed=42,
            )
            store.register_task(
                "run-1",
                task_id="task-1",
                arm_spec_id="C2_DIAG_ROUTED",
                repeat=0,
                blinded_arm_code="X1",
                payload={"informal_statement": "x equals x"},
            )
            claimed = store.claim_task("run-1", worker_id="worker-1")
            self.assertEqual(claimed["task_id"], "task-1")
            store.start_attempt("run-1", "task-1", "C2_DIAG_ROUTED", 0, 1)
            store.finish_attempt(
                "run-1",
                "task-1",
                "C2_DIAG_ROUTED",
                0,
                1,
                status="verified",
                candidate={"source": "import Mathlib"},
                critic={"passed": True},
                lean={"ok": True},
            )
            store.finish_task(
                "run-1",
                "task-1",
                "C2_DIAG_ROUTED",
                0,
                status="completed",
                first_pass_success=True,
                terminal_success=True,
                final_record={"status": "verified"},
            )
            self.assertEqual(store.connection.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(store.connection.execute("PRAGMA synchronous").fetchone()[0], 2)
            store.close()

            restored = ResultStore(db_path)
            task = restored.get_task("run-1", "task-1", "C2_DIAG_ROUTED", 0)
            self.assertEqual(task["status"], "completed")
            self.assertEqual(task["first_pass_success"], 1)
            self.assertEqual(task["terminal_success"], 1)
            attempts = restored.list_attempts("run-1", "task-1", "C2_DIAG_ROUTED", 0)
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]["status"], "verified")
            self.assertEqual(restored.integrity_check(), "ok")
            restored.close()


if __name__ == "__main__":
    unittest.main()
