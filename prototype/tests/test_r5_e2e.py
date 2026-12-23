from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mathlang.arm_contract import FIVE_ARM_NAMES
from mathlang.critic_rollback import RollbackPolicy
from mathlang.lean_verify import LeanEnvironmentError
from mathlang.llm_provider import LLMProviderError, LLMTruncationError
from mathlang.r5_fakes import FakeLeanVerifier, ScriptedLLM, SimulatedCrash
from mathlang.r5_runner import execute_unit
from mathlang.result_store import ResultStore


TMP_ROOT = Path("F:/wb_tmp")
CODE = {arm: f"X{index + 1}" for index, arm in enumerate(FIVE_ARM_NAMES)}

GOOD_SOURCE = "import Mathlib\ntheorem foo (x : ℕ) : x = x := by rfl\n"
FROZEN = "theorem foo (x : ℕ) : x = x := by sorry"
PROBLEM = {
    "name": "foo",
    "informal_statement": "for every natural number x, x equals x",
    "formal_statement": FROZEN,
}
BLOCK_RE = re.compile(r"^R\d{2}/n\d{3}/[ABC]$")


def _run(store: ResultStore, run_id: str = "run-e2e") -> None:
    store.create_run(run_id, config={}, dataset_sha256="dataset")


def _register(
    store: ResultStore,
    arm: str,
    *,
    run_id: str = "run-e2e",
    task_id: str = "task-1",
    repeat: int = 0,
) -> None:
    store.register_unit(
        run_id,
        task_id=task_id,
        arm_spec_id=arm,
        blinded_arm_code=CODE[arm],
        repeat=repeat,
        payload={"informal_statement": PROBLEM["informal_statement"]},
    )


def _execute(
    store: ResultStore,
    arm: str,
    provider,
    verifier,
    *,
    run_id: str = "run-e2e",
    task_id: str = "task-1",
    repeat: int = 0,
    **kwargs,
):
    return execute_unit(
        store,
        run_id=run_id,
        task_id=task_id,
        arm_spec_id=arm,
        repeat=repeat,
        problem=PROBLEM,
        provider=provider,
        verifier=verifier,
        worker_id="worker-1",
        **kwargs,
    )


class FiveArmSuccessTests(unittest.TestCase):
    def test_all_five_arms_reach_verified_terminal(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                for arm in FIVE_ARM_NAMES:
                    _register(store, arm)
                    outcome = _execute(
                        store, arm, ScriptedLLM([GOOD_SOURCE]), FakeLeanVerifier([True])
                    )
                    self.assertEqual(outcome.status, "verified", arm)
                    unit = store.get_unit("run-e2e", "task-1", arm, 0)
                    self.assertEqual(unit["status"], "terminal")
                    self.assertEqual(unit["terminal_success"], 1)
                    self.assertEqual(unit["pass_at_3"], 1)
                    self.assertEqual(unit["first_pass_success"], 1)
                self.assertEqual(store.integrity_check(), "ok")

    def test_state_machine_and_budget_events_are_persisted(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                _register(store, "C2_DIAG_ROUTED")
                _execute(
                    store,
                    "C2_DIAG_ROUTED",
                    ScriptedLLM([GOOD_SOURCE]),
                    FakeLeanVerifier([True]),
                )
                kinds = [event["kind"] for event in store.list_events("run-e2e")]
                for expected in (
                    "unit_reserved",
                    "unit_request_prepared",
                    "unit_request_sent",
                    "budget_reserved",
                    "unit_response_recorded",
                    "unit_verified",
                    "budget_settled",
                    "unit_terminal",
                ):
                    self.assertIn(expected, kinds)

    def test_structured_arms_emit_fixed_width_blocks_and_c1_emits_none(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                for arm in FIVE_ARM_NAMES:
                    _register(store, arm, task_id=f"t-{arm}")
                    provider = ScriptedLLM([GOOD_SOURCE, GOOD_SOURCE])
                    outcome = _execute(
                        store,
                        arm,
                        provider,
                        FakeLeanVerifier([False, True]),
                        task_id=f"t-{arm}",
                    )
                    self.assertEqual(outcome.status, "verified")
                    if arm == "C1_RAW_ERROR":
                        self.assertFalse(
                            any(BLOCK_RE.fullmatch(item) for item in provider.calls[1])
                        )
                        continue
                    blocks = [
                        item for item in provider.calls[1] if BLOCK_RE.fullmatch(item)
                    ]
                    self.assertEqual(len(blocks), 1, (arm, provider.calls[1]))
                    if arm == "C2V_DIAG_PLACEBO":
                        self.assertEqual(blocks[0], "R00/n000/C")
                    if arm == "C2C_DIAG_FORCED_C":
                        self.assertTrue(blocks[0].endswith("/C"))

    def test_c2c_never_emits_a_or_b(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                _register(store, "C2C_DIAG_FORCED_C")
                provider = ScriptedLLM([GOOD_SOURCE] * 3)
                outcome = _execute(
                    store,
                    "C2C_DIAG_FORCED_C",
                    provider,
                    FakeLeanVerifier([False, False, True]),
                )
                self.assertEqual(outcome.status, "verified")
                for diagnostics in provider.calls[1:]:
                    for item in diagnostics:
                        if BLOCK_RE.fullmatch(item):
                            self.assertTrue(item.endswith("/C"))

    def test_c2c_terminal_when_forced_strategy_is_disabled(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                _register(store, "C2C_DIAG_FORCED_C")
                frozen = RollbackPolicy(
                    allow_parent_rollback=False,
                    allow_decomposition=False,
                    allow_reelaboration=False,
                )
                provider = ScriptedLLM([GOOD_SOURCE] * 3)
                outcome = _execute(
                    store,
                    "C2C_DIAG_FORCED_C",
                    provider,
                    FakeLeanVerifier([False, False, False]),
                    policy=frozen,
                )
                self.assertEqual(outcome.status, "exhausted")
                attempts = outcome.final_record["attempts"]
                self.assertEqual(
                    attempts[0]["diagnosis"]["status"], "strategy_not_executable"
                )
                self.assertTrue(attempts[0]["diagnostic_terminal"])


class FailurePersistenceTests(unittest.TestCase):
    def test_empty_proof_exhausts_and_is_terminal_failure(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "r.db"
            with ResultStore(db_path) as store:
                _run(store)
                _register(store, "C1_RAW_ERROR")
                empty_proof = "import Mathlib\ntheorem foo (x : ℕ) : x = x := by\n"
                outcome = _execute(
                    store,
                    "C1_RAW_ERROR",
                    ScriptedLLM([empty_proof] * 3),
                    FakeLeanVerifier(["Candidate.lean:3:0: error: unsolved goals"] * 3),
                )
                self.assertEqual(outcome.status, "exhausted")
                self.assertFalse(outcome.terminal_success)
                unit = store.get_unit("run-e2e", "task-1", "C1_RAW_ERROR", 0)
                self.assertEqual(unit["status"], "terminal")
                self.assertEqual(unit["terminal_success"], 0)
            with ResultStore(db_path) as store:
                unit = store.get_unit("run-e2e", "task-1", "C1_RAW_ERROR", 0)
                self.assertEqual(unit["final_record"]["status"], "exhausted")

    def test_truncation_is_persisted_as_received_terminal_failure(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                _register(store, "C2_DIAG_ROUTED")
                outcome = _execute(
                    store,
                    "C2_DIAG_ROUTED",
                    ScriptedLLM([LLMTruncationError("finish_reason=length")]),
                    FakeLeanVerifier([]),
                )
                self.assertEqual(outcome.status, "failed")
                self.assertEqual(outcome.error["kind"], "truncation")
                unit = store.get_unit("run-e2e", "task-1", "C2_DIAG_ROUTED", 0)
                self.assertEqual(unit["status"], "terminal")
                self.assertEqual(unit["error"]["kind"], "truncation")
                self.assertEqual(unit["settled_prompt"], 100)
                kinds = [event["kind"] for event in store.list_events("run-e2e")]
                self.assertIn("failure_truncation", kinds)

    def test_empty_response_is_persisted_as_terminal_failure(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                _register(store, "C2V_DIAG_PLACEBO")
                outcome = _execute(
                    store,
                    "C2V_DIAG_PLACEBO",
                    ScriptedLLM([None]),
                    FakeLeanVerifier([]),
                )
                self.assertEqual(outcome.status, "failed")
                self.assertEqual(outcome.error["kind"], "empty_response")
                unit = store.get_unit("run-e2e", "task-1", "C2V_DIAG_PLACEBO", 0)
                self.assertEqual(unit["status"], "terminal")
                self.assertEqual(unit["error"]["kind"], "empty_response")

    def test_lean_environment_error_is_terminal_infrastructure_failure(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                _register(store, "C2R_DIAG_SAME_ITEM_RANDOM")
                outcome = _execute(
                    store,
                    "C2R_DIAG_SAME_ITEM_RANDOM",
                    ScriptedLLM([GOOD_SOURCE]),
                    FakeLeanVerifier([LeanEnvironmentError("lake env lean failed")]),
                )
                self.assertEqual(outcome.status, "failed")
                self.assertEqual(outcome.error["kind"], "lean_environment_error")
                unit = store.get_unit(
                    "run-e2e", "task-1", "C2R_DIAG_SAME_ITEM_RANDOM", 0
                )
                self.assertEqual(unit["status"], "terminal")
                self.assertIn("lake env lean failed", unit["error"]["message"])

    def test_unknown_provider_error_requires_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                _register(store, "C2_DIAG_ROUTED")
                outcome = _execute(
                    store,
                    "C2_DIAG_ROUTED",
                    ScriptedLLM([LLMProviderError("HTTP 500 upstream")]),
                    FakeLeanVerifier([]),
                )
                self.assertEqual(outcome.status, "needs_reconciliation")
                unit = store.get_unit("run-e2e", "task-1", "C2_DIAG_ROUTED", 0)
                self.assertEqual(unit["status"], "needs_reconciliation")
                # execute_unit reserves max_attempts * (prompt_reserve + max_tokens)
                # up front; default max_attempts is 3.
                self.assertEqual(unit["reserved_prompt"], 3 * 4096)
                self.assertEqual(unit["settled_prompt"], 0)
                self.assertIsNone(
                    store.claim_unit(
                        "run-e2e",
                        worker_id="worker-2",
                        task_id="task-1",
                        arm_spec_id="C2_DIAG_ROUTED",
                        repeat=0,
                    )
                )

    def test_crash_after_send_recovers_to_needs_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            db_path = Path(tmp) / "r.db"
            with ResultStore(db_path) as store:
                _run(store)
                _register(store, "C2_DIAG_ROUTED")
                with self.assertRaises(SimulatedCrash):
                    _execute(
                        store,
                        "C2_DIAG_ROUTED",
                        ScriptedLLM([SimulatedCrash("process died")]),
                        FakeLeanVerifier([]),
                    )
                self.assertEqual(
                    store.get_unit("run-e2e", "task-1", "C2_DIAG_ROUTED", 0)[
                        "status"
                    ],
                    "request_sent",
                )
            with ResultStore(db_path) as store:
                counts = store.recover_units("run-e2e")
                self.assertEqual(counts["request_sent_to_reconciliation"], 1)
                unit = store.get_unit("run-e2e", "task-1", "C2_DIAG_ROUTED", 0)
                self.assertEqual(unit["status"], "needs_reconciliation")


class BudgetStopTests(unittest.TestCase):
    def test_budget_stop_requeues_and_resumes_after_lifting(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                _register(store, "C1_RAW_ERROR")
                with (
                    patch("mathlang.result_store.BATCH_PROMPT_STOP", 1_000),
                    patch("mathlang.result_store.BATCH_COMPLETION_STOP", 1_000),
                ):
                    stopped = _execute(
                        store,
                        "C1_RAW_ERROR",
                        ScriptedLLM([GOOD_SOURCE]),
                        FakeLeanVerifier([True]),
                    )
                self.assertEqual(stopped.status, "budget_stopped")
                unit = store.get_unit("run-e2e", "task-1", "C1_RAW_ERROR", 0)
                self.assertEqual(unit["status"], "queued")
                self.assertIsNone(unit["worker_id"])
                kinds = [event["kind"] for event in store.list_events("run-e2e")]
                self.assertIn("batch_budget_stopped", kinds)

                resumed = _execute(
                    store,
                    "C1_RAW_ERROR",
                    ScriptedLLM([GOOD_SOURCE]),
                    FakeLeanVerifier([True]),
                )
                self.assertEqual(resumed.status, "verified")
                unit = store.get_unit("run-e2e", "task-1", "C1_RAW_ERROR", 0)
                self.assertEqual(unit["status"], "terminal")
                self.assertEqual(unit["terminal_success"], 1)

    def test_budget_stop_leaves_other_units_claimable(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "r.db") as store:
                _run(store)
                _register(store, "C1_RAW_ERROR", task_id="blocked")
                _register(store, "C2_DIAG_ROUTED", task_id="other")
                with patch("mathlang.result_store.BATCH_PROMPT_STOP", 1_000):
                    stopped = _execute(
                        store,
                        "C1_RAW_ERROR",
                        ScriptedLLM([]),
                        FakeLeanVerifier([]),
                        task_id="blocked",
                    )
                self.assertEqual(stopped.status, "budget_stopped")
                other = _execute(
                    store,
                    "C2_DIAG_ROUTED",
                    ScriptedLLM([GOOD_SOURCE]),
                    FakeLeanVerifier([True]),
                    task_id="other",
                )
                self.assertEqual(other.status, "verified")


if __name__ == "__main__":
    unittest.main()
