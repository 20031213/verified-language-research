"""Tests for the OI-M2-006 process pools and persistent worker CLI."""

from __future__ import annotations

import os
import socket
import tempfile
import unittest
from pathlib import Path

from mathlang.arm_contract import FIVE_ARM_NAMES
from mathlang.lean_verify import LeanEnvironmentError
from mathlang.llm_provider import LLMProviderError, LLMTruncationError
from mathlang.r5_fakes import SimulatedCrash
from mathlang.r5_pools import (
    LLMProcessPool,
    LeanProcessPool,
    NetworkAccessDenied,
    install_network_guard,
)
from mathlang.r5_worker_cli import (
    DEFAULT_OUT_DIR,
    GOOD_SOURCE,
    run_e2e,
    run_identity,
    run_no_network_smoke,
)

TMP_ROOT = Path("F:/wb_tmp")


class PoolIsolationTests(unittest.TestCase):
    def test_llm_and_lean_workers_are_distinct_processes(self) -> None:
        with (
            LLMProcessPool([GOOD_SOURCE]) as llm,
            LeanProcessPool([True]) as lean,
        ):
            identity = {
                "parent": os.getpid(),
                "llm": llm.stats().worker_pids,
                "lean": lean.stats().worker_pids,
            }
            self.assertTrue(identity["llm"])
            self.assertTrue(identity["lean"])
            self.assertNotIn(identity["parent"], identity["llm"])
            self.assertNotIn(identity["parent"], identity["lean"])
            self.assertFalse(set(identity["llm"]) & set(identity["lean"]))

    def test_rpc_returns_typed_candidate_and_verification(self) -> None:
        with (
            LLMProcessPool([GOOD_SOURCE]) as llm,
            LeanProcessPool([True]) as lean,
        ):
            candidate = llm.generate({"name": "foo"}, ())
            self.assertEqual(candidate.source, GOOD_SOURCE)
            self.assertEqual(candidate.provider, "fake_llm")
            self.assertTrue(lean.verify(candidate.source).ok)
            self.assertEqual(llm.usage_totals["prompt_tokens"], 100)
            self.assertEqual(llm.usage_totals["completion_tokens"], 50)

    def test_exception_types_survive_the_process_boundary(self) -> None:
        cases = (
            (LLMTruncationError("finish_reason=length"), LLMTruncationError),
            (LLMProviderError("empty content"), LLMProviderError),
            (SimulatedCrash("process died"), SimulatedCrash),
        )
        for error, expected in cases:
            with self.subTest(error=type(error).__name__):
                with LLMProcessPool([error]) as llm:
                    with self.assertRaises(expected):
                        llm.generate({"name": "foo"}, ())
        with LeanProcessPool([LeanEnvironmentError("lake failed")]) as lean:
            with self.assertRaises(LeanEnvironmentError):
                lean.verify(GOOD_SOURCE)

    def test_scripted_state_stays_ordered_inside_worker(self) -> None:
        sources = [GOOD_SOURCE, "import Mathlib\ntheorem a : True := by trivial\n"]
        with LLMProcessPool(sources) as llm:
            first = llm.generate({"name": "a"}, ())
            second = llm.generate({"name": "b"}, ())
        self.assertEqual(first.source, sources[0])
        self.assertEqual(second.source, sources[1])
        self.assertEqual(llm.usage_totals["prompt_tokens"], 200)


def _save_socket_guard_state() -> tuple[Any, Any, Any, bool]:
    return (
        socket.socket.connect,
        socket.socket.connect_ex,
        socket.create_connection,
        getattr(socket, "_r5_network_guard", False),
    )


def _restore_socket_guard_state(state: tuple[Any, Any, Any, bool]) -> None:
    connect, connect_ex, create_connection, guard_flag = state
    socket.socket.connect = connect  # type: ignore[assignment]
    socket.socket.connect_ex = connect_ex  # type: ignore[assignment]
    socket.create_connection = create_connection  # type: ignore[assignment]
    if guard_flag:
        socket._r5_network_guard = True  # type: ignore[attr-defined]
    elif hasattr(socket, "_r5_network_guard"):
        delattr(socket, "_r5_network_guard")


class NoNetworkTests(unittest.TestCase):
    def test_guard_refuses_socket_in_parent_and_both_workers(self) -> None:
        saved = _save_socket_guard_state()
        self.addCleanup(_restore_socket_guard_state, saved)
        install_network_guard()
        with self.assertRaises(NetworkAccessDenied):
            socket.create_connection(("127.0.0.1", 1), timeout=0.2)
        with (
            LLMProcessPool([GOOD_SOURCE], network_guard=True) as llm,
            LeanProcessPool([True], network_guard=True) as lean,
        ):
            for pool in (llm, lean):
                probe = pool.probe_network_guard()
                self.assertTrue(probe["guard_installed"])
                self.assertTrue(probe["connection_refused"])


class WorkerCLITests(unittest.TestCase):
    def test_identity_report(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            payload = run_identity(out_dir=Path(tmp))
            identity = payload["identity"]
            self.assertTrue(identity["disjoint_from_parent"])
            self.assertTrue(identity["pools_disjoint"])
            self.assertTrue(Path(payload["log_path"]).is_file())

    def test_five_arm_fake_e2e(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            payload = run_e2e(out_dir=Path(tmp))
            self.assertTrue(payload["all_verified"])
            self.assertEqual(payload["integrity_check"], "ok")
            self.assertEqual(
                [unit["arm"] for unit in payload["units"]], list(FIVE_ARM_NAMES)
            )
            self.assertTrue(Path(payload["log_path"]).is_file())

    def test_no_network_smoke(self) -> None:
        saved = _save_socket_guard_state()
        self.addCleanup(_restore_socket_guard_state, saved)
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            payload = run_no_network_smoke(out_dir=Path(tmp))
            self.assertTrue(payload["passed"])
            self.assertTrue(payload["network_probe"]["connection_refused"])
            self.assertEqual(len(payload["worker_network_probes"]), 2)
            self.assertTrue(
                all(
                    item["guard_installed"] and item["connection_refused"]
                    for item in payload["worker_network_probes"]
                )
            )
            self.assertTrue(Path(payload["log_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
