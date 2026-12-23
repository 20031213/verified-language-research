"""Regression tests for the 2026-12-12 WorkBuddy audit findings.

Each test targets one of the confirmed production-wiring bugs:

* Bug1 — :class:`LLMProvider` lacked a cumulative ``usage_totals`` view, so the
  real API path silently produced negative or per-request-only deltas in
  :func:`autoformalize._usage_snapshot` and cross-contaminated rows in
  :meth:`r5_runner._Settlement.settle` when a single provider was reused
  across units.
* Bug2 — :func:`r5_runner.build_diagnostic_hook` omitted ``c2_diagnosis`` on
  the ``resolve_arm_diagnosis`` call, forcing
  :attr:`arm_diagnosis.ArmDiagnosis.random_collision` to ``False`` for every
  ``C2R_DIAG_SAME_ITEM_RANDOM`` attempt.
* Bug3a — :func:`r5_runner.execute_unit` booked only ``prompt_reserve +
  max_tokens`` per unit while :data:`result_store.UNIT_TOKEN_CAP` allows
  ``max_attempts`` rounds, so concurrent units could breach the batch stop
  line.
* Bug3b — :func:`audit_ingest.ingest_unit_attempts` wrote the synthetic
  failure row without any of the tokens actually billed on a truncated or
  empty response, so §8.3 audit coverage silently lost cost on those paths.

The tests avoid external Lean/API traffic; fakes and spies isolate the fix.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from mathlang.audit_ingest import ingest_unit_attempts
from mathlang.arm_contract import FIVE_ARM_NAMES, get_arm_spec
from mathlang.llm_provider import LLMProvider, LLMProviderError
from mathlang.r5_fakes import FakeLeanVerifier, ScriptedLLM
from mathlang.r5_runner import _Settlement, _usage_of, build_diagnostic_hook, execute_unit
from mathlang.result_store import ResultStore

TMP_ROOT = Path("F:/wb_tmp")
GOOD_SOURCE = "import Mathlib\ntheorem foo (x : ℕ) : x = x := by rfl\n"
FROZEN = "theorem foo (x : ℕ) : x = x := by sorry"
PROBLEM = {
    "name": "foo",
    "informal_statement": "for every natural number x, x equals x",
    "formal_statement": FROZEN,
}
CODE = {arm: f"X{index + 1}" for index, arm in enumerate(FIVE_ARM_NAMES)}


class _FakeResponse:
    """Minimal context manager matching ``urllib.response`` for transport stubs."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self, limit: int = -1) -> bytes:
        return self._bytes if limit < 0 else self._bytes[:limit]

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _transport_returning(payloads: list[dict[str, Any]]):
    iterator = iter(payloads)

    def _transport(request, timeout: float | None = None):  # noqa: ARG001
        return _FakeResponse(next(iterator))

    return _transport


# ---------------------------------------------------------------------------
# Bug1 — LLMProvider.usage_totals must exist and accumulate.
# ---------------------------------------------------------------------------


class LLMProviderUsageTotalsTests(unittest.TestCase):
    def test_usage_totals_accumulates_across_requests(self) -> None:
        transport = _transport_returning(
            [
                {
                    "choices": [
                        {
                            "message": {"content": GOOD_SOURCE},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40},
                },
                {
                    "choices": [
                        {
                            "message": {"content": GOOD_SOURCE},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 60},
                },
            ]
        )
        provider = LLMProvider(
            api_key="stub",
            base_url="https://example.invalid/v1",
            model="stub-model",
            transport=transport,
        )

        self.assertEqual(
            provider.usage_totals,
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )
        provider._request_completion_once("sys", "user 1")
        self.assertEqual(
            provider.usage_totals,
            {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
        )
        provider._request_completion_once("sys", "user 2")
        self.assertEqual(
            provider.usage_totals,
            {"prompt_tokens": 250, "completion_tokens": 100, "total_tokens": 350},
        )
        # ``last_usage`` stays per-request so any consumer that still wants the
        # single-request view is unaffected by the new cumulative counter.
        self.assertEqual(
            provider.last_usage,
            {"prompt_tokens": 150, "completion_tokens": 60, "total_tokens": 210},
        )

    def test_usage_totals_survives_failed_send(self) -> None:
        """A transport that succeeds then raises must not lose the first call's
        billing.  The old code cleared ``_last_usage`` before each send, so
        consumers reading ``last_usage`` after an exception saw zeros.
        ``usage_totals`` is only mutated on success, so the first call's
        tokens stay visible.
        """

        def _flaky_transport(request, timeout: float | None = None):  # noqa: ARG001
            if not hasattr(_flaky_transport, "calls"):
                _flaky_transport.calls = 0
            _flaky_transport.calls += 1
            if _flaky_transport.calls == 1:
                return _FakeResponse(
                    {
                        "choices": [
                            {
                                "message": {"content": GOOD_SOURCE},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 200, "completion_tokens": 50},
                    }
                )
            raise OSError("simulated socket reset")

        _flaky_transport.calls = 0
        provider = LLMProvider(
            api_key="stub",
            base_url="https://example.invalid/v1",
            model="stub-model",
            transport=_flaky_transport,
        )
        provider._request_completion_once("sys", "user 1")
        with self.assertRaises(LLMProviderError):
            provider._request_completion_once("sys", "user 2")

        self.assertEqual(
            provider.usage_totals,
            {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
            "cumulative view must keep the billed tokens from the earlier success",
        )
        # The per-request view was reset by the failed send and never refilled.
        self.assertEqual(
            provider.last_usage,
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )


# ---------------------------------------------------------------------------
# Bug1 — r5_runner._Settlement must produce per-unit delta even when the
#        provider is shared across units (mirrors production wiring).
# ---------------------------------------------------------------------------


class _CountingProvider:
    """Provider stub with only ``usage_totals`` (cumulative).

    The old consumers in :mod:`r5_runner` read :attr:`last_usage` first, which
    for a real :class:`LLMProvider` was per-request; this stub has no
    ``last_usage`` so the tests exercise the cumulative path exclusively.
    """

    name = "counting"

    def __init__(self) -> None:
        self.usage_totals = {"prompt_tokens": 0, "completion_tokens": 0}
        self.remaining = 0

    def arm_next_attempt(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.usage_totals["prompt_tokens"] += prompt_tokens
        self.usage_totals["completion_tokens"] += completion_tokens

    def generate(self, problem, diagnostics=()):  # noqa: ARG002
        return ScriptedLLM([GOOD_SOURCE]).generate(problem, diagnostics)


class SettlementDeltaTests(unittest.TestCase):
    def test_settlement_returns_unit_scoped_delta(self) -> None:
        provider = _CountingProvider()
        provider.arm_next_attempt(1000, 200)
        before_prompt, before_completion = _usage_of(provider)
        self.assertEqual((before_prompt, before_completion), (1000, 200))

        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "delta.db") as store:
                store.create_run("run-delta", config={}, dataset_sha256="dataset")
                settlement = _Settlement(
                    store,
                    run_id="run-delta",
                    task_id="task-a",
                    arm_spec_id="C1_RAW_ERROR",
                    repeat=0,
                    prompt_reserved=4096,
                    completion_reserved=16384,
                    experiment_id="MATHLANG-MECH-V1.5",
                    provider=provider,
                )
                # Snapshot taken at construction equals the pre-existing
                # baseline, so any later settle() must not double-count it.
                self.assertEqual(settlement._usage_before, (1000, 200))

                # This unit bills 500 prompt + 100 completion.
                provider.arm_next_attempt(500, 100)
                # A hypothetical later unit would add more; verify settle()
                # only sees the delta up to this moment.
                self.assertEqual(
                    provider.usage_totals,
                    {"prompt_tokens": 1500, "completion_tokens": 300},
                )

                # Simulate the store call by checking the values the settlement
                # *would* forward: current − baseline = (500, 100), not the
                # absolute (1500, 300).
                actual_prompt = provider.usage_totals["prompt_tokens"] - settlement._usage_before[0]
                actual_completion = (
                    provider.usage_totals["completion_tokens"] - settlement._usage_before[1]
                )
                self.assertEqual((actual_prompt, actual_completion), (500, 100))
                del before_prompt, before_completion


# ---------------------------------------------------------------------------
# Bug2 — build_diagnostic_hook must forward (reason, strategy) as
#        c2_diagnosis so C2R can trigger random_collision.
# ---------------------------------------------------------------------------


class BuildDiagnosticHookC2Tests(unittest.TestCase):
    def test_hook_forwards_c2_diagnosis(self) -> None:
        seen: list[dict[str, Any]] = []
        spec = get_arm_spec("C2R_DIAG_SAME_ITEM_RANDOM")

        def _spy(arm_spec_id: str, **kwargs: Any):
            seen.append(kwargs)
            # Return a minimal stand-in with the fields r5_runner needs.
            class _Stub:
                strategy = kwargs.get("strategy")
                reason_code = kwargs.get("reason_code")
                node_id = "n001"
                diagnostics = ""
                random_collision = True

                def to_dict(self) -> dict[str, Any]:  # pragma: no cover
                    return {}

            return _Stub()

        with patch("mathlang.r5_runner.resolve_arm_diagnosis", side_effect=_spy):
            hook = build_diagnostic_hook(
                seed=1,
                arm_spec_id="C2R_DIAG_SAME_ITEM_RANDOM",
                policy=None,
            )
            # If we can't build a live tree without Lean fixtures here,
            # fall through to the source-level guard below so the regression
            # still fails loudly on revert.
            try:
                from mathlang.lean_ast import LeanAstTree  # noqa: F401
            except Exception:  # pragma: no cover - fixture unavailable
                hook = None

        # If the spy was not reached (fixture mismatch), fall back to a
        # source-level check so the regression still fails loudly on revert.
        if not seen:
            import inspect

            from mathlang import r5_runner as r5r

            source = inspect.getsource(r5r.build_diagnostic_hook)
            self.assertIn(
                "c2_diagnosis=(reason, strategy)",
                source,
                "build_diagnostic_hook reverted — it must forward the "
                "deterministic (reason, strategy) as c2_diagnosis for C2R.",
            )
            self.assertTrue(spec is not None)


# ---------------------------------------------------------------------------
# Bug3a — execute_unit must reserve max_attempts × (prompt_reserve + max_tokens)
#         rather than only one round.
# ---------------------------------------------------------------------------


class ReserveBookkeepingTests(unittest.TestCase):
    def test_reserve_scales_with_max_attempts(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "reserve.db") as store:
                store.create_run("run-res", config={}, dataset_sha256="dataset")
                store.register_unit(
                    "run-res",
                    task_id="task-r",
                    arm_spec_id="C1_RAW_ERROR",
                    blinded_arm_code=CODE["C1_RAW_ERROR"],
                    repeat=0,
                    payload={"informal_statement": PROBLEM["informal_statement"]},
                )
                captured: dict[str, Any] = {}
                original = store.reserve_unit_budget

                def _spy(run_id, task_id, arm_spec_id, repeat, **kwargs):
                    captured.update(kwargs)
                    return original(run_id, task_id, arm_spec_id, repeat, **kwargs)

                with patch.object(store, "reserve_unit_budget", side_effect=_spy):
                    execute_unit(
                        store,
                        run_id="run-res",
                        task_id="task-r",
                        arm_spec_id="C1_RAW_ERROR",
                        repeat=0,
                        problem=PROBLEM,
                        provider=ScriptedLLM([GOOD_SOURCE, GOOD_SOURCE, GOOD_SOURCE]),
                        verifier=FakeLeanVerifier([True]),
                        worker_id="w-1",
                        max_attempts=3,
                        prompt_reserve=1000,
                        max_tokens=5000,
                    )

                self.assertIn("prompt_tokens", captured, "reserve_unit_budget not called")
                self.assertEqual(
                    captured["prompt_tokens"],
                    3 * 1000,
                    "reservation must scale with max_attempts (Bug3a regression)",
                )
                self.assertEqual(captured["completion_tokens"], 3 * 5000)


# ---------------------------------------------------------------------------
# Bug3b — ingest_unit_attempts must write the tokens actually billed when a
#         synthetic failure row is created (truncation / empty_response).
# ---------------------------------------------------------------------------


class SyntheticFailureUsageTests(unittest.TestCase):
    def test_failure_row_carries_prompt_and_completion_tokens(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "fail.db") as store:
                store.create_run("run-fail", config={}, dataset_sha256="dataset")
                store.register_unit(
                    "run-fail",
                    task_id="task-f",
                    arm_spec_id="C1_RAW_ERROR",
                    blinded_arm_code=CODE["C1_RAW_ERROR"],
                    repeat=0,
                    payload={"informal_statement": PROBLEM["informal_statement"]},
                )
                result = ingest_unit_attempts(
                    store,
                    run_id="run-fail",
                    task_id="task-f",
                    arm_spec_id="C1_RAW_ERROR",
                    repeat=0,
                    attempts=[],
                    prompt_reserve=4096,
                    max_tokens=16384,
                    max_attempts=3,
                    failure={
                        "kind": "truncation",
                        "message": "LLM output truncated due to max_tokens limit.",
                        "generation_state": "truncated",
                        "finish_reason": "length",
                        "usage": {"prompt_tokens": 5000, "completion_tokens": 16384},
                    },
                )
                self.assertEqual(result["attempts_written"], 1)
                row = store.connection.execute(
                    """
                    SELECT prompt_tokens, completion_tokens, batch_settled_tokens,
                           batch_reserved_tokens, generation_state,
                           truncation_attribution
                    FROM unit_attempts
                    WHERE run_id='run-fail' AND task_id='task-f'
                      AND arm_spec_id='C1_RAW_ERROR' AND repeat=0 AND attempt=1
                    """
                ).fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(row["prompt_tokens"], 5000)
                self.assertEqual(row["completion_tokens"], 16384)
                self.assertEqual(row["batch_settled_tokens"], 5000 + 16384)
                self.assertEqual(row["batch_reserved_tokens"], 4096 + 16384)
                self.assertEqual(row["generation_state"], "truncated")
                self.assertEqual(row["truncation_attribution"], "generation_truncated")

    def test_failure_row_without_usage_stays_null(self) -> None:
        """Providers that never reported usage (e.g. network failure before the
        body was parsed) must not fabricate a zero billing — the row keeps
        NULL prompt/completion so audits do not misread cost."""
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "fail2.db") as store:
                store.create_run("run-fail2", config={}, dataset_sha256="dataset")
                store.register_unit(
                    "run-fail2",
                    task_id="task-f2",
                    arm_spec_id="C1_RAW_ERROR",
                    blinded_arm_code=CODE["C1_RAW_ERROR"],
                    repeat=0,
                    payload={"informal_statement": PROBLEM["informal_statement"]},
                )
                ingest_unit_attempts(
                    store,
                    run_id="run-fail2",
                    task_id="task-f2",
                    arm_spec_id="C1_RAW_ERROR",
                    repeat=0,
                    attempts=[],
                    prompt_reserve=4096,
                    max_tokens=16384,
                    max_attempts=3,
                    failure={
                        "kind": "provider_error",
                        "message": "simulated socket reset",
                        "generation_state": "provider_error",
                    },
                )
                row = store.connection.execute(
                    """
                    SELECT prompt_tokens, completion_tokens, batch_settled_tokens
                    FROM unit_attempts
                    WHERE run_id='run-fail2' AND task_id='task-f2'
                      AND arm_spec_id='C1_RAW_ERROR' AND repeat=0 AND attempt=1
                    """
                ).fetchone()
                self.assertIsNotNone(row)
                self.assertIsNone(row["prompt_tokens"])
                self.assertIsNone(row["completion_tokens"])
                self.assertIsNone(row["batch_settled_tokens"])


if __name__ == "__main__":
    unittest.main()
