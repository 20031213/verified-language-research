"""Regression tests for the 2026-12-14 codebase scan and wiring fixes."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mathlang.arm_contract import FIVE_ARM_NAMES
from mathlang.autoformalize import Candidate, review_candidate, run_autoformalization
from mathlang.critic_rollback import RollbackPolicy
from mathlang.intent_ir import Evidence, FormalHint, IntentNode, IntentTree, Obligation, SourceSpan
from mathlang.lean_ast import extract_many, make_lean_ast_extractor
from mathlang.llm_provider import LLMProvider, LLMTruncationError
from mathlang.r5_fakes import FakeLeanVerifier
from mathlang.r5_pools import LLMProcessPool
from mathlang.r5_runner import build_diagnostic_hook, execute_unit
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


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self, limit: int = -1) -> bytes:
        return self._bytes if limit < 0 else self._bytes[:limit]

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _transport_returning(payloads: list[dict]):
    iterator = iter(payloads)

    def _transport(request, timeout: float | None = None):  # noqa: ARG001
        return _FakeResponse(next(iterator))

    return _transport


class LeanAstPreambleAndFactoryTests(unittest.TestCase):
    def test_extract_many_handles_import_and_open_preamble(self) -> None:
        lean_bin = os.environ.get("LEAN_BIN", r"D:\Lean4\lean-4.36.0-windows\bin\lean.exe")
        if not Path(lean_bin).is_file():
            self.skipTest("Lean toolchain not available")
        with_preamble = (
            "import Mathlib\n"
            "open Real\n"
            "set_option maxHeartbeats 0\n\n"
            "-- comment with lemma keyword\n"
            "theorem foo (x : Nat) : x = x := by rfl\n"
        )
        bare = "theorem foo (y : Nat) : y = y := by omega\n"
        results = extract_many([with_preamble, bare])
        self.assertTrue(results[0][0], results[0][2])
        self.assertTrue(results[1][0], results[1][2])
        self.assertEqual(results[0][1], results[1][1])

    def test_make_lean_ast_extractor_does_not_mutate_env(self) -> None:
        before = os.environ.get("LEAN_BIN")
        make_lean_ast_extractor(lean_bin=r"C:\nonexistent\lean.exe", timeout=12.0)
        self.assertEqual(os.environ.get("LEAN_BIN"), before)


class CriticTheoremNamePreservedTests(unittest.TestCase):
    def test_accepts_theorem_name_without_trailing_space(self) -> None:
        candidate = Candidate(
            source="import Mathlib\ntheorem foo(x : ℕ) : x = x := by rfl\n",
            confidence=None,
            provider="test",
        )
        review = review_candidate(PROBLEM, candidate)
        self.assertTrue(review.checks["theorem_name_preserved"])
        self.assertTrue(review.passed)


class FinishReasonAndPromptShaPersistenceTests(unittest.TestCase):
    def test_normal_and_empty_and_truncated_attempts_persist_finish_reason_and_prompt_sha(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "audit.db") as store:
                store.create_run("run-meta", config={}, dataset_sha256="dataset")
                for task_id in ("t-ok", "t-empty", "t-trunc"):
                    store.register_unit(
                        "run-meta",
                        task_id=task_id,
                        arm_spec_id="C1_RAW_ERROR",
                        blinded_arm_code=CODE["C1_RAW_ERROR"],
                        repeat=0,
                        payload={"informal_statement": PROBLEM["informal_statement"]},
                    )

                ok_provider = LLMProvider(
                    api_key="stub",
                    base_url="https://example.invalid/v1",
                    model="stub-model",
                    transport=_transport_returning(
                        [
                            {
                                "choices": [
                                    {
                                        "message": {"content": GOOD_SOURCE},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 110, "completion_tokens": 20},
                            }
                        ]
                    ),
                )
                self.assertEqual(
                    execute_unit(
                        store,
                        run_id="run-meta",
                        task_id="t-ok",
                        arm_spec_id="C1_RAW_ERROR",
                        repeat=0,
                        problem=PROBLEM,
                        provider=ok_provider,
                        verifier=FakeLeanVerifier([True]),
                        worker_id="w-1",
                    ).status,
                    "verified",
                )

                empty_provider = LLMProvider(
                    api_key="stub",
                    base_url="https://example.invalid/v1",
                    model="stub-model",
                    transport=_transport_returning(
                        [
                            {
                                "choices": [
                                    {
                                        "message": {"content": "   "},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 110, "completion_tokens": 1},
                            }
                        ]
                    ),
                )
                self.assertEqual(
                    execute_unit(
                        store,
                        run_id="run-meta",
                        task_id="t-empty",
                        arm_spec_id="C1_RAW_ERROR",
                        repeat=0,
                        problem=PROBLEM,
                        provider=empty_provider,
                        verifier=FakeLeanVerifier([]),
                        worker_id="w-1",
                    ).status,
                    "failed",
                )

                trunc_provider = LLMProvider(
                    api_key="stub",
                    base_url="https://example.invalid/v1",
                    model="stub-model",
                    transport=_transport_returning(
                        [
                            {
                                "choices": [
                                    {
                                        "message": {"content": "import Mathlib\ntheorem foo"},
                                        "finish_reason": "length",
                                    }
                                ],
                                "usage": {"prompt_tokens": 110, "completion_tokens": 16384},
                            }
                        ]
                    ),
                )
                self.assertEqual(
                    execute_unit(
                        store,
                        run_id="run-meta",
                        task_id="t-trunc",
                        arm_spec_id="C1_RAW_ERROR",
                        repeat=0,
                        problem=PROBLEM,
                        provider=trunc_provider,
                        verifier=FakeLeanVerifier([]),
                        worker_id="w-1",
                    ).status,
                    "failed",
                )

                rows = {
                    row["task_id"]: row for row in store.list_unit_attempts("run-meta")
                }
                self.assertEqual(rows["t-ok"]["finish_reason"], "stop")
                self.assertEqual(rows["t-ok"]["truncation_attribution"], "none")
                self.assertEqual(len(rows["t-ok"]["prompt_sha256"] or ""), 64)

                self.assertEqual(rows["t-empty"]["generation_state"], "empty_response")
                self.assertEqual(rows["t-empty"]["finish_reason"], "stop")
                self.assertEqual(rows["t-empty"]["truncation_attribution"], "none")
                self.assertEqual(len(rows["t-empty"]["prompt_sha256"] or ""), 64)

                self.assertEqual(rows["t-trunc"]["generation_state"], "truncated")
                self.assertEqual(rows["t-trunc"]["finish_reason"], "length")
                self.assertEqual(
                    rows["t-trunc"]["truncation_attribution"], "generation_truncated"
                )
                self.assertEqual(len(rows["t-trunc"]["prompt_sha256"] or ""), 64)


class DiagnosticHookLocalizationTests(unittest.TestCase):
    def test_c2r_live_execution_forwards_c2_diagnosis(self) -> None:
        captured: list[tuple[str, str] | None] = []
        from mathlang import r5_runner as r5r

        original = r5r.resolve_arm_diagnosis

        def _spy(arm_spec_id: str, **kwargs):
            captured.append(kwargs.get("c2_diagnosis"))
            return original(arm_spec_id, **kwargs)

        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "c2r.db") as store:
                store.create_run("run-c2r", config={}, dataset_sha256="dataset")
                store.register_unit(
                    "run-c2r",
                    task_id="task-c2r",
                    arm_spec_id="C2R_DIAG_SAME_ITEM_RANDOM",
                    blinded_arm_code=CODE["C2R_DIAG_SAME_ITEM_RANDOM"],
                    repeat=0,
                    payload={"informal_statement": PROBLEM["informal_statement"]},
                )
                with patch("mathlang.r5_runner.resolve_arm_diagnosis", side_effect=_spy):
                    from mathlang.r5_fakes import ScriptedLLM

                    outcome = execute_unit(
                        store,
                        run_id="run-c2r",
                        task_id="task-c2r",
                        arm_spec_id="C2R_DIAG_SAME_ITEM_RANDOM",
                        repeat=0,
                        problem=PROBLEM,
                        provider=ScriptedLLM([GOOD_SOURCE, GOOD_SOURCE]),
                        verifier=FakeLeanVerifier([False, True]),
                        worker_id="w-1",
                        seed=7,
                    )
        self.assertEqual(outcome.status, "verified")
        self.assertEqual(len(captured), 1)
        self.assertIsNotNone(captured[0])

    def test_hook_localizes_child_failure_and_prefers_rollback_event(self) -> None:
        span = SourceSpan(doc_id="d", start_line=1, start_col=1, end_line=1, end_col=2, text="x=x")
        root = IntentNode(
            id="intent.foo",
            kind="claim",
            role="root",
            summary="x=x",
            source_span=span,
            formal_hint=FormalHint(target="lean4", level="TYPED_SPEC"),
            obligations=[],
            children_ids=["definition.foo"],
            confidence=0.95,
            status="ready_to_lower",
        )
        child = IntentNode(
            id="definition.foo",
            kind="definition",
            role="typed_definition",
            summary="x:Nat",
            source_span=span,
            formal_hint=FormalHint(target="lean4", level="typed"),
            obligations=[
                Obligation(
                    id="obl.def",
                    kind="definition_mapping",
                    description="bad type",
                    status="blocked",
                    severity="blocking",
                    owner="critic",
                    diagnostics=["lean_compile_error: type mismatch"],
                )
            ],
            evidence=[
                Evidence(
                    id="evd.def",
                    kind="lean_typecheck",
                    status="fail",
                    produced_by="lean4",
                    artifact="candidate-1",
                    details="type mismatch",
                    score=0.0,
                )
            ],
            parent_id="intent.foo",
            confidence=0.4,
            status="needs_refinement",
        )
        tree = IntentTree(root_id="intent.foo", nodes={"intent.foo": root, "definition.foo": child})

        hook_c2c = build_diagnostic_hook("C2C_DIAG_FORCED_C", policy=RollbackPolicy(), seed=1)
        assert hook_c2c is not None
        log_c2c: dict = {}
        blocks = hook_c2c(tree, PROBLEM, 1, log_c2c)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(log_c2c["diagnosis"]["ir_node_id"], "definition.foo")
        self.assertEqual(log_c2c["diagnosis"]["label_node_id"], "n001")

        hook_c2 = build_diagnostic_hook("C2_DIAG_ROUTED", policy=RollbackPolicy(), seed=1)
        assert hook_c2 is not None
        log_c2: dict = {
            "rollback": [
                {
                    "node_id": "definition.foo",
                    "reason_code": "type_mismatch",
                    "strategy": "C",
                }
            ]
        }
        blocks_c2 = hook_c2(tree, PROBLEM, 1, log_c2)
        self.assertEqual(blocks_c2, ["R03/n001/C"])


class PoolFailureUsageTests(unittest.TestCase):
    def test_llm_pool_preserves_billed_usage_on_truncation(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "pool_trunc.db") as store:
                store.create_run("run-pt", config={}, dataset_sha256="dataset")
                store.register_unit(
                    "run-pt",
                    task_id="t-pt",
                    arm_spec_id="C1_RAW_ERROR",
                    blinded_arm_code=CODE["C1_RAW_ERROR"],
                    repeat=0,
                    payload={"informal_statement": PROBLEM["informal_statement"]},
                )
                lean = FakeLeanVerifier([])
                with (
                    LLMProcessPool(
                        [LLMTruncationError("finish_reason=length")],
                        prompt_tokens=120,
                        completion_tokens=80,
                    ) as llm,
                ):
                    outcome = execute_unit(
                        store,
                        run_id="run-pt",
                        task_id="t-pt",
                        arm_spec_id="C1_RAW_ERROR",
                        repeat=0,
                        problem=PROBLEM,
                        provider=llm,
                        verifier=lean,
                        worker_id="pool-w",
                    )
                self.assertEqual(outcome.status, "failed")
                unit = store.get_unit("run-pt", "t-pt", "C1_RAW_ERROR", 0)
                self.assertEqual(unit["settled_prompt"], 120)
                self.assertEqual(unit["settled_completion"], 80)
                attempts = store.list_unit_attempts("run-pt")
                self.assertEqual(attempts[0]["prompt_tokens"], 120)
                self.assertEqual(attempts[0]["completion_tokens"], 80)


if __name__ == "__main__":
    unittest.main()
