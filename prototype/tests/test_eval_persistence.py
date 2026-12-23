from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_pipeline import run_evaluation
from mathlang.autoformalize import Candidate
from mathlang.intent_ir import IntentTree
from mathlang.lean_verify import LeanVerificationResult
from mathlang.result_store import (
    LEGACY_EXPERIMENT_ID,
    InvalidStateError,
    ResultStore,
)


class FakeProvider:
    name = "fake_persistent_provider"
    model = "fake-model"
    total_tokens = 0
    last_usage_reported = True

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, problem, diagnostics=()):
        self.calls += 1
        self.total_tokens += 5
        return Candidate(
            "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n",
            None,
            self.name,
        )


class FakeVerifier:
    def verify(self, source, stem="Candidate"):
        return LeanVerificationResult(True, 0, False, 0.01)


class EvalPersistenceTests(unittest.TestCase):
    def test_evaluation_persists_attempts_requests_and_success_flags(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            db = Path(tmp) / "results.db"
            with ResultStore(db) as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                result = run_evaluation(
                    [{"name": "identity", "informal_statement": "x equals x"}],
                    mode="critic_gate_only",
                    provider=FakeProvider(),
                    verifier=FakeVerifier(),
                    max_attempts=1,
                    confidence_samples=3,
                    store=store,
                    run_id="run",
                )
                task = store.get_task(
                    "run", "identity", "critic_gate_only", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                self.assertEqual(task["status"], "completed")
                self.assertEqual(task["first_pass_success"], 1)
                self.assertEqual(task["terminal_success"], 1)
                self.assertEqual(task["final_record"]["status"], "verified")
                attempts = store.list_attempts(
                    "run", "identity", "critic_gate_only", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                self.assertEqual(len(attempts), 1)
                self.assertEqual(attempts[0]["status"], "verified")
                request = store.get_request(attempts[0]["request_id"])
                self.assertEqual(request["status"], "response_received")
                self.assertEqual(request["attempt"], 1)
                self.assertEqual(request["response"]["source"], result["records"][0]["candidate_source"])
                requests = store.list_requests(
                    "run", "identity", "critic_gate_only", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                self.assertEqual(len(requests), 3)
                self.assertEqual([item["usage"]["total_tokens"] for item in requests], [5, 5, 5])
                tree = IntentTree.from_dict(task["final_record"]["final_tree"])
                self.assertEqual(len(tree.nodes), 3)

    def test_skip_existing_reuses_terminal_record_without_calling_provider(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                problem = {"name": "identity", "informal_statement": "x equals x"}
                run_evaluation(
                    [problem], mode="baseline", provider=FakeProvider(),
                    verifier=FakeVerifier(), store=store, run_id="run",
                )
                provider = FakeProvider()
                result = run_evaluation(
                    [problem], mode="baseline", provider=provider,
                    verifier=FakeVerifier(), store=store, run_id="run",
                    skip_existing=True,
                )
                self.assertEqual(provider.calls, 0)
                self.assertEqual(result["records"][0]["status"], "verified")

    def test_persisted_self_consistency_uses_per_sample_provider_hook(self) -> None:
        class SamplingFakeProvider(FakeProvider):
            def __init__(self) -> None:
                super().__init__()
                self.sample_indices: list[int] = []

            def generate(self, problem, diagnostics=()):
                raise AssertionError("sampled generation must use generate_sample")

            def generate_sample(self, problem, diagnostics=(), *, sample_index=0):
                self.sample_indices.append(sample_index)
                self.total_tokens += 5
                return Candidate(
                    "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n",
                    None,
                    self.name,
                )

        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                provider = SamplingFakeProvider()
                run_evaluation(
                    [{"name": "identity", "informal_statement": "x equals x"}],
                    mode="critic_gate_only", provider=provider,
                    verifier=FakeVerifier(), max_attempts=1,
                    confidence_samples=3, store=store, run_id="run",
                )
                requests = store.list_requests(
                    "run", "identity", "critic_gate_only", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )

        self.assertEqual(provider.sample_indices, [0, 1, 2])
        self.assertEqual(
            [request["request"]["sample_index"] for request in requests],
            [0, 1, 2],
        )
        self.assertTrue(all(
            request["request"]["kind"] == "candidate_generation_sample"
            for request in requests
        ))

    def test_semantic_review_requests_are_persisted_with_generation_requests(self) -> None:
        class FakeSemanticCritic:
            model = "fake-semantic-model"

            def evaluate_semantics(self, informal_statement, lean_code):
                return {
                    "semantic_equivalent": True,
                    "confidence": 0.9,
                    "differences": [],
                }

        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                run_evaluation(
                    [{"name": "identity", "informal_statement": "x equals x"}],
                    mode="semantic_critic", provider=FakeProvider(),
                    verifier=FakeVerifier(), semantic_critic=FakeSemanticCritic(),
                    store=store, run_id="run",
                )
                requests = store.list_requests(
                    "run", "identity", "semantic_critic", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )

        self.assertEqual(
            [request["request"]["kind"] for request in requests],
            ["candidate_generation", "semantic_review"],
        )
        self.assertEqual([request["status"] for request in requests], ["response_received"] * 2)
        self.assertEqual([request["request_seq"] for request in requests], [1, 2])

    def test_restart_with_request_unknown_never_calls_provider(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            db = Path(tmp) / "results.db"
            problem = {"name": "identity", "informal_statement": "x equals x"}
            with ResultStore(db) as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.register_task(
                    "run", task_id="identity", arm_spec_id="baseline", repeat=0,
                    payload=problem, experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.claim_task("run", worker_id="crashed-worker")
                store.start_attempt(
                    "run", "identity", "baseline", 0, 1,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                request_id = store.prepare_request(
                    "run", "identity", "baseline", 0, 1,
                    request={"kind": "candidate_generation"},
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.mark_request_sent(request_id)

            with ResultStore(db) as store:
                provider = FakeProvider()
                with self.assertRaisesRegex(InvalidStateError, "reconciliation"):
                    run_evaluation(
                        [problem], mode="baseline", provider=provider,
                        verifier=FakeVerifier(), store=store, run_id="run",
                        recover_interrupted=True,
                    )
                self.assertEqual(provider.calls, 0)
                self.assertEqual(store.get_request(request_id)["status"], "request_unknown")
                attempts = store.list_attempts(
                    "run", "identity", "baseline", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                self.assertEqual(attempts[0]["status"], "error")
                self.assertIsNotNone(attempts[0]["finished_at"])

    def test_active_worker_requires_explicit_interrupted_recovery(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                problem = {"name": "identity", "informal_statement": "x equals x"}
                store.register_task(
                    "run", task_id="identity", arm_spec_id="baseline", repeat=0,
                    payload=problem, experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.claim_task("run", worker_id="active-worker")
                provider = FakeProvider()
                with self.assertRaisesRegex(InvalidStateError, "active"):
                    run_evaluation(
                        [problem], mode="baseline", provider=provider,
                        verifier=FakeVerifier(), store=store, run_id="run",
                    )
                self.assertEqual(provider.calls, 0)

                run_evaluation(
                    [problem], mode="baseline", provider=provider,
                    verifier=FakeVerifier(), store=store, run_id="run",
                    recover_interrupted=True,
                )
                self.assertEqual(provider.calls, 1)

    def test_processed_reconciliation_reuses_response_without_new_api_call(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            db = Path(tmp) / "results.db"
            problem = {"name": "identity", "informal_statement": "x equals x"}
            source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
            with ResultStore(db) as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.register_task(
                    "run", task_id="identity", arm_spec_id="baseline", repeat=0,
                    payload=problem, experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.claim_task("run", worker_id="crashed-worker")
                store.start_attempt(
                    "run", "identity", "baseline", 0, 1,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                request_id = store.prepare_request(
                    "run", "identity", "baseline", 0, 1,
                    request={"kind": "candidate_generation", "problem": problem, "diagnostics": []},
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.mark_request_sent(request_id)
                store.recover("run")
                store.reconcile_request(
                    request_id,
                    processed=True,
                    response={"source": source, "notes": ["recovered"]},
                    usage={"total_tokens": 7},
                    note="provider confirmed processing",
                )

            with ResultStore(db) as store:
                provider = FakeProvider()
                provider.last_usage_reported = False
                result = run_evaluation(
                    [problem], mode="baseline", provider=provider,
                    verifier=FakeVerifier(), store=store, run_id="run",
                )
                requests = store.list_requests(
                    "run", "identity", "baseline", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )

        self.assertEqual(provider.calls, 0)
        self.assertEqual(result["records"][0]["status"], "verified")
        self.assertEqual(result["records"][0]["tokens_total"], 7)
        self.assertTrue(result["records"][0]["token_usage_complete"])
        self.assertEqual(len(requests), 1)

    def test_semantic_reconciliation_reuses_preceding_generation_checkpoint(self) -> None:
        class UnexpectedSemanticCritic:
            model = "unexpected-semantic-model"

            def evaluate_semantics(self, informal_statement, lean_code):
                raise AssertionError("reconciled semantic review must not be billed again")

        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            db = Path(tmp) / "results.db"
            problem = {"name": "identity", "informal_statement": "x equals x"}
            source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
            with ResultStore(db) as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.register_task(
                    "run", task_id="identity", arm_spec_id="semantic_critic", repeat=0,
                    payload=problem, experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.claim_task("run", worker_id="crashed-worker")
                store.start_attempt(
                    "run", "identity", "semantic_critic", 0, 1,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                generation_id = store.prepare_request(
                    "run", "identity", "semantic_critic", 0, 1,
                    request={"kind": "candidate_generation", "problem": problem, "diagnostics": []},
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.mark_request_sent(generation_id)
                store.record_response(
                    generation_id,
                    response={"source": source, "notes": ["completed before crash"]},
                    usage={"total_tokens": 5},
                )
                semantic_id = store.prepare_request(
                    "run", "identity", "semantic_critic", 0, 1,
                    request_seq=2,
                    request={
                        "kind": "semantic_review",
                        "informal_statement": "x equals x",
                        "lean_code": source,
                    },
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.mark_request_sent(semantic_id)
                store.recover("run")
                store.reconcile_request(
                    semantic_id,
                    processed=True,
                    response={
                        "semantic_equivalent": True,
                        "confidence": 0.9,
                        "differences": [],
                    },
                    note="provider confirmed semantic review",
                )

            with ResultStore(db) as store:
                provider = FakeProvider()
                result = run_evaluation(
                    [problem], mode="semantic_critic", provider=provider,
                    verifier=FakeVerifier(),
                    semantic_critic=UnexpectedSemanticCritic(),
                    store=store, run_id="run",
                )
                requests = store.list_requests(
                    "run", "identity", "semantic_critic", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )

        self.assertEqual(provider.calls, 0)
        self.assertEqual(result["records"][0]["status"], "verified")
        self.assertEqual(result["records"][0]["tokens_total"], 5)
        self.assertEqual(len(requests), 2)

    def test_interrupted_attempt_reuses_generation_and_semantic_checkpoints(self) -> None:
        class UnexpectedProvider(FakeProvider):
            def generate(self, problem, diagnostics=()):
                raise AssertionError("persisted generation must not be billed again")

        class UnexpectedSemanticCritic:
            model = "unexpected-semantic-model"

            def evaluate_semantics(self, informal_statement, lean_code):
                raise AssertionError("persisted semantic review must not be billed again")

        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            db = Path(tmp) / "results.db"
            problem = {"name": "identity", "informal_statement": "x equals x"}
            source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
            with ResultStore(db) as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.register_task(
                    "run", task_id="identity", arm_spec_id="semantic_critic", repeat=0,
                    payload=problem, experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.claim_task("run", worker_id="crashed-worker")
                store.start_attempt(
                    "run", "identity", "semantic_critic", 0, 1,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                generation_id = store.prepare_request(
                    "run", "identity", "semantic_critic", 0, 1,
                    request={
                        "kind": "candidate_generation",
                        "problem": problem,
                        "diagnostics": [],
                    },
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.mark_request_sent(generation_id)
                store.record_response(
                    generation_id,
                    response={"source": source, "notes": ["generation persisted"]},
                    usage={"total_tokens": 5},
                )
                semantic_id = store.prepare_request(
                    "run", "identity", "semantic_critic", 0, 1,
                    request_seq=2,
                    request={
                        "kind": "semantic_review",
                        "informal_statement": "x equals x",
                        "lean_code": source,
                    },
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.mark_request_sent(semantic_id)
                store.record_response(
                    semantic_id,
                    response={
                        "semantic_equivalent": True,
                        "confidence": 0.9,
                        "differences": [],
                    },
                    usage={"total_tokens": 4},
                )
                store.recover("run")

            with ResultStore(db) as store:
                provider = UnexpectedProvider()
                result = run_evaluation(
                    [problem], mode="semantic_critic", provider=provider,
                    verifier=FakeVerifier(),
                    semantic_critic=UnexpectedSemanticCritic(),
                    store=store, run_id="run",
                )
                requests = store.list_requests(
                    "run", "identity", "semantic_critic", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                attempts = store.list_attempts(
                    "run", "identity", "semantic_critic", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )

        self.assertEqual(provider.calls, 0)
        self.assertEqual(result["records"][0]["status"], "verified")
        self.assertEqual(result["records"][0]["tokens_total"], 9)
        self.assertTrue(result["records"][0]["token_usage_complete"])
        self.assertEqual(len(requests), 2)
        self.assertEqual(attempts[0]["error"]["code"], "interrupted_attempt")
        self.assertEqual(attempts[-1]["status"], "verified")

    def test_crash_after_attempt_commit_reuses_persisted_generation(self) -> None:
        class UnexpectedProvider(FakeProvider):
            def generate(self, problem, diagnostics=()):
                raise AssertionError("persisted generation must not be billed again")

        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            db = Path(tmp) / "results.db"
            problem = {"name": "identity", "informal_statement": "x equals x"}
            source = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"
            with ResultStore(db) as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.register_task(
                    "run", task_id="identity", arm_spec_id="baseline", repeat=0,
                    payload=problem, experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.claim_task("run", worker_id="crashed-worker")
                store.start_attempt(
                    "run", "identity", "baseline", 0, 1,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                request_id = store.prepare_request(
                    "run", "identity", "baseline", 0, 1,
                    request={
                        "kind": "candidate_generation",
                        "problem": problem,
                        "diagnostics": [],
                    },
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.mark_request_sent(request_id)
                store.record_response(
                    request_id,
                    response={"source": source, "notes": ["persisted before crash"]},
                    usage={"total_tokens": 5},
                )
                store.finish_attempt(
                    "run", "identity", "baseline", 0, 1,
                    status="verified", candidate={"source": source}, lean={"ok": True},
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.recover("run")

            with ResultStore(db) as store:
                provider = UnexpectedProvider()
                result = run_evaluation(
                    [problem], mode="baseline", provider=provider,
                    verifier=FakeVerifier(), store=store, run_id="run",
                )
                requests = store.list_requests(
                    "run", "identity", "baseline", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )

        self.assertEqual(provider.calls, 0)
        self.assertEqual(result["records"][0]["status"], "verified")
        self.assertEqual(result["records"][0]["tokens_total"], 5)
        self.assertEqual(len(requests), 1)

    def test_exception_preserves_completed_attempt_evidence(self) -> None:
        class FailOnSecondProvider(FakeProvider):
            def generate(self, problem, diagnostics=()):
                if self.calls == 1:
                    raise RuntimeError("second generation failed")
                return super().generate(problem, diagnostics)

        class RejectingVerifier(FakeVerifier):
            def verify(self, source, stem="Candidate"):
                return LeanVerificationResult(
                    False, 1, False, 0.01,
                    stdout="",
                    stderr="Candidate.lean:1:1: error: preserved failure",
                )

        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                run_evaluation(
                    [{"name": "identity", "informal_statement": "x equals x"}],
                    mode="critic_gate_only", provider=FailOnSecondProvider(),
                    verifier=RejectingVerifier(), max_attempts=2,
                    store=store, run_id="run",
                )
                attempts = store.list_attempts(
                    "run", "identity", "critic_gate_only", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )

        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0]["status"], "failed")
        self.assertIn("identity", attempts[0]["candidate"]["source"])
        self.assertIn("preserved failure", attempts[0]["lean"]["stderr"])
        self.assertEqual(attempts[1]["status"], "error")

    def test_self_consistency_exception_preserves_prior_attempt_evidence(self) -> None:
        class SamplingCrashProvider(FakeProvider):
            def __init__(self) -> None:
                super().__init__()
                self.group = -1

            def generate(self, problem, diagnostics=()):
                raise AssertionError("sampled generation must use generate_sample")

            def generate_sample(self, problem, diagnostics=(), *, sample_index=0):
                if sample_index == 0:
                    self.group += 1
                if self.group == 1:
                    raise RuntimeError("second sample group failed")
                self.total_tokens += 5
                return Candidate(
                    "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n",
                    None,
                    self.name,
                )

        class RejectingVerifier(FakeVerifier):
            def verify(self, source, stem="Candidate"):
                return LeanVerificationResult(False, 1, False, 0.01, stderr="first attempt failed")

        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                run_evaluation(
                    [{"name": "identity", "informal_statement": "x equals x"}],
                    mode="critic_gate_only", provider=SamplingCrashProvider(),
                    verifier=RejectingVerifier(), max_attempts=2,
                    confidence_samples=2, store=store, run_id="run",
                )
                attempts = store.list_attempts(
                    "run", "identity", "critic_gate_only", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )

        self.assertEqual(len(attempts), 2)
        self.assertIn("identity", attempts[0]["candidate"]["source"])
        self.assertEqual(attempts[0]["lean"]["ok"], False)
        self.assertIsNone(attempts[1]["candidate"])
        self.assertIn("second sample group failed", attempts[1]["error"]["message"])

    def test_partial_batch_resume_reuses_terminal_tasks_and_runs_only_pending(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                first = {"name": "first", "informal_statement": "first statement"}
                second = {"name": "second", "informal_statement": "second statement"}
                run_evaluation(
                    [first], mode="baseline", provider=FakeProvider(),
                    verifier=FakeVerifier(), store=store, run_id="run",
                )
                store.register_task(
                    "run", task_id="second", arm_spec_id="baseline", repeat=0,
                    payload=second, experiment_id=LEGACY_EXPERIMENT_ID,
                )
                skipped_provider = FakeProvider()
                with self.assertRaises(InvalidStateError):
                    run_evaluation(
                        [first, second], mode="baseline", provider=skipped_provider,
                        verifier=FakeVerifier(), store=store, run_id="run",
                        skip_existing=True,
                    )
                self.assertEqual(skipped_provider.calls, 0)

                provider = FakeProvider()
                result = run_evaluation(
                    [first, second], mode="baseline", provider=provider,
                    verifier=FakeVerifier(), store=store, run_id="run",
                )
                self.assertEqual(provider.calls, 1)
                self.assertEqual([record["name"] for record in result["records"]], ["first", "second"])
                self.assertEqual(result["summary"]["compile_pass_rate"], "100.0%")

    def test_resume_metrics_include_prior_attempts_and_request_usage(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                problem = {"name": "identity", "informal_statement": "x equals x"}
                store.register_task(
                    "run", task_id="identity", arm_spec_id="baseline", repeat=0,
                    payload=problem, experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.claim_task("run", worker_id="previous-worker")
                store.start_attempt(
                    "run", "identity", "baseline", 0, 1,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                request_id = store.prepare_request(
                    "run", "identity", "baseline", 0, 1,
                    request={"kind": "candidate_generation"},
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.mark_request_sent(request_id)
                store.record_response(
                    request_id, response={"source": "old"}, usage={"total_tokens": 7},
                )
                store.finish_attempt(
                    "run", "identity", "baseline", 0, 1, status="failed",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.recover("run")
                result = run_evaluation(
                    [problem], mode="baseline", provider=FakeProvider(),
                    verifier=FakeVerifier(), store=store, run_id="run",
                )
                task = store.get_task(
                    "run", "identity", "baseline", 0,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )

        record = result["records"][0]
        self.assertEqual(task["first_pass_success"], 0)
        self.assertEqual(record["attempts_total"], 2)
        self.assertEqual(record["tokens"], 5)
        self.assertEqual(record["tokens_per_attempt"], [5])
        self.assertTrue(record["token_usage_complete"])
        self.assertEqual(record["tokens_total"], 12)
        self.assertGreaterEqual(
            record["elapsed_ms_total_cumulative"], record["elapsed_ms_total"]
        )
        self.assertEqual(result["summary"]["avg_attempts"], 2.0)
        self.assertEqual(result["summary"]["total_tokens"], 12)

    def test_skip_existing_fails_closed_on_incomplete_task(self) -> None:
        with tempfile.TemporaryDirectory(dir="F:/wb_tmp") as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run(
                    "run", config={}, dataset_sha256="dataset",
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                store.register_task(
                    "run", task_id="identity", arm_spec_id="baseline", repeat=0,
                    payload={}, experiment_id=LEGACY_EXPERIMENT_ID,
                )
                with self.assertRaises(InvalidStateError):
                    run_evaluation(
                        [{"name": "identity", "informal_statement": "x equals x"}],
                        mode="baseline", provider=FakeProvider(), verifier=FakeVerifier(),
                        store=store, run_id="run", skip_existing=True,
                    )


if __name__ == "__main__":
    unittest.main()
