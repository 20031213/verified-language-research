import io
import json
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from mathlang.lean_verify import LeanVerifier
from mathlang.local_prover import LocalProver
from mathlang.r5_pools import _build_backend, LLMProcessPool, LeanProcessPool


class RealBackendTests(unittest.TestCase):
    def test_request_and_accounting(self):
        backend = _build_backend("llm", {"real": {}})
        self.assertIsInstance(backend, LocalProver)
        response = dict(choices=[dict(finish_reason="stop",
            message=dict(content="```lean\ntheorem T : True := by trivial\n```"))],
            usage=dict(prompt_tokens=42, completion_tokens=8))
        backend.client.open = Mock(side_effect=lambda *a, **k:
                                   io.BytesIO(json.dumps(response).encode()))
        problem = dict(formal_statement="theorem T : True := by",
                       informal_statement="prove truth", formal_proof="SECRET",
                       seed=303, max_tokens=512)
        for feedback in ([], ["unsolved goals"]):
            c = backend.generate(problem, feedback)
            request = backend.client.open.call_args.args[0]
            self.assertEqual(request.full_url, "http://127.0.0.1:18080/v1/chat/completions")
            data = json.loads(request.data)
            self.assertEqual((data["seed"], data["max_tokens"]), (303, 512))
            prompt = data["messages"][0]["content"]
            self.assertNotIn("SECRET", prompt)
            self.assertIn(problem["formal_statement"], prompt)
            self.assertEqual("unsolved goals" in prompt, bool(feedback))
            self.assertTrue(c.source.startswith("import Mathlib"))
        self.assertEqual(backend.usage_totals, dict(prompt_tokens=84, completion_tokens=16))

    def test_lean_backend(self):
        with TemporaryDirectory() as work:
            verifier = _build_backend("lean", {"real": dict(project_dir=work, work_dir=work)})
            self.assertIsInstance(verifier, LeanVerifier)
            self.assertFalse(verifier.verify("theorem T : True := by sorry").ok)

    def test_cannot_mix_scripted_and_real(self):
        for pool in [LLMProcessPool, LeanProcessPool]:
            with self.assertRaises(ValueError):
                pool(["scripted"], real={})

    def test_observed_lean_tactic_failures(self):
        from mathlang.critic_rollback import Diagnostic, FailureAssessment, classify_failure_reason
        for text in ("linarith failed to find a contradiction",
                     "Goal was closed before the tactic could be applied at ⊢"):
            d = Diagnostic("lean_compile_error", text, "lean4", "proof")
            self.assertEqual(classify_failure_reason(FailureAssessment("proof", [d])),
                             "tactic_failure")

    def test_repair_keeps_target_last_and_feedback_paired(self):
        backend = LocalProver()
        result = dict(choices=[dict(finish_reason="stop", message=dict(content="proof"))],
                      usage=dict(prompt_tokens=5, completion_tokens=1))
        backend.client.open = Mock(side_effect=lambda *a, **k:
                                   io.BytesIO(json.dumps(result).encode()))
        problem = dict(formal_statement="theorem T : True := by",
                       informal_statement="prove truth", previous="failed proof",
                       formal_proof="SECRET", seed=1202)
        raw = "line 2: unsolved goals"
        hint = "Diagnosis: unsolved"
        prompts = []
        for feedback in ([raw], [raw, hint]):
            backend.generate(problem, feedback)
            data = json.loads(backend.client.open.call_args.args[0].data)
            self.assertEqual(data["seed"], 1202)
            text = data["messages"][0]["content"]
            self.assertNotIn("SECRET", text)
            self.assertIn("```lean\nfailed proof\n```", text)
            self.assertLess(text.index(raw), text.rindex(problem["formal_statement"]))
            self.assertTrue(text.endswith(":= by\n  sorry\n```"))
            prompts.append(text)
        self.assertEqual(prompts[1].replace("\n" + hint, ""), prompts[0])
