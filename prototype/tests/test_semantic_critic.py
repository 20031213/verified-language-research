from __future__ import annotations

import json
import unittest
from collections.abc import Sequence
from typing import Any
from unittest.mock import patch

from mathlang.autoformalize import Candidate, run_autoformalization
from mathlang.lean_verify import LeanVerificationResult
from mathlang.llm_provider import LLMProviderError
from mathlang.semantic_critic import SemanticCritic, SemanticCriticError


class ScriptedProvider:
    def __init__(self, response: str | Exception | Sequence[str | Exception]) -> None:
        self.responses = iter(response) if isinstance(response, list) else None
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        response = next(self.responses) if self.responses is not None else self.response
        if isinstance(response, Exception):
            raise response
        return response


class FlowCandidateProvider:
    name = "semantic_flow_provider"

    def __init__(self, count: int) -> None:
        self.remaining = count
        self.diagnostics_seen: list[tuple[str, ...]] = []

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        self.diagnostics_seen.append(tuple(diagnostics))
        if self.remaining < 1:
            raise AssertionError("unexpected extra candidate generation")
        self.remaining -= 1
        return Candidate(
            "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n",
            confidence=0.95,
            provider=self.name,
        )


class FlowVerifier:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        self.calls.append(source)
        return LeanVerificationResult(
            ok=True,
            returncode=0,
            timed_out=False,
            duration_sec=0.01,
        )


class SemanticCriticTests(unittest.TestCase):
    def test_evaluate_semantics_sends_exact_prompts_and_returns_parsed_json(self) -> None:
        expected = {
            "confidence": 0.95,
            "semantic_equivalent": True,
            "differences": [],
        }
        provider = ScriptedProvider(json.dumps(expected, ensure_ascii=False))
        critic = SemanticCritic(provider=provider)
        statement = "每个非负实数都有平方根"
        lean_code = (
            "import Mathlib\n\n"
            "theorem sqrt_nonneg (x : ℝ) (h : x ≥ 0) : ∃ y : ℝ, y ^ 2 = x := by\n"
            "  exact ⟨Real.sqrt x, Real.sq_sqrt h⟩"
        )

        result = critic.evaluate_semantics(statement, lean_code)

        self.assertEqual(result, expected)
        self.assertEqual(
            provider.calls,
            [
                (
                    "你是一个严格的数学评审员。你需要对比原始的数学自然语言陈述和生成的 "
                    "Lean 4 代码，判断它们的语义是否完全等价。",
                    "请按照以下 JSON 格式输出你的审查结果：\n"
                    "{\n"
                    '  "confidence": 0.95,\n'
                    '  "semantic_equivalent": true,\n'
                    '  "differences": []\n'
                    "}\n\n"
                    "【输入】\n"
                    f"原始陈述：{statement}\n"
                    f"生成的 Lean 代码：{lean_code}\n\n"
                    "请严格输出上述 JSON 格式，不要加多余的 Markdown 标记。",
                )
            ],
        )

    def test_default_constructor_uses_llm_provider(self) -> None:
        provider = ScriptedProvider(
            '{"confidence": 0.0, "semantic_equivalent": false, "differences": ["类型错误"]}'
        )
        with patch("mathlang.semantic_critic.LLMProvider", return_value=provider) as factory:
            result = SemanticCritic().evaluate_semantics("x 等于自身", "import Mathlib")

        factory.assert_called_once_with()
        self.assertEqual(
            result,
            {
                "confidence": 0.0,
                "semantic_equivalent": False,
                "differences": ["类型错误"],
            },
        )

    def test_json_code_fence_is_tolerated(self) -> None:
        payload = (
            '{"confidence": 0.8, "semantic_equivalent": false, '
            '"differences": ["遗漏前提 x ≥ 0"]}'
        )
        critic = SemanticCritic(provider=ScriptedProvider(f"```json\n{payload}\n```"))

        result = critic.evaluate_semantics("非负实数有平方根", "import Mathlib")

        self.assertEqual(result["differences"], ["遗漏前提 x ≥ 0"])
        self.assertFalse(result["semantic_equivalent"])

    def test_invalid_json_raises_controlled_error_without_returning_partial_data(self) -> None:
        critic = SemanticCritic(provider=ScriptedProvider("This is not a JSON"))

        with self.assertRaisesRegex(SemanticCriticError, "invalid JSON"):
            critic.evaluate_semantics("x 等于自身", "import Mathlib")

    def test_invalid_response_schema_is_rejected(self) -> None:
        invalid_payloads: list[Any] = [
            [],
            {},
            {"confidence": "0.9", "semantic_equivalent": True, "differences": []},
            {"confidence": True, "semantic_equivalent": True, "differences": []},
            {"confidence": -0.1, "semantic_equivalent": True, "differences": []},
            {"confidence": 1.1, "semantic_equivalent": True, "differences": []},
            {"confidence": 0.9, "semantic_equivalent": "true", "differences": []},
            {"confidence": 0.9, "semantic_equivalent": True, "differences": "none"},
            {"confidence": 0.9, "semantic_equivalent": True, "differences": [1]},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                critic = SemanticCritic(
                    provider=ScriptedProvider(json.dumps(payload, ensure_ascii=False))
                )
                with self.assertRaises(SemanticCriticError):
                    critic.evaluate_semantics("x 等于自身", "import Mathlib")

    def test_provider_failure_is_wrapped_without_exposing_raw_response(self) -> None:
        critic = SemanticCritic(
            provider=ScriptedProvider(LLMProviderError("LLM API returned HTTP 429"))
        )

        with self.assertRaisesRegex(SemanticCriticError, "HTTP 429"):
            critic.evaluate_semantics("x 等于自身", "import Mathlib")

    def test_empty_inputs_are_rejected_before_calling_llm(self) -> None:
        provider = ScriptedProvider("{}")
        critic = SemanticCritic(provider=provider)

        with self.assertRaises(ValueError):
            critic.evaluate_semantics("  ", "import Mathlib")
        with self.assertRaises(ValueError):
            critic.evaluate_semantics("x 等于自身", "\n")

        self.assertEqual(provider.calls, [])


    def test_optional_differences_default_to_empty_list(self) -> None:
        critic = SemanticCritic(
            provider=ScriptedProvider(
                '{"confidence": 0.2, "semantic_equivalent": false}'
            )
        )

        result = critic.evaluate_semantics("x 等于自身", "import Mathlib")

        self.assertEqual(
            result,
            {
                "confidence": 0.2,
                "semantic_equivalent": False,
                "differences": [],
            },
        )

    def test_flow_semantic_false_adds_fail_evidence_and_decomposes(self) -> None:
        problem = {"name": "identity", "informal_statement": "For every real x, x equals x."}
        provider = FlowCandidateProvider(count=1)
        critic = SemanticCritic(
            provider=ScriptedProvider(
                [
                    '{"semantic_equivalent": false, "confidence": 0.2}',
                    '{"semantic_equivalent": true, "confidence": 0.9}',
                ]
            )
        )

        record = run_autoformalization(
            problem,
            provider=provider,
            verifier=FlowVerifier(),
            semantic_critic=critic,
            max_attempts=2,
            enable_symbol_prevalidation=False,
        )

        self.assertEqual(record["status"], "awaiting_child_refinement")
        first_attempt = record["attempt_log"][0]
        self.assertFalse(first_attempt["semantic_critic"]["semantic_equivalent"])
        self.assertEqual(first_attempt["semantic_critic"]["confidence"], 0.2)
        self.assertEqual(first_attempt["rollback"][0]["strategy"], "B")
        self.assertEqual(first_attempt["rollback"][0]["reason_code"], "conclusion_mismatch")
        self.assertGreater(
            first_attempt["rollback"][0]["metadata"]["candidate_reason_pool_size"], 0
        )
        self.assertEqual(len(provider.diagnostics_seen), 1)
        root = record["final_tree"]["nodes"]["intent.identity"]
        failures = [
            item for item in root["evidence"] if item["kind"] == "critic_semantic_error"
        ]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["status"], "fail")
        self.assertTrue(failures[0]["active"])
        self.assertIsNone(failures[0]["superseded_by"])

    def test_flow_semantic_true_is_recorded_and_allowed_without_using_confidence_as_gate(self) -> None:
        problem = {"name": "identity", "informal_statement": "For every real x, x equals x."}
        for confidence in (0.9, 0.0):
            with self.subTest(confidence=confidence):
                critic = SemanticCritic(
                    provider=ScriptedProvider(
                        json.dumps(
                            {
                                "semantic_equivalent": True,
                                "confidence": confidence,
                            }
                        )
                    )
                )
                record = run_autoformalization(
                    problem,
                    provider=FlowCandidateProvider(count=1),
                    verifier=FlowVerifier(),
                    semantic_critic=critic,
                    max_attempts=1,
                    enable_symbol_prevalidation=False,
                )

                self.assertEqual(record["status"], "verified")
                self.assertEqual(
                    record["attempt_log"][0]["semantic_critic"],
                    {
                        "semantic_equivalent": True,
                        "confidence": confidence,
                        "differences": [],
                    },
                )
                root = record["final_tree"]["nodes"]["intent.identity"]
                semantic_obligation = next(
                    item
                    for item in root["obligations"]
                    if item["kind"] == "semantic_equivalence"
                )
                self.assertEqual(semantic_obligation["status"], "discharged")

    def test_flow_invalid_json_raises_semantic_critic_error(self) -> None:
        problem = {"name": "identity", "informal_statement": "For every real x, x equals x."}
        critic = SemanticCritic(provider=ScriptedProvider("This is not a JSON"))

        with self.assertRaisesRegex(SemanticCriticError, "invalid JSON"):
            run_autoformalization(
                problem,
                provider=FlowCandidateProvider(count=1),
                verifier=FlowVerifier(),
                semantic_critic=critic,
                max_attempts=1,
                enable_symbol_prevalidation=False,
            )


if __name__ == "__main__":
    unittest.main()
