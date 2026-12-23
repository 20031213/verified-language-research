"""LLM-based semantic fidelity review for generated Lean 4 code.

The returned confidence is the reviewer model's self-reported judgment, not a
proof of semantic equivalence. Lean verifies formal correctness; this module
adds a separate, heuristic check of the informal-to-formal mapping.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, Protocol

from .llm_provider import LLMProvider, LLMProviderError


_SYSTEM_PROMPT = (
    "你是一个严格的数学评审员。你需要对比原始的数学自然语言陈述和生成的 "
    "Lean 4 代码，判断它们的语义是否完全等价。"
)
_JSON_FENCE_RE = re.compile(
    r"\A[ \t\r\n]*```(?:json)?[ \t]*\r?\n(?P<body>.*?)\r?\n?```[ \t\r\n]*\Z",
    re.DOTALL | re.IGNORECASE,
)


class SemanticCriticError(RuntimeError):
    """Raised when semantic review cannot produce a valid structured result."""


SELF_BIAS_WARNING = (
    "WARNING: Semantic critic model is identical to generator model. "
    "This may lead to self-bias."
)


def warn_if_semantic_model_matches_generator(
    generator_model: str | None,
    semantic_model: str | None,
) -> bool:
    """Print the required self-bias warning when both resolved models match."""

    if not generator_model or generator_model != semantic_model:
        return False
    print(SELF_BIAS_WARNING, file=sys.stderr)
    return True


def create_semantic_critic(
    *,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float = 120.0,
    max_tokens: int | None = None,
    seed: int | None = None,
    network_retry_limit: int = 1,
) -> "SemanticCritic":
    """Build an independent OpenAI-compatible reviewer configuration."""

    return SemanticCritic(
        provider=LLMProvider(
            model=model,
            base_url=base_url,
            timeout=timeout,
            max_tokens=max_tokens,
            seed=seed,
            network_retry_limit=network_retry_limit,
        )
    )


class CompletionProvider(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class SemanticCritic:
    """Compare an informal mathematical statement with candidate Lean code."""

    def __init__(self, provider: CompletionProvider | None = None) -> None:
        self.provider = provider if provider is not None else LLMProvider()

    @property
    def model(self) -> str | None:
        """Resolved reviewer model when the completion provider exposes one."""

        model = getattr(self.provider, "model", None)
        return model if isinstance(model, str) and model else None

    def evaluate_semantics(self, informal_statement: str, lean_code: str) -> dict[str, Any]:
        """Return the LLM's parsed semantic review, rejecting malformed results."""

        if not informal_statement.strip():
            raise ValueError("informal_statement must not be empty")
        if not lean_code.strip():
            raise ValueError("lean_code must not be empty")
        user_prompt = (
            "请按照以下 JSON 格式输出你的审查结果：\n"
            "{\n"
            '  "confidence": 0.95,\n'
            '  "semantic_equivalent": true,\n'
            '  "differences": []\n'
            "}\n\n"
            "【输入】\n"
            f"原始陈述：{informal_statement}\n"
            f"生成的 Lean 代码：{lean_code}\n\n"
            "请严格输出上述 JSON 格式，不要加多余的 Markdown 标记。"
        )
        try:
            response = self.provider.complete(_SYSTEM_PROMPT, user_prompt)
        except LLMProviderError as exc:
            raise SemanticCriticError(f"semantic review request failed: {exc}") from exc

        if not isinstance(response, str):
            raise SemanticCriticError("semantic review returned non-text content")
        fenced = _JSON_FENCE_RE.fullmatch(response)
        json_text = fenced.group("body").strip() if fenced is not None else response.strip()
        try:
            result = json.loads(json_text)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise SemanticCriticError("semantic review returned invalid JSON") from exc
        return self._validate_result(result)

    @staticmethod
    def _validate_result(result: Any) -> dict[str, Any]:
        if not isinstance(result, dict):
            raise SemanticCriticError("semantic review JSON must be an object")

        required = {"confidence", "semantic_equivalent"}
        missing = required.difference(result)
        if missing:
            names = ", ".join(sorted(missing))
            raise SemanticCriticError(f"semantic review JSON is missing fields: {names}")

        confidence = result["confidence"]
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1
        ):
            raise SemanticCriticError("confidence must be a number between 0 and 1")
        if not isinstance(result["semantic_equivalent"], bool):
            raise SemanticCriticError("semantic_equivalent must be a boolean")

        differences = result.get("differences", [])
        if not isinstance(differences, list) or not all(
            isinstance(item, str) for item in differences
        ):
            raise SemanticCriticError("differences must be a list of strings")
        return {**result, "differences": differences}
