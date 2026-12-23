"""Deterministic fake LLM and fake Lean for the M2-5 five-arm E2E harness.

These are test doubles, never used by a real batch.  They make every failure
mode the frozen protocol must persist reproducible:

* a normal candidate,
* an empty response (``None`` or ``""``),
* a provider truncation (``LLMTruncationError``),
* an infrastructure error,
* a Lean compile error, or a Lean environment error,
* a simulated crash after the request was marked sent.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .autoformalize import Candidate
from .lean_verify import LeanEnvironmentError, LeanVerificationResult
from .llm_provider import LLMProviderError, LLMTruncationError

__all__ = [
    "FakeLeanVerifier",
    "ScriptedLLM",
    "SimulatedCrash",
]


class SimulatedCrash(RuntimeError):
    """Raised by the fake LLM to emulate a process death after send."""


class ScriptedLLM:
    """One scripted response per ``generate`` call.

    Each item may be a :class:`Candidate`, a Lean source string, ``None`` for
    an empty response, or an exception instance to raise.
    """

    name = "fake_llm"

    def __init__(
        self,
        responses: Sequence[Any],
        *,
        prompt_tokens: int = 100,
        completion_tokens: int = 50,
    ) -> None:
        self.responses = list(responses)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[tuple[str, ...]] = []
        self.usage_totals = {"prompt_tokens": 0, "completion_tokens": 0}
        self._index = 0

    @property
    def last_usage(self) -> dict[str, int]:
        return dict(self.usage_totals)

    def _bill(self) -> None:
        self.usage_totals["prompt_tokens"] += self.prompt_tokens
        self.usage_totals["completion_tokens"] += self.completion_tokens

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        self.calls.append(tuple(diagnostics))
        if self._index >= len(self.responses):
            raise LLMProviderError("scripted responses exhausted")
        item = self.responses[self._index]
        self._index += 1
        self._bill()
        if item is None:
            raise LLMProviderError("LLM returned empty content")
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            if not item.strip():
                raise LLMProviderError("LLM returned empty content")
            return Candidate(source=item, confidence=None, provider=self.name)
        if isinstance(item, Candidate):
            return item
        raise TypeError(f"unsupported scripted response: {type(item)!r}")


class FakeLeanVerifier:
    """Deterministic verifier: each entry is a bool, an error message, or an exception."""

    name = "fake_lean"
    project_dir = None

    def __init__(self, outcomes: Sequence[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[str] = []
        self._index = 0

    def find_missing_symbols(self, names: list[str]) -> set[str]:
        return set(names)

    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        self.calls.append(source)
        if self._index >= len(self.outcomes):
            raise AssertionError("fake Lean outcomes exhausted")
        item = self.outcomes[self._index]
        self._index += 1
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, str):
            return LeanVerificationResult(
                ok=False,
                returncode=1,
                timed_out=False,
                duration_sec=0.01,
                stdout=item,
                stderr="",
            )
        if not isinstance(item, bool):
            raise TypeError(f"unsupported fake Lean outcome: {type(item)!r}")
        return LeanVerificationResult(
            ok=item,
            returncode=0 if item else 1,
            timed_out=False,
            duration_sec=0.01,
            stdout="" if item else "Candidate.lean:1:1: error: unsolved goals",
            stderr="",
        )


__all__ += ["LeanEnvironmentError", "LLMProviderError", "LLMTruncationError"]
