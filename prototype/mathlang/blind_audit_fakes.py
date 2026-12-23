"""Deterministic offline annotators for the sealed blind-audit executor.

These doubles implement the injected auditor callables used by
:mod:`mathlang.blind_audit_executor`.  They are pure functions of the isolated
payload plus an explicit guideline version; they never see arm names, traces,
diagnostics, attempts, tokens or costs, and they perform no network I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .arm_contract import BLINDED_ARM_CODES
from .blind_audit import assert_isolated
from .blind_audit_executor import BlindAuditExecutorError
from .blind_audit import candidate_key


__all__ = [
    "fake_adjudicator",
    "fake_annotator_a",
    "fake_annotator_b",
    "make_adjudicator",
    "make_annotators",
    "fake_batch",
]


def _verdict(payload: Mapping[str, str]) -> str:
    statement = payload.get("candidate_statement", "")
    if "EQUIV_true" in statement:
        return "accept"
    if "EQUIV_false" in statement:
        return "reject"
    raise BlindAuditExecutorError("fake payload has no EQUIV_true/EQUIV_false marker")


def _envelope(
    *,
    role: str,
    payload: Mapping[str, str],
    decision: str,
    guess: str,
    guideline_version: int,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    assert_isolated(payload)
    if guess not in BLINDED_ARM_CODES:
        raise BlindAuditExecutorError(f"invalid fake guessed_arm_code: {guess}")
    raw: dict[str, Any] = {
        "role": role,
        "decision": decision,
        "guessed_arm_code": guess,
        "guideline_version": guideline_version,
        "payload_keys": sorted(payload),
        "marker_seen": "EQUIV_true" in payload.get("candidate_statement", ""),
    }
    if extra:
        raw.update(dict(extra))
    return {
        "decision": decision,
        "guessed_arm_code": guess,
        "raw": raw,
    }


def make_annotators(
    *, guess_code: str = "X1", disagree_marker: str = "DISAGREE_IN_V1"
):
    """Return two independent pure annotators with a controlled disagreement."""

    if guess_code not in BLINDED_ARM_CODES:
        raise BlindAuditExecutorError(f"invalid guessed_arm_code: {guess_code}")

    def annotator_a(
        payload: Mapping[str, str], *, guideline_version: int
    ) -> dict[str, Any]:
        assert_isolated(payload)
        return _envelope(
            role="annotator_a",
            payload=payload,
            decision=_verdict(payload),
            guess=guess_code,
            guideline_version=guideline_version,
        )

    def annotator_b(
        payload: Mapping[str, str], *, guideline_version: int
    ) -> dict[str, Any]:
        assert_isolated(payload)
        decision = _verdict(payload)
        if (
            guideline_version == 1
            and disagree_marker in payload.get("candidate_lean_source", "")
        ):
            decision = "reject" if decision == "accept" else "accept"
        return _envelope(
            role="annotator_b",
            payload=payload,
            decision=decision,
            guess=guess_code,
            guideline_version=guideline_version,
            extra={"disagree_in_v1": disagree_marker in payload.get("candidate_lean_source", "")},
        )

    return annotator_a, annotator_b


def make_adjudicator(*, guess_code: str = "X1"):
    """Return a pure third-party adjudicator using the same frozen verdict rule."""

    if guess_code not in BLINDED_ARM_CODES:
        raise BlindAuditExecutorError(f"invalid guessed_arm_code: {guess_code}")

    def adjudicator(
        payload: Mapping[str, str],
        *,
        decision_a: str,
        decision_b: str,
        guideline_version: int,
    ) -> dict[str, Any]:
        assert_isolated(payload)
        return _envelope(
            role="third_party",
            payload=payload,
            decision=_verdict(payload),
            guess=guess_code,
            guideline_version=guideline_version,
            extra={"decision_a": decision_a, "decision_b": decision_b},
        )

    return adjudicator


fake_annotator_a, fake_annotator_b = make_annotators()
fake_adjudicator = make_adjudicator()


def fake_batch(
    *, size: int = 10, truth_code: str = "X1", correct_guesses: int = 2
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Build deterministic tasks, gold labels and unblinding truth."""

    if size < 2:
        raise BlindAuditExecutorError("fake_batch requires size >= 2")
    if truth_code not in BLINDED_ARM_CODES:
        raise BlindAuditExecutorError(f"invalid truth_code: {truth_code}")

    tasks: list[dict[str, Any]] = []
    gold: dict[str, dict[str, Any]] = {}
    truth: dict[str, str] = {}
    for index in range(size):
        equivalent = index % 2 == 0
        marker = "EQUIV_true" if equivalent else "EQUIV_false"
        disagreement = " DISAGREE_IN_V1" if index == 0 else ""
        statement = f"theorem t{index} : ({marker}) := by"
        source = f"theorem t{index} : ({marker}{disagreement}) := by rfl"
        task = {
            "task_id": f"task-{index}",
            "informal_statement": f"Informal item {index} maps to {marker}.",
            "formal_statement": f"theorem ref{index} : ({marker}) := by",
            "blinded_arm_code": BLINDED_ARM_CODES[index % 5],
            "attempts": [
                {
                    "attempt_no": 1,
                    "candidate": {"source": source},
                    "candidate_statement": statement,
                    "statement": {
                        "statement_equivalent": None,
                        "candidate_statement_ast_sha256": None,
                    },
                    "proof_kernel_accepted": True,
                }
            ],
            "pass_at_3": True,
            "terminal_success": True,
            "terminal_attempt_no": 1,
        }
        tasks.append(task)
        key = candidate_key(statement)
        gold[key] = {"arm": BLINDED_ARM_CODES[index % 5], "equivalent": equivalent}
        truth[key] = truth_code if index < correct_guesses else BLINDED_ARM_CODES[(index + 1) % 5]
        if truth[key] == truth_code and index >= correct_guesses:
            truth[key] = BLINDED_ARM_CODES[(index + 2) % 5]
    return tasks, gold, truth
