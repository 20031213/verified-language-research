"""Sequence-paired structural-block analysis (P1)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


PairKey = tuple[str, int, int]


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _has_structural_block(attempt: Mapping[str, Any]) -> bool:
    block = attempt.get("diagnostic_block")
    if isinstance(block, Mapping):
        return all(key in block for key in ("reason", "node", "strategy"))
    if isinstance(block, str):
        return bool(block.strip())
    return False


def _index_blocks(records: Sequence[Mapping[str, Any]]) -> dict[PairKey, Mapping[str, Any]]:
    indexed: dict[PairKey, Mapping[str, Any]] = {}
    for record in records:
        task = record.get("name", record.get("task_id"))
        if not isinstance(task, str) or not task:
            raise ValueError("paired records require a task name or task_id")
        repeat = record.get("repeat", 0)
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
            raise ValueError("repeat must be an integer >= 0")
        attempts = record.get("attempt_log", [])
        if not isinstance(attempts, list):
            continue
        for index, attempt in enumerate(attempts, start=1):
            if not isinstance(attempt, Mapping) or not _has_structural_block(attempt):
                continue
            attempt_no = attempt.get("attempt_no", index)
            if (
                isinstance(attempt_no, bool)
                or not isinstance(attempt_no, int)
                or attempt_no < 1
            ):
                raise ValueError("attempt_no must be an integer >= 1")
            key = (task, repeat, attempt_no)
            if key in indexed:
                raise ValueError(f"duplicate structural-block sequence: {key}")
            indexed[key] = attempt
    return indexed


def evaluate_paired_blocks(
    left_records: Sequence[Mapping[str, Any]],
    right_records: Sequence[Mapping[str, Any]],
    *,
    left_arm: str,
    right_arm: str,
    tolerance: float = 0.10,
    minimum_coverage: float = 0.30,
) -> dict[str, Any]:
    """Pair blocks by ``(task, repeat, attempt_no)`` and apply the P1 gate.

    Missing counterparts are excluded from the width-test denominator, but
    remain in the coverage denominator. Total-prompt differences are reported
    separately and never used as the structural-block equality criterion.
    """

    if not 0 <= tolerance <= 1:
        raise ValueError("tolerance must be in [0, 1]")
    if not 0 <= minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be in [0, 1]")
    left = _index_blocks(left_records)
    right = _index_blocks(right_records)
    paired_keys = sorted(left.keys() & right.keys())
    union_keys = sorted(left.keys() | right.keys())
    coverage = len(paired_keys) / len(union_keys) if union_keys else 0.0

    pairs: list[dict[str, Any]] = []
    block_differences: list[float] = []
    prompt_differences: list[float] = []
    token_complete = True
    for key in paired_keys:
        left_attempt = left[key]
        right_attempt = right[key]
        left_tokens = _token_count(left_attempt.get("diagnostic_block_tokens"))
        right_tokens = _token_count(right_attempt.get("diagnostic_block_tokens"))
        left_prompt = _token_count(left_attempt.get("prompt_tokens"))
        right_prompt = _token_count(right_attempt.get("prompt_tokens"))
        block_difference: float | None = None
        prompt_difference: float | None = None
        if left_tokens is None or right_tokens is None or left_tokens == 0:
            token_complete = False
        else:
            block_difference = abs(left_tokens - right_tokens) / left_tokens
            block_differences.append(block_difference)
        if left_prompt is None or right_prompt is None or left_prompt == 0:
            token_complete = False
        else:
            prompt_difference = abs(left_prompt - right_prompt) / left_prompt
            prompt_differences.append(prompt_difference)
        pairs.append(
            {
                "task": key[0],
                "repeat": key[1],
                "attempt_no": key[2],
                "left_structural_block_tokens": left_tokens,
                "right_structural_block_tokens": right_tokens,
                "structural_block_relative_difference": block_difference,
                "total_prompt_relative_difference": prompt_difference,
            }
        )

    if coverage < minimum_coverage:
        gate = "无法评估"
    elif not paired_keys or not token_complete:
        gate = "无法评估"
    elif all(
        value <= tolerance or math.isclose(value, tolerance, abs_tol=1e-12)
        for value in block_differences
    ):
        gate = "通过"
    else:
        gate = "未通过"
    return {
        "left_arm": left_arm,
        "right_arm": right_arm,
        "pairing_key": ["task", "repeat", "attempt_no"],
        "left_structural_block_sequences": len(left),
        "right_structural_block_sequences": len(right),
        "paired_attempts": len(paired_keys),
        "pairing_coverage": coverage,
        "minimum_coverage": minimum_coverage,
        "unpaired_sequences": [list(key) for key in union_keys if key not in paired_keys],
        "structural_block_comparisons": len(block_differences),
        "structural_block_tolerance": tolerance,
        "max_structural_block_relative_difference": (
            max(block_differences) if block_differences else None
        ),
        "total_prompt_relative_differences": prompt_differences,
        "token_measurement_complete": token_complete,
        "gate": gate,
        "pairs": pairs,
    }
