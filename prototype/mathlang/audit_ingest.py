"""Project executed attempts into the §8.3 audit schema.

``r5_runner`` executes a unit and keeps the per-attempt evidence in
``final_record.attempts`` (a free-form JSON blob).  OI-M2-011 forbids claiming
§8.3 closure through such a blob, so this module copies the evidence into the
named, validated carriers registered in :mod:`mathlang.audit_fields`:

* one ``unit_attempts`` row per attempt (tokens, states, Lean, diagnosis,
  critic, rollback, failure),
* one set of unit-level fields (terminal candidate hash, structured-diagnosis
  activation and opportunity counters).

Everything written here is derived from evidence that was actually produced;
a value the run did not observe stays ``NULL`` instead of being invented.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping, Sequence

from .arm_contract import EXPERIMENT_ID
from .result_store import ResultStore

__all__ = ["ingest_unit_attempts", "token_counter"]

_HEX = set("0123456789abcdef")


@lru_cache(maxsize=1)
def token_counter() -> Any:
    """Frozen tokenizer, or ``None`` when it cannot be loaded offline."""

    try:
        from .tokenizer_gate import load_frozen_tokenizer

        return load_frozen_tokenizer()
    except Exception:  # pragma: no cover - defensive, offline asset missing
        return None


def _count(text: str | None) -> int | None:
    if text is None:
        return None
    if text == "":
        return 0
    counter = token_counter()
    if counter is None:
        return None
    try:
        return int(counter.count(text))
    except Exception:  # pragma: no cover - defensive
        return None


def _hex(value: Any) -> str | None:
    if isinstance(value, str) and len(value) == 64 and set(value) <= _HEX:
        return value
    return None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _mapping(value: Any) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _critic_document(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    critic = _mapping(entry.get("critic"))
    semantic = _mapping(entry.get("semantic_critic"))
    if critic is None and semantic is None:
        return None
    document: dict[str, Any] = {"audit_only": True}
    if critic is not None:
        document["critic_raw"] = dict(critic)
        confidence = critic.get("confidence")
        if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
            # documented range is [0, 1]; clamp defensively for the CHECK
            document["confidence"] = max(0.0, min(1.0, float(confidence)))
    if semantic is not None:
        document["semantic_raw"] = dict(semantic)
        equivalent = semantic.get("semantic_equivalent")
        if isinstance(equivalent, bool):
            document["semantic_equivalent"] = equivalent
    calibration = _hex(entry.get("calibration_manifest_sha256"))
    if calibration is not None:
        document["calibration_manifest_sha256"] = calibration
    return document


def _attempt_fields(
    entry: Mapping[str, Any],
    *,
    prompt_reserve: int,
    max_tokens: int,
) -> dict[str, Any]:
    usage = _mapping(entry.get("usage")) or {}
    prompt_tokens = _optional_int(usage.get("prompt_tokens"))
    completion_tokens = _optional_int(usage.get("completion_tokens"))
    cached_tokens = _optional_int(usage.get("cached_tokens"))
    reasoning_tokens = _optional_int(usage.get("reasoning_tokens"))

    diagnostics_used = entry.get("diagnostics_used")
    diag_tokens: int | None = None
    if isinstance(diagnostics_used, Sequence) and not isinstance(diagnostics_used, str):
        counts = [_count(str(item)) for item in diagnostics_used]
        if all(count is not None for count in counts):
            diag_tokens = int(sum(count for count in counts if count is not None))

    total_prompt = (
        prompt_tokens + diag_tokens
        if prompt_tokens is not None and diag_tokens is not None
        else None
    )
    settled = (
        prompt_tokens + completion_tokens
        if prompt_tokens is not None and completion_tokens is not None
        else None
    )

    lean = _mapping(entry.get("lean"))
    statement = entry.get("statement")

    if entry.get("candidate_statement_ast_sha256"):
        extraction_state = "ast"
    elif statement is not None:
        extraction_state = "lexical"
    else:
        extraction_state = "not_attempted"

    if entry.get("statement_equivalent") is False:
        verification_class = "statement_blocked"
    elif lean is None:
        verification_class = "not_run"
    elif lean.get("ok") is True:
        verification_class = "kernel_accepted"
    else:
        verification_class = "kernel_rejected"

    finish_reason = entry.get("finish_reason")
    finish_reason = finish_reason if isinstance(finish_reason, str) else None
    truncation = (
        None
        if finish_reason is None
        else ("generation_truncated" if finish_reason == "length" else "none")
    )

    generation_state = entry.get("generation_state")
    if not isinstance(generation_state, str):
        generation_state = "completed"

    proof = entry.get("proof_kernel_accepted")
    statement_equivalent = entry.get("statement_equivalent")
    rollback = entry.get("rollback")

    fields: dict[str, Any] = {
        "candidate_sha256": _hex(entry.get("candidate_sha256")),
        "prompt_sha256": _hex(entry.get("prompt_sha256")),
        "generation_state": generation_state,
        "extraction_state": extraction_state,
        "verification_class": verification_class,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "diag_block_tokens": diag_tokens,
        "total_prompt_tokens": total_prompt,
        "batch_reserved_tokens": int(prompt_reserve + max_tokens),
        "batch_settled_tokens": settled,
        "formal_statement_sha256": _hex(entry.get("formal_statement_sha256")),
        "candidate_statement_ast_sha256": _hex(
            entry.get("candidate_statement_ast_sha256")
        ),
        "statement_equivalent": (
            int(statement_equivalent) if isinstance(statement_equivalent, bool) else None
        ),
        "proof_kernel_accepted": (
            int(proof) if isinstance(proof, bool) else None
        ),
        "lean": dict(lean) if lean is not None else None,
        "diagnosis": dict(_mapping(entry.get("diagnosis")) or {}) or None,
        "critic": _critic_document(entry),
        "rollback": list(rollback) if isinstance(rollback, list) else None,
    }
    if truncation is not None:
        fields["truncation_attribution"] = truncation
    return fields


def _unit_fields(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if not attempts:
        return fields
    last = attempts[-1]
    terminal_hash = _hex(last.get("candidate_sha256"))
    if terminal_hash is not None:
        fields["terminal_candidate_sha256"] = terminal_hash

    diagnoses = [
        diagnosis
        for diagnosis in (_mapping(entry.get("diagnosis")) for entry in attempts)
        if diagnosis is not None
    ]
    if diagnoses:
        fields["strategy_not_executable"] = int(
            any(diagnosis.get("status") == "strategy_not_executable"
                for diagnosis in diagnoses)
        )
        fields["activation_structured_diagnosis"] = len(diagnoses)
        for code in ("A", "B", "C"):
            fields[f"activation_{code.lower()}"] = sum(
                1 for diagnosis in diagnoses if diagnosis.get("strategy") == code
            )
        fields["opportunity_node"] = sum(
            1 for diagnosis in diagnoses if diagnosis.get("ir_node_id")
        )
        fields["opportunity_strategy"] = sum(
            1 for diagnosis in diagnoses if diagnosis.get("strategy")
        )
        fields["opportunity_eligible"] = sum(
            1 for diagnosis in diagnoses if diagnosis.get("opportunity") is True
        )
    return fields


def ingest_unit_attempts(
    store: ResultStore,
    *,
    run_id: str,
    task_id: str,
    arm_spec_id: str,
    repeat: int,
    attempts: Sequence[Mapping[str, Any]],
    prompt_reserve: int,
    max_tokens: int,
    max_attempts: int = 3,
    experiment_id: str = EXPERIMENT_ID,
    failure: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy the executed attempts and the unit counters into the audit schema.

    ``failure`` adds one synthetic row for a generation that never produced an
    attempt record (truncation, empty response, provider error), so those
    paths keep a §8.3 row instead of vanishing.
    """

    written = 0
    for entry in attempts:
        attempt_no = entry.get("attempt_no")
        if (
            isinstance(attempt_no, bool)
            or not isinstance(attempt_no, int)
            or attempt_no < 1
        ):
            continue
        store.record_unit_attempt(
            run_id,
            task_id,
            arm_spec_id,
            repeat,
            attempt_no,
            experiment_id=experiment_id,
            **_attempt_fields(
                entry, prompt_reserve=prompt_reserve, max_tokens=max_tokens
            ),
        )
        written += 1

    if failure is not None and len(attempts) < max_attempts:
        attempt_no = len(attempts) + 1
        finish_reason = failure.get("finish_reason")
        failure_usage = _mapping(failure.get("usage")) or {}
        failure_prompt = _optional_int(failure_usage.get("prompt_tokens"))
        failure_completion = _optional_int(failure_usage.get("completion_tokens"))
        failure_cached = _optional_int(failure_usage.get("cached_tokens"))
        failure_reasoning = _optional_int(failure_usage.get("reasoning_tokens"))
        fields: dict[str, Any] = {
            "generation_state": failure.get("generation_state", "provider_error"),
            "batch_reserved_tokens": int(prompt_reserve + max_tokens),
            "failure": {
                "kind": str(failure.get("kind") or "failure"),
                "message": str(failure.get("message") or ""),
            },
        }
        # Truncation and empty_response paths still incur real billed tokens;
        # carry them through so §8.3 rows show the true cost rather than NULL.
        if failure_prompt is not None:
            fields["prompt_tokens"] = failure_prompt
        if failure_completion is not None:
            fields["completion_tokens"] = failure_completion
        if failure_cached is not None:
            fields["cached_tokens"] = failure_cached
        if failure_reasoning is not None:
            fields["reasoning_tokens"] = failure_reasoning
        if failure_prompt is not None and failure_completion is not None:
            fields["batch_settled_tokens"] = failure_prompt + failure_completion
        failure_prompt_sha256 = _hex(failure.get("prompt_sha256"))
        if failure_prompt_sha256 is not None:
            fields["prompt_sha256"] = failure_prompt_sha256
        if isinstance(finish_reason, str) and finish_reason:
            fields["finish_reason"] = finish_reason
            fields["truncation_attribution"] = (
                "generation_truncated" if finish_reason == "length" else "none"
            )
        store.record_unit_attempt(
            run_id,
            task_id,
            arm_spec_id,
            repeat,
            attempt_no,
            experiment_id=experiment_id,
            **fields,
        )
        written += 1

    unit_fields = _unit_fields(attempts)
    if unit_fields:
        store.set_unit_audit_fields(
            run_id,
            task_id,
            arm_spec_id,
            repeat,
            experiment_id=experiment_id,
            **unit_fields,
        )
    return {
        "attempts_written": written,
        "unit_fields": sorted(unit_fields),
    }
