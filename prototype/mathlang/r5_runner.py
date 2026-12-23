"""Single-unit execution driver for the MECH-V1.5-R5 five-arm protocol.

The runner is the only place that combines the frozen arm contract, the
diagnostic renderer, the auditable autoformalization loop, the unit state
machine and the transactional budget ledger.  It deliberately contains no
network code: callers inject a provider and a verifier, so the M2-5 end-to-end
tests can use :mod:`mathlang.r5_fakes`.

Failure discipline:

* a provider truncation or empty response is a received-but-invalid response
  and is finalized as a terminal failure;
* a Lean environment error is an infrastructure failure and is finalized;
* an unknown post-send exception becomes ``needs_reconciliation`` and is never
  automatically retried;
* a batch budget stop releases the claim back to ``queued`` so the unit can be
  resumed after the stop is lifted.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .arm_contract import EXPERIMENT_ID, get_arm_spec
from .audit_ingest import ingest_unit_attempts
from .autoformalize import (
    CandidateProvider,
    SemanticReviewer,
    Verifier,
    run_autoformalization,
)
from .critic_rollback import (
    RollbackPolicy,
    assess_node,
    classify_failure_reason,
    localize_failure,
)
from .diagnosis_policy import (
    MECHANISM_REASON_CODES,
    primary_reason_code,
    strategy_set,
)
from .intent_ir import IntentTree
from .lean_verify import LeanEnvironmentError
from .llm_provider import LLMProviderError, LLMTruncationError
from .node_ids import assign_node_ids
from .result_store import (
    UNIT_TOKEN_CAP,
    BatchBudgetStop,
    ResultStore,
    UnitBudgetError,
)
from .r5_fakes import SimulatedCrash
from .arm_diagnosis import resolve_arm_diagnosis

__all__ = [
    "UnitExecution",
    "build_diagnostic_hook",
    "execute_unit",
]

DEFAULT_PROMPT_RESERVE = 4_096
DEFAULT_COMPLETION_TOKENS = 16_384


@dataclass(frozen=True)
class UnitExecution:
    status: str
    claimed: bool
    first_pass_success: bool = False
    pass_at_3: bool = False
    terminal_success: bool = False
    final_record: Mapping[str, Any] = field(default_factory=dict)
    error: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "claimed": self.claimed,
            "first_pass_success": self.first_pass_success,
            "pass_at_3": self.pass_at_3,
            "terminal_success": self.terminal_success,
            "final_record": dict(self.final_record),
            "error": None if self.error is None else dict(self.error),
        }


def build_diagnostic_hook(
    arm_spec_id: str,
    *,
    policy: RollbackPolicy | None = None,
    seed: int = 0,
):
    """Return the arm-specific ``diagnostic_hook`` used by the retry loop."""

    spec = get_arm_spec(arm_spec_id)
    if not spec.has_structured_diagnosis:
        return None
    active_policy = policy or RollbackPolicy()

    def hook(
        tree: IntentTree,
        problem: dict[str, Any],
        attempt_no: int,
        attempt_log: dict[str, Any],
    ) -> Sequence[str]:
        events = attempt_log.get("rollback") if isinstance(attempt_log, Mapping) else None
        focus_node_id: str | None = None
        reason: str | None = None
        strategy: str | None = None

        if isinstance(events, list) and events:
            latest = events[-1]
            if isinstance(latest, Mapping):
                node_id = latest.get("node_id")
                event_reason = latest.get("reason_code")
                event_strategy = latest.get("strategy")
                if (
                    isinstance(node_id, str)
                    and node_id in tree.nodes
                    and isinstance(event_strategy, str)
                    and event_strategy in {"A", "B", "C"}
                    and isinstance(event_reason, str)
                    and primary_reason_code(event_reason) in MECHANISM_REASON_CODES
                ):
                    focus_node_id = node_id
                    reason = event_reason
                    strategy = event_strategy
                else:
                    reason = str(event_reason or "theorem_structure")
        else:
            focus_node_id = (
                localize_failure(tree, tree.root_id, threshold=active_policy.threshold)
                or tree.root_id
            )
            focus_node = tree.nodes[focus_node_id]
            assessment = assess_node(
                tree, focus_node_id, threshold=active_policy.threshold
            )
            reason = classify_failure_reason(assessment)
            if primary_reason_code(reason) in MECHANISM_REASON_CODES:
                strategies = strategy_set(reason, focus_node, active_policy)
                if strategies:
                    strategy = strategies[0]

        node_ids = assign_node_ids(tree)
        if focus_node_id is None or strategy is None or reason is None:
            attempt_log["diagnosis"] = {
                "status": "no_executable_strategy",
                "reason_code": reason or "theorem_structure",
                "arm_spec_id": arm_spec_id,
                # §8.3 opportunity flag: no repair strategy was executable
                "opportunity": False,
            }
            if spec.diagnosis_mode == "forced_c":
                attempt_log["diagnostic_terminal"] = True
            return []
        try:
            diagnosis = resolve_arm_diagnosis(
                arm_spec_id,
                tree=tree,
                node_ids=node_ids,
                policy=active_policy,
                seed=seed + attempt_no,
                focus_node_id=focus_node_id,
                reason_code=reason,
                strategy=strategy,
                c2_diagnosis=(reason, strategy),
            )
        except (KeyError, ValueError) as exc:
            attempt_log["diagnosis"] = {
                "status": "diagnosis_unavailable",
                "reason_code": reason,
                "error": str(exc),
                "opportunity": False,
            }
            return []
        attempt_log["diagnosis"] = diagnosis.to_dict()
        # §8.3 opportunity flag: a legally executable repair strategy existed.
        attempt_log["diagnosis"]["opportunity"] = (
            diagnosis.status != "strategy_not_executable"
            and diagnosis.block is not None
        )
        if diagnosis.status == "strategy_not_executable":
            attempt_log["diagnostic_terminal"] = True
            return []
        if diagnosis.block is None:
            return []
        return [diagnosis.block]

    return hook


def _kernel_ok(attempt: Mapping[str, Any]) -> bool:
    lean = attempt.get("lean")
    return bool(isinstance(lean, Mapping) and lean.get("ok"))


def _statement_ok(attempt: Mapping[str, Any]) -> bool:
    return attempt.get("statement_equivalent") is True


def _semantic_ok(attempt: Mapping[str, Any]) -> bool:
    semantic = attempt.get("semantic_critic")
    if semantic is None:
        return True
    return bool(semantic.get("semantic_equivalent"))


# §8.3 generation_state for the paths that never reached a candidate record.
_FAILURE_GENERATION_STATE = {
    "truncation": "truncated",
    "empty_response": "empty_response",
    "provider_error": "provider_error",
    "transport_unknown": "provider_error",
    "lean_environment_error": "completed",
}


def _provider_str(provider: Any, attr_name: str) -> str | None:
    value = getattr(provider, attr_name, None)
    if callable(value):
        try:
            value = value()
        except Exception:
            return None
    return value if isinstance(value, str) and value else None


def _usage_of(provider: Any) -> tuple[int, int]:
    usage = getattr(provider, "usage_totals", None)
    if not isinstance(usage, Mapping):
        usage = getattr(provider, "last_usage", None)
    if not isinstance(usage, Mapping):
        return 0, 0
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    return int(prompt), int(completion)


class _Settlement:
    """Remember the one reservation so every exit path releases it once.

    The provider is shared across units in production.  ``settle`` therefore
    returns the usage accumulated since the settlement was created rather than
    the provider's absolute cumulative counter, so each unit's ledger reflects
    only its own LLM calls.
    """

    def __init__(
        self,
        store: ResultStore,
        *,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        prompt_reserved: int,
        completion_reserved: int,
        experiment_id: str,
        provider: Any,
    ) -> None:
        self.store = store
        self.run_id = run_id
        self.task_id = task_id
        self.arm_spec_id = arm_spec_id
        self.repeat = repeat
        self.prompt_reserved = prompt_reserved
        self.completion_reserved = completion_reserved
        self.experiment_id = experiment_id
        self.provider = provider
        # Snapshot the provider's cumulative counters at unit entry; ``settle``
        # subtracts this baseline so concurrent units sharing the provider do
        # not cross-contaminate each other's ledger rows.
        self._usage_before = _usage_of(provider)
        self.done = False

    def settle(self, prompt_reserved: int | None = None,
               completion_reserved: int | None = None) -> dict[str, Any] | None:
        if self.done:
            return None
        self.done = True
        actual_prompt, actual_completion = _usage_of(self.provider)
        actual_prompt = max(0, actual_prompt - self._usage_before[0])
        actual_completion = max(0, actual_completion - self._usage_before[1])
        return self.store.settle_unit_budget(
            self.run_id,
            self.task_id,
            self.arm_spec_id,
            self.repeat,
            prompt_reserved=(
                self.prompt_reserved if prompt_reserved is None else prompt_reserved
            ),
            completion_reserved=(
                self.completion_reserved
                if completion_reserved is None
                else completion_reserved
            ),
            actual_prompt=actual_prompt,
            actual_completion=actual_completion,
            experiment_id=self.experiment_id,
        )

    def release(self) -> dict[str, Any] | None:
        """Release a reservation without claiming any usage happened."""

        if self.done:
            return None
        self.done = True
        return self.store.settle_unit_budget(
            self.run_id,
            self.task_id,
            self.arm_spec_id,
            self.repeat,
            prompt_reserved=self.prompt_reserved,
            completion_reserved=self.completion_reserved,
            actual_prompt=0,
            actual_completion=0,
            experiment_id=self.experiment_id,
        )

    def failed_call_usage(
        self, attempts: Sequence[Mapping[str, Any]]
    ) -> dict[str, int] | None:
        """Tokens billed by a call that raised before producing an attempt row.

        Reads the provider's cumulative counter (via :func:`_usage_of`),
        subtracts the snapshot taken when this unit started, then subtracts the
        usage already attributed to completed attempts.  A network failure that
        never reached ``_record_usage`` yields all-zero (or negative → clamped)
        remainders, which the caller treats as "no usage to attribute".
        """

        cumulative = getattr(self.provider, "usage_totals", None)
        if not isinstance(cumulative, Mapping):
            # Providers without a cumulative view (older fakes) cannot be
            # decomposed this way; skip the attribution rather than guess.
            return None
        unit_prompt = max(0, int(cumulative.get("prompt_tokens", 0)) - self._usage_before[0])
        unit_completion = max(
            0, int(cumulative.get("completion_tokens", 0)) - self._usage_before[1]
        )
        for entry in attempts:
            usage = entry.get("usage")
            if isinstance(usage, Mapping):
                unit_prompt = max(
                    0, unit_prompt - int(usage.get("prompt_tokens", 0) or 0)
                )
                unit_completion = max(
                    0, unit_completion - int(usage.get("completion_tokens", 0) or 0)
                )
        if unit_prompt == 0 and unit_completion == 0:
            return None
        return {"prompt_tokens": unit_prompt, "completion_tokens": unit_completion}


def execute_unit(
    store: ResultStore,
    *,
    run_id: str,
    task_id: str,
    arm_spec_id: str,
    repeat: int,
    problem: Mapping[str, Any],
    provider: CandidateProvider,
    verifier: Verifier,
    worker_id: str,
    policy: RollbackPolicy | None = None,
    max_attempts: int = 3,
    prompt_reserve: int = DEFAULT_PROMPT_RESERVE,
    max_tokens: int = DEFAULT_COMPLETION_TOKENS,
    seed: int = 0,
    semantic_critic: SemanticReviewer | None = None,
    statement_ast_extractor: Callable[[str], Any] | None = None,
    experiment_id: str = EXPERIMENT_ID,
) -> UnitExecution:
    """Claim, reserve, execute, settle and finalize one unit."""

    spec = get_arm_spec(arm_spec_id)
    policy = policy or RollbackPolicy()
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    unit_reservation = max_attempts * (prompt_reserve + max_tokens)
    if unit_reservation > UNIT_TOKEN_CAP:
        raise ValueError(
            f"unit reservation {unit_reservation} exceeds the frozen cap {UNIT_TOKEN_CAP}"
        )

    claimed = store.claim_unit(
        run_id,
        worker_id=worker_id,
        task_id=task_id,
        arm_spec_id=arm_spec_id,
        repeat=repeat,
    )
    if claimed is None:
        return UnitExecution(status="not_queued", claimed=False)

    try:
        store.reserve_unit_budget(
            run_id,
            task_id,
            arm_spec_id,
            repeat,
            prompt_tokens=max_attempts * prompt_reserve,
            completion_tokens=max_attempts * max_tokens,
            experiment_id=experiment_id,
            detail={"unit_reservation": unit_reservation},
        )
    except (BatchBudgetStop, UnitBudgetError) as exc:
        store.transition_unit(
            run_id,
            task_id,
            arm_spec_id,
            repeat,
            expected="reserved",
            target="queued",
            experiment_id=experiment_id,
            detail={"reason": "budget_stopped", "message": str(exc)},
        )
        store.record_event(
            run_id,
            "batch_budget_stopped",
            task_id=task_id,
            experiment_id=experiment_id,
            arm_spec_id=arm_spec_id,
            repeat=repeat,
            detail={"kind": type(exc).__name__, "message": str(exc)},
        )
        return UnitExecution(
            status="budget_stopped",
            claimed=True,
            error={"kind": "budget_stopped", "message": str(exc)},
        )

    settlement = _Settlement(
        store,
        run_id=run_id,
        task_id=task_id,
        arm_spec_id=arm_spec_id,
        repeat=repeat,
        prompt_reserved=max_attempts * prompt_reserve,
        completion_reserved=max_attempts * max_tokens,
        experiment_id=experiment_id,
        provider=provider,
    )

    store.transition_unit(
        run_id, task_id, arm_spec_id, repeat,
        expected="reserved", target="request_prepared",
        experiment_id=experiment_id,
    )
    store.transition_unit(
        run_id, task_id, arm_spec_id, repeat,
        expected="request_prepared", target="request_sent",
        experiment_id=experiment_id,
    )

    attempts: list[dict[str, Any]] = []
    hook = build_diagnostic_hook(arm_spec_id, policy=policy, seed=seed)

    try:
        generation_problem = dict(problem)
        if getattr(provider, "name", None) == "local_prover":
            generation_problem.update(seed=seed, max_tokens=max_tokens)
        result = run_autoformalization(
            generation_problem,
            provider,
            verifier,
            max_attempts=max_attempts,
            enable_critic=True,
            enable_rollback=spec.allows_rollback,
            enable_symbol_prevalidation=False,
            policy=policy,
            semantic_critic=semantic_critic,
            attempt_sink=attempts,
            diagnostic_hook=hook,
            statement_ast_extractor=statement_ast_extractor,
        )
    except SimulatedCrash:
        # Deliberately leave the unit at ``request_sent`` so restart recovery
        # must route it to ``needs_reconciliation``.
        raise
    except LLMTruncationError as exc:
        settlement.settle()
        return _finalize_failure(
            store,
            run_id=run_id,
            task_id=task_id,
            arm_spec_id=arm_spec_id,
            repeat=repeat,
            experiment_id=experiment_id,
            prompt_reserve=prompt_reserve,
            max_tokens=max_tokens,
            max_attempts=max_attempts,
            failure_kind="truncation",
            message=str(exc),
            attempts=attempts,
            extra={"finish_reason": "length"},
            settlement=settlement,
        )
    except LLMProviderError as exc:
        message = str(exc)
        if "empty content" in message.lower():
            settlement.settle()
            return _finalize_failure(
                store,
                run_id=run_id,
                task_id=task_id,
                arm_spec_id=arm_spec_id,
                repeat=repeat,
                experiment_id=experiment_id,
                prompt_reserve=prompt_reserve,
                max_tokens=max_tokens,
                max_attempts=max_attempts,
                failure_kind="empty_response",
                message=message,
                attempts=attempts,
                settlement=settlement,
            )
        return _mark_unknown(
            store,
            settlement,
            run_id=run_id,
            task_id=task_id,
            arm_spec_id=arm_spec_id,
            repeat=repeat,
            experiment_id=experiment_id,
            prompt_reserve=prompt_reserve,
            max_tokens=max_tokens,
            max_attempts=max_attempts,
            failure_kind="provider_error",
            message=message,
            attempts=attempts,
        )
    except LeanEnvironmentError as exc:
        settlement.settle()
        return _finalize_failure(
            store,
            run_id=run_id,
            task_id=task_id,
            arm_spec_id=arm_spec_id,
            repeat=repeat,
            experiment_id=experiment_id,
            prompt_reserve=prompt_reserve,
            max_tokens=max_tokens,
            max_attempts=max_attempts,
            failure_kind="lean_environment_error",
            message=str(exc),
            attempts=attempts,
            settlement=settlement,
        )
    except Exception as exc:  # noqa: BLE001 - unknown post-send state is unsafe
        return _mark_unknown(
            store,
            settlement,
            run_id=run_id,
            task_id=task_id,
            arm_spec_id=arm_spec_id,
            repeat=repeat,
            experiment_id=experiment_id,
            prompt_reserve=prompt_reserve,
            max_tokens=max_tokens,
            max_attempts=max_attempts,
            failure_kind="transport_unknown",
            message=f"{type(exc).__name__}: {exc}",
            attempts=attempts,
        )

    settlement.settle()
    status = str(result.get("status", "exhausted"))
    attempts = list(result.get("attempt_log", attempts))
    first_pass = bool(
        attempts
        and _kernel_ok(attempts[0])
        and _statement_ok(attempts[0])
        and _semantic_ok(attempts[0])
    )
    pass_at_3 = any(_kernel_ok(attempt) for attempt in attempts)
    terminal_success = status == "verified"

    # §8.3 evidence: one validated unit_attempts row per attempt plus the
    # unit-level opportunity/activation counters.
    ingest_unit_attempts(
        store,
        run_id=run_id,
        task_id=task_id,
        arm_spec_id=arm_spec_id,
        repeat=repeat,
        attempts=attempts,
        prompt_reserve=prompt_reserve,
        max_tokens=max_tokens,
        max_attempts=max_attempts,
        experiment_id=experiment_id,
    )

    store.transition_unit(
        run_id, task_id, arm_spec_id, repeat,
        expected="request_sent", target="response_recorded",
        experiment_id=experiment_id,
    )
    if terminal_success:
        store.transition_unit(
            run_id, task_id, arm_spec_id, repeat,
            expected="response_recorded", target="verified",
            experiment_id=experiment_id,
        )

    final_record = {
        "status": status,
        "attempts": attempts,
        "rollback_trace": result.get("rollback_trace", []),
        "final_tree": result.get("final_tree"),
    }
    store.finalize_unit(
        run_id,
        task_id,
        arm_spec_id,
        repeat,
        first_pass_success=first_pass,
        pass_at_3=pass_at_3,
        terminal_success=terminal_success,
        final_record=final_record,
        experiment_id=experiment_id,
    )
    return UnitExecution(
        status=status,
        claimed=True,
        first_pass_success=first_pass,
        pass_at_3=pass_at_3,
        terminal_success=terminal_success,
        final_record=final_record,
    )


def _finalize_failure(
    store: ResultStore,
    *,
    run_id: str,
    task_id: str,
    arm_spec_id: str,
    repeat: int,
    experiment_id: str,
    failure_kind: str,
    message: str,
    attempts: Sequence[Mapping[str, Any]],
    prompt_reserve: int = DEFAULT_PROMPT_RESERVE,
    max_tokens: int = DEFAULT_COMPLETION_TOKENS,
    max_attempts: int = 3,
    extra: Mapping[str, Any] | None = None,
    settlement: "_Settlement | None" = None,
) -> UnitExecution:
    store.transition_unit(
        run_id, task_id, arm_spec_id, repeat,
        expected="request_sent", target="response_recorded",
        experiment_id=experiment_id,
    )
    error = {
        "kind": failure_kind,
        "message": message,
        **dict(extra or {}),
    }
    failed_usage = settlement.failed_call_usage(attempts) if settlement is not None else None
    provider = settlement.provider if settlement is not None else None
    finish_reason = (extra or {}).get("finish_reason") or (
        _provider_str(provider, "last_finish_reason") if provider is not None else None
    )
    prompt_sha256 = (
        _provider_str(provider, "last_prompt_sha256") if provider is not None else None
    )
    ingest_failure: dict[str, Any] = {
        "kind": failure_kind,
        "message": message,
        "generation_state": _FAILURE_GENERATION_STATE.get(
            failure_kind, "not_attempted"
        ),
        "finish_reason": finish_reason,
    }
    if prompt_sha256 is not None:
        ingest_failure["prompt_sha256"] = prompt_sha256
    if failed_usage is not None:
        ingest_failure["usage"] = failed_usage
    ingest_unit_attempts(
        store,
        run_id=run_id,
        task_id=task_id,
        arm_spec_id=arm_spec_id,
        repeat=repeat,
        attempts=attempts,
        prompt_reserve=prompt_reserve,
        max_tokens=max_tokens,
        max_attempts=max_attempts,
        experiment_id=experiment_id,
        failure=ingest_failure,
    )
    store.finalize_unit(
        run_id,
        task_id,
        arm_spec_id,
        repeat,
        first_pass_success=False,
        pass_at_3=False,
        terminal_success=False,
        final_record={
            "status": "failed",
            "failure_kind": failure_kind,
            "attempts": list(attempts),
        },
        error=error,
        experiment_id=experiment_id,
    )
    store.record_event(
        run_id,
        f"failure_{failure_kind}",
        task_id=task_id,
        experiment_id=experiment_id,
        arm_spec_id=arm_spec_id,
        repeat=repeat,
        detail=error,
    )
    return UnitExecution(
        status="failed",
        claimed=True,
        final_record={"status": "failed", "failure_kind": failure_kind},
        error=error,
    )


def _mark_unknown(
    store: ResultStore,
    settlement: _Settlement,
    *,
    run_id: str,
    task_id: str,
    arm_spec_id: str,
    repeat: int,
    experiment_id: str,
    failure_kind: str,
    message: str,
    attempts: Sequence[Mapping[str, Any]],
    prompt_reserve: int = DEFAULT_PROMPT_RESERVE,
    max_tokens: int = DEFAULT_COMPLETION_TOKENS,
    max_attempts: int = 3,
) -> UnitExecution:
    provider = settlement.provider
    del settlement  # the reservation intentionally survives until reconciliation
    store.transition_unit(
        run_id, task_id, arm_spec_id, repeat,
        expected="request_sent", target="sent_but_response_unknown",
        experiment_id=experiment_id,
        detail={"reason": failure_kind},
    )
    store.transition_unit(
        run_id, task_id, arm_spec_id, repeat,
        expected="sent_but_response_unknown", target="needs_reconciliation",
        experiment_id=experiment_id,
        detail={"reason": "manual_reconciliation_required"},
    )
    error = {"kind": failure_kind, "message": message}
    unknown_failure: dict[str, Any] = {
        "kind": failure_kind,
        "message": message,
        "generation_state": _FAILURE_GENERATION_STATE.get(
            failure_kind, "provider_error"
        ),
    }
    prompt_sha256 = _provider_str(provider, "last_prompt_sha256")
    if prompt_sha256 is not None:
        unknown_failure["prompt_sha256"] = prompt_sha256
    finish_reason = _provider_str(provider, "last_finish_reason")
    if finish_reason is not None:
        unknown_failure["finish_reason"] = finish_reason
    ingest_unit_attempts(
        store,
        run_id=run_id,
        task_id=task_id,
        arm_spec_id=arm_spec_id,
        repeat=repeat,
        attempts=attempts,
        prompt_reserve=prompt_reserve,
        max_tokens=max_tokens,
        max_attempts=max_attempts,
        experiment_id=experiment_id,
        failure=unknown_failure,
    )
    store.record_event(
        run_id,
        f"failure_{failure_kind}",
        task_id=task_id,
        experiment_id=experiment_id,
        arm_spec_id=arm_spec_id,
        repeat=repeat,
        detail=error,
    )
    return UnitExecution(
        status="needs_reconciliation",
        claimed=True,
        error=error,
    )
