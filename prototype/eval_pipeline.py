"""Batch evaluation for the auditable miniF2F autoformalization pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from mathlang.autoformalize import (
    Candidate,
    CandidateProvider,
    SemanticReviewer,
    Verifier,
    run_autoformalization,
)
from mathlang.arm_contract import get_arm_spec
from mathlang.arm_diagnosis import resolve_arm_diagnosis
from mathlang.critic_rollback import (
    RollbackPolicy,
    assess_node,
    classify_failure_reason,
    localize_failure,
    strategy_set,
)
from mathlang.diagnosis_policy import MECHANISM_REASON_CODES, primary_reason_code
from mathlang.intent_ir import IntentTree
from mathlang.lean_verify import LeanVerifier
from mathlang.llm_provider import LLMProvider, LLMProviderError, LLMTruncationError
from mathlang.mathlib_symbols import MathlibSymbolIndex, find_mathlib_directory
from mathlang.minif2f import load_problems
from mathlang.node_ids import assign_node_ids
from mathlang.result_store import LEGACY_EXPERIMENT_ID, ResultStore
from mathlang.self_consistency import SelfConsistencyError, SelfConsistencyProvider
from mathlang.semantic_critic import (
    SemanticCriticError,
    create_semantic_critic,
    warn_if_semantic_model_matches_generator,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "datasets" / "minif2f_smoke.jsonl"
DEFAULT_OUTPUT = ROOT / "results.db"
DEFAULT_WORK_DIR = ROOT / "results" / "mathlang_lean"

EVALUATION_MODES = (
    "baseline",
    "retry_only",
    "symbols_only",
    "critic_gate_only",
    "full",
    "semantic_critic",
)
MODE_ALIASES = {"rollback": "full"}
ARM_COMPONENTS = {
    "baseline": {"critic": False, "symbols": False, "rollback": False, "semantic_critic": False},
    "retry_only": {"critic": False, "symbols": False, "rollback": False, "semantic_critic": False},
    "symbols_only": {"critic": False, "symbols": True, "rollback": False, "semantic_critic": False},
    "critic_gate_only": {"critic": True, "symbols": True, "rollback": False, "semantic_critic": False},
    "full": {"critic": True, "symbols": True, "rollback": True, "semantic_critic": False},
    "semantic_critic": {"critic": True, "symbols": True, "rollback": True, "semantic_critic": True},
}


def _canonical_arm(mode: str) -> str:
    arm = MODE_ALIASES.get(mode, mode)
    if arm not in EVALUATION_MODES:
        raise ValueError(f"mode must be one of: {', '.join((*EVALUATION_MODES, 'rollback'))}")
    return arm


def _validate_seed(seed: int) -> int:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed < 2**32
    ):
        raise ValueError("seed must be an integer satisfying 0 <= seed < 2**32")
    return seed


def _total_tokens(provider: CandidateProvider) -> int:
    value = getattr(provider, "total_tokens", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _usage_reported(provider: CandidateProvider) -> bool:
    value = getattr(provider, "last_usage_reported", None)
    if isinstance(value, bool):
        return value
    return _total_tokens(provider) > 0


def _network_retries(provider: CandidateProvider) -> int:
    value = getattr(provider, "network_retries", 0)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def _max_tokens(provider: CandidateProvider) -> int | None:
    value = getattr(provider, "max_tokens", None)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return None


def _git_commit() -> str | None:
    """Return the evaluated source revision, or null outside a Git checkout."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return None
    commit = result.stdout.strip()
    return commit if re.fullmatch(r"[0-9a-fA-F]{40}", commit) else None


def _lean_elapsed_ms(record: dict[str, Any]) -> int:
    lean_results: list[dict[str, Any]] = []
    if isinstance(record.get("lean"), dict):
        lean_results.append(record["lean"])
    attempt_log = record.get("attempt_log", [])
    if isinstance(attempt_log, list):
        for attempt in attempt_log:
            if not isinstance(attempt, dict):
                continue
            if isinstance(attempt.get("lean"), dict):
                lean_results.append(attempt["lean"])
            symbols = attempt.get("mathlib_symbols")
            confirmation = symbols.get("confirmation") if isinstance(symbols, dict) else None
            if isinstance(confirmation, dict):
                lean_results.append(confirmation)
    duration_sec = sum(
        result["duration_sec"]
        for result in lean_results
        if isinstance(result.get("duration_sec"), (int, float))
        and not isinstance(result["duration_sec"], bool)
        and result["duration_sec"] >= 0
    )
    return int(round(duration_sec * 1000))


def _rollback_audit(
    record: dict[str, Any], *, baseline: bool = False
) -> tuple[dict[str, int], list[str]]:
    counts = {} if baseline else {"A": 0, "B": 0, "C": 0}
    focus_node_ids: list[str] = []
    trace = record.get("rollback_trace", [])
    events = trace if isinstance(trace, list) else []
    if not events:
        attempt_log = record.get("attempt_log", [])
        if isinstance(attempt_log, list):
            events = [
                event
                for attempt in attempt_log
                if isinstance(attempt, dict) and isinstance(attempt.get("rollback"), list)
                for event in attempt["rollback"]
            ]
    for event in events:
        if not isinstance(event, dict):
            continue
        strategy = event.get("strategy")
        if strategy in counts:
            counts[strategy] += 1
        for key in ("node_id", "focus_after"):
            node_id = event.get(key)
            if isinstance(node_id, str) and node_id and node_id not in focus_node_ids:
                focus_node_ids.append(node_id)
    return counts, focus_node_ids


def _critic_audit(
    record: dict[str, Any], *, enabled: bool
) -> tuple[float | None, list[str]]:
    if not enabled:
        return None, []
    attempt_log = record.get("attempt_log", [])
    if not isinstance(attempt_log, list):
        return None, []
    reviewed = [
        attempt
        for attempt in attempt_log
        if isinstance(attempt, dict) and isinstance(attempt.get("critic"), dict)
    ]
    if not reviewed:
        return None, []
    candidate = reviewed[-1].get("candidate", {})
    confidence = candidate.get("confidence") if isinstance(candidate, dict) else None
    raw_confidence = (
        float(confidence)
        if isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
        else None
    )
    failed_checks: list[str] = []
    for attempt in reviewed:
        checks = attempt["critic"].get("checks", {})
        if not isinstance(checks, dict):
            continue
        for name, passed in checks.items():
            if passed is False and name not in failed_checks:
                failed_checks.append(name)
    return raw_confidence, failed_checks


class _AttemptTrackingProvider:
    """Count generation calls, token deltas, and missing token usage."""

    def __init__(
        self,
        delegate: CandidateProvider,
        *,
        before_attempt: Any = None,
    ) -> None:
        self.delegate = delegate
        self.before_attempt = before_attempt
        self.attempts = 0
        self.usage_complete = True
        self.tokens_per_attempt: list[int] = []

    @property
    def name(self) -> str:
        return self.delegate.name

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        self.attempts += 1
        if self.before_attempt is not None:
            self.before_attempt(self.attempts)
        tokens_before = _total_tokens(self.delegate)
        try:
            return self.delegate.generate(problem, diagnostics)
        finally:
            self.tokens_per_attempt.append(
                max(0, _total_tokens(self.delegate) - tokens_before)
            )
            if not _usage_reported(self.delegate):
                self.usage_complete = False


class _StoreProvider:
    """Ledger each candidate-generation call before invoking the provider."""

    def __init__(
        self,
        delegate: CandidateProvider,
        *,
        store: ResultStore,
        run_id: str,
        task_id: str,
        arm_spec_id: str,
        repeat: int,
        attempt_offset: int,
        checkpoint_request_ids: Sequence[str] = (),
    ) -> None:
        self.delegate = delegate
        self.store = store
        self.run_id = run_id
        self.task_id = task_id
        self.arm_spec_id = arm_spec_id
        self.repeat = repeat
        self.attempt_offset = attempt_offset
        self.attempt_no = attempt_offset + 1
        self.request_seq = 0
        self.last_request_id: str | None = None
        self.checkpoint_request_ids = set(checkpoint_request_ids)
        self.reused_request_ids: set[str] = set()
        self._last_call_reused = False
        self._last_call_usage_reported = False

    @property
    def name(self) -> str:
        return self.delegate.name

    @property
    def total_tokens(self) -> int:
        return int(getattr(self.delegate, "total_tokens", 0))

    @property
    def last_usage_reported(self) -> bool:
        if self._last_call_reused:
            return self._last_call_usage_reported
        return bool(getattr(self.delegate, "last_usage_reported", False))

    def before_attempt(self, generation_attempt: int) -> None:
        self.attempt_no = self.attempt_offset + generation_attempt
        self.request_seq = 0
        self.store.start_attempt(
            self.run_id,
            self.task_id,
            self.arm_spec_id,
            self.repeat,
            self.attempt_no,
            experiment_id=LEGACY_EXPERIMENT_ID,
        )

    def _reuse_reconciled_response(self, request: dict[str, Any]) -> tuple[bool, Any]:
        """Consume an explicitly reconciled response instead of billing again."""

        if not self.checkpoint_request_ids:
            return False, None
        for persisted in self.store.list_requests(
            self.run_id,
            self.task_id,
            self.arm_spec_id,
            self.repeat,
            experiment_id=LEGACY_EXPERIMENT_ID,
        ):
            request_id = persisted["request_id"]
            if (
                request_id not in self.checkpoint_request_ids
                or request_id in self.reused_request_ids
                or persisted["status"] != "response_received"
            ):
                continue
            prior = persisted["request"]
            if not isinstance(prior, dict) or prior.get("kind") != request["kind"]:
                continue
            if request["kind"] in {
                "candidate_generation",
                "candidate_generation_sample",
            }:
                if (
                    prior.get("problem") != request["problem"]
                    or prior.get("diagnostics") != request["diagnostics"]
                    or prior.get("sample_index") != request.get("sample_index")
                ):
                    continue
                response = persisted["response"]
                if not isinstance(response, dict) or not isinstance(
                    response.get("source"), str
                ):
                    raise RuntimeError("reconciled candidate response is malformed")
                notes = response.get("notes", [])
                if not isinstance(notes, list) or not all(
                    isinstance(note, str) for note in notes
                ):
                    notes = []
                value = Candidate(
                    response["source"],
                    None,
                    self.name,
                    notes=[
                        *notes,
                        f"Reconciled response reused from request {request_id}; no new API call",
                    ],
                )
            elif request["kind"] == "semantic_review":
                if (
                    prior.get("informal_statement") != request["informal_statement"]
                    or prior.get("lean_code") != request["lean_code"]
                ):
                    continue
                response = persisted["response"]
                if not isinstance(response, dict):
                    raise RuntimeError("reconciled semantic response is malformed")
                value = response
            else:
                continue
            self.reused_request_ids.add(request_id)
            self.last_request_id = request_id
            self._last_call_reused = True
            usage = persisted["usage"]
            self._last_call_usage_reported = (
                isinstance(usage, dict)
                and isinstance(usage.get("total_tokens"), int)
                and not isinstance(usage.get("total_tokens"), bool)
            )
            return True, value
        return False, None

    def _send_request(
        self,
        request: dict[str, Any],
        invoke: Any,
        serialize_response: Any,
        *,
        include_usage: bool = True,
    ) -> Any:
        reused, response = self._reuse_reconciled_response(request)
        if reused:
            return response
        self._last_call_reused = False
        self._last_call_usage_reported = False
        self.request_seq += 1
        request_id = self.store.prepare_request(
            self.run_id,
            self.task_id,
            self.arm_spec_id,
            self.repeat,
            self.attempt_no,
            request_seq=self.request_seq,
            request=request,
            experiment_id=LEGACY_EXPERIMENT_ID,
        )
        self.last_request_id = request_id
        if not self.store.can_send(request_id):
            raise RuntimeError("persisted request is not safe to send")
        tokens_before = _total_tokens(self.delegate)
        self.store.mark_request_sent(request_id)
        try:
            response = invoke()
        except Exception as exc:
            self.store.record_request_error(
                request_id, {"type": type(exc).__name__, "message": str(exc)}
            )
            raise
        self.store.record_response(
            request_id,
            response=serialize_response(response),
            usage=(
                {"total_tokens": max(0, _total_tokens(self.delegate) - tokens_before)}
                if include_usage
                else None
            ),
        )
        return response

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        return self._send_request(
            {"kind": "candidate_generation", "problem": problem, "diagnostics": list(diagnostics)},
            lambda: self.delegate.generate(problem, diagnostics),
            lambda candidate: {"source": candidate.source, "notes": candidate.notes},
        )

    def generate_sample(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
        *,
        sample_index: int = 0,
    ) -> Candidate:
        """Preserve the delegate's per-sample seed and temperature hook."""

        generate_sample = getattr(self.delegate, "generate_sample", None)
        if callable(generate_sample):
            invoke = lambda: generate_sample(
                problem,
                diagnostics,
                sample_index=sample_index,
            )
            hook = "provider_generate_sample"
        else:
            invoke = lambda: self.delegate.generate(problem, diagnostics)
            hook = "provider_generate_fallback"
        return self._send_request(
            {
                "kind": "candidate_generation_sample",
                "problem": problem,
                "diagnostics": list(diagnostics),
                "sample_index": sample_index,
                "sampling_hook": hook,
            },
            invoke,
            lambda candidate: {"source": candidate.source, "notes": candidate.notes},
        )


class _StoreSemanticCritic:
    """Ledger semantic-review calls with the same crash semantics as generation."""

    def __init__(self, reviewer: SemanticReviewer, provider: _StoreProvider) -> None:
        self.reviewer = reviewer
        self.provider = provider

    @property
    def model(self) -> str | None:
        model = getattr(self.reviewer, "model", None)
        return model if isinstance(model, str) else None

    def evaluate_semantics(self, informal_statement: str, lean_code: str) -> dict[str, Any]:
        return self.provider._send_request(
            {
                "kind": "semantic_review",
                "informal_statement": informal_statement,
                "lean_code": lean_code,
            },
            lambda: self.reviewer.evaluate_semantics(informal_statement, lean_code),
            dict,
            include_usage=False,
        )


def _run_baseline(
    problem: dict[str, Any],
    provider: CandidateProvider,
    verifier: Verifier,
) -> dict[str, Any]:
    candidate = provider.generate(problem)
    lean_result = verifier.verify(candidate.source, stem=str(problem["name"]))
    return {
        "name": problem["name"],
        "status": "verified" if lean_result.ok else "failed",
        "attempts": 1,
        "candidate_source": candidate.source,
        "critic": None,
        "mathlib_symbols": {"status": "disabled", "reason": "baseline mode"},
        "lean": lean_result.to_dict(),
        "rollback": [],
        "error": None,
    }


def _derive_diagnosis_seed(task_name: str, attempt: int, base_seed: int) -> int:
    """Deterministic per-(task, attempt) seed for C2R sampling."""

    payload = f"{task_name}|{attempt}|{base_seed}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") % (2**32)


def _real_diagnosis(
    tree: IntentTree,
    attempt_log: dict[str, Any],
    policy: RollbackPolicy,
) -> tuple[str, str, str] | None:
    """Return ``(focus_node_id, reason_code, strategy)`` for a failed attempt.

    The rollback event already records the real prediction; when rollback is
    disabled we classify the failing node directly from the tree.  Only the nine
    mechanism reasons can carry a structured block.
    """

    events = attempt_log.get("rollback") if isinstance(attempt_log, dict) else None
    if isinstance(events, list) and events:
        latest = events[-1]
        if isinstance(latest, dict):
            node_id = latest.get("node_id")
            strategy = latest.get("strategy")
            reason = latest.get("reason_code")
            if (
                isinstance(node_id, str)
                and node_id in tree.nodes
                and isinstance(strategy, str)
                and strategy in {"A", "B", "C"}
                and isinstance(reason, str)
            ):
                canonical = primary_reason_code(reason)
                if canonical in MECHANISM_REASON_CODES:
                    return node_id, canonical, strategy
        return None

    focus = (
        localize_failure(tree, tree.root_id, threshold=policy.threshold)
        or tree.root_id
    )
    assessment = assess_node(tree, focus, threshold=policy.threshold)
    if not assessment.failed:
        return None
    reason = classify_failure_reason(assessment)
    canonical = primary_reason_code(reason)
    if canonical not in MECHANISM_REASON_CODES:
        return None
    strategies = strategy_set(reason, tree.nodes[focus], policy)
    if not strategies:
        return None
    return focus, canonical, strategies[0]


def _make_diagnosis_hook(
    arm_spec_id: str,
    policy: RollbackPolicy,
    base_seed: int,
    sink: list[dict[str, Any]],
    tokenizer: Any | None = None,
):
    """Build the retry hook that injects one R5 arm's structured block."""

    def hook(
        tree: IntentTree,
        problem: dict[str, Any],
        attempt: int,
        attempt_log: dict[str, Any],
    ) -> list[str]:
        real = _real_diagnosis(tree, attempt_log, policy)
        if real is None:
            return []
        focus, reason_code, strategy = real
        node_ids = assign_node_ids(tree)
        seed = _derive_diagnosis_seed(str(problem.get("name", "")), attempt, base_seed)
        diagnosis = resolve_arm_diagnosis(
            arm_spec_id,
            tree=tree,
            node_ids=node_ids,
            policy=policy,
            seed=seed,
            focus_node_id=focus,
            reason_code=reason_code,
            strategy=strategy,
            c2_diagnosis=(reason_code, strategy),
        )
        sample = diagnosis.c2r_sample
        block = diagnosis.block
        block_tokens = (
            int(tokenizer.count(block))
            if tokenizer is not None and block is not None
            else None
        )
        sink.append(
            {
                "attempt": attempt,
                "focus_node_id": focus,
                "reason_code": reason_code,
                "strategy": strategy,
                "diagnosis": diagnosis.to_dict(),
                "block": block,
                "diagnostic_block_tokens": block_tokens,
                "seed": seed,
                "node_pool_size": None if sample is None else sample.node_pool_size,
                "joint_pair_pool_size": (
                    None if sample is None else sample.joint_pair_pool_size
                ),
            }
        )
        if diagnosis.status == "strategy_not_executable":
            # C2C cannot emit a legal block when C is disabled: the unit ends as
            # a terminal failure instead of silently degrading to a raw retry.
            attempt_log["strategy_not_executable"] = True
            attempt_log["diagnostic_terminal"] = True
            return []
        if block is None:
            return []
        return [f"structured_diagnosis: {block}"]

    return hook


def _attach_attempt_diagnostics(
    record: dict[str, Any], sink: list[dict[str, Any]]
) -> None:
    """Attach each consumed diagnosis to the attempt that received it.

    Sink entries are produced after attempt ``N`` and consumed by attempt
    ``N + 1``; the P1 pairing key (task, repeat, attempt_no) therefore belongs
    on the receiving attempt, which is list index ``N`` (0-based).
    """

    attempt_log = record.get("attempt_log")
    if not isinstance(attempt_log, list):
        return
    for entry in sink:
        if not isinstance(entry, dict):
            continue
        produced_at = entry.get("attempt")
        if not isinstance(produced_at, int) or produced_at < 1:
            continue
        target = attempt_log[produced_at] if produced_at < len(attempt_log) else None
        if target is None:
            continue  # diagnosis was never consumed by a later attempt
        diagnosis = entry.get("diagnosis") or {}
        block = entry.get("block")
        target["diagnosis_arm_spec_id"] = diagnosis.get("arm_spec_id")
        target["diagnosis_seed"] = entry.get("seed")
        target["candidate_source"] = diagnosis.get("candidate_source")
        target["random_collision"] = diagnosis.get("random_collision")
        sample = diagnosis.get("c2r_sample") or {}
        if sample:
            target["node_pool"] = sample.get("node_pool")
            target["node_pool_size"] = sample.get("node_pool_size")
            target["joint_pair_pool"] = sample.get("joint_pair_pool")
            target["joint_pair_pool_size"] = sample.get("joint_pair_pool_size")
            target["c2r_seed"] = sample.get("seed")
        if diagnosis.get("status") == "strategy_not_executable":
            target["strategy_not_executable"] = True
        if block is not None:
            target["diagnostic_block"] = {
                "reason": diagnosis.get("reason_code"),
                "node": diagnosis.get("label_node_id"),
                "strategy": diagnosis.get("strategy"),
                "text": block,
            }
            target["diagnostic_block_tokens"] = entry.get("diagnostic_block_tokens")


def _progress_detail(value: Any, *, limit: int = 300) -> str:
    """Collapse diagnostic data into one bounded, log-friendly line."""

    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        text = "; ".join(
            detail
            for item in value
            if (detail := _progress_detail(item, limit=limit))
        )
    elif isinstance(value, str):
        text = value
    else:
        text = str(value)
    text = " ".join(text.split())
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def _attempt_failure_reasons(attempt: dict[str, Any]) -> list[str]:
    """Extract concise causes for a failed generation/verification attempt."""

    reasons: list[str] = []
    critic = attempt.get("critic")
    if isinstance(critic, dict) and critic.get("passed") is False:
        checks = critic.get("checks", {})
        failed_checks = (
            [name for name, passed in checks.items() if passed is False]
            if isinstance(checks, dict)
            else []
        )
        detail = _progress_detail(critic.get("diagnostics")) or ", ".join(failed_checks)
        reasons.append(f"Critic 门禁未通过: {detail or 'candidate failed the Critic gate'}")

    symbols = attempt.get("mathlib_symbols")
    if isinstance(symbols, dict) and (
        symbols.get("ok") is False or symbols.get("status") in {"fail", "error"}
    ):
        detail = _progress_detail(symbols.get("error")) or _progress_detail(
            symbols.get("diagnostics")
        )
        if not detail:
            unknown = symbols.get("unknown", [])
            detail = f"unknown symbols: {_progress_detail(unknown)}"
        reasons.append(f"Mathlib 符号预检未通过: {detail or 'symbol prevalidation failed'}")

    lean = attempt.get("lean")
    if isinstance(lean, dict) and lean.get("ok") is False:
        detail = (
            _progress_detail(lean.get("rejected_reason"))
            or _progress_detail(lean.get("stderr"))
            or _progress_detail(lean.get("stdout"))
        )
        reasons.append(f"Lean 报错: {detail or 'Lean rejected the candidate'}")

    semantic = attempt.get("semantic_critic")
    if isinstance(semantic, dict) and semantic.get("semantic_equivalent") is False:
        detail = _progress_detail(semantic.get("differences"))
        reasons.append(
            f"语义门禁未通过: {detail or 'informal-to-formal mapping was rejected'}"
        )
    return reasons


def _print_task_progress(record: dict[str, Any]) -> None:
    """Print the final task status plus any retry/rollback triggers."""

    attempt_log = record.get("attempt_log", [])
    if not isinstance(attempt_log, list):
        attempt_log = []
    attempts = record.get("attempts", len(attempt_log))
    if not isinstance(attempts, int) or isinstance(attempts, bool):
        attempts = len(attempt_log)

    network_retries = record.get("network_retries", 0)
    if isinstance(network_retries, int) and network_retries > 0:
        print(
            f"[!] 网络超时，已重试 {network_retries} 次"
            "（不计入模型尝试次数）",
            flush=True,
        )

    for index, attempt in enumerate(attempt_log, start=1):
        if not isinstance(attempt, dict):
            continue
        reasons = _attempt_failure_reasons(attempt)
        if reasons:
            retry_suffix = "，触发重试" if index < attempts else ""
            print(
                f"[!] 第 {index}/{attempts} 次尝试失败{retry_suffix}: "
                + "; ".join(reasons),
                flush=True,
            )
        rollback_events = attempt.get("rollback", [])
        if not isinstance(rollback_events, list):
            continue
        for event in rollback_events:
            if not isinstance(event, dict):
                continue
            strategy = event.get("strategy", "unknown")
            reason = _progress_detail(event.get("reason")) or _progress_detail(
                event.get("reason_code")
            )
            print(
                f"[!] 触发策略 {strategy}: {reason or 'rollback selected'}",
                flush=True,
            )

    error = _progress_detail(record.get("error"))
    if error:
        print(f"[!] 任务异常: {error}", flush=True)
    elapsed_ms_lean = record.get("elapsed_ms_lean", 0)
    if not isinstance(elapsed_ms_lean, (int, float)) or isinstance(
        elapsed_ms_lean, bool
    ):
        elapsed_ms_lean = 0
    print(
        f"--> 状态: {record.get('status', 'unknown')} | "
        f"尝试次数: {attempts} | Lean耗时: {elapsed_ms_lean / 1000:.1f}s",
        flush=True,
    )


def _finish_persisted_task(
    store: ResultStore,
    run_id: str,
    record: dict[str, Any],
    *,
    arm_spec_id: str,
    repeat: int,
    started_attempts: int,
    attempt_offset: int,
) -> None:
    prior_elapsed_ms = store.task_elapsed_ms(
        run_id,
        str(record["name"]),
        arm_spec_id,
        repeat,
        experiment_id=LEGACY_EXPERIMENT_ID,
    )
    attempt_log = record.get("attempt_log", [])
    if not isinstance(attempt_log, list):
        attempt_log = []
    for index, attempt in enumerate(attempt_log, start=attempt_offset + 1):
        if not isinstance(attempt, dict):
            continue
        lean = attempt.get("lean")
        semantic = attempt.get("semantic_critic")
        accepted = (
            isinstance(lean, dict)
            and lean.get("ok") is True
            and not (
                isinstance(semantic, dict)
                and semantic.get("semantic_equivalent") is False
            )
        )
        store.finish_attempt(
            run_id,
            str(record["name"]),
            arm_spec_id,
            repeat,
            index,
            status="verified" if accepted else "failed",
            candidate=attempt.get("candidate"),
            critic=attempt.get("critic"),
            lean=lean,
            diagnostics=_attempt_failure_reasons(attempt),
            error=attempt.get("error"),
            experiment_id=LEGACY_EXPERIMENT_ID,
        )
    for index in range(attempt_offset + len(attempt_log) + 1, attempt_offset + started_attempts + 1):
        store.finish_attempt(
            run_id,
            str(record["name"]),
            arm_spec_id,
            repeat,
            index,
            status="error",
            error={"message": record.get("error") or "attempt ended without a record"},
            experiment_id=LEGACY_EXPERIMENT_ID,
        )
    verified = record.get("status") == "verified"
    attempts_total = attempt_offset + int(record.get("attempts", 0) or 0)
    record["attempts_total"] = attempts_total
    record["tokens_total"] = store.task_token_total(
        run_id,
        str(record["name"]),
        arm_spec_id,
        repeat,
        experiment_id=LEGACY_EXPERIMENT_ID,
    )
    persisted_requests = store.list_requests(
        run_id,
        str(record["name"]),
        arm_spec_id,
        repeat,
        experiment_id=LEGACY_EXPERIMENT_ID,
    )
    record["token_usage_complete"] = bool(record.get("token_usage_complete")) and all(
        isinstance(request["usage"], dict)
        and isinstance(request["usage"].get("total_tokens"), int)
        and not isinstance(request["usage"].get("total_tokens"), bool)
        for request in persisted_requests
        if request["request"]["kind"].startswith("candidate_generation")
        and request["status"] in {"request_sent", "request_unknown", "response_received"}
    )
    record["elapsed_ms_total_cumulative"] = prior_elapsed_ms + int(
        record.get("elapsed_ms_total", 0) or 0
    )
    store.finish_task(
        run_id,
        str(record["name"]),
        arm_spec_id,
        repeat,
        status="completed" if verified else "failed",
        first_pass_success=verified and attempts_total == 1,
        terminal_success=verified,
        final_record=record,
        error=record.get("error"),
        experiment_id=LEGACY_EXPERIMENT_ID,
    )


def run_evaluation(
    problems: list[dict[str, Any]],
    *,
    mode: str,
    provider: CandidateProvider,
    verifier: Verifier,
    max_attempts: int = 3,
    policy: RollbackPolicy | None = None,
    semantic_critic: SemanticReviewer | None = None,
    seed: int = 42,
    confidence_samples: int = 1,
    store: ResultStore | None = None,
    run_id: str | None = None,
    repeat: int = 0,
    skip_existing: bool = False,
    recover_interrupted: bool = False,
    dataset_sha256: str | None = None,
    arm_spec_id: str | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Run one legacy evaluation mode, optionally persisted through ResultStore.

    ``arm_spec_id`` (optional) selects one of the five MECH-V1.5-R5 arms whose
    structured diagnostic block is injected on every retry via
    :func:`mathlang.arm_diagnosis.resolve_arm_diagnosis`.  The legacy ``mode``
    still controls generation, Critic, symbol and rollback components.
    ``tokenizer`` (optional) is the frozen block tokenizer; when supplied every
    consumed block records ``diagnostic_block_tokens`` for the P1 width gate.
    """

    arm = _canonical_arm(mode)
    seed = _validate_seed(seed)
    if arm_spec_id is not None:
        get_arm_spec(arm_spec_id)  # validate against the frozen five-arm contract
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if (
        isinstance(confidence_samples, bool)
        or not isinstance(confidence_samples, int)
        or confidence_samples < 1
    ):
        raise ValueError("confidence_samples must be an integer >= 1")
    components = ARM_COMPONENTS[arm]
    if confidence_samples > 1 and not components["critic"]:
        raise ValueError("confidence_samples > 1 requires a Critic-enabled arm")
    if components["semantic_critic"] and semantic_critic is None:
        raise ValueError("semantic_critic arm requires a semantic critic")
    if arm == "baseline" and semantic_critic is not None:
        raise ValueError("baseline arm does not accept a semantic critic")
    policy = policy or RollbackPolicy()

    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
        raise ValueError("repeat must be an integer >= 0")
    if store is not None and not run_id:
        raise ValueError("run_id is required when store is provided")
    records: list[dict[str, Any]] = []
    work: list[tuple[dict[str, Any], int, list[str]]] = [
        (problem, 0, []) for problem in problems
    ]
    if store is not None:
        assert run_id is not None
        store.recover(run_id, fail_on_running=not recover_interrupted)
        store.register_tasks(
            run_id,
            [
                {
                    "task_id": str(problem["name"]),
                    "arm_spec_id": arm,
                    "repeat": repeat,
                    "payload": problem,
                }
                for problem in problems
            ],
            experiment_id=LEGACY_EXPERIMENT_ID,
            skip_existing=skip_existing,
        )
        requested_task_ids = {str(problem["name"]) for problem in problems}
        records.extend(
            task["final_record"]
            for task in store.list_tasks(run_id)
            if task["task_id"] in requested_task_ids
            and task["arm_spec_id"] == arm
            and task["repeat"] == repeat
            and task["status"] in {"completed", "failed"}
            and isinstance(task["final_record"], dict)
        )
        work = []
        while (claimed := store.claim_task(run_id, worker_id=f"eval-{uuid.uuid4().hex}")) is not None:
            claimed_requests = store.list_requests(
                run_id,
                claimed["task_id"],
                arm,
                repeat,
                experiment_id=LEGACY_EXPERIMENT_ID,
            )
            interrupted_attempts = {
                attempt["attempt"]
                for attempt in store.list_attempts(
                    run_id,
                    claimed["task_id"],
                    arm,
                    repeat,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                )
                if attempt["status"] == "error"
                and isinstance(attempt["error"], dict)
                and attempt["error"].get("code") == "interrupted_attempt"
            }
            checkpoint_attempts = interrupted_attempts | {
                request["attempt"]
                for request in claimed_requests
                if request["status"] == "response_received"
            }
            checkpoint_attempt = (
                max(checkpoint_attempts) if checkpoint_attempts else None
            )
            checkpoint_request_ids = [
                request["request_id"]
                for request in claimed_requests
                if request["status"] == "response_received"
                and request["attempt"] == checkpoint_attempt
            ]
            work.append(
                (
                    claimed["payload"],
                    len(store.list_attempts(
                        run_id,
                        claimed["task_id"],
                        arm,
                        repeat,
                        experiment_id=LEGACY_EXPERIMENT_ID,
                    )),
                    checkpoint_request_ids,
                )
            )
    total_tokens = sum(
        record.get("tokens_total", record.get("tokens", 0)) for record in records
        if isinstance(record.get("tokens_total", record.get("tokens", 0)), int)
    )
    git_commit = _git_commit()
    model_version = getattr(provider, "model", None)
    if not isinstance(model_version, str) or not model_version:
        model_version = "unknown"
    symbol_index: MathlibSymbolIndex | None = None
    if components["symbols"]:
        project_dir = getattr(verifier, "project_dir", None)
        mathlib_dir = find_mathlib_directory(project_dir) if project_dir is not None else None
        if mathlib_dir is not None:
            symbol_index = MathlibSymbolIndex(mathlib_dir)
    total_problems = len(work)
    for problem_index, (problem, attempt_offset, checkpoint_request_ids) in enumerate(
        work, start=1
    ):
        print(
            f"\n[Progress {problem_index}/{total_problems}] "
            f"正在处理: {problem['name']} ...",
            flush=True,
        )
        started_at = time.perf_counter()
        tokens_before = _total_tokens(provider)
        network_retries_before = _network_retries(provider)
        persistent_provider: _StoreProvider | None = None
        generation_provider: CandidateProvider = provider
        active_semantic_critic = semantic_critic
        if store is not None:
            assert run_id is not None
            persistent_provider = _StoreProvider(
                provider,
                store=store,
                run_id=run_id,
                task_id=str(problem["name"]),
                arm_spec_id=arm,
                repeat=repeat,
                attempt_offset=attempt_offset,
                checkpoint_request_ids=checkpoint_request_ids,
            )
            generation_provider = persistent_provider
            if active_semantic_critic is not None:
                active_semantic_critic = _StoreSemanticCritic(
                    active_semantic_critic, persistent_provider
                )
        if components["critic"] and confidence_samples > 1:
            generation_provider = SelfConsistencyProvider(
                generation_provider, samples=confidence_samples
            )
        tracking_provider = _AttemptTrackingProvider(
            generation_provider,
            before_attempt=(
                persistent_provider.before_attempt if persistent_provider else None
            ),
        )
        attempt_evidence: list[dict[str, Any]] = []
        diagnosis_sink: list[dict[str, Any]] = []
        diagnosis_hook = (
            _make_diagnosis_hook(arm_spec_id, policy, seed, diagnosis_sink, tokenizer)
            if arm_spec_id is not None
            else None
        )
        try:
            if mode == "baseline":
                record = _run_baseline(problem, tracking_provider, verifier)
            else:
                record = run_autoformalization(
                    problem,
                    provider=tracking_provider,
                    verifier=verifier,
                    max_attempts=max_attempts,
                    symbol_index=symbol_index,
                    enable_critic=components["critic"],
                    enable_rollback=components["rollback"],
                    enable_symbol_prevalidation=components["symbols"],
                    policy=policy,
                    semantic_critic=active_semantic_critic,
                    attempt_sink=attempt_evidence,
                    diagnostic_hook=diagnosis_hook,
                )
                record.setdefault("error", None)
        except SelfConsistencyError as exc:
            record = {
                "name": problem["name"],
                "arm": arm,
                "status": (
                    "truncated_error"
                    if isinstance(exc.cause, LLMTruncationError)
                    else "error"
                ),
                "attempts": tracking_provider.attempts,
                "candidate_source": "",
                "critic": None,
                "lean": None,
                "rollback": [],
                "error": f"{type(exc.cause).__name__}: {exc.cause}",
                "attempt_log": [
                    *attempt_evidence,
                    {
                        "candidate": None,
                        "critic": None,
                        "mathlib_symbols": None,
                        "lean": None,
                        "rollback": [],
                        "semantic_critic": None,
                        "confidence_calibration": exc.evidence,
                        "error": {
                            "code": "self_consistency_error",
                            "message": f"{type(exc.cause).__name__}: {exc.cause}",
                        },
                    },
                ],
            }
        except Exception as exc:  # keep batch execution auditable
            record = {
                "name": problem["name"],
                "arm": arm,
                "status": (
                    "truncated_error"
                    if isinstance(exc, LLMTruncationError)
                    else "error"
                ),
                "attempts": tracking_provider.attempts,
                "candidate_source": "",
                "critic": None,
                "lean": None,
                "rollback": [],
                "attempt_log": attempt_evidence,
                "error": f"{type(exc).__name__}: {exc}",
            }
        record["arm"] = arm
        if arm_spec_id is not None:
            record["arm_spec_id"] = arm_spec_id
            record["structured_diagnoses"] = diagnosis_sink
            _attach_attempt_diagnostics(record, diagnosis_sink)
        record["tokens"] = max(0, _total_tokens(provider) - tokens_before)
        record["token_usage_reported"] = _usage_reported(provider)
        record["token_usage_complete"] = (
            tracking_provider.attempts > 0 and tracking_provider.usage_complete
        )
        record["network_retries"] = max(
            0, _network_retries(provider) - network_retries_before
        )
        strategy_counts, focus_node_ids = _rollback_audit(
            record, baseline=arm == "baseline"
        )
        critic_confidence_raw, critic_checks_failed = _critic_audit(
            record, enabled=components["critic"]
        )
        record.update(
            {
                "seed": seed,
                "elapsed_ms_total": int(round((time.perf_counter() - started_at) * 1000)),
                "elapsed_ms_lean": _lean_elapsed_ms(record),
                "tokens_per_attempt": list(tracking_provider.tokens_per_attempt),
                "strategy_counts": strategy_counts,
                "focus_node_ids": focus_node_ids,
                "critic_confidence_raw": critic_confidence_raw,
                "critic_checks_failed": critic_checks_failed,
                "model_version": model_version,
                "git_commit": git_commit or "unknown",
            }
        )
        if store is not None:
            assert run_id is not None
            _finish_persisted_task(
                store,
                run_id,
                record,
                arm_spec_id=arm,
                repeat=repeat,
                started_attempts=tracking_provider.attempts,
                attempt_offset=attempt_offset,
            )
        _print_task_progress(record)
        records.append(record)
        total_tokens += record.get("tokens_total", record["tokens"])

    if store is not None:
        problem_order = {
            str(problem["name"]): index for index, problem in enumerate(problems)
        }
        records.sort(key=lambda record: problem_order.get(str(record["name"]), len(problems)))

    passed = sum(1 for record in records if record["status"] == "verified")
    total = len(records)
    summary: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "policy": asdict(policy),
        "model": getattr(provider, "model", None),
        "max_tokens": _max_tokens(provider),
        "dataset_sha256": dataset_sha256,
        "max_attempts": max_attempts,
        "elapsed_ms_total": sum(
            record.get("elapsed_ms_total_cumulative", record["elapsed_ms_total"])
            for record in records
        ),
        "compile_pass_rate": f"{passed / total * 100:.1f}%" if total else "0.0%",
        "avg_attempts": round(
            sum(record.get("attempts_total", record["attempts"]) for record in records)
            / total,
            3,
        )
        if total
        else 0.0,
        "total_tokens": total_tokens,
        "truncated_errors": sum(
            record["status"] == "truncated_error" for record in records
        ),
        "token_usage_complete": all(
            record["token_usage_complete"] for record in records
        ),
    }
    if arm_spec_id is not None:
        summary["arm_spec_id"] = arm_spec_id
        if tokenizer is not None:
            summary["tokenizer_id"] = getattr(tokenizer, "tokenizer_id", None)
            summary["tokenizer_sha256"] = getattr(tokenizer, "tokenizer_sha256", None)
    if components["critic"] and confidence_samples > 1:
        calibration_summary: dict[str, Any] = {
            "method": "theorem_statement_self_consistency",
            "samples": confidence_samples,
        }
        sampling_temperature = getattr(provider, "self_consistency_temperature", None)
        if isinstance(sampling_temperature, (int, float)) and not isinstance(
            sampling_temperature, bool
        ):
            calibration_summary["temperature"] = sampling_temperature
        seed_strategy = getattr(provider, "self_consistency_seed_strategy", None)
        if isinstance(seed_strategy, str) and seed_strategy:
            calibration_summary["seed_strategy"] = seed_strategy
        summary["confidence_calibration"] = calibration_summary
    if semantic_critic is not None:
        semantic_model = getattr(semantic_critic, "model", None)
        summary["semantic_critic"] = {
            "enabled": True,
            "model": semantic_model if isinstance(semantic_model, str) else None,
        }
    if store is not None:
        assert run_id is not None
        store.save_summary(run_id, arm, summary)
    return {"summary": summary, "records": records}


def _find_recovered_tasks(
    task_results: dict[str, Any], comparison_mode: str = "rollback"
) -> list[str]:
    """Find tasks that baseline did not verify but the full pipeline verified."""

    baseline_records = task_results.get("baseline")
    full_records = task_results.get(comparison_mode)
    if not isinstance(baseline_records, list) or not isinstance(full_records, list):
        return []
    baseline_statuses = {
        record["name"]: record.get("status")
        for record in baseline_records
    }
    return [
        record["name"]
        for record in full_records
        if record.get("status") == "verified"
        and baseline_statuses.get(record["name"]) != "verified"
    ]


def _dataset_sha256(dataset_path: Path) -> str:
    digest = hashlib.sha256()
    with dataset_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _endpoint_identity(explicit_base_url: str | None) -> str:
    """Hash the resolved endpoint without persisting credentials or raw URLs."""

    base_url = (
        explicit_base_url
        or os.environ.get("MATHLANG_LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).rstrip("/")
    return hashlib.sha256(base_url.encode("utf-8")).hexdigest()


def write_results(
    output_path: str | Path,
    *,
    mode: str,
    evaluation: dict[str, Any],
    dataset_path: str | Path,
    allow_overwrite: bool = True,
) -> None:
    """Merge one mode into a shared results.json without discarding the other mode."""

    _canonical_arm(mode)
    output = Path(output_path)
    if output.exists() and not allow_overwrite:
        raise FileExistsError(f"output already exists: {output}")
    if output.exists():
        try:
            document = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read existing results file: {output}") from exc
        if not isinstance(document, dict):
            raise ValueError("existing results file must contain a JSON object")
    else:
        document = {}

    dataset = Path(dataset_path).expanduser().resolve()
    dataset_sha256 = _dataset_sha256(dataset)
    arm_summary = dict(evaluation["summary"])
    arm_summary["dataset_sha256"] = dataset_sha256
    evaluation["summary"] = arm_summary
    existing_dataset = document.get("dataset")
    if existing_dataset is not None and Path(existing_dataset).resolve() != dataset:
        raise ValueError(
            "cannot merge results from a different dataset; "
            "use a separate --output file"
        )
    existing_dataset_sha256 = document.get("dataset_sha256")
    if (
        existing_dataset_sha256 is not None
        and existing_dataset_sha256 != dataset_sha256
    ):
        raise ValueError(
            "cannot merge results from a different dataset hash; "
            "use a separate --output file"
        )

    new_task_names = sorted(record["name"] for record in evaluation["records"])
    task_results = document.get("task_results", {})
    if not isinstance(task_results, dict):
        raise ValueError("existing task_results must be a JSON object")
    for previous_mode, previous_records in task_results.items():
        if not isinstance(previous_records, list):
            raise ValueError(f"existing task_results.{previous_mode} must be a list")
        previous_task_names = sorted(record["name"] for record in previous_records)
        if previous_task_names != new_task_names:
            raise ValueError(
                "cannot merge results from a different task set; "
                "use a separate --output file"
            )

    document.setdefault("task_results", {})
    document["total_tasks"] = len(evaluation["records"])
    document[mode] = dict(evaluation["summary"])
    document["task_results"][mode] = evaluation["records"]
    if "baseline" in document["task_results"]:
        for full_mode in ("rollback", "full"):
            if full_mode in document["task_results"]:
                document[full_mode]["recovered_tasks"] = _find_recovered_tasks(
                    document["task_results"], full_mode
                )
    document["dataset"] = str(dataset_path)
    document["dataset_sha256"] = dataset_sha256
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    if allow_overwrite:
        output.write_text(serialized, encoding="utf-8")
    else:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(serialized)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Evaluate a legacy controlled mode with crash-safe SQLite persistence."
    )
    parser.add_argument(
        "--mode", choices=(*EVALUATION_MODES, "rollback"), required=True
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="SQLite result ledger path (default: results.db)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="skip terminal tasks in --run-id; incomplete tasks fail closed",
    )
    parser.add_argument("--run-id", default=None, help="reuse an existing run identifier")
    parser.add_argument(
        "--recover-interrupted", action="store_true",
        help=(
            "explicitly reclaim running tasks after confirming all previous workers "
            "are stopped; uncertain requests still require reconciliation"
        ),
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="fail instead of merging if the output file already exists",
    )
    parser.add_argument(
        "--project-dir",
        default=os.environ.get("MATHLANG_LEAN_PROJECT", "mathlib-project"),
        help="Lake project directory containing mathlib",
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--timeout", type=float, default=600.0, help="Lean timeout in seconds")
    parser.add_argument("--llm-timeout", type=float, default=300.0, help="LLM timeout in seconds")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="global RNG and OpenAI-compatible deterministic-sampling seed (default: 42)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="LLM completion token limit (default: 16384)",
    )
    parser.add_argument(
        "--rollback-threshold",
        "--threshold",
        type=float,
        default=RollbackPolicy.threshold,
        help=(
            "legacy rollback confidence threshold retained for policy audit records; "
            "the Critic gate uses structural checks (0 to 1)"
        ),
    )
    parser.add_argument(
        "--confidence-samples",
        type=int,
        default=None,
        help=(
            "candidates sampled per generation for self-consistency calibration; "
            "default: 3 for critic_gate_only, 1 otherwise"
        ),
    )
    parser.add_argument(
        "--arm-spec-id",
        default=None,
        help=(
            "optional MECH-V1.5-R5 arm whose structured diagnostic block is "
            "injected on retries (C1_RAW_ERROR, C2_DIAG_ROUTED, "
            "C2C_DIAG_FORCED_C, C2V_DIAG_PLACEBO, C2R_DIAG_SAME_ITEM_RANDOM)"
        ),
    )
    parser.add_argument(
        "--tokenizer-manifest",
        type=Path,
        default=None,
        help=(
            "frozen canonical tokenizer manifest used to record "
            "diagnostic_block_tokens; defaults to the M2 freeze package when "
            "--arm-spec-id is set"
        ),
    )
    parser.add_argument(
        "--allow-parent-rollback",
        action=argparse.BooleanOptionalAction,
        default=RollbackPolicy.allow_parent_rollback,
        help="enable rollback strategy A",
    )
    parser.add_argument(
        "--allow-decomposition",
        action=argparse.BooleanOptionalAction,
        default=RollbackPolicy.allow_decomposition,
        help="enable rollback strategy B",
    )
    parser.add_argument(
        "--allow-reelaboration",
        action=argparse.BooleanOptionalAction,
        default=RollbackPolicy.allow_reelaboration,
        help="enable rollback strategy C",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=RollbackPolicy.max_steps,
        help="maximum steps in one rollback call",
    )
    parser.add_argument(
        "--max-reelaboration-attempts",
        type=int,
        default=RollbackPolicy.max_reelaboration_attempts,
        help="per-node re-elaboration budget",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument(
        "--semantic-critic",
        action="store_true",
        help="enable the independent semantic review stage for a non-baseline arm",
    )
    parser.add_argument(
        "--semantic-model",
        default=None,
        help="semantic critic model; defaults to the normal LLM model configuration",
    )
    parser.add_argument(
        "--semantic-base-url",
        default=None,
        help="OpenAI-compatible API base URL for the independent semantic critic",
    )
    parser.add_argument(
        "--toolchain-bin",
        default=None,
        help="optional Lean/Lake bin directory to prepend to PATH",
    )
    parser.add_argument(
        "--lake-command",
        default=None,
        help="optional absolute lake executable path",
    )
    args = parser.parse_args(argv)

    try:
        args.seed = _validate_seed(args.seed)
        confidence_samples = args.confidence_samples
        if confidence_samples is None:
            confidence_samples = 3 if _canonical_arm(args.mode) == "critic_gate_only" else 1
        if args.arm_spec_id is not None:
            get_arm_spec(args.arm_spec_id)
        block_tokenizer = None
        if args.arm_spec_id is not None:
            from mathlang.tokenizer_gate import (
                DEFAULT_MANIFEST,
                load_frozen_tokenizer,
            )

            block_tokenizer = load_frozen_tokenizer(
                args.tokenizer_manifest or DEFAULT_MANIFEST
            )
        random.seed(args.seed)
        np.random.seed(args.seed)
        if args.no_overwrite and args.output.exists():
            raise FileExistsError(f"output already exists: {args.output}")
        policy = RollbackPolicy(
            threshold=args.rollback_threshold,
            allow_parent_rollback=args.allow_parent_rollback,
            allow_decomposition=args.allow_decomposition,
            allow_reelaboration=args.allow_reelaboration,
            max_steps=args.max_steps,
            max_reelaboration_attempts=args.max_reelaboration_attempts,
        )
        if args.toolchain_bin:
            toolchain_bin = Path(args.toolchain_bin).expanduser().resolve()
            if not toolchain_bin.is_dir():
                raise ValueError(f"toolchain bin directory not found: {toolchain_bin}")
            os.environ["PATH"] = str(toolchain_bin) + os.pathsep + os.environ.get("PATH", "")
        verifier = LeanVerifier(
            project_dir=args.project_dir,
            work_dir=args.work_dir,
            timeout_sec=args.timeout,
            lake_command=[args.lake_command] if args.lake_command else None,
        )
        environment = verifier.check_environment()
        if not environment["ok"]:
            print(
                json.dumps(
                    {"status": "environment_error", "environment": environment},
                    ensure_ascii=False,
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 3
        problems = load_problems(args.dataset)
        provider = LLMProvider(
            model=args.model,
            base_url=args.base_url,
            timeout=args.llm_timeout,
            max_tokens=args.max_tokens,
            seed=args.seed,
            network_retry_limit=0,
        )
        semantic_enabled = args.semantic_critic or args.mode == "semantic_critic"
        if (args.semantic_model is not None or args.semantic_base_url is not None) and not semantic_enabled:
            raise ValueError(
                "--semantic-model and --semantic-base-url require --semantic-critic "
                "or --mode semantic_critic"
            )
        if semantic_enabled and args.mode == "baseline":
            raise ValueError("baseline arm does not support the semantic critic stage")
        semantic_critic = None
        if semantic_enabled:
            semantic_critic = create_semantic_critic(
                model=args.semantic_model,
                base_url=args.semantic_base_url,
                timeout=args.llm_timeout,
                max_tokens=args.max_tokens,
                seed=args.seed,
                network_retry_limit=0,
            )
            warn_if_semantic_model_matches_generator(
                getattr(provider, "model", None),
                semantic_critic.model,
            )
        run_id = args.run_id or f"run-{uuid.uuid4().hex}"
        run_config = {
            "mode": args.mode,
            "max_attempts": args.max_attempts,
            "confidence_samples": confidence_samples,
            "policy": asdict(policy),
            "llm_timeout": args.llm_timeout,
            "verifier": {
                "project_dir": str(args.project_dir),
                "work_dir": str(args.work_dir),
                "timeout": args.timeout,
                "lake_command": args.lake_command,
                "toolchain_bin": str(args.toolchain_bin) if args.toolchain_bin else None,
            },
            "provider_base_url_sha256": _endpoint_identity(args.base_url),
            "semantic_critic": {
                "enabled": semantic_enabled,
                "model": semantic_critic.model if semantic_critic is not None else None,
                "base_url_sha256": (
                    _endpoint_identity(args.semantic_base_url)
                    if semantic_critic is not None
                    else None
                ),
            },
        }
        code_tag = _git_commit()
        dataset_sha256 = _dataset_sha256(args.dataset)
        if args.arm_spec_id:
            run_config["arm_spec_id"] = args.arm_spec_id
        if block_tokenizer is not None:
            run_config["tokenizer"] = {
                "tokenizer_id": block_tokenizer.tokenizer_id,
                "sha256": block_tokenizer.tokenizer_sha256,
            }
        with ResultStore(args.output) as store:
            if args.run_id is None:
                store.create_run(
                    run_id,
                    config=run_config,
                    dataset_sha256=dataset_sha256,
                    experiment_id=LEGACY_EXPERIMENT_ID,
                    model=getattr(provider, "model", None),
                    code_tag=code_tag,
                    temperature=getattr(provider, "temperature", None),
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                )
            else:
                try:
                    existing_run = store.get_run(run_id)
                except KeyError as exc:
                    raise ValueError(f"unknown run_id: {run_id}") from exc
                if existing_run["experiment_id"] != LEGACY_EXPERIMENT_ID:
                    raise ValueError("run_id belongs to a different experiment")
                if (
                    existing_run["config"] != run_config
                    or existing_run["dataset_sha256"] != dataset_sha256
                    or existing_run["seed"] != args.seed
                    or existing_run["model"] != getattr(provider, "model", None)
                    or existing_run["temperature"]
                    != getattr(provider, "temperature", None)
                    or existing_run["max_tokens"] != args.max_tokens
                    or existing_run["code_tag"] != code_tag
                ):
                    raise ValueError(
                        "run_id configuration, dataset, seed, model, temperature, "
                        "max_tokens, or code tag does not match this invocation"
                    )
            evaluation = run_evaluation(
                problems,
                mode=args.mode,
                provider=provider,
                verifier=verifier,
                max_attempts=args.max_attempts,
                policy=policy,
                semantic_critic=semantic_critic,
                seed=args.seed,
                confidence_samples=confidence_samples,
                store=store,
                run_id=run_id,
                skip_existing=args.skip_existing,
                recover_interrupted=args.recover_interrupted,
                dataset_sha256=_dataset_sha256(args.dataset),
                arm_spec_id=args.arm_spec_id,
                tokenizer=block_tokenizer,
            )
    except (OSError, ValueError, LLMProviderError, LLMTruncationError, SemanticCriticError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(evaluation["summary"], ensure_ascii=False, indent=2))
    print(f"wrote SQLite ledger {args.output} (run_id={run_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
