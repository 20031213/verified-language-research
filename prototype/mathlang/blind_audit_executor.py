"""Sealed, offline executor for the final blinded semantic audit (OI-M2-008).

This module is the execution layer on top of the frozen pure library
:mod:`mathlang.blind_audit`.  It never imports a network client and performs no
I/O except writing the single canonical evidence artifact requested by the
caller.  All auditor behaviour is injected as plain callables, so the same code
path runs with deterministic fakes here and with a sealed external endpoint
later without changing semantics.

Frozen rules enforced here (see ``blind_audit.py`` and the R5 spec section 6.3):

* a candidate is sent to the blind auditor only after a deterministic
  statement check has been performed and Lean has accepted the proof;
* the payload passed to an auditor is re-checked with ``assert_isolated``
  immediately before every single call;
* the same candidate is audited once across arms (``dedupe_audit_candidates``);
* at most three newly selected candidates per task go to the LLM, the rest are
  recorded for manual adjudication;
* two independent annotators label every candidate; Cohen's kappa below 0.7
  forces a revised-guideline re-annotation and **never** a direct merge;
  remaining disagreements go to a third-party adjudicator;
* every annotation carries ``guessed_arm_code`` alongside its verdict, and
  ``assess_blinding`` applies the 95% Wilson lower-bound >20% failure rule;
* per-arm false-reject / false-accept / uncertainty rates carry numerator,
  denominator and Wilson 95% intervals.

No existing public interface is modified; this is a new module only.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .arm_contract import BLINDED_ARM_CODES
from .blind_audit import (
    ALLOWED_AUDIT_KEYS,
    DEFAULT_MAX_LLM_AUDITS,
    BlindAuditError,
    assess_blinding,
    assert_isolated,
    build_audit_payload,
    candidate_key,
    dedupe_audit_candidates,
    per_arm_error_rates,
    plan_blind_audit,
    wilson_interval,
)


__all__ = [
    "KAPPA_THRESHOLD",
    "TRACE_COMPLETENESS_THRESHOLD",
    "BlindAuditExecutorError",
    "cohen_kappa",
    "execute_blind_audit",
]


KAPPA_THRESHOLD = 0.7
TRACE_COMPLETENESS_THRESHOLD = 0.95
_DECISIONS = frozenset({"accept", "reject", "uncertain"})
_GUIDELINE_VERSIONS = (1, 2)


class BlindAuditExecutorError(ValueError):
    """An injected auditor returned a malformed or incomplete decision."""


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _frozen_library_sha256() -> str:
    path = Path(__file__).with_name("blind_audit.py")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _proportion(count: int, total: int) -> dict[str, Any]:
    if total <= 0:
        return {"count": count, "n": total, "rate": None, "ci95": None}
    low, high = wilson_interval(count, total)
    return {
        "count": count,
        "n": total,
        "rate": count / total,
        "ci95": [low, high],
    }


def cohen_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float | None:
    """Categorical Cohen's kappa over ``accept``/``reject``/``uncertain``."""

    if len(labels_a) != len(labels_b):
        raise BlindAuditExecutorError("kappa requires equal-length label sequences")
    for label in list(labels_a) + list(labels_b):
        if label not in _DECISIONS:
            raise BlindAuditExecutorError(f"unknown annotation label: {label}")
    n = len(labels_a)
    if n == 0:
        return None
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    marginals_a = {label: labels_a.count(label) / n for label in _DECISIONS}
    marginals_b = {label: labels_b.count(label) / n for label in _DECISIONS}
    expected = sum(marginals_a[label] * marginals_b[label] for label in _DECISIONS)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return max(-1.0, min(1.0, (observed - expected) / (1.0 - expected)))


def _validate_decision_output(
    *, role: str, key: str, output: Any
) -> tuple[str, str, dict[str, Any]]:
    if not isinstance(output, Mapping):
        raise BlindAuditExecutorError(f"{role} for {key} must return a mapping")
    decision = output.get("decision")
    guess = output.get("guessed_arm_code")
    if decision not in _DECISIONS:
        raise BlindAuditExecutorError(
            f"{role} for {key} returned invalid decision: {decision!r}"
        )
    if guess not in BLINDED_ARM_CODES:
        raise BlindAuditExecutorError(
            f"{role} for {key} returned invalid guessed_arm_code: {guess!r}"
        )
    raw_value = output.get("raw")
    if raw_value is None:
        raw = dict(output)
    elif isinstance(raw_value, Mapping):
        raw = dict(raw_value)
    else:
        raise BlindAuditExecutorError(
            f"{role} for {key} returned a non-mapping raw field"
        )
    try:
        _json_dump(raw)
    except (TypeError, ValueError) as exc:
        raise BlindAuditExecutorError(
            f"{role} for {key} returned non-serializable raw output"
        ) from exc
    return str(decision), str(guess), raw


def _attempt_candidate_key(attempt: Mapping[str, Any]) -> str:
    statement = attempt.get("candidate_statement")
    if not isinstance(statement, str) or not statement.strip():
        candidate = attempt.get("candidate")
        statement = (
            str(candidate.get("source", ""))
            if isinstance(candidate, Mapping)
            else ""
        )
    check = attempt.get("statement")
    ast_sha: str | None = None
    if isinstance(check, Mapping):
        ast_sha = check.get("candidate_statement_ast_sha256")
    elif "candidate_statement_ast_sha256" in attempt:
        ast_sha = attempt.get("candidate_statement_ast_sha256")
    if ast_sha is not None and not isinstance(ast_sha, str):
        ast_sha = None
    return candidate_key(statement, candidate_statement_ast_sha256=ast_sha)


def _preflight_attempt(
    attempt: Mapping[str, Any],
) -> tuple[bool, str]:
    """Return whether deterministic check + Lean verification both happened."""

    check = attempt.get("statement")
    if not isinstance(check, Mapping) or "statement_equivalent" not in check:
        return False, "deterministic_statement_check_missing"
    if attempt.get("proof_kernel_accepted") is not True:
        return False, "lean_kernel_acceptance_missing"
    return True, ""


def _overall_metrics(
    decisions: Mapping[str, str], gold: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    correct = 0
    positives = 0
    positive_correct = 0
    negatives = 0
    negative_correct = 0
    for key, decision in decisions.items():
        if key not in gold:
            raise BlindAuditExecutorError(f"gold label missing for candidate: {key}")
        equivalent = gold[key].get("equivalent")
        if not isinstance(equivalent, bool):
            raise BlindAuditExecutorError(f"gold equivalent must be boolean for: {key}")
        if equivalent:
            positives += 1
        else:
            negatives += 1
        hit = (decision == "accept" and equivalent) or (
            decision == "reject" and not equivalent
        )
        if hit:
            correct += 1
            if equivalent:
                positive_correct += 1
            else:
                negative_correct += 1
    return {
        "accuracy": _proportion(correct, len(decisions)),
        "sensitivity": _proportion(positive_correct, positives),
        "specificity": _proportion(negative_correct, negatives),
    }


def _gate(name: str, basis: str, metric: Mapping[str, Any], threshold: float) -> dict[str, Any]:
    rate = metric.get("rate")
    return {
        "name": name,
        "basis": basis,
        "threshold": threshold,
        "count": metric.get("count"),
        "n": metric.get("n"),
        "observed": rate,
        "ci95": metric.get("ci95"),
        "pass": rate is not None and rate >= threshold,
    }


def execute_blind_audit(
    *,
    run_id: str,
    tasks: Sequence[Mapping[str, Any]],
    gold: Mapping[str, Mapping[str, Any]],
    truth: Mapping[str, str],
    annotator_a: Callable[..., Mapping[str, Any]],
    annotator_b: Callable[..., Mapping[str, Any]],
    adjudicator: Callable[..., Mapping[str, Any]],
    out_path: str | Path | None = None,
    max_llm: int = DEFAULT_MAX_LLM_AUDITS,
    kappa_threshold: float = KAPPA_THRESHOLD,
    chance: float = 0.20,
) -> dict[str, Any]:
    """Run one sealed offline audit batch and return its canonical report."""

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    if max_llm < 0:
        raise BlindAuditError("max_llm must be >= 0")
    if not 0.0 < kappa_threshold <= 1.0:
        raise ValueError("kappa_threshold must be in (0, 1]")

    plans: list[dict[str, Any]] = []
    context_by_key: dict[str, dict[str, Any]] = {}
    occurrences: dict[str, list[dict[str, Any]]] = {}
    blocked: list[dict[str, Any]] = []
    manual: list[dict[str, Any]] = []
    selected_candidates: list[Any] = []

    for task in tasks:
        if not isinstance(task, Mapping):
            raise BlindAuditExecutorError("every task must be a mapping")
        task_id = str(task.get("task_id", ""))
        informal = task.get("informal_statement")
        formal = task.get("formal_statement")
        attempts = task.get("attempts")
        if attempts is None:
            raise BlindAuditExecutorError(f"task {task_id} has no attempts")
        attempt_by_key: dict[str, Mapping[str, Any]] = {}
        for attempt in attempts:
            if not isinstance(attempt, Mapping):
                raise BlindAuditExecutorError(f"task {task_id} has a non-mapping attempt")
            attempt_by_key[_attempt_candidate_key(attempt)] = attempt

        plan = plan_blind_audit(task, max_llm=max_llm)
        plans.append(plan.to_dict())
        for entry in plan.manual_candidates:
            manual.append(
                {
                    "task_id": task_id,
                    "candidate_key": entry.candidate_key,
                    "attempt_no": entry.attempt_no,
                    "reason": "llm_cap_exceeded",
                }
            )
        task_llm_used = 0
        for candidate in plan.llm_candidates:
            key = candidate.candidate_key
            occurrence = {
                "task_id": task_id,
                "attempt_no": candidate.attempt_no,
                "blinded_arm_code": task.get("blinded_arm_code"),
            }
            occurrences.setdefault(key, []).append(occurrence)
            attempt = attempt_by_key.get(key)
            if attempt is None:
                blocked.append(
                    {
                        "task_id": task_id,
                        "candidate_key": key,
                        "attempt_no": candidate.attempt_no,
                        "reason": "missing_attempt_context",
                    }
                )
                continue
            ready, reason = _preflight_attempt(attempt)
            if not ready:
                blocked.append(
                    {
                        "task_id": task_id,
                        "candidate_key": key,
                        "attempt_no": candidate.attempt_no,
                        "reason": reason,
                    }
                )
                continue
            if not isinstance(informal, str) or not isinstance(formal, str):
                blocked.append(
                    {
                        "task_id": task_id,
                        "candidate_key": key,
                        "attempt_no": candidate.attempt_no,
                        "reason": "statement_context_missing",
                    }
                )
                continue
            if task_llm_used >= max_llm:
                manual.append(
                    {
                        "task_id": task_id,
                        "candidate_key": key,
                        "attempt_no": candidate.attempt_no,
                        "reason": "llm_cap_exceeded",
                    }
                )
                continue
            task_llm_used += 1
            context_by_key.setdefault(
                key,
                {
                    "task_id": task_id,
                    "attempt_no": candidate.attempt_no,
                    "blinded_arm_code": task.get("blinded_arm_code"),
                    "informal_statement": informal,
                    "formal_statement": formal,
                    "candidate_statement": candidate.candidate_statement,
                    "candidate_lean_source": candidate.candidate_lean_source,
                },
            )
            selected_candidates.append(candidate)

    unique_candidates = dedupe_audit_candidates(selected_candidates)
    audits: dict[str, dict[str, Any]] = {}
    for candidate in unique_candidates:
        key = candidate.candidate_key
        context = context_by_key[key]
        try:
            payload = build_audit_payload(
                informal_statement=context["informal_statement"],
                formal_statement=context["formal_statement"],
                candidate_statement=context["candidate_statement"],
                candidate_lean_source=context["candidate_lean_source"],
            )
            assert_isolated(payload.payload)
        except BlindAuditError as exc:
            blocked.append(
                {
                    "task_id": context["task_id"],
                    "candidate_key": key,
                    "attempt_no": context["attempt_no"],
                    "reason": f"payload_isolation_failure: {exc}",
                }
            )
            continue
        audits[key] = {
            "candidate_key": key,
            "payload": dict(payload.payload),
            "payload_sha256": payload.payload_sha256,
            "occurrences": occurrences.get(key, []),
            "allowed_keys": list(ALLOWED_AUDIT_KEYS),
        }

    round_records: list[dict[str, Any]] = []
    accepted_round: dict[str, Any] | None = None
    for guideline_version in (_GUIDELINE_VERSIONS if audits else ()):
        annotations: dict[str, dict[str, Any]] = {}
        for key, audit in audits.items():
            payload = audit["payload"]
            assert_isolated(payload)
            a_decision, a_guess, a_raw = _validate_decision_output(
                role="annotator_a",
                key=key,
                output=annotator_a(payload, guideline_version=guideline_version),
            )
            assert_isolated(payload)
            b_decision, b_guess, b_raw = _validate_decision_output(
                role="annotator_b",
                key=key,
                output=annotator_b(payload, guideline_version=guideline_version),
            )
            annotations[key] = {
                "a": {
                    "decision": a_decision,
                    "guessed_arm_code": a_guess,
                    "raw": a_raw,
                },
                "b": {
                    "decision": b_decision,
                    "guessed_arm_code": b_guess,
                    "raw": b_raw,
                },
            }
        kappa = cohen_kappa(
            [item["a"]["decision"] for item in annotations.values()],
            [item["b"]["decision"] for item in annotations.values()],
        )
        disagreements = sorted(
            key
            for key, item in annotations.items()
            if item["a"]["decision"] != item["b"]["decision"]
        )
        record = {
            "guideline_version": guideline_version,
            "annotations": annotations,
            "kappa": kappa,
            "agreements": len(annotations) - len(disagreements),
            "disagreements": disagreements,
        }
        round_records.append(record)
        if kappa is not None and kappa >= kappa_threshold:
            accepted_round = record
            break

    if accepted_round is not None:
        status = "completed"
    elif not audits:
        status = "no_auditable_candidates"
    else:
        status = "kappa_below_threshold"
    adjudications: list[dict[str, Any]] = []
    final_decisions: dict[str, dict[str, Any]] = {}
    guesses: dict[str, str] = {}
    if accepted_round is not None:
        for key in sorted(audits):
            item = accepted_round["annotations"][key]
            if key in accepted_round["disagreements"]:
                payload = audits[key]["payload"]
                assert_isolated(payload)
                decision, guess, raw = _validate_decision_output(
                    role="adjudicator",
                    key=key,
                    output=adjudicator(
                        payload,
                        decision_a=item["a"]["decision"],
                        decision_b=item["b"]["decision"],
                        guideline_version=accepted_round["guideline_version"],
                    ),
                )
                adjudications.append(
                    {
                        "candidate_key": key,
                        "payload_sha256": audits[key]["payload_sha256"],
                        "decision_a": item["a"]["decision"],
                        "decision_b": item["b"]["decision"],
                        "decision": decision,
                        "guessed_arm_code": guess,
                        "raw": raw,
                    }
                )
            else:
                decision = item["a"]["decision"]
                guess = item["a"]["guessed_arm_code"]
            final_decisions[key] = {
                "decision": decision,
                "guessed_arm_code": guess,
                "source": "third_party" if key in accepted_round["disagreements"] else "annotator_agreement",
                "guideline_version": accepted_round["guideline_version"],
                "payload_sha256": audits[key]["payload_sha256"],
            }
            guesses[key] = guess
    elif round_records:
        for key in sorted(audits):
            guesses[key] = round_records[-1]["annotations"][key]["a"]["guessed_arm_code"]

    missing_truth = sorted(set(guesses) - set(truth))
    if missing_truth:
        raise BlindAuditExecutorError(f"unblinding truth missing for: {missing_truth}")
    blinding = assess_blinding(guesses, dict(truth), chance=chance)
    blinding["requires_input_reseal"] = bool(blinding.get("blinding_failure"))

    decision_map = {key: item["decision"] for key, item in final_decisions.items()}
    per_arm = {}
    if decision_map:
        for arm, bucket in per_arm_error_rates(decision_map, dict(gold)).items():
            enriched = dict(bucket)
            for name in ("false_reject", "false_accept", "uncertain"):
                enriched[f"{name}_interval"] = _proportion(bucket[name], bucket["n"])
            per_arm[arm] = enriched
    overall = _overall_metrics(decision_map, dict(gold)) if decision_map else {
        "accuracy": _proportion(0, 0),
        "sensitivity": _proportion(0, 0),
        "specificity": _proportion(0, 0),
    }

    trace_items: list[dict[str, Any]] = []
    for plan in plans:
        for entry in plan["entries"]:
            key = entry["candidate_key"]
            blocked_entry = next(
                (item for item in blocked if item["candidate_key"] == key),
                None,
            )
            if blocked_entry is not None:
                disposition = "blocked_before_audit"
                complete = True
            elif any(item["candidate_key"] == key for item in manual):
                disposition = "manual_adjudication"
                complete = True
            elif entry["disposition"] == "llm_audit":
                disposition = entry["disposition"]
                complete = bool(
                    key in final_decisions
                    and key in guesses
                    and key in audits
                    and accepted_round is not None
                    and key in accepted_round["annotations"]
                )
            elif entry["disposition"] == "manual_adjudication":
                disposition = entry["disposition"]
                complete = any(item["candidate_key"] == key for item in manual)
            else:
                disposition = entry["disposition"]
                complete = True
            trace_items.append(
                {
                    "task_id": plan["task_id"],
                    "candidate_key": key,
                    "attempt_no": entry["attempt_no"],
                    "original_disposition": entry["disposition"],
                    "disposition": disposition,
                    "complete": complete,
                }
            )
    trace_total = len(trace_items)
    trace_complete = sum(1 for item in trace_items if item["complete"])
    completeness = _proportion(trace_complete, trace_total)

    kappa_final = accepted_round["kappa"] if accepted_round is not None else (
        round_records[-1]["kappa"] if round_records else None
    )
    gates = {
        "a_confirm": {
            "basis": "执行提示词-极简五臂重构 §6.1（L358-362）；适用 A-confirm 自然证明分布",
            "accuracy": _gate("accuracy", "§6.1", overall["accuracy"], 0.90),
            "sensitivity": _gate("sensitivity", "§6.1", overall["sensitivity"], 0.85),
            "specificity": _gate("specificity", "§6.1", overall["specificity"], 0.85),
            "kappa": _gate("cohen_kappa", "§6.1", {"count": None, "n": len(audits), "rate": kappa_final, "ci95": None}, 0.7),
            "trace_completeness": _gate("trace_completeness", "§6.1", completeness, 0.95),
        },
        "protocol_6_2": {
            "basis": "核心机制验证协议 §6.2（L274-276）；适用语义评审金标集，阶段 B 解锁",
            "kappa": _gate("cohen_kappa", "§6.2", {"count": None, "n": len(audits), "rate": kappa_final, "ci95": None}, 0.7),
            "accuracy": _gate("accuracy", "§6.2", overall["accuracy"], 0.85),
            "sensitivity": _gate("sensitivity", "§6.2", overall["sensitivity"], 0.80),
            "specificity": _gate("specificity", "§6.2", overall["specificity"], 0.80),
        },
        "protocol_final_gate": {
            "basis": "核心机制验证协议 §14.1 最终门禁（L614）；适用 H1/H2 结论解锁",
            "accuracy": _gate("accuracy", "§14.1", overall["accuracy"], 0.85),
            "kappa": _gate("cohen_kappa", "§14.1", {"count": None, "n": len(audits), "rate": kappa_final, "ci95": None}, 0.7),
        },
    }

    report: dict[str, Any] = {
        "run_id": run_id,
        "status": status,
        "frozen_blind_audit_sha256": _frozen_library_sha256(),
        "frozen_rule_order": [
            "statement_normalization_or_ast_equivalence",
            "lean_kernel_proof_verification",
            "blinded_informal_formal_mapping_audit",
        ],
        "plans": plans,
        "preflight": {
            "audited_candidates": len(audits),
            "blocked_before_audit": blocked,
        },
        "dedupe": {
            "llm_candidates_selected": len(selected_candidates),
            "unique_candidates_audited": len(audits),
            "occurrences": occurrences,
        },
        "manual_adjudication_queue": manual,
        "audits": [audits[key] for key in sorted(audits)],
        "annotation_rounds": round_records,
        "kappa": {
            "threshold": kappa_threshold,
            "final": kappa_final,
            "accepted_guideline_version": (
                accepted_round["guideline_version"] if accepted_round is not None else None
            ),
            "revision_triggered": len(round_records) > 1,
            "labels_merged_without_revision": False,
        },
        "adjudications": adjudications,
        "final_decisions": final_decisions,
        "guessed_arm_codes": guesses,
        "blinding": blinding,
        "metrics": {
            "overall": overall,
            "per_arm": per_arm,
            "trace_completeness": completeness,
            "trace_items": trace_items,
        },
        "gates": gates,
    }

    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The digest covers the report with both artifact-locator fields
        # neutralised, so the on-disk artifact stays byte-identical across
        # runs and across output paths.  The locator itself is returned to the
        # caller but deliberately not embedded in the sealed file.
        sealed = dict(report)
        sealed["artifact_sha256"] = None
        sealed["artifact_path"] = None
        digest = hashlib.sha256(_json_dump(sealed).encode("utf-8")).hexdigest()
        sealed["artifact_sha256"] = digest
        path.write_text(_json_dump(sealed), encoding="utf-8", newline="\n")
        report["artifact_sha256"] = digest
        report["artifact_path"] = str(path)
    return report
