"""Physical isolation and blinding checks for the final semantic audit (M2-2).

Frozen rules implemented here (spec section 6.3):

* The audit endpoint receives only ``informal_statement``, the frozen
  ``formal_statement``, the candidate statement and the candidate Lean source.
  It never receives arm names/mapping, rollback traces, diagnostic blocks,
  attempt numbers, token counts or costs.
* The same candidate statement is audited once across arms; later occurrences
  reuse the conclusion.
* Every terminal candidate and every candidate contributing to a
  ``pass_at_3 != terminal_success`` inconsistency must complete a deterministic
  check, a blinded audit, or manual adjudication.  At most three candidates per
  task may go to the LLM; excess candidates are recorded for manual
  adjudication and are never silently dropped.
* The auditor must submit ``guessed_arm_code`` with the equivalence verdict.
  Blinding fails when the 95% Wilson lower bound of guess accuracy exceeds the
  20% chance level.

The module is pure: it performs no I/O and never reads the sealed arm mapping.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .arm_contract import BLINDED_ARM_CODES
from .statement_equivalence import normalize_statement

__all__ = [
    "ALLOWED_AUDIT_KEYS",
    "AuditCandidate",
    "AuditPayload",
    "AuditPlan",
    "AuditPlanEntry",
    "BlindAuditError",
    "DEFAULT_MAX_LLM_AUDITS",
    "assert_isolated",
    "assess_blinding",
    "build_audit_payload",
    "candidate_key",
    "dedupe_audit_candidates",
    "per_arm_error_rates",
    "plan_blind_audit",
    "wilson_interval",
]


DEFAULT_MAX_LLM_AUDITS = 3

ALLOWED_AUDIT_KEYS = (
    "informal_statement",
    "formal_statement",
    "candidate_statement",
    "candidate_lean_source",
)

_FORBIDDEN_KEY_FRAGMENTS = (
    "arm",
    "blind",
    "trace",
    "diagnos",
    "attempt",
    "token",
    "cost",
    "block",
    "rollback",
    "repeat",
    "seed",
    "strategy",
    "reason",
    "node_id",
    "experiment",
    "run_id",
    "task_id",
    "guess",
)


class BlindAuditError(ValueError):
    """An audit payload or plan violates the frozen isolation contract."""


@dataclass(frozen=True)
class AuditPayload:
    payload: dict[str, str]
    payload_sha256: str
    candidate_key: str


def _key_is_forbidden(key: str) -> bool:
    lowered = key.lower()
    return any(fragment in lowered for fragment in _FORBIDDEN_KEY_FRAGMENTS)


def assert_isolated(payload: Mapping[str, Any]) -> None:
    """Raise unless ``payload`` only contains the four allowed audit fields."""

    if not isinstance(payload, Mapping):
        raise BlindAuditError("audit payload must be a mapping")
    extra = [key for key in payload if key not in ALLOWED_AUDIT_KEYS]
    if extra:
        raise BlindAuditError(f"audit payload leaks non-audit fields: {sorted(extra)}")
    forbidden = [key for key in payload if _key_is_forbidden(key)]
    if forbidden:
        raise BlindAuditError(f"audit payload leaks identity fields: {sorted(forbidden)}")


def candidate_key(
    candidate_statement: str,
    *,
    candidate_statement_ast_sha256: str | None = None,
) -> str:
    """Stable statement-level key used for cross-arm deduplication."""

    from .statement_equivalence import DeclarationNotFound, extract_declaration

    if candidate_statement_ast_sha256 is not None:
        return candidate_statement_ast_sha256
    try:
        declaration = extract_declaration(candidate_statement)
        return _sha256(declaration.text)
    except DeclarationNotFound:
        normalized = normalize_statement(candidate_statement)
        return _sha256(normalized)


def _sha256(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_audit_payload(
    *,
    informal_statement: str,
    formal_statement: str,
    candidate_statement: str,
    candidate_lean_source: str,
    candidate_statement_ast_sha256: str | None = None,
) -> AuditPayload:
    """Build a payload from whitelisted parameters and verify its isolation."""

    payload = {
        "informal_statement": informal_statement,
        "formal_statement": formal_statement,
        "candidate_statement": candidate_statement,
        "candidate_lean_source": candidate_lean_source,
    }
    for key, value in payload.items():
        if not isinstance(value, str) or not value.strip():
            raise BlindAuditError(f"audit field '{key}' must be a non-empty string")
    assert_isolated(payload)
    return AuditPayload(
        payload=payload,
        payload_sha256=_sha256(
            "\n".join(f"{key}\x1f{payload[key]}" for key in ALLOWED_AUDIT_KEYS)
        ),
        candidate_key=candidate_key(
            candidate_statement,
            candidate_statement_ast_sha256=candidate_statement_ast_sha256,
        ),
    )


@dataclass(frozen=True)
class AuditCandidate:
    candidate_key: str
    candidate_statement: str
    candidate_lean_source: str
    statement_equivalent: bool | None
    attempt_no: int
    terminal: bool = False
    inconsistent: bool = False
    reused_from: str | None = None

    def __post_init__(self) -> None:
        if self.statement_equivalent not in (True, False, None):
            raise BlindAuditError("statement_equivalent must be True, False or None")
        if self.attempt_no < 1:
            raise BlindAuditError("attempt_no must be >= 1")


@dataclass(frozen=True)
class AuditPlanEntry:
    candidate_key: str
    attempt_no: int
    disposition: str
    terminal: bool
    inconsistent: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_key": self.candidate_key,
            "attempt_no": self.attempt_no,
            "disposition": self.disposition,
            "terminal": self.terminal,
            "inconsistent": self.inconsistent,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AuditPlan:
    task_id: str
    pass_at_3: bool
    terminal_success: bool
    inconsistent_pass_terminal: bool
    entries: tuple[AuditPlanEntry, ...]
    llm_candidates: tuple[AuditCandidate, ...] = field(default_factory=tuple)
    manual_candidates: tuple[AuditCandidate, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "pass_at_3": self.pass_at_3,
            "terminal_success": self.terminal_success,
            "inconsistent_pass_terminal": self.inconsistent_pass_terminal,
            "entries": [entry.to_dict() for entry in self.entries],
            "llm_candidate_keys": [item.candidate_key for item in self.llm_candidates],
            "manual_candidate_keys": [item.candidate_key for item in self.manual_candidates],
        }


def dedupe_audit_candidates(
    candidates: Sequence[AuditCandidate],
) -> list[AuditCandidate]:
    """Keep the first occurrence of each candidate key; mark later ones reused."""

    seen: set[str] = set()
    unique: list[AuditCandidate] = []
    for candidate in candidates:
        if candidate.candidate_key in seen:
            continue
        seen.add(candidate.candidate_key)
        unique.append(candidate)
    return unique


def _attempt_to_candidate(attempt: Mapping[str, Any]) -> AuditCandidate:
    candidate = attempt.get("candidate")
    if isinstance(candidate, Mapping):
        source = str(candidate.get("source", ""))
    else:
        source = ""
    statement = attempt.get("candidate_statement")
    if isinstance(statement, str) and statement.strip():
        statement_text = statement
    else:
        statement_text = source
    check = attempt.get("statement")
    equivalent: bool | None = None
    ast_sha: str | None = None
    if isinstance(check, Mapping):
        equivalent = check.get("statement_equivalent")
        ast_sha = check.get("candidate_statement_ast_sha256")
    elif "statement_equivalent" in attempt:
        equivalent = attempt.get("statement_equivalent")
        ast_sha = attempt.get("candidate_statement_ast_sha256")
    attempt_no = attempt.get("attempt_no")
    if not isinstance(attempt_no, int) or isinstance(attempt_no, bool) or attempt_no < 1:
        raise BlindAuditError("attempt entries require a positive integer attempt_no")
    return AuditCandidate(
        candidate_key=candidate_key(statement_text, candidate_statement_ast_sha256=ast_sha),
        candidate_statement=statement_text,
        candidate_lean_source=source,
        statement_equivalent=equivalent,
        attempt_no=attempt_no,
    )


def plan_blind_audit(
    task: Mapping[str, Any],
    *,
    max_llm: int = DEFAULT_MAX_LLM_AUDITS,
) -> AuditPlan:
    """Select candidates that still require a blinded audit or manual ruling.

    ``task`` carries ``task_id``, ``attempts``, ``pass_at_3``,
    ``terminal_success`` and optionally ``terminal_attempt_no`` (defaults to
    the last attempt).  Every candidate selected must already have a
    deterministic check in ``attempt['statement']['statement_equivalent']``.
    """

    if max_llm < 0:
        raise BlindAuditError("max_llm must be >= 0")
    task_id = str(task.get("task_id", ""))
    if not task_id:
        raise BlindAuditError("task requires a task_id")
    attempts = task.get("attempts")
    if not isinstance(attempts, Sequence) or not attempts or isinstance(attempts, (str, bytes)):
        raise BlindAuditError("task requires a non-empty attempts sequence")
    pass_at_3 = bool(task.get("pass_at_3"))
    terminal_success = bool(task.get("terminal_success"))
    if terminal_success and not pass_at_3:
        raise BlindAuditError("terminal_success implies pass_at_3")
    inconsistent = pass_at_3 and not terminal_success

    parsed = [_attempt_to_candidate(attempt) for attempt in attempts]
    by_attempt = {item.attempt_no: item for item in parsed}
    if len(by_attempt) != len(parsed):
        raise BlindAuditError("duplicate attempt_no in task")
    terminal_no = task.get("terminal_attempt_no", parsed[-1].attempt_no)
    if not isinstance(terminal_no, int) or isinstance(terminal_no, bool) or terminal_no not in by_attempt:
        raise BlindAuditError("terminal_attempt_no is missing from attempts")

    selected: list[AuditCandidate] = []
    terminal_candidate = by_attempt[terminal_no]
    selected.append(
        replace(terminal_candidate, terminal=True, inconsistent=inconsistent)
    )
    if inconsistent:
        for item in parsed:
            if item.attempt_no == terminal_no:
                continue
            if item.statement_equivalent is True:
                selected.append(replace(item, inconsistent=True))

    unique = dedupe_audit_candidates(selected)
    entries: list[AuditPlanEntry] = []
    llm: list[AuditCandidate] = []
    manual: list[AuditCandidate] = []
    for item in unique:
        if item.statement_equivalent is True:
            disposition = "deterministic_accepted"
        elif item.statement_equivalent is False:
            disposition = "deterministic_rejected"
        elif len(llm) < max_llm:
            disposition = "llm_audit"
            llm.append(item)
        else:
            disposition = "manual_adjudication"
            manual.append(item)
        entries.append(
            AuditPlanEntry(
                candidate_key=item.candidate_key,
                attempt_no=item.attempt_no,
                disposition=disposition,
                terminal=item.terminal,
                inconsistent=item.inconsistent,
            )
        )
    return AuditPlan(
        task_id=task_id,
        pass_at_3=pass_at_3,
        terminal_success=terminal_success,
        inconsistent_pass_terminal=inconsistent,
        entries=tuple(entries),
        llm_candidates=tuple(llm),
        manual_candidates=tuple(manual),
    )


def wilson_interval(successes: int, trials: int, *, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""

    if isinstance(successes, bool) or isinstance(trials, bool):
        raise BlindAuditError("successes/trials must be integers")
    if trials <= 0:
        raise BlindAuditError("trials must be positive")
    if not 0 <= successes <= trials:
        raise BlindAuditError("successes must be within [0, trials]")
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (proportion + z * z / (2 * trials)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials))
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def assess_blinding(
    guesses: Mapping[str, str],
    truth: Mapping[str, str],
    *,
    chance: float = 0.20,
    z: float = 1.96,
) -> dict[str, Any]:
    """Assess arm-guess accuracy after unblinding.

    Blinding fails only when at least one guess is recorded and the 95% Wilson
    lower bound strictly exceeds the chance level.
    """

    if not 0.0 < chance < 1.0:
        raise BlindAuditError("chance must be in (0, 1)")
    missing = sorted(set(guesses) - set(truth))
    if missing:
        raise BlindAuditError(f"unblinding truth missing for: {missing}")
    for key, code in guesses.items():
        if code not in BLINDED_ARM_CODES:
            raise BlindAuditError(f"invalid guessed_arm_code for {key}: {code}")
    for key in guesses:
        if truth[key] not in BLINDED_ARM_CODES:
            raise BlindAuditError(f"invalid true arm code for {key}: {truth[key]}")

    trials = len(guesses)
    if trials == 0:
        return {
            "status": "not_evaluable",
            "trials": 0,
            "correct": 0,
            "accuracy": None,
            "wilson_low": None,
            "wilson_high": None,
            "chance": chance,
            "blinding_failure": False,
            "detail": "no arm guesses recorded",
        }
    correct = sum(1 for key, code in guesses.items() if truth[key] == code)
    low, high = wilson_interval(correct, trials, z=z)
    failure = low > chance
    return {
        "status": "evaluated",
        "trials": trials,
        "correct": correct,
        "accuracy": correct / trials,
        "wilson_low": low,
        "wilson_high": high,
        "chance": chance,
        "z": z,
        "above_chance": correct / trials > chance,
        "blinding_failure": failure,
        "detail": (
            "95% Wilson lower bound exceeds chance; blinding failed"
            if failure
            else "95% Wilson lower bound does not exceed chance"
        ),
    }


def per_arm_error_rates(
    decisions: Mapping[str, str],
    gold: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Report per-arm false-reject, false-accept and uncertainty rates.

    ``decisions`` maps candidate key to ``accept``/``reject``/``uncertain``.
    ``gold`` maps candidate key to ``{"arm": "X1", "equivalent": bool}``.
    """

    allowed_decisions = {"accept", "reject", "uncertain"}
    stats: dict[str, dict[str, Any]] = {}
    for key, decision in decisions.items():
        if decision not in allowed_decisions:
            raise BlindAuditError(f"unknown decision: {decision}")
        if key not in gold:
            raise BlindAuditError(f"gold label missing for candidate: {key}")
        entry = gold[key]
        arm = entry.get("arm")
        equivalent = entry.get("equivalent")
        if arm not in BLINDED_ARM_CODES:
            raise BlindAuditError(f"invalid arm in gold label: {arm}")
        if not isinstance(equivalent, bool):
            raise BlindAuditError("gold equivalent must be boolean")
        bucket = stats.setdefault(
            arm,
            {
                "n": 0,
                "false_reject": 0,
                "false_accept": 0,
                "uncertain": 0,
            },
        )
        bucket["n"] += 1
        if decision == "uncertain":
            bucket["uncertain"] += 1
        elif decision == "reject" and equivalent:
            bucket["false_reject"] += 1
        elif decision == "accept" and not equivalent:
            bucket["false_accept"] += 1
    for bucket in stats.values():
        n = bucket["n"]
        bucket["false_reject_rate"] = bucket["false_reject"] / n
        bucket["false_accept_rate"] = bucket["false_accept"] / n
        bucket["uncertain_rate"] = bucket["uncertain"] / n
    return stats
