"""Frozen diagnosis-to-strategy policy (T1/S1).

The table has eleven protocol reason rows and three decision columns: default,
budget-exhausted, and structurally-unavailable fallback. Detailed diagnoses such
as ``hypothesis_missing`` retain their own audit code but use the frozen
``type_mismatch`` row. Infrastructure failures have no mechanism strategy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .critic_rollback import RollbackPolicy
    from .intent_ir import IntentNode


REASON_CODES = (
    "syntax_error",
    "unknown_symbol",
    "type_mismatch",
    "tactic_failure",
    "domain_missing",
    "quantifier_scope",
    "conclusion_mismatch",
    "parent_intent_conflict",
    "theorem_structure",
    "generation_truncated",
    "infrastructure_error",
)
MECHANISM_REASON_CODES = tuple(
    code for code in REASON_CODES if code not in {"generation_truncated", "infrastructure_error"}
)
PRIMARY_REASON_ALIASES = {"hypothesis_missing": "type_mismatch"}

# code: (default, budget-exhausted, structure-empty fallback)
STRATEGY_TABLE: dict[str, tuple[str | None, str | None, str | None]] = {
    "syntax_error": ("C", "A", "C"),
    "unknown_symbol": ("C", "A", "C"),
    "type_mismatch": ("C", "A", "C"),
    "tactic_failure": ("C", "A", "C"),
    "domain_missing": ("B", "A", "C"),
    "quantifier_scope": ("B", "A", "C"),
    "conclusion_mismatch": ("B", "A", "C"),
    "parent_intent_conflict": ("A", "C", "C"),
    "theorem_structure": ("C", "A", "C"),
    "generation_truncated": ("C", "A", "C"),
    "infrastructure_error": (None, None, None),
}


def primary_reason_code(reason_code: str) -> str:
    return PRIMARY_REASON_ALIASES.get(reason_code, reason_code)


def _decomposable(node: IntentNode, policy: RollbackPolicy) -> bool:
    return (
        policy.allow_decomposition
        and node.metadata.get("atomic") is not True
        and node.metadata.get("decomposable") is not False
        and node.kind in {"claim", "definition", "proof_obligation", "lowering_obligation"}
    )


def _structural_strategies(
    reason_code: str, node: IntentNode, policy: RollbackPolicy
) -> tuple[str, ...]:
    row = STRATEGY_TABLE[primary_reason_code(reason_code)]
    attempts = int(node.metadata.get("reelaboration_attempts", 0))
    requested = row[1] if attempts >= policy.max_reelaboration_attempts else row[0]
    if requested is None:
        return ()
    if requested == "B" and not _decomposable(node, policy):
        requested = row[2]
    if requested == "A" and node.parent_id is None:
        requested = row[2]
    enabled = {
        "A": policy.allow_parent_rollback,
        "B": policy.allow_decomposition,
        "C": policy.allow_reelaboration,
    }
    return (requested,) if enabled[requested] else ()


def strategy_set(
    reason_code: str, node: IntentNode, policy: RollbackPolicy
) -> tuple[str, ...]:
    """Apply the frozen table, then force C when structural filtering is empty."""

    strategies = _structural_strategies(reason_code, node, policy)
    if strategies:
        return strategies
    row = STRATEGY_TABLE[primary_reason_code(reason_code)]
    if row[0] is None:
        return ()
    return ("C",)


def candidate_reason_pool(
    tree: object, node_id: str, policy: RollbackPolicy
) -> list[str]:
    """Return mechanism codes with an executable pre-fallback strategy.

    ``tree`` is typed loosely to keep this policy module independent of the IR
    implementation; callers pass an ``IntentTree``.
    """

    node = tree.nodes[node_id]  # type: ignore[attr-defined]
    return [
        code
        for code in MECHANISM_REASON_CODES
        if _structural_strategies(code, node, policy)
    ]
