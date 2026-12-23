"""Fixed-width diagnostic blocks for MECH-V1.5-R5.

The model-visible block is always ``Rxx/nxxx/X``. Natural-language reason names
remain available for labels and audit, but never enter this block.
"""

from __future__ import annotations

import re

from .arm_contract import get_arm_spec
from .diagnosis_policy import MECHANISM_REASON_CODES, primary_reason_code

PLACEBO_WIRE_CODE = "R00"
PLACEBO_NODE_ID = "n000"
PLACEBO_STRATEGY = "C"
PLACEBO_DIAG_BLOCK = f"{PLACEBO_WIRE_CODE}/{PLACEBO_NODE_ID}/{PLACEBO_STRATEGY}"
FIXED_DIAG_LENGTH = len(PLACEBO_DIAG_BLOCK)

WIRE_CODE_TO_REASON: dict[str, str] = {
    "R01": "syntax_error",
    "R02": "unknown_symbol",
    "R03": "type_mismatch",
    "R04": "tactic_failure",
    "R05": "domain_missing",
    "R06": "quantifier_scope",
    "R07": "conclusion_mismatch",
    "R08": "parent_intent_conflict",
    "R09": "theorem_structure",
}
REASON_TO_WIRE_CODE = {reason: code for code, reason in WIRE_CODE_TO_REASON.items()}

if tuple(WIRE_CODE_TO_REASON.values()) != MECHANISM_REASON_CODES:
    raise RuntimeError(
        "fixed wire-code table must match frozen MECHANISM_REASON_CODES exactly"
    )
if len(PLACEBO_DIAG_BLOCK) != 10:
    raise RuntimeError("diagnostic block must remain fixed at 10 characters")

_NODE_ID_PATTERN = re.compile(r"^n\d{3}$")
_STRATEGIES = frozenset({"A", "B", "C"})


def _validate_node_id(node_id: str) -> str:
    if not isinstance(node_id, str) or _NODE_ID_PATTERN.fullmatch(node_id) is None:
        raise ValueError(f"node_id must match n000..n999: {node_id!r}")
    return node_id


def _validate_strategy(strategy: str) -> str:
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of A, B, C: {strategy!r}")
    return strategy


def render_diag(reason_code: str, node_id: str, strategy: str) -> str:
    """Render one fixed-width diagnostic block.

    ``hypothesis_missing`` is accepted only as an audit alias and is rendered as
    the frozen ``type_mismatch`` wire code. Infrastructure and truncation codes
    have no mechanism block and are rejected.
    """

    canonical_reason = primary_reason_code(reason_code)
    try:
        wire_code = REASON_TO_WIRE_CODE[canonical_reason]
    except KeyError as exc:
        raise ValueError(f"reason has no fixed diagnostic block: {reason_code!r}") from exc
    return f"{wire_code}/{_validate_node_id(node_id)}/{_validate_strategy(strategy)}"


def render_placebo_diag() -> str:
    """Return the C2V fixed placebo block."""

    return PLACEBO_DIAG_BLOCK


def render_arm_diag(
    arm_spec_id: str,
    *,
    reason_code: str | None = None,
    node_id: str | None = None,
    strategy: str | None = None,
) -> str | None:
    """Render the block that a specific arm is allowed to see.

    C1 returns ``None``. C2C always forces ``C``. C2V always returns the fixed
    placebo block. C2 and C2R require a complete predicted/sampled triple.
    """

    spec = get_arm_spec(arm_spec_id)
    if spec.diagnosis_mode == "none":
        return None
    if spec.diagnosis_mode == "placebo":
        return render_placebo_diag()
    if reason_code is None or node_id is None or strategy is None:
        raise ValueError(
            f"{arm_spec_id} requires reason_code, node_id and strategy"
        )
    if spec.diagnosis_mode == "forced_c":
        strategy = "C"
    return render_diag(reason_code, node_id, strategy)
