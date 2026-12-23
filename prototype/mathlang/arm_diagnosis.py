"""Per-arm diagnosis resolution for MECH-V1.5-R5 (M2-1 wiring).

One auditable entry point turns an arm identity plus the current task state into
the exact 10-character block the model may see.  It composes three frozen
pieces so the runner never re-implements arm logic:

* :mod:`mathlang.arm_contract` - who the five arms are and what they may see.
* :mod:`mathlang.labels`       - the single fixed-width rendering entry.
* :mod:`mathlang.c2r_sampler`  - the same-item legal joint-pair random policy.

Arm behaviour recap:

* ``C1_RAW_ERROR``            - no structured block (``None``).
* ``C2_DIAG_ROUTED``          - render the real predicted triple.
* ``C2C_DIAG_FORCED_C``       - real reason/node, strategy forced to ``C``.
* ``C2V_DIAG_PLACEBO``        - fixed ``R00/n000/C``.
* ``C2R_DIAG_SAME_ITEM_RANDOM`` - sample a legal pair on a same-task node.

Node ids are always translated through :func:`mathlang.node_ids.node_label`, so
the block only ever carries ``n000``..``n999``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .arm_contract import get_arm_spec
from .c2r_sampler import C2RSample, STATUS_POOL_EMPTY, sample_same_item_random
from .critic_rollback import RollbackPolicy
from .intent_ir import IntentTree
from .labels import render_arm_diag
from .node_ids import node_label


@dataclass(frozen=True)
class ArmDiagnosis:
    """The model-visible block plus the audit fields behind it."""

    arm_spec_id: str
    block: str | None
    ir_node_id: str | None
    label_node_id: str | None
    reason_code: str | None
    strategy: str | None
    candidate_source: str | None
    random_collision: bool
    c2r_sample: C2RSample | None = None
    status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_spec_id": self.arm_spec_id,
            "block": self.block,
            "ir_node_id": self.ir_node_id,
            "label_node_id": self.label_node_id,
            "reason_code": self.reason_code,
            "strategy": self.strategy,
            "candidate_source": self.candidate_source,
            "random_collision": self.random_collision,
            "c2r_sample": None if self.c2r_sample is None else self.c2r_sample.to_dict(),
            "status": self.status,
        }


def resolve_arm_diagnosis(
    arm_spec_id: str,
    *,
    tree: IntentTree,
    node_ids: Mapping[str, str],
    policy: RollbackPolicy | None = None,
    seed: int | None = None,
    focus_node_id: str | None = None,
    reason_code: str | None = None,
    strategy: str | None = None,
    c2_diagnosis: tuple[str, str] | None = None,
) -> ArmDiagnosis:
    """Resolve one arm's model-visible block and its audit record.

    ``focus_node_id`` / ``reason_code`` / ``strategy`` describe the real
    predicted diagnosis and are required for C2 and C2C.  ``policy`` and
    ``seed`` are required for C2R.  ``c2_diagnosis`` is C2's real
    ``(reason, strategy)`` used only to record C2R collisions; it never changes
    the random draw.
    """

    spec = get_arm_spec(arm_spec_id)

    if spec.diagnosis_mode == "none":
        return ArmDiagnosis(arm_spec_id, None, None, None, None, None, None, False)

    if spec.diagnosis_mode == "placebo":
        return ArmDiagnosis(
            arm_spec_id,
            render_arm_diag(arm_spec_id),
            None, None, None, None, None, False,
        )

    if spec.diagnosis_mode == "same_item_random":
        if policy is None or seed is None:
            raise ValueError(f"{arm_spec_id} requires policy and seed")
        sample = sample_same_item_random(
            tree, policy, seed=seed, c2_diagnosis=c2_diagnosis
        )
        if sample.status == STATUS_POOL_EMPTY:
            return ArmDiagnosis(
                arm_spec_id, None, None, None, None, None,
                sample.candidate_source, False, sample,
            )
        label = node_label(node_ids, sample.node_id)
        block = render_arm_diag(
            arm_spec_id,
            reason_code=sample.reason_code,
            node_id=label,
            strategy=sample.strategy,
        )
        return ArmDiagnosis(
            arm_spec_id,
            block,
            sample.node_id,
            label,
            sample.reason_code,
            sample.strategy,
            sample.candidate_source,
            sample.random_collision,
            sample,
        )

    # predicted (C2) or forced_c (C2C): both render the real reason/node.
    if focus_node_id is None or reason_code is None or strategy is None:
        raise ValueError(
            f"{arm_spec_id} requires focus_node_id, reason_code and strategy"
        )
    label = node_label(node_ids, focus_node_id)
    if spec.diagnosis_mode == "forced_c" and policy is not None:
        # C2C may only ever execute C; when C is disabled the arm cannot emit a
        # legal block and the unit must end as a terminal failure.
        if not policy.allow_reelaboration:
            return ArmDiagnosis(
                arm_spec_id,
                None,
                focus_node_id,
                label,
                reason_code,
                "C",
                None,
                False,
                None,
                "strategy_not_executable",
            )
    block = render_arm_diag(
        arm_spec_id, reason_code=reason_code, node_id=label, strategy=strategy
    )
    effective_strategy = "C" if spec.diagnosis_mode == "forced_c" else strategy
    return ArmDiagnosis(
        arm_spec_id,
        block,
        focus_node_id,
        label,
        reason_code,
        effective_strategy,
        None,
        False,
    )
