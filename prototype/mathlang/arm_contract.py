"""Frozen MECH-V1.5-R5 arm identity contract.

This module is the single source of truth for the five confirmatory arm names.
Persistence, rendering and future runners must import these constants instead
of maintaining local arm-name lists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EXPERIMENT_ID = "MECH-V1.5-R5"
LEGACY_EXPERIMENT_ID = "LEGACY-PIPELINE-V1"
BLINDED_ARM_CODES = ("X1", "X2", "X3", "X4", "X5")

DiagnosisMode = Literal["none", "predicted", "forced_c", "placebo", "same_item_random"]


@dataclass(frozen=True)
class ArmSpec:
    """Static behavior contract for one confirmatory arm."""

    arm_spec_id: str
    diagnosis_mode: DiagnosisMode
    has_structured_diagnosis: bool
    allows_rollback: bool
    placebo_fixed_strategy: str | None = None


ARM_SPECS: tuple[ArmSpec, ...] = (
    ArmSpec(
        arm_spec_id="C1_RAW_ERROR",
        diagnosis_mode="none",
        has_structured_diagnosis=False,
        allows_rollback=False,
    ),
    ArmSpec(
        arm_spec_id="C2_DIAG_ROUTED",
        diagnosis_mode="predicted",
        has_structured_diagnosis=True,
        allows_rollback=True,
    ),
    ArmSpec(
        arm_spec_id="C2C_DIAG_FORCED_C",
        diagnosis_mode="forced_c",
        has_structured_diagnosis=True,
        allows_rollback=False,
        placebo_fixed_strategy="C",
    ),
    ArmSpec(
        arm_spec_id="C2V_DIAG_PLACEBO",
        diagnosis_mode="placebo",
        has_structured_diagnosis=True,
        allows_rollback=False,
        placebo_fixed_strategy="C",
    ),
    ArmSpec(
        arm_spec_id="C2R_DIAG_SAME_ITEM_RANDOM",
        diagnosis_mode="same_item_random",
        has_structured_diagnosis=True,
        allows_rollback=True,
    ),
)

FIVE_ARM_NAMES: tuple[str, ...] = tuple(spec.arm_spec_id for spec in ARM_SPECS)
_ARM_BY_ID = {spec.arm_spec_id: spec for spec in ARM_SPECS}


def get_arm_spec(arm_spec_id: str) -> ArmSpec:
    """Return the frozen arm contract or raise for a non-R5 arm name."""

    try:
        return _ARM_BY_ID[arm_spec_id]
    except KeyError as exc:
        raise ValueError(f"unknown five-arm experiment arm: {arm_spec_id}") from exc


def validate_blinded_arm_code(blinded_arm_code: str | None) -> str | None:
    """Validate the R5 blinding namespace without assigning a mapping."""

    if blinded_arm_code is None:
        return None
    if blinded_arm_code not in BLINDED_ARM_CODES:
        raise ValueError(
            f"blinded_arm_code must be one of {BLINDED_ARM_CODES}: {blinded_arm_code}"
        )
    return blinded_arm_code
