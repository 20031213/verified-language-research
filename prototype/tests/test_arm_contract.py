from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mathlang.arm_contract import (
    ARM_SPECS,
    BLINDED_ARM_CODES,
    EXPERIMENT_ID,
    FIVE_ARM_NAMES,
    get_arm_spec,
    validate_blinded_arm_code,
)
from mathlang.result_store import (
    EXPERIMENT_ID as STORE_EXPERIMENT_ID,
)
from mathlang.result_store import (
    FIVE_ARM_NAMES as STORE_FIVE_ARM_NAMES,
)
from mathlang.result_store import ResultStore


TMP_ROOT = Path("F:/wb_tmp")


class ArmContractTests(unittest.TestCase):
    def test_five_arm_names_are_frozen_and_shared_with_result_store(self) -> None:
        self.assertEqual(EXPERIMENT_ID, "MECH-V1.5-R5")
        self.assertEqual(STORE_EXPERIMENT_ID, EXPERIMENT_ID)
        self.assertEqual(STORE_FIVE_ARM_NAMES, FIVE_ARM_NAMES)
        self.assertEqual(
            FIVE_ARM_NAMES,
            (
                "C1_RAW_ERROR",
                "C2_DIAG_ROUTED",
                "C2C_DIAG_FORCED_C",
                "C2V_DIAG_PLACEBO",
                "C2R_DIAG_SAME_ITEM_RANDOM",
            ),
        )
        self.assertEqual(len(set(FIVE_ARM_NAMES)), 5)
        self.assertEqual(BLINDED_ARM_CODES, ("X1", "X2", "X3", "X4", "X5"))

    def test_arm_behaviour_flags_match_the_protocol(self) -> None:
        self.assertFalse(get_arm_spec("C1_RAW_ERROR").has_structured_diagnosis)
        self.assertEqual(get_arm_spec("C1_RAW_ERROR").diagnosis_mode, "none")

        self.assertTrue(get_arm_spec("C2_DIAG_ROUTED").allows_rollback)
        self.assertEqual(get_arm_spec("C2_DIAG_ROUTED").diagnosis_mode, "predicted")

        forced_c = get_arm_spec("C2C_DIAG_FORCED_C")
        self.assertEqual(forced_c.diagnosis_mode, "forced_c")
        self.assertFalse(forced_c.allows_rollback)

        placebo = get_arm_spec("C2V_DIAG_PLACEBO")
        self.assertEqual(placebo.diagnosis_mode, "placebo")
        self.assertEqual(placebo.placebo_fixed_strategy, "C")

        self.assertEqual(
            get_arm_spec("C2R_DIAG_SAME_ITEM_RANDOM").diagnosis_mode,
            "same_item_random",
        )
        self.assertEqual(len(ARM_SPECS), 5)

    def test_unknown_arm_and_blinding_code_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown five-arm"):
            get_arm_spec("baseline")
        self.assertIsNone(validate_blinded_arm_code(None))
        self.assertEqual(validate_blinded_arm_code("X5"), "X5")
        with self.assertRaisesRegex(ValueError, "blinded_arm_code"):
            validate_blinded_arm_code("X9")

    def test_result_store_applies_the_same_blinding_contract(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            with ResultStore(Path(tmp) / "results.db") as store:
                store.create_run("run-contract", config={}, dataset_sha256="dataset")
                with self.assertRaisesRegex(ValueError, "blinded_arm_code"):
                    store.register_task(
                        "run-contract",
                        task_id="task",
                        arm_spec_id="C1_RAW_ERROR",
                        blinded_arm_code="X9",
                        repeat=0,
                        payload={},
                    )


if __name__ == "__main__":
    unittest.main()
