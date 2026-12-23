from __future__ import annotations

import re
import unittest

from mathlang.diagnosis_policy import MECHANISM_REASON_CODES
from mathlang.labels import (
    FIXED_DIAG_LENGTH,
    PLACEBO_DIAG_BLOCK,
    REASON_TO_WIRE_CODE,
    WIRE_CODE_TO_REASON,
    render_arm_diag,
    render_diag,
    render_placebo_diag,
)


class FixedDiagnosticBlockTests(unittest.TestCase):
    def test_wire_codes_are_frozen_in_protocol_order(self) -> None:
        self.assertEqual(
            WIRE_CODE_TO_REASON,
            {
                "R01": "syntax_error",
                "R02": "unknown_symbol",
                "R03": "type_mismatch",
                "R04": "tactic_failure",
                "R05": "domain_missing",
                "R06": "quantifier_scope",
                "R07": "conclusion_mismatch",
                "R08": "parent_intent_conflict",
                "R09": "theorem_structure",
            },
        )
        self.assertEqual(
            tuple(WIRE_CODE_TO_REASON.values()), MECHANISM_REASON_CODES
        )
        self.assertEqual(set(REASON_TO_WIRE_CODE), set(MECHANISM_REASON_CODES))

    def test_all_nine_reasons_render_as_ten_character_blocks(self) -> None:
        pattern = re.compile(r"^R0[1-9]/n\d{3}/[ABC]$")
        for reason_code in MECHANISM_REASON_CODES:
            with self.subTest(reason_code=reason_code):
                block = render_diag(reason_code, "n007", "B")
                self.assertEqual(len(block), FIXED_DIAG_LENGTH)
                self.assertEqual(len(block), 10)
                self.assertRegex(block, pattern)
                self.assertTrue(block.startswith(REASON_TO_WIRE_CODE[reason_code] + "/"))

    def test_node_and_strategy_validation_is_strict(self) -> None:
        for node_id in ("n000", "n007", "n999"):
            with self.subTest(node_id=node_id):
                self.assertEqual(len(render_diag("syntax_error", node_id, "A")), 10)
        for node_id in ("n1", "n0000", "n1000", "node001", None, 7):
            with self.subTest(node_id=node_id):
                with self.assertRaisesRegex(ValueError, "node_id"):
                    render_diag("syntax_error", node_id, "A")
        for strategy in ("D", "c", "", None):
            with self.subTest(strategy=strategy):
                with self.assertRaisesRegex(ValueError, "strategy"):
                    render_diag("syntax_error", "n001", strategy)

    def test_only_mechanism_reasons_can_enter_the_block(self) -> None:
        for reason_code in ("generation_truncated", "infrastructure_error", "unknown"):
            with self.subTest(reason_code=reason_code):
                with self.assertRaisesRegex(ValueError, "no fixed diagnostic block"):
                    render_diag(reason_code, "n001", "C")

    def test_hypothesis_missing_alias_uses_type_mismatch_code(self) -> None:
        self.assertEqual(
            render_diag("hypothesis_missing", "n003", "C"),
            render_diag("type_mismatch", "n003", "C"),
        )
        self.assertTrue(render_diag("hypothesis_missing", "n003", "C").startswith("R03/"))

    def test_placebo_block_is_fixed_and_cannot_be_used_by_real_arms(self) -> None:
        self.assertEqual(PLACEBO_DIAG_BLOCK, "R00/n000/C")
        self.assertEqual(render_placebo_diag(), PLACEBO_DIAG_BLOCK)
        self.assertEqual(len(render_placebo_diag()), 10)
        with self.assertRaisesRegex(ValueError, "no fixed diagnostic block"):
            render_diag("unknown", "n000", "C")

    def test_arm_dispatch_matches_the_five_arm_contract(self) -> None:
        self.assertIsNone(
            render_arm_diag(
                "C1_RAW_ERROR",
                reason_code="syntax_error",
                node_id="n001",
                strategy="B",
            )
        )
        self.assertEqual(
            render_arm_diag(
                "C2_DIAG_ROUTED",
                reason_code="domain_missing",
                node_id="n002",
                strategy="B",
            ),
            "R05/n002/B",
        )
        self.assertEqual(
            render_arm_diag(
                "C2C_DIAG_FORCED_C",
                reason_code="domain_missing",
                node_id="n002",
                strategy="B",
            ),
            "R05/n002/C",
        )
        self.assertEqual(
            render_arm_diag(
                "C2V_DIAG_PLACEBO",
                reason_code="syntax_error",
                node_id="n999",
                strategy="A",
            ),
            "R00/n000/C",
        )
        self.assertEqual(
            render_arm_diag(
                "C2R_DIAG_SAME_ITEM_RANDOM",
                reason_code="quantifier_scope",
                node_id="n004",
                strategy="A",
            ),
            "R06/n004/A",
        )


if __name__ == "__main__":
    unittest.main()
