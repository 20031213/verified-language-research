from __future__ import annotations

import unittest

from mathlang.arm_diagnosis import resolve_arm_diagnosis
from mathlang.c2r_sampler import STATUS_POOL_EMPTY, sample_same_item_random
from mathlang.critic_rollback import RollbackPolicy
from mathlang.intent_ir import FormalHint, IntentNode, IntentTree, SourceSpan
from mathlang.labels import PLACEBO_DIAG_BLOCK, render_diag
from mathlang.node_ids import assign_node_ids


def _span() -> SourceSpan:
    return SourceSpan(
        doc_id="fake", start_line=1, start_col=1, end_line=1, end_col=2,
        text="x", synthetic=True,
    )


def _node(node_id: str, parent_id: str | None = None) -> IntentNode:
    return IntentNode(
        id=node_id,
        kind="claim",
        role=node_id,
        summary=node_id,
        source_span=_span(),
        formal_hint=FormalHint(),
        parent_id=parent_id,
    )


def build_tree(*nodes: IntentNode) -> IntentTree:
    mapping = {node.id: node for node in nodes}
    for node in nodes:
        if node.parent_id is not None:
            mapping[node.parent_id].children_ids.append(node.id)
    return IntentTree(root_id=nodes[0].id, nodes=mapping)


def child_tree() -> IntentTree:
    return build_tree(_node("root"), _node("child", "root"))


class ArmDiagnosisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = child_tree()
        self.ids = assign_node_ids(self.tree)
        self.policy = RollbackPolicy()

    def test_c1_has_no_block(self) -> None:
        diag = resolve_arm_diagnosis("C1_RAW_ERROR", tree=self.tree, node_ids=self.ids)
        self.assertIsNone(diag.block)
        self.assertIsNone(diag.reason_code)
        self.assertIsNone(diag.candidate_source)

    def test_c2v_is_the_fixed_placebo_block(self) -> None:
        diag = resolve_arm_diagnosis(
            "C2V_DIAG_PLACEBO", tree=self.tree, node_ids=self.ids
        )
        self.assertEqual(diag.block, PLACEBO_DIAG_BLOCK)
        self.assertEqual(diag.block, "R00/n000/C")

    def test_c2_renders_the_real_predicted_triple(self) -> None:
        diag = resolve_arm_diagnosis(
            "C2_DIAG_ROUTED",
            tree=self.tree,
            node_ids=self.ids,
            focus_node_id="child",
            reason_code="type_mismatch",
            strategy="C",
        )
        self.assertEqual(diag.block, "R03/n001/C")
        self.assertEqual(diag.ir_node_id, "child")
        self.assertEqual(diag.label_node_id, "n001")
        self.assertEqual(diag.strategy, "C")
        self.assertEqual(len(diag.block), 10)

    def test_c2c_forces_strategy_c_even_when_real_is_b(self) -> None:
        diag = resolve_arm_diagnosis(
            "C2C_DIAG_FORCED_C",
            tree=self.tree,
            node_ids=self.ids,
            focus_node_id="child",
            reason_code="domain_missing",
            strategy="B",
        )
        self.assertEqual(diag.block, "R05/n001/C")
        self.assertEqual(diag.strategy, "C")

    def test_predicted_arms_require_the_real_triple(self) -> None:
        for arm in ("C2_DIAG_ROUTED", "C2C_DIAG_FORCED_C"):
            with self.subTest(arm=arm):
                with self.assertRaises(ValueError):
                    resolve_arm_diagnosis(arm, tree=self.tree, node_ids=self.ids)

    def test_c2r_renders_the_sampled_pair_on_the_sampled_node(self) -> None:
        sample = sample_same_item_random(self.tree, self.policy, seed=11)
        diag = resolve_arm_diagnosis(
            "C2R_DIAG_SAME_ITEM_RANDOM",
            tree=self.tree,
            node_ids=self.ids,
            policy=self.policy,
            seed=11,
        )
        expected = render_diag(
            sample.reason_code, self.ids[sample.node_id], sample.strategy
        )
        self.assertEqual(diag.block, expected)
        self.assertEqual(diag.ir_node_id, sample.node_id)
        self.assertEqual(diag.label_node_id, self.ids[sample.node_id])
        self.assertEqual(diag.candidate_source, "same_item_valid")
        self.assertIsNotNone(diag.c2r_sample)

    def test_c2r_collision_is_flagged_without_changing_the_block(self) -> None:
        base = resolve_arm_diagnosis(
            "C2R_DIAG_SAME_ITEM_RANDOM",
            tree=self.tree,
            node_ids=self.ids,
            policy=self.policy,
            seed=11,
        )
        collided = resolve_arm_diagnosis(
            "C2R_DIAG_SAME_ITEM_RANDOM",
            tree=self.tree,
            node_ids=self.ids,
            policy=self.policy,
            seed=11,
            c2_diagnosis=(base.reason_code, base.strategy),
        )
        self.assertTrue(collided.random_collision)
        self.assertEqual(collided.block, base.block)

    def test_c2r_empty_pool_yields_no_block(self) -> None:
        policy = RollbackPolicy(
            allow_parent_rollback=False,
            allow_decomposition=False,
            allow_reelaboration=False,
        )
        diag = resolve_arm_diagnosis(
            "C2R_DIAG_SAME_ITEM_RANDOM",
            tree=self.tree,
            node_ids=self.ids,
            policy=policy,
            seed=1,
        )
        self.assertIsNone(diag.block)
        self.assertEqual(diag.candidate_source, "same_item_valid")
        self.assertEqual(diag.c2r_sample.status, STATUS_POOL_EMPTY)

    def test_c2r_requires_policy_and_seed(self) -> None:
        with self.assertRaises(ValueError):
            resolve_arm_diagnosis(
                "C2R_DIAG_SAME_ITEM_RANDOM", tree=self.tree, node_ids=self.ids
            )

    def test_unknown_arm_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_arm_diagnosis("A3", tree=self.tree, node_ids=self.ids)

    def test_audit_dict_embeds_c2r_sample(self) -> None:
        diag = resolve_arm_diagnosis(
            "C2R_DIAG_SAME_ITEM_RANDOM",
            tree=self.tree,
            node_ids=self.ids,
            policy=self.policy,
            seed=5,
        )
        record = diag.to_dict()
        self.assertEqual(record["arm_spec_id"], "C2R_DIAG_SAME_ITEM_RANDOM")
        self.assertEqual(record["candidate_source"], "same_item_valid")
        self.assertIsNotNone(record["c2r_sample"])
        self.assertEqual(record["c2r_sample"]["seed"], 5)
        self.assertIsNone(record["status"])

    def test_c2c_reports_strategy_not_executable_when_c_is_disabled(self) -> None:
        policy = RollbackPolicy(
            allow_parent_rollback=True,
            allow_decomposition=True,
            allow_reelaboration=False,
        )
        diag = resolve_arm_diagnosis(
            "C2C_DIAG_FORCED_C",
            tree=self.tree,
            node_ids=self.ids,
            policy=policy,
            focus_node_id="child",
            reason_code="type_mismatch",
            strategy="C",
        )
        self.assertIsNone(diag.block)
        self.assertEqual(diag.strategy, "C")
        self.assertEqual(diag.status, "strategy_not_executable")

    def test_c2c_renders_forced_c_when_c_is_available(self) -> None:
        diag = resolve_arm_diagnosis(
            "C2C_DIAG_FORCED_C",
            tree=self.tree,
            node_ids=self.ids,
            policy=self.policy,
            focus_node_id="child",
            reason_code="domain_missing",
            strategy="B",
        )
        self.assertTrue(diag.block.endswith("/C"))
        self.assertIsNone(diag.status)


if __name__ == "__main__":
    unittest.main()
