from __future__ import annotations

import unittest

from mathlang.c2r_sampler import (
    CANDIDATE_SOURCE,
    STATUS_POOL_EMPTY,
    STATUS_SAMPLED,
    eligible_nodes,
    legal_joint_pairs,
    sample_many,
    sample_same_item_random,
)
from mathlang.critic_rollback import RollbackPolicy
from mathlang.diagnosis_policy import MECHANISM_REASON_CODES
from mathlang.intent_ir import FormalHint, IntentNode, IntentTree, SourceSpan


def _span() -> SourceSpan:
    return SourceSpan(
        doc_id="fake", start_line=1, start_col=1, end_line=1, end_col=2,
        text="x", synthetic=True,
    )


def _node(
    node_id: str,
    parent_id: str | None = None,
    *,
    kind: str = "claim",
    atomic: bool = False,
    decomposable: bool | None = None,
    attempts: int = 0,
) -> IntentNode:
    metadata: dict[str, object] = {}
    if atomic:
        metadata["atomic"] = True
    if decomposable is not None:
        metadata["decomposable"] = decomposable
    if attempts:
        metadata["reelaboration_attempts"] = attempts
    return IntentNode(
        id=node_id,
        kind=kind,
        role=node_id,
        summary=node_id,
        source_span=_span(),
        formal_hint=FormalHint(),
        parent_id=parent_id,
        metadata=metadata,
    )


def build_tree(*nodes: IntentNode) -> IntentTree:
    mapping = {node.id: node for node in nodes}
    for node in nodes:
        if node.parent_id is not None:
            mapping[node.parent_id].children_ids.append(node.id)
    return IntentTree(root_id=nodes[0].id, nodes=mapping)


def child_tree(**child_kwargs) -> IntentTree:
    return build_tree(_node("root"), _node("child", "root", **child_kwargs))


class LegalJointPairTests(unittest.TestCase):
    def test_default_policy_pairs_follow_s1_execution_order(self) -> None:
        tree = child_tree()
        pairs = legal_joint_pairs(tree.nodes["child"], RollbackPolicy())
        self.assertEqual(
            pairs,
            (
                ("syntax_error", "C"),
                ("unknown_symbol", "C"),
                ("type_mismatch", "C"),
                ("tactic_failure", "C"),
                ("domain_missing", "B"),
                ("quantifier_scope", "B"),
                ("conclusion_mismatch", "B"),
                ("parent_intent_conflict", "A"),
                ("theorem_structure", "C"),
            ),
        )
        # Exactly the nine mechanism reasons, in frozen order, and no extras.
        self.assertEqual(tuple(reason for reason, _ in pairs), MECHANISM_REASON_CODES)

    def test_root_forces_parent_conflict_to_c_and_keeps_domain_decomposable(self) -> None:
        tree = build_tree(_node("root"))
        by_reason = dict(legal_joint_pairs(tree.nodes["root"], RollbackPolicy()))
        self.assertEqual(by_reason["parent_intent_conflict"], "C")
        # A root claim is still decomposable, so domain still routes to B.
        self.assertEqual(by_reason["domain_missing"], "B")

    def test_non_decomposable_node_never_pairs_domain_with_b(self) -> None:
        tree = child_tree(decomposable=False)
        pairs = legal_joint_pairs(tree.nodes["child"], RollbackPolicy())
        by_reason = dict(pairs)
        self.assertEqual(len(by_reason), len(MECHANISM_REASON_CODES))
        self.assertEqual(by_reason["domain_missing"], "C")
        self.assertEqual(by_reason["quantifier_scope"], "C")
        self.assertEqual(by_reason["conclusion_mismatch"], "C")
        self.assertNotIn(("domain_missing", "B"), pairs)
        # A non-root node still legitimately routes parent conflict to A.
        self.assertEqual(by_reason["parent_intent_conflict"], "A")

    def test_disabled_parent_rollback_routes_parent_conflict_to_c(self) -> None:
        tree = child_tree()
        policy = RollbackPolicy(allow_parent_rollback=False)
        by_reason = dict(legal_joint_pairs(tree.nodes["child"], policy))
        self.assertEqual(by_reason["parent_intent_conflict"], "C")
        # Disabling A only removes A; the pool is still complete via forced C.
        self.assertEqual(len(by_reason), len(MECHANISM_REASON_CODES))

    def test_budget_exhausted_uses_parent_before_c(self) -> None:
        tree = child_tree(attempts=RollbackPolicy().max_reelaboration_attempts)
        by_reason = dict(legal_joint_pairs(tree.nodes["child"], RollbackPolicy()))
        self.assertEqual(by_reason["syntax_error"], "A")
        self.assertEqual(by_reason["domain_missing"], "A")


class SamplingTests(unittest.TestCase):
    def test_pool_is_empty_when_no_strategy_is_enabled(self) -> None:
        tree = child_tree()
        policy = RollbackPolicy(
            allow_parent_rollback=False,
            allow_decomposition=False,
            allow_reelaboration=False,
        )
        self.assertEqual(eligible_nodes(tree, policy), ())
        sample = sample_same_item_random(tree, policy, seed=1)
        self.assertEqual(sample.status, STATUS_POOL_EMPTY)
        self.assertIsNone(sample.node_id)
        self.assertIsNone(sample.reason_code)
        self.assertIsNone(sample.strategy)
        self.assertEqual(sample.node_pool, ())
        self.assertEqual(sample.joint_pair_pool, ())
        self.assertEqual(sample.candidate_source, CANDIDATE_SOURCE)
        self.assertFalse(sample.random_collision)

    def test_same_seed_is_reproducible_and_pairs_are_always_legal(self) -> None:
        tree = child_tree()
        policy = RollbackPolicy()
        first = sample_same_item_random(tree, policy, seed=20261202)
        again = sample_same_item_random(tree, policy, seed=20261202)
        self.assertEqual(first, again)
        legal = set(legal_joint_pairs(tree.nodes[first.node_id], policy))
        self.assertIn((first.reason_code, first.strategy), legal)

    def test_every_draw_stays_inside_the_chosen_node_legal_set(self) -> None:
        tree = build_tree(
            _node("root"),
            _node("child", "root"),
            _node("leaf", "child", decomposable=False),
        )
        policy = RollbackPolicy()
        for seed in range(500):
            sample = sample_same_item_random(tree, policy, seed=seed)
            self.assertEqual(sample.status, STATUS_SAMPLED)
            self.assertEqual(sample.candidate_source, CANDIDATE_SOURCE)
            legal = set(legal_joint_pairs(tree.nodes[sample.node_id], policy))
            self.assertIn((sample.reason_code, sample.strategy), legal)
            # Illegal-for-node combos must never leak through.
            if sample.node_id == "root":
                self.assertNotEqual(
                    (sample.reason_code, sample.strategy),
                    ("parent_intent_conflict", "A"),
                )
            if sample.node_id == "leaf":
                self.assertNotEqual(
                    (sample.reason_code, sample.strategy),
                    ("domain_missing", "B"),
                )

    def test_node_and_pair_are_uniform(self) -> None:
        tree = build_tree(_node("root"), _node("child", "root"))
        policy = RollbackPolicy()
        total = 9000
        samples = sample_many(tree, policy, seeds=range(total))
        node_counts: dict[str, int] = {}
        per_node_pairs: dict[str, dict[tuple[str, str], int]] = {}
        for sample in samples:
            node_counts[sample.node_id] = node_counts.get(sample.node_id, 0) + 1
            bucket = per_node_pairs.setdefault(sample.node_id, {})
            key = (sample.reason_code, sample.strategy)
            bucket[key] = bucket.get(key, 0) + 1
        # Stage 1: node uniform over the two eligible nodes.
        self.assertEqual(set(node_counts), {"root", "child"})
        for count in node_counts.values():
            self.assertGreaterEqual(count, 4000)
            self.assertLessEqual(count, 5000)
        # Stage 2: within each node, all nine pairs are roughly uniform.
        for node_id, bucket in per_node_pairs.items():
            self.assertEqual(len(bucket), 9, node_id)
            expected = node_counts[node_id] / 9
            for count in bucket.values():
                self.assertGreaterEqual(count, expected * 0.7)
                self.assertLessEqual(count, expected * 1.3)

    def test_collision_is_recorded_without_resampling(self) -> None:
        tree = child_tree()
        policy = RollbackPolicy()
        baseline = sample_same_item_random(tree, policy, seed=7)
        matched = sample_same_item_random(
            tree, policy, seed=7,
            c2_diagnosis=(baseline.reason_code, baseline.strategy),
        )
        # The draw is identical: a collision never triggers a redraw.
        self.assertEqual(
            (matched.node_id, matched.reason_code, matched.strategy),
            (baseline.node_id, baseline.reason_code, baseline.strategy),
        )
        self.assertTrue(matched.random_collision)
        self.assertFalse(baseline.random_collision)

        different = ("theorem_structure", "C")
        if (baseline.reason_code, baseline.strategy) == different:
            different = ("syntax_error", "C")
        other = sample_same_item_random(tree, policy, seed=7, c2_diagnosis=different)
        self.assertEqual(
            (other.node_id, other.reason_code, other.strategy),
            (baseline.node_id, baseline.reason_code, baseline.strategy),
        )
        self.assertFalse(other.random_collision)

    def test_hypothesis_missing_alias_counts_as_type_mismatch_collision(self) -> None:
        tree = child_tree()
        policy = RollbackPolicy()
        seed = next(
            s
            for s in range(200)
            if (lambda sample: (sample.reason_code, sample.strategy))(
                sample_same_item_random(tree, policy, seed=s)
            )
            == ("type_mismatch", "C")
        )
        sample = sample_same_item_random(
            tree, policy, seed=seed, c2_diagnosis=("hypothesis_missing", "C")
        )
        self.assertEqual((sample.reason_code, sample.strategy), ("type_mismatch", "C"))
        self.assertTrue(sample.random_collision)

    def test_no_cross_task_sampling(self) -> None:
        tree_a = build_tree(_node("a.root"), _node("a.child", "a.root"))
        tree_b = build_tree(_node("b.root"), _node("b.child", "b.root"))
        for seed in range(200):
            sample = sample_same_item_random(tree_a, RollbackPolicy(), seed=seed)
            self.assertIn(sample.node_id, tree_a.nodes)
            self.assertNotIn(sample.node_id, tree_b.nodes)

    def test_audit_record_exposes_pools_and_sizes(self) -> None:
        tree = child_tree()
        sample = sample_same_item_random(tree, RollbackPolicy(), seed=3)
        record = sample.to_dict()
        self.assertEqual(record["status"], STATUS_SAMPLED)
        self.assertEqual(record["candidate_source"], "same_item_valid")
        self.assertEqual(record["node_pool"], ["root", "child"])
        self.assertEqual(record["node_pool_size"], 2)
        self.assertEqual(record["joint_pair_pool_size"], 9)
        self.assertEqual(
            [pair["reason_code"] for pair in record["joint_pair_pool"]],
            list(MECHANISM_REASON_CODES),
        )
        self.assertEqual(record["seed"], 3)
        self.assertIn("random_collision", record)


if __name__ == "__main__":
    unittest.main()
