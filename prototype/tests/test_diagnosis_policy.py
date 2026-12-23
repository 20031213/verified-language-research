from __future__ import annotations

import unittest

from mathlang.critic_rollback import (
    Diagnostic,
    FailureAssessment,
    RollbackPolicy,
    candidate_reason_pool,
    choose_strategy,
    strategy_set,
)
from mathlang.intent_ir import FormalHint, IntentNode, IntentTree, SourceSpan


def make_tree(*, root: bool = False, decomposable: bool = True) -> IntentTree:
    span = SourceSpan(
        doc_id="fake", start_line=1, start_col=1, end_line=1, end_col=2,
        text="x", synthetic=True,
    )
    root_node = IntentNode(
        id="intent.root",
        kind="claim",
        role="root",
        summary="root",
        source_span=span,
        formal_hint=FormalHint(),
        metadata={"atomic": not decomposable},
    )
    child = IntentNode(
        id="intent.child",
        kind="claim",
        role="child",
        summary="child",
        source_span=span,
        formal_hint=FormalHint(),
        parent_id=root_node.id,
        metadata={"atomic": not decomposable},
    )
    if not root:
        root_node.children_ids = [child.id]
    nodes = {root_node.id: root_node}
    if not root:
        nodes[child.id] = child
    return IntentTree(root_id=root_node.id, nodes=nodes)


def assessment(code: str, message: str) -> FailureAssessment:
    return FailureAssessment(
        node_id="intent.child",
        diagnostics=[Diagnostic(code, message, "fake", "intent.child")],
    )


class DiagnosisPolicyTests(unittest.TestCase):
    def test_semantic_default_falls_back_to_c_on_non_decomposable_node(self) -> None:
        tree = make_tree(decomposable=False)
        node = tree.nodes["intent.child"]
        self.assertEqual(
            strategy_set("domain_missing", node, RollbackPolicy()), ("C",)
        )
        self.assertEqual(
            choose_strategy(
                tree,
                node.id,
                assessment("critic_semantic_error", "domain is missing"),
                RollbackPolicy(),
            ),
            "C",
        )

    def test_parent_conflict_falls_back_to_c_at_root(self) -> None:
        tree = make_tree(root=True)
        node = tree.nodes["intent.root"]
        self.assertEqual(
            strategy_set("parent_intent_conflict", node, RollbackPolicy()), ("C",)
        )

    def test_local_budget_exhaustion_uses_parent_then_c_at_root(self) -> None:
        child_tree = make_tree()
        child = child_tree.nodes["intent.child"]
        child.metadata["reelaboration_attempts"] = 2
        self.assertEqual(
            strategy_set("syntax_error", child, RollbackPolicy()), ("A",)
        )
        root_tree = make_tree(root=True)
        root = root_tree.nodes["intent.root"]
        root.metadata["reelaboration_attempts"] = 2
        self.assertEqual(
            strategy_set("syntax_error", root, RollbackPolicy()), ("C",)
        )

    def test_candidate_pool_excludes_non_mechanism_codes_and_unavailable_branches(self) -> None:
        tree = make_tree(decomposable=False)
        pool = candidate_reason_pool(
            tree, "intent.child", RollbackPolicy(allow_reelaboration=False)
        )
        self.assertEqual(pool, ["parent_intent_conflict"])
        pool = candidate_reason_pool(tree, "intent.child", RollbackPolicy())
        self.assertNotIn("infrastructure_error", pool)
        self.assertNotIn("generation_truncated", pool)
        self.assertIn("domain_missing", pool)  # B-on-nondecomposable falls back to C.
        self.assertIn("syntax_error", pool)
        self.assertIn("parent_intent_conflict", pool)

    def test_hypothesis_is_specific_but_uses_frozen_type_strategy_row(self) -> None:
        tree = make_tree()
        selected = choose_strategy(
            tree,
            "intent.child",
            assessment("lean_compile_error", "hypothesis is missing"),
            RollbackPolicy(),
        )
        self.assertEqual(selected, "C")


if __name__ == "__main__":
    unittest.main()
