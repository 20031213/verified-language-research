from __future__ import annotations

import json
import unittest
from pathlib import Path

from mathlang import (
    Evidence,
    FormalHint,
    IntentNode,
    IntentTree,
    Obligation,
    RollbackPolicy,
    SourceSpan,
    assess_node,
    localize_failure,
    rollback,
)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def load(name: str) -> IntentTree:
    return IntentTree.from_json((EXAMPLES / name).read_text(encoding="utf-8"))


def build_semantic_root() -> IntentTree:
    root = IntentNode(
        id="claim.semantic",
        kind="claim",
        role="theorem_statement",
        summary="A claim with independent semantic ambiguities",
        source_span=SourceSpan("doc", 1, 1, 1, 20, "对任意自然数 n，存在素数 p > n。"),
        formal_hint=FormalHint(level="ambiguous"),
        obligations=[
            Obligation(
                id="obl.semantic.domain",
                kind="domain_resolution",
                description="Resolve the natural number domain",
                status="open",
                severity="blocking",
                owner="critic",
            ),
            Obligation(
                id="obl.semantic.quantifier",
                kind="quantifier_scope",
                description="Resolve quantifier scope",
                status="open",
                severity="blocking",
                owner="critic",
            ),
        ],
        confidence=0.40,
        status="fallback_required",
    )
    return IntentTree(root_id=root.id, nodes={root.id: root})


class CriticRollbackTests(unittest.TestCase):
    def test_high_confidence_tree_needs_no_rollback(self) -> None:
        tree = load("infinite_primes_high_confidence.json")
        result = rollback(tree, tree.root_id)
        self.assertEqual(result.status, "resolved")
        self.assertEqual(result.events, [])
        self.assertNotIn("rollback_trace", tree.metadata)

    def test_low_confidence_semantic_tree_uses_decomposition(self) -> None:
        tree = build_semantic_root()
        before_children = list(tree.nodes[tree.root_id].children_ids)
        result = rollback(tree, tree.root_id)

        self.assertEqual(result.status, "awaiting_child_refinement")
        self.assertEqual(result.events[-1].strategy, "B")
        self.assertGreater(len(tree.nodes[tree.root_id].children_ids), len(before_children))
        self.assertEqual(tree.nodes[tree.root_id].status, "needs_refinement")
        self.assertEqual(len(tree.metadata["rollback_trace"]), 1)
        self.assertTrue(
            any(
                item.kind == "recomposition"
                for item in tree.nodes[tree.root_id].obligations
            )
        )

    def test_low_confidence_example_localizes_to_atomic_ambiguity(self) -> None:
        tree = load("infinite_primes_low_confidence.json")
        result = rollback(tree, tree.root_id)
        self.assertEqual(result.status, "awaiting_reelaboration")
        self.assertEqual(result.events[-1].strategy, "C")
        self.assertEqual(result.focus_node_id, "ambiguity.natural_domain")

    def test_lean_type_error_uses_targeted_reelaboration(self) -> None:
        tree = load("infinite_primes_high_confidence.json")
        root = tree.nodes[tree.root_id]
        root.evidence.append(
            Evidence(
                id="evd.test.lean",
                kind="lean_compile",
                status="fail",
                produced_by="lean4",
                artifact="lean-error-001",
                details="type mismatch at p > n",
                score=0.0,
            )
        )

        result = rollback(tree, root.id)
        self.assertEqual(result.status, "awaiting_reelaboration")
        self.assertEqual(result.events[-1].strategy, "C")
        self.assertEqual(root.metadata["reelaboration_attempts"], 1)
        re_elaboration = next(
            item for item in root.obligations if item.kind == "reelaboration"
        )
        self.assertTrue(
            any("lean_compile_error" in item for item in re_elaboration.diagnostics)
        )
        self.assertTrue(
            any(item.kind == "reelaboration_request" for item in root.evidence)
        )

    def test_lean_failures_emit_specific_reason_codes(self) -> None:
        cases = (
            ("error: unexpected token 'in'; expected ','", "syntax_error"),
            ("Unknown constant `Nat.PrimeDoesNotExist`", "unknown_symbol"),
            ("type mismatch at p > n", "type_mismatch"),
            ("hypothesis is missing: invalid field `h`", "hypothesis_missing"),
        )
        for index, (details, expected_code) in enumerate(cases):
            with self.subTest(expected_code=expected_code):
                tree = load("infinite_primes_high_confidence.json")
                root = tree.nodes[tree.root_id]
                root.evidence.append(
                    Evidence(
                        id=f"evd.test.classified.{index}",
                        kind="lean_typecheck",
                        status="fail",
                        produced_by="lean4",
                        artifact=f"lean-error-{index}",
                        details=details,
                        score=0.0,
                    )
                )

                result = rollback(tree, tree.root_id)

                self.assertEqual(result.events[-1].strategy, "C")
                self.assertEqual(result.events[-1].reason_code, expected_code)

    def test_parent_intent_conflict_rolls_back_to_parent(self) -> None:
        tree = load("infinite_primes_high_confidence.json")
        child = tree.nodes["definition.natural"]
        child.evidence.append(
            Evidence(
                id="evd.test.parent_conflict",
                kind="critic_semantic_check",
                status="fail",
                produced_by="critic",
                artifact="critic-parent-conflict",
                details="parent intent conflict: parent uses positive integers",
                score=0.2,
            )
        )

        result = rollback(tree, tree.root_id)
        self.assertEqual(result.events[-1].strategy, "A")
        self.assertEqual(result.focus_node_id, tree.root_id)
        self.assertEqual(child.status, "blocked")
        self.assertEqual(child.metadata["rolled_back_to"], tree.root_id)
        self.assertTrue(
            any(item.kind == "rollback_review" for item in tree.nodes[tree.root_id].obligations)
        )

    def test_exhausted_root_reelaboration_falls_back_to_c(self) -> None:
        tree = load("infinite_primes_high_confidence.json")
        root = tree.nodes[tree.root_id]
        root.metadata["reelaboration_attempts"] = 2
        root.evidence.append(
            Evidence(
                id="evd.test.lean.retry",
                kind="lean_compile",
                status="fail",
                produced_by="lean4",
                artifact="lean-error-retry",
                details="repeated type mismatch",
                score=0.0,
            )
        )

        result = rollback(tree, root.id, RollbackPolicy(max_reelaboration_attempts=2))
        self.assertEqual(result.events[-1].strategy, "C")
        self.assertEqual(result.status, "awaiting_reelaboration")

    def test_failure_is_localized_to_deepest_child(self) -> None:
        tree = load("infinite_primes_high_confidence.json")
        child = tree.nodes["domain_constraint.natural_includes_zero"]
        child.confidence = 0.2
        focus = localize_failure(tree, tree.root_id)
        self.assertEqual(focus, child.id)

        result = rollback(tree, tree.root_id)
        self.assertEqual(result.events[-1].node_id, child.id)
        self.assertNotEqual(result.events[-1].node_id, tree.root_id)

    def test_rollback_trace_is_json_serializable_and_auditable(self) -> None:
        tree = build_semantic_root()
        result = rollback(tree, tree.root_id)
        event = result.events[-1]
        payload = event.to_dict()

        self.assertEqual(payload["strategy"], "B")
        self.assertIn("before_status", payload)
        self.assertIn("after_status", payload)
        self.assertIn("before_confidence", payload)
        self.assertIn("after_confidence", payload)
        self.assertTrue(payload["children_added"])
        self.assertTrue(payload["obligation_ids"])
        json.dumps(tree.metadata["rollback_trace"], ensure_ascii=False)

    def test_blocking_semantic_obligation_prevents_lowering(self) -> None:
        tree = load("infinite_primes_high_confidence.json")
        root = tree.nodes[tree.root_id]
        root.obligations.append(
            Obligation(
                id="obl.test.semantic",
                kind="quantifier_scope",
                description="quantifier scope must be rechecked",
                status="open",
                severity="blocking",
                owner="critic",
            )
        )
        assessment = assess_node(tree, root.id)
        self.assertTrue(assessment.has_blocking_obligation)
        self.assertFalse(tree.can_lower(root.id))


if __name__ == "__main__":
    unittest.main()
