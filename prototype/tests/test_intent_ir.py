from __future__ import annotations

import json
import unittest
from pathlib import Path

from mathlang.intent_ir import (
    Evidence,
    FormalHint,
    IntentNode,
    IntentTree,
    Obligation,
    SourceSpan,
)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
REQUIRED_NODE_FIELDS = {
    "id",
    "kind",
    "role",
    "summary",
    "source_span",
    "formal_hint",
    "obligations",
    "evidence",
    "confidence",
    "parent_id",
    "children_ids",
    "status",
}


class IntentIRTests(unittest.TestCase):
    def load_example(self, name: str) -> IntentTree:
        return IntentTree.from_json((EXAMPLES / name).read_text(encoding="utf-8"))

    def test_high_confidence_root_can_lower_to_lean(self) -> None:
        tree = self.load_example("infinite_primes_high_confidence.json")
        self.assertTrue(tree.can_lower(tree.root_id))
        self.assertFalse(tree.requires_fallback(tree.root_id))
        self.assertEqual(tree.nodes[tree.root_id].formal_hint.target, "lean4")
        self.assertIn("Nat.Prime", tree.nodes[tree.root_id].formal_hint.lean_fragment)

    def test_low_confidence_root_triggers_fallback(self) -> None:
        tree = self.load_example("infinite_primes_low_confidence.json")
        self.assertFalse(tree.can_lower(tree.root_id))
        self.assertTrue(tree.requires_fallback(tree.root_id))
        self.assertEqual(tree.nodes[tree.root_id].status, "fallback_required")
        self.assertTrue(tree.nodes[tree.root_id].blocking_obligations)
        self.assertTrue(tree.nodes[tree.root_id].has_failed_evidence)

    def test_every_example_node_has_required_fields(self) -> None:
        for name in (
            "infinite_primes_high_confidence.json",
            "infinite_primes_low_confidence.json",
        ):
            data = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
            for node_id, node in data["nodes"].items():
                with self.subTest(example=name, node=node_id):
                    self.assertTrue(REQUIRED_NODE_FIELDS <= set(node))
                    self.assertIn("text", node["source_span"])
                    self.assertIn("level", node["formal_hint"])
                    self.assertIsInstance(node["obligations"], list)
                    self.assertIsInstance(node["evidence"], list)
                    self.assertGreaterEqual(node["confidence"], 0.0)
                    self.assertLessEqual(node["confidence"], 1.0)

    def test_tree_is_semantic_decomposition_not_source_ast(self) -> None:
        tree = self.load_example("infinite_primes_high_confidence.json")
        kinds = {node.kind for node in tree.walk()}
        self.assertIn("definition", kinds)
        self.assertIn("proof_obligation", kinds)
        self.assertIn("domain_constraint", kinds)
        self.assertIn("lowering_obligation", kinds)
        self.assertFalse(kinds & {"binary", "call", "literal", "if"})

    def test_json_roundtrip_preserves_tree(self) -> None:
        for name in (
            "infinite_primes_high_confidence.json",
            "infinite_primes_low_confidence.json",
        ):
            tree = self.load_example(name)
            restored = IntentTree.from_json(tree.to_json())
            self.assertEqual(restored.to_dict(), tree.to_dict())

    def test_parent_child_consistency_is_enforced(self) -> None:
        tree = self.load_example("infinite_primes_high_confidence.json")
        child = tree.nodes["definition.natural"]
        tree.nodes[tree.root_id].children_ids.remove(child.id)
        with self.assertRaises(ValueError):
            tree.validate()

    def test_confidence_range_is_enforced(self) -> None:
        source = SourceSpan("doc", 1, 1, 1, 2, "x")
        with self.assertRaises(ValueError):
            IntentNode(
                id="n1",
                kind="ambiguity",
                role="test",
                summary="test",
                source_span=source,
                formal_hint=FormalHint(),
                confidence=1.1,
            )

    def test_blocking_obligation_prevents_lowering(self) -> None:
        tree = self.load_example("infinite_primes_high_confidence.json")
        root = tree.nodes[tree.root_id]
        root.obligations.append(
            Obligation(
                id="obl.test.blocking",
                kind="domain_resolution",
                description="blocking test obligation",
                status="open",
                severity="blocking",
            )
        )
        self.assertFalse(tree.can_lower(root.id))
        self.assertTrue(tree.requires_fallback(root.id))

    def test_superseded_failure_does_not_block_lowering(self) -> None:
        tree = self.load_example("infinite_primes_high_confidence.json")
        root = tree.nodes[tree.root_id]
        root.evidence.append(
            Evidence(
                id="evd.test.old_fail",
                kind="critic_semantic_check",
                status="fail",
                produced_by="critic",
                artifact="old-report",
                score=0.2,
            )
        )
        self.assertFalse(tree.can_lower(root.id))

        root.evidence[-1].active = False
        root.evidence[-1].superseded_by = "evd.test.new_pass"
        self.assertTrue(tree.can_lower(root.id))

    def test_failed_critic_evidence_prevents_lowering(self) -> None:
        tree = self.load_example("infinite_primes_high_confidence.json")
        root = tree.nodes[tree.root_id]
        root.evidence.append(
            Evidence(
                id="evd.test.fail",
                kind="critic_semantic_check",
                status="fail",
                produced_by="critic",
                artifact="test-report",
                score=0.2,
            )
        )
        self.assertFalse(tree.can_lower(root.id))
        self.assertTrue(tree.requires_fallback(root.id))


if __name__ == "__main__":
    unittest.main()
