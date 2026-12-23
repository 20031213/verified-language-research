from __future__ import annotations

import unittest
from collections.abc import Sequence
from typing import Any

from mathlang.autoformalize import Candidate, run_autoformalization
from mathlang.intent_ir import (
    Evidence,
    FormalHint,
    IntentNode,
    IntentTree,
    Obligation,
    SourceSpan,
)
from mathlang.lean_verify import LeanVerificationResult


PROBLEM = {"name": "identity", "informal_statement": "For every real x, x equals x."}
SOURCE = "import Mathlib\n\ntheorem identity (x : ℝ) : x = x := by rfl\n"


class SingleCandidateProvider:
    name = "fixture_provider"

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        return Candidate(SOURCE, confidence=0.95, provider=self.name)


class AcceptingVerifier:
    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        return LeanVerificationResult(
            ok=True,
            returncode=0,
            timed_out=False,
            duration_sec=0.01,
        )


def source_span() -> SourceSpan:
    return SourceSpan(
        doc_id="fixture/identity",
        start_line=1,
        start_col=1,
        end_line=1,
        end_col=len(PROBLEM["informal_statement"]) + 1,
        text=PROBLEM["informal_statement"],
    )


def parent_conflict_tree() -> IntentTree:
    parent = IntentNode(
        id="claim.identity",
        kind="claim",
        role="formalization_root",
        summary=PROBLEM["informal_statement"],
        source_span=source_span(),
        formal_hint=FormalHint(
            level="TYPED_SPEC",
            type_signature="∀ x : ℝ, x = x",
            lean_fragment=SOURCE,
        ),
        confidence=0.90,
        status="ready_to_lower",
        children_ids=["proof.identity.equality"],
        metadata={"atomic": True},
    )
    child = IntentNode(
        id="proof.identity.equality",
        kind="proof_obligation",
        role="equality_proof",
        summary="Prove reflexive equality without changing the parent intent",
        source_span=source_span(),
        formal_hint=FormalHint(level="typed", lean_fragment=SOURCE),
        evidence=[
            Evidence(
                id="evd.fixture.parent_conflict",
                kind="critic_semantic_review",
                status="fail",
                produced_by="fixture_critic",
                artifact="parent-conflict-review",
                details="parent intent conflict",
                score=0.2,
            )
        ],
        confidence=0.20,
        status="needs_refinement",
        parent_id=parent.id,
    )
    return IntentTree(root_id=parent.id, nodes={parent.id: parent, child.id: child})


def decomposable_semantic_tree() -> IntentTree:
    root = IntentNode(
        id="claim.identity",
        kind="claim",
        role="formalization_root",
        summary=PROBLEM["informal_statement"],
        source_span=source_span(),
        formal_hint=FormalHint(
            level="TYPED_SPEC",
            type_signature="∀ x : ℝ, x = x",
            lean_fragment=SOURCE,
        ),
        obligations=[
            Obligation(
                id="obl.fixture.semantic_equivalence",
                kind="semantic_equivalence",
                description="Check the mapping from the informal claim to the Lean proposition",
                status="blocked",
                severity="blocking",
                owner="semantic_critic",
            ),
            Obligation(
                id="obl.fixture.quantifier_scope",
                kind="quantifier_scope",
                description="Resolve the universal quantifier independently",
                status="open",
                severity="blocking",
                owner="semantic_critic",
            ),
        ],
        evidence=[
            Evidence(
                id="evd.fixture.multiple_obligations",
                kind="critic_semantic_review",
                status="fail",
                produced_by="fixture_critic",
                artifact="semantic-decomposition-review",
                details="Multiple independent quantifier and premise obligations require verification",
                score=0.3,
            )
        ],
        confidence=0.40,
        status="needs_refinement",
        metadata={"atomic": False, "decomposable": True},
    )
    return IntentTree(root_id=root.id, nodes={root.id: root})


class RollbackPipelineFixtureTests(unittest.TestCase):
    def assert_complete_event(self, event: dict[str, Any]) -> None:
        self.assertIn(event["strategy"], {"A", "B", "C"})
        self.assertIsInstance(event["before_confidence"], float)
        self.assertIsInstance(event["after_confidence"], float)
        self.assertIsInstance(event["children_added"], list)
        self.assertTrue(event["obligation_ids"])
        self.assertTrue(event["evidence_ids"])

    def test_parent_intent_conflict_naturally_rolls_back_with_strategy_a(self) -> None:
        tree = parent_conflict_tree()

        record = run_autoformalization(
            PROBLEM,
            provider=SingleCandidateProvider(),
            verifier=AcceptingVerifier(),
            initial_tree=tree,
            max_attempts=1,
            enable_symbol_prevalidation=False,
        )

        events = [
            event
            for attempt in record["attempt_log"]
            for event in attempt["rollback"]
        ]
        self.assertTrue(any(event["strategy"] == "A" for event in events))
        event = next(event for event in events if event["strategy"] == "A")
        self.assert_complete_event(event)
        self.assertEqual(event["node_id"], "proof.identity.equality")
        self.assertEqual(event["focus_after"], "claim.identity")
        self.assertEqual(record["rollback_trace"][0], event)
        parent = record["final_tree"]["nodes"]["claim.identity"]
        child = record["final_tree"]["nodes"]["proof.identity.equality"]
        self.assertEqual(parent["status"], "needs_refinement")
        self.assertEqual(child["status"], "blocked")
        self.assertTrue(
            any(item["kind"] == "rollback_review" for item in parent["obligations"])
        )

    def test_blocking_semantic_obligations_naturally_decompose_with_strategy_b(self) -> None:
        tree = decomposable_semantic_tree()

        record = run_autoformalization(
            PROBLEM,
            provider=SingleCandidateProvider(),
            verifier=AcceptingVerifier(),
            initial_tree=tree,
            max_attempts=1,
            enable_symbol_prevalidation=False,
        )

        events = [
            event
            for attempt in record["attempt_log"]
            for event in attempt["rollback"]
        ]
        self.assertEqual([event["strategy"] for event in events], ["B"])
        event = events[0]
        self.assert_complete_event(event)
        self.assertGreaterEqual(len(event["children_added"]), 2)
        self.assertEqual(record["status"], "awaiting_child_refinement")
        root = record["final_tree"]["nodes"]["claim.identity"]
        self.assertGreaterEqual(len(root["children_ids"]), 2)
        for child_id in event["children_added"]:
            child = record["final_tree"]["nodes"][child_id]
            self.assertEqual(child["parent_id"], root["id"])
            self.assertTrue(child["obligations"])
        self.assertEqual(record["rollback_trace"][0], event)


if __name__ == "__main__":
    unittest.main()
