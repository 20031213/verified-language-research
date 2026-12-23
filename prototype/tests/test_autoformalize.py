from __future__ import annotations

import json
import os
import tempfile
import unittest
from collections.abc import Sequence
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from mathlang.autoformalize import (
    AlgebraExpansionProvider,
    Candidate,
    run_autoformalization,
)
from mathlang.critic_rollback import rollback
from mathlang.intent_ir import Evidence, IntentTree
from mathlang.cli import (
    DEFAULT_AUTO_OUTPUT,
    DEFAULT_SMOKE_OUTPUT,
    DEFAULT_WORK_DIR,
    main,
)
from mathlang.lean_verify import LeanEnvironmentError, LeanVerificationResult


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets" / "minif2f_smoke.jsonl"
TMP_ROOT = Path(os.environ.get("MATHLANG_TEST_TMP", "F:/wb_tmp"))


class CliExperimentPathTests(unittest.TestCase):
    def test_default_experiment_outputs_stay_inside_workspace(self) -> None:
        self.assertEqual(DEFAULT_WORK_DIR, ROOT / "results" / "mathlang_lean")
        self.assertEqual(
            DEFAULT_SMOKE_OUTPUT,
            ROOT / "results" / "minif2f_smoke_results.jsonl",
        )
        self.assertEqual(
            DEFAULT_AUTO_OUTPUT,
            ROOT / "results" / "minif2f_autoformalization.json",
        )


class FakeVerifier:
    def __init__(self, ok: bool = True, stdout: str = "") -> None:
        self.ok = ok
        self.stdout = stdout
        self.calls: list[str] = []

    def find_missing_symbols(self, names: list[str]) -> set[str]:
        return set(names)

    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        self.calls.append(source)
        return LeanVerificationResult(
            ok=self.ok,
            returncode=0 if self.ok else 1,
            timed_out=False,
            duration_sec=0.01,
            stdout=self.stdout,
        )


class ScriptedProvider:
    name = "scripted_test"

    def __init__(self, candidates: list[Candidate]) -> None:
        self.candidates = iter(candidates)
        self.diagnostics_seen: list[tuple[str, ...]] = []

    def generate(
        self,
        problem: dict[str, object],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        self.diagnostics_seen.append(tuple(diagnostics))
        return next(self.candidates)


class ScriptedVerifier:
    name = "scripted_verifier"

    def __init__(self, outcomes: list[bool]) -> None:
        self.outcomes = iter(outcomes)
        self.calls: list[str] = []

    def find_missing_symbols(self, names: list[str]) -> set[str]:
        return set(names)

    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        self.calls.append(source)
        ok = next(self.outcomes)
        return LeanVerificationResult(
            ok=ok,
            returncode=0 if ok else 1,
            timed_out=False,
            duration_sec=0.01,
            stdout="" if ok else "Candidate.lean:1:1: error: scripted Lean failure",
        )


class AutoformalizationTests(unittest.TestCase):
    def test_rule_based_candidate_can_finish_one_audited_lean_loop(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": (
                "Expand the following expression: $7(3y+2)$ "
                "Show that it is 21y+14."
            ),
        }
        verifier = FakeVerifier()

        record = run_autoformalization(
            problem,
            provider=AlgebraExpansionProvider(),
            verifier=verifier,
        )

        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(record["provider"], "rule_based_algebra_expansion")
        self.assertIsNone(record["attempt_log"][0]["candidate"]["confidence"])
        self.assertEqual(
            record["attempt_log"][0]["candidate"]["confidence_source"],
            "not_reported",
        )
        self.assertIn("theorem mathd_algebra_182 (y : ℂ)", record["candidate_source"])
        self.assertIn("7 * (3 * y + 2) = 21 * y + 14", record["candidate_source"])
        self.assertEqual(len(verifier.calls), 1)
        root = record["final_tree"]["nodes"][record["final_tree"]["root_id"]]
        self.assertEqual(root["source_span"]["text"], problem["informal_statement"])
        self.assertEqual(root["formal_hint"]["target"], "lean4")
        self.assertEqual(root["status"], "verified")
        self.assertTrue(all(item["status"] == "discharged" for item in root["obligations"]))

    def test_diagnostic_terminal_flag_stops_retries(self) -> None:
        problem = {"name": "terminal", "informal_statement": "x equals x"}
        source = "import Mathlib\n\ntheorem terminal : True := by\n  sorry\n"
        provider = ScriptedProvider(
            [Candidate(source, None, "scripted"), Candidate(source, None, "scripted")]
        )
        verifier = FakeVerifier(ok=False)

        def hook(tree, problem, attempt, attempt_log):
            attempt_log["diagnostic_terminal"] = True
            return []

        record = run_autoformalization(
            problem,
            provider=provider,
            verifier=verifier,
            max_attempts=3,
            enable_critic=False,
            enable_rollback=False,
            enable_symbol_prevalidation=False,
            diagnostic_hook=hook,
        )
        self.assertEqual(record["status"], "exhausted")
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(len(provider.diagnostics_seen), 1)
        self.assertEqual(len(verifier.calls), 1)

    def test_initial_tree_is_a_decomposable_semantic_tree(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": (
                "Expand the following expression: $7(3y+2)$ "
                "Show that it is 21y+14."
            ),
        }
        source = (
            "import Mathlib\n\n"
            "theorem mathd_algebra_182 (y : ℂ) :\n"
            "  7 * (3 * y + 2) = 21 * y + 14 := by\n"
            "  ring\n"
        )

        record = run_autoformalization(
            problem,
            provider=ScriptedProvider([Candidate(source, 0.0, "scripted_test")]),
            verifier=FakeVerifier(),
            enable_symbol_prevalidation=False,
        )

        tree = record["final_tree"]
        root = tree["nodes"][tree["root_id"]]
        self.assertGreater(len(tree["nodes"]), 1)
        self.assertGreaterEqual(len(root["children_ids"]), 2)
        self.assertFalse(root["metadata"]["atomic"])
        for child_id in root["children_ids"]:
            child = tree["nodes"][child_id]
            self.assertEqual(child["parent_id"], root["id"])
        self.assertEqual(
            {tree["nodes"][child_id]["kind"] for child_id in root["children_ids"]},
            {"definition", "lowering_obligation"},
        )

    def test_generated_tree_can_reach_semantic_decomposition(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": (
                "Expand the following expression: $7(3y+2)$ "
                "Show that it is 21y+14."
            ),
        }
        source = (
            "import Mathlib\n\n"
            "theorem mathd_algebra_182 (y : ℂ) :\n"
            "  7 * (3 * y + 2) = 21 * y + 14 := by\n"
            "  ring\n"
        )
        record = run_autoformalization(
            problem,
            provider=ScriptedProvider([Candidate(source, 0.0, "scripted_test")]),
            verifier=FakeVerifier(),
            enable_symbol_prevalidation=False,
        )
        tree = IntentTree.from_dict(record["final_tree"])
        root = tree.nodes[tree.root_id]
        root.status = "needs_refinement"
        root.confidence = 0.4
        root.evidence.append(
            Evidence(
                id="evd.stage_a.semantic",
                kind="critic_semantic_review",
                status="fail",
                produced_by="critic",
                artifact="stage-a-semantic",
                details="definition domain conflicts with the source claim",
            )
        )

        result = rollback(tree, tree.root_id)

        self.assertEqual(result.status, "awaiting_child_refinement")
        self.assertEqual(result.events[-1].strategy, "B")
        self.assertTrue(result.events[-1].children_added)
        self.assertGreater(len(root.children_ids), 2)

    def test_generated_tree_can_reach_parent_rollback(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": (
                "Expand the following expression: $7(3y+2)$ "
                "Show that it is 21y+14."
            ),
        }
        source = (
            "import Mathlib\n\n"
            "theorem mathd_algebra_182 (y : ℂ) :\n"
            "  7 * (3 * y + 2) = 21 * y + 14 := by\n"
            "  ring\n"
        )
        record = run_autoformalization(
            problem,
            provider=ScriptedProvider([Candidate(source, 0.0, "scripted_test")]),
            verifier=FakeVerifier(),
            enable_symbol_prevalidation=False,
        )
        tree = IntentTree.from_dict(record["final_tree"])
        root = tree.nodes[tree.root_id]
        child = tree.nodes[root.children_ids[0]]
        child.status = "needs_refinement"
        child.confidence = 0.2
        child.evidence.append(
            Evidence(
                id="evd.stage_a.parent_conflict",
                kind="critic_semantic_review",
                status="fail",
                produced_by="critic",
                artifact="stage-a-parent-conflict",
                details="parent intent conflict: the root uses a different domain",
            )
        )

        result = rollback(tree, tree.root_id)

        self.assertEqual(result.status, "awaiting_reelaboration")
        self.assertEqual(result.events[-1].strategy, "A")
        self.assertEqual(result.focus_node_id, root.id)
        self.assertEqual(child.status, "blocked")

    def test_critic_rejection_rolls_back_and_reelaborates_before_lean(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": (
                "Expand the following expression: $7(3y+2)$ "
                "Show that it is 21y+14."
            ),
        }
        good_source = (
            "import Mathlib\n\n"
            "theorem mathd_algebra_182 (y : ℂ) :\n"
            "  7 * (3 * y + 2) = 21 * y + 14 := by\n"
            "  ring\n"
        )
        bad_source = good_source.replace("21 * y + 14", "21 * y + 15")
        provider = ScriptedProvider(
            [
                Candidate(bad_source, 0.95, "scripted_test"),
                Candidate(good_source, 0.93, "scripted_test"),
            ]
        )
        verifier = FakeVerifier()

        record = run_autoformalization(problem, provider=provider, verifier=verifier)

        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 2)
        self.assertEqual(verifier.calls, [good_source])
        self.assertIsNone(record["attempt_log"][0]["lean"])
        self.assertEqual(record["attempt_log"][0]["rollback"][0]["strategy"], "C")
        self.assertTrue(provider.diagnostics_seen[1])
        self.assertEqual(len(record["rollback_trace"]), 1)
        root = record["final_tree"]["nodes"][record["final_tree"]["root_id"]]
        critic_evidence = [item for item in root["evidence"] if item["kind"] == "critic_semantic_review"]
        self.assertEqual([item["status"] for item in critic_evidence], ["fail", "pass"])
        self.assertFalse(critic_evidence[0]["active"])
        self.assertEqual(critic_evidence[0]["superseded_by"], critic_evidence[1]["id"])
        self.assertTrue(all(item["status"] == "discharged" for item in root["obligations"]))

    def test_lean_failure_rolls_back_and_reelaborates_the_candidate(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": (
                "Expand the following expression: $7(3y+2)$ "
                "Show that it is 21y+14."
            ),
        }
        first_source = (
            "import Mathlib\n\n"
            "theorem mathd_algebra_182 (y : ℂ) :\n"
            "  7 * (3 * y + 2) = 21 * y + 14 := by\n"
            "  simp\n"
        )
        repaired_source = first_source.replace("  simp\n", "  ring\n")
        provider = ScriptedProvider(
            [
                Candidate(first_source, 0.93, "scripted_test"),
                Candidate(repaired_source, 0.94, "scripted_test"),
            ]
        )
        verifier = ScriptedVerifier([False, True])

        record = run_autoformalization(problem, provider=provider, verifier=verifier)

        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 2)
        self.assertEqual(verifier.calls, [first_source, repaired_source])
        self.assertEqual(record["attempt_log"][0]["rollback"][0]["strategy"], "C")
        self.assertTrue(any("lean" in item.lower() for item in provider.diagnostics_seen[1]))
        root = record["final_tree"]["nodes"][record["final_tree"]["root_id"]]
        lean_evidence = [item for item in root["evidence"] if item["kind"] == "lean_typecheck"]
        self.assertEqual([item["status"] for item in lean_evidence], ["fail", "pass"])
        self.assertFalse(lean_evidence[0]["active"])
        self.assertEqual(lean_evidence[0]["superseded_by"], lean_evidence[1]["id"])
        self.assertTrue(all(item["status"] == "discharged" for item in root["obligations"]))

    def test_unknown_mathlib_symbol_triggers_strategy_c_before_full_lean_compile(self) -> None:
        problem = {"name": "limit", "informal_statement": "The sine slope limit is one."}
        bad_source = (
            "import Mathlib\n\n"
            "theorem limit : True := by\n"
            "  have h := Real.tendsto_sin_div_self\n"
            "  trivial\n"
        )
        good_source = bad_source.replace(
            "Real.tendsto_sin_div_self", "Real.tendsto_sin_div_nhdsNE_zero"
        )
        provider = ScriptedProvider(
            [Candidate(bad_source, 0.93, "scripted_test"), Candidate(good_source, 0.94, "scripted_test")]
        )
        verifier = FakeVerifier()
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            source = Path(tmp) / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem tendsto_sin_div_nhdsNE_zero : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            verifier.project_dir = Path(tmp)

            record = run_autoformalization(
                problem,
                provider=provider,
                verifier=verifier,
            )

        self.assertEqual(record["status"], "verified")
        self.assertEqual(record["attempts"], 2)
        self.assertEqual(verifier.calls, [good_source])
        first_attempt = record["attempt_log"][0]
        self.assertIsNone(first_attempt["lean"])
        self.assertFalse(first_attempt["mathlib_symbols"]["ok"])
        self.assertEqual(first_attempt["rollback"][0]["strategy"], "C")
        regeneration_context = "\n".join(provider.diagnostics_seen[1])
        self.assertIn("mathlib_symbol_unknown", regeneration_context)
        self.assertIn("Real.tendsto_sin_div_nhdsNE_zero", regeneration_context)
        self.assertIn("Analysis/Trig.lean:2", regeneration_context)

    def test_lean_confirmation_accepts_source_index_false_positive(self) -> None:
        problem = {"name": "limit", "informal_statement": "The sine slope limit is one."}
        source = (
            "import Mathlib\n\n"
            "theorem limit : True := by\n"
            "  have h := Real.sin 0\n"
            "  trivial\n"
        )
        verifier = FakeVerifier()
        verifier.confirmed_names: list[list[str]] = []

        def find_missing_symbols(names: list[str]) -> set[str]:
            verifier.confirmed_names.append(names)
            return set()

        verifier.find_missing_symbols = find_missing_symbols
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            mathlib_source = root / "Mathlib" / "Analysis" / "Trig.lean"
            mathlib_source.parent.mkdir(parents=True)
            mathlib_source.write_text(
                "namespace Real\n"
                "theorem other : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            verifier.project_dir = root

            record = run_autoformalization(
                problem,
                provider=ScriptedProvider([Candidate(source, 0.93, "scripted_test")]),
                verifier=verifier,
            )

        self.assertEqual(record["status"], "verified")
        self.assertEqual(verifier.confirmed_names, [["Real.sin"]])
        self.assertEqual(verifier.calls, [source])
        self.assertTrue(record["attempt_log"][0]["mathlib_symbols"]["ok"])

    def test_symbol_confirmation_infrastructure_failure_is_audited_without_rollback(self) -> None:
        problem = {"name": "limit", "informal_statement": "The sine slope limit is one."}
        source = (
            "import Mathlib\n\n"
            "theorem limit : True := by\n"
            "  have h := Real.sin 0\n"
            "  trivial\n"
        )
        verifier = FakeVerifier()

        def find_missing_symbols(names: list[str]) -> set[str]:
            raise LeanEnvironmentError(
                "missing Mathlib.olean",
                result=LeanVerificationResult(
                    ok=False,
                    returncode=1,
                    timed_out=False,
                    duration_sec=0.01,
                    stderr="error: missing Mathlib.olean",
                    command=["lake", "env", "lean", "SymbolCheck.lean"],
                ),
                source="import Mathlib\n#check Real.sin\n",
                checked=names,
            )

        verifier.find_missing_symbols = find_missing_symbols
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            mathlib_source = root / "Mathlib" / "Analysis" / "Trig.lean"
            mathlib_source.parent.mkdir(parents=True)
            mathlib_source.write_text(
                "namespace Real\n"
                "theorem other : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            verifier.project_dir = root

            record = run_autoformalization(
                problem,
                provider=ScriptedProvider([Candidate(source, 0.93, "scripted_test")]),
                verifier=verifier,
            )

        self.assertEqual(record["status"], "error")
        self.assertEqual(verifier.calls, [])
        attempt = record["attempt_log"][0]
        self.assertIn("missing Mathlib.olean", attempt["mathlib_symbols"]["error"])
        confirmation = attempt["mathlib_symbols"]["confirmation"]
        self.assertFalse(confirmation["confirmation_completed"])
        self.assertEqual(confirmation["checked"], ["Real.sin"])
        self.assertIn("#check Real.sin", confirmation["source"])
        self.assertEqual(confirmation["returncode"], 1)
        self.assertEqual(confirmation["command"], ["lake", "env", "lean", "SymbolCheck.lean"])
        self.assertIn("missing Mathlib.olean", record["error"])
        self.assertIsNone(attempt["lean"])
        self.assertEqual(attempt["rollback"], [])
        root_node = record["final_tree"]["nodes"][record["final_tree"]["root_id"]]
        evidence = [
            item
            for item in root_node["evidence"]
            if item["kind"] == "mathlib_symbol_confirmation_error"
        ]
        self.assertEqual(evidence[-1]["status"], "fail")
        self.assertEqual(evidence[-1]["produced_by"], "lean4")
        self.assertEqual(evidence[-1]["kind"], "mathlib_symbol_confirmation_error")

    def test_missing_confirmation_seam_is_an_error_not_a_symbol_failure(self) -> None:
        problem = {"name": "limit", "informal_statement": "The sine slope limit is one."}
        source = (
            "import Mathlib\n\n"
            "theorem limit : True := by\n"
            "  have h := Real.sin 0\n"
            "  trivial\n"
        )
        verifier = FakeVerifier()
        verifier.find_missing_symbols = None
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            mathlib_source = root / "Mathlib" / "Analysis" / "Trig.lean"
            mathlib_source.parent.mkdir(parents=True)
            mathlib_source.write_text(
                "namespace Real\n"
                "theorem other : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            verifier.project_dir = root

            record = run_autoformalization(
                problem,
                provider=ScriptedProvider([Candidate(source, 0.93, "scripted_test")]),
                verifier=verifier,
            )

        self.assertEqual(record["status"], "error")
        self.assertEqual(verifier.calls, [])
        self.assertEqual(record["attempt_log"][0]["rollback"], [])
        self.assertIn("no symbol confirmation seam", record["attempt_log"][0]["mathlib_symbols"]["error"])

    def test_missing_mathlib_index_is_audited_and_full_lean_check_still_runs(self) -> None:
        problem = {"name": "limit", "informal_statement": "The sine slope limit is one."}
        source = "import Mathlib\n\ntheorem limit : True := by trivial\n"
        verifier = FakeVerifier()

        record = run_autoformalization(
            problem,
            provider=ScriptedProvider([Candidate(source, 0.93, "scripted_test")]),
            verifier=verifier,
        )

        self.assertEqual(record["status"], "verified")
        self.assertEqual(verifier.calls, [source])
        self.assertEqual(record["attempt_log"][0]["mathlib_symbols"]["status"], "unavailable")

    def test_mathlib_index_io_failure_is_audited_without_rollback(self) -> None:
        problem = {"name": "limit", "informal_statement": "The sine slope limit is one."}
        source = (
            "import Mathlib\n\n"
            "theorem limit : True := by\n"
            "  have h := Real.sin 0\n"
            "  trivial\n"
        )
        verifier = FakeVerifier()
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            mathlib_source = root / "Mathlib" / "Analysis" / "Trig.lean"
            mathlib_source.parent.mkdir(parents=True)
            mathlib_source.write_text(
                "namespace Real\n"
                "theorem other : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            verifier.project_dir = root
            with patch("mathlang.mathlib_symbols.Path.read_text", side_effect=OSError("index read failed")):
                record = run_autoformalization(
                    problem,
                    provider=ScriptedProvider([Candidate(source, 0.93, "scripted_test")]),
                    verifier=verifier,
                )

        self.assertEqual(record["status"], "error")
        self.assertEqual(verifier.calls, [])
        self.assertEqual(record["attempt_log"][0]["rollback"], [])
        self.assertIn("index read failed", record["attempt_log"][0]["mathlib_symbols"]["error"])

    def test_critic_uses_structural_comparisons_not_provider_confidence(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": (
                "Expand the following expression: $7(3y+2)$ "
                "Show that it is 21y+14."
            ),
        }
        source = (
            "import Mathlib\n\n"
            "theorem mathd_algebra_182 (y : ℂ) :\n"
            "  7 * (3 * y + 2) = 21 * y + 14 := by\n"
            "  ring\n"
        )
        provider = ScriptedProvider([Candidate(source, 0.0, "scripted_test")])
        verifier = FakeVerifier()

        record = run_autoformalization(
            problem,
            provider=provider,
            verifier=verifier,
            max_attempts=1,
        )

        self.assertEqual(record["status"], "verified")
        self.assertEqual(verifier.calls, [source])
        critic = record["attempt_log"][0]["critic"]
        self.assertTrue(critic["passed"])
        self.assertNotIn("confidence_threshold", critic["checks"])
        self.assertEqual(critic["confidence"], 1.0)

    def test_attempt_limit_returns_exhausted_with_open_lean_obligation(self) -> None:
        problem = {
            "name": "mathd_algebra_182",
            "informal_statement": (
                "Expand the following expression: $7(3y+2)$ "
                "Show that it is 21y+14."
            ),
        }
        provider = ScriptedProvider(
            [
                Candidate(
                    (
                        "import Mathlib\n\n"
                        "theorem mathd_algebra_182 (y : ℂ) :\n"
                        "  7 * (3 * y + 2) = 21 * y + 14 := by\n"
                        "  ring\n"
                    ),
                    0.92,
                    "scripted_test",
                )
            ]
        )
        verifier = FakeVerifier(ok=False)

        record = run_autoformalization(
            problem,
            provider=provider,
            verifier=verifier,
            max_attempts=1,
        )

        self.assertEqual(record["status"], "exhausted")
        root = record["final_tree"]["nodes"][record["final_tree"]["root_id"]]
        lean_obligations = [
            item
            for item in root["obligations"]
            if item["kind"] == "lowering_obligation"
        ]
        self.assertEqual([item["status"] for item in lean_obligations], ["open"])
        self.assertEqual(len(record["rollback_trace"]), 1)

    def test_cli_writes_one_selected_problem_audit_record(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            output = Path(tmp) / "autoformalization.json"
            verifier = FakeVerifier()
            with patch("mathlang.cli.LeanVerifier", return_value=verifier):
                exit_code = main(
                    [
                        "minif2f-autoformalize",
                        str(DATASET),
                        "--name",
                        "mathd_algebra_182",
                        "--provider",
                        "rule",
                        "--project-dir",
                        "mathlib-project",
                        "--output",
                        str(output),
                    ]
                )

            self.assertEqual(exit_code, 0)
            record = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(record["name"], "mathd_algebra_182")
            self.assertEqual(record["status"], "verified")
            self.assertEqual(record["attempts"], 1)
            self.assertEqual(len(verifier.calls), 1)


    def test_cli_semantic_critic_flags_and_self_bias_warning(self) -> None:
        source = (
            "import Mathlib\n\n"
            "theorem mathd_algebra_182 (y : ℂ) :\n"
            "  7 * (3 * y + 2) = 21 * y + 14 := by\n"
            "  ring\n"
        )
        provider = ScriptedProvider([Candidate(source, 0.95, "scripted_test")])
        provider.model = "shared-model"

        class FakeSemanticCritic:
            model = "shared-model"

            def evaluate_semantics(
                self, informal_statement: str, lean_code: str
            ) -> dict[str, object]:
                return {
                    "semantic_equivalent": True,
                    "confidence": 0.9,
                    "differences": [],
                }

        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            output = Path(tmp) / "autoformalization.json"
            stderr = StringIO()
            with (
                patch("mathlang.cli.create_provider", return_value=provider),
                patch(
                    "mathlang.cli.create_semantic_critic",
                    return_value=FakeSemanticCritic(),
                ) as critic_factory,
                patch("mathlang.cli.LeanVerifier", return_value=FakeVerifier()),
                redirect_stderr(stderr),
            ):
                exit_code = main(
                    [
                        "minif2f-autoformalize",
                        str(DATASET),
                        "--name",
                        "mathd_algebra_182",
                        "--provider",
                        "llm",
                        "--model",
                        "shared-model",
                        "--semantic-critic",
                        "--semantic-model",
                        "shared-model",
                        "--semantic-base-url",
                        "http://127.0.0.1:8000/v1",
                        "--project-dir",
                        "mathlib-project",
                        "--output",
                        str(output),
                    ]
                )
            record = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            stderr.getvalue().strip(),
            "WARNING: Semantic critic model is identical to generator model. "
            "This may lead to self-bias.",
        )
        critic_factory.assert_called_once_with(
            model="shared-model",
            base_url="http://127.0.0.1:8000/v1",
        )
        self.assertTrue(record["attempt_log"][0]["semantic_critic"]["semantic_equivalent"])


class FormalStatementAnchorTests(unittest.TestCase):
    def _run(self, frozen: str, candidate_source: str, *, max_attempts: int = 1):
        problem = {
            "name": "demo",
            "informal_statement": "One plus one is two.",
            "formal_statement": frozen,
        }
        provider = ScriptedProvider(
            [Candidate(candidate_source, None, "scripted_test")]
        )
        return run_autoformalization(
            problem,
            provider=provider,
            verifier=FakeVerifier(ok=True),
            max_attempts=max_attempts,
            enable_critic=False,
            enable_rollback=False,
            enable_symbol_prevalidation=False,
        )

    def test_matching_statement_is_verified_and_anchors_are_recorded(self) -> None:
        record = self._run(
            "theorem demo : 1 + 1 = 2 := by norm_num",
            "theorem demo : 1 + 1 = 2 := by\n  norm_num\n",
        )
        self.assertEqual(record["status"], "verified")
        attempt = record["attempt_log"][0]
        self.assertTrue(attempt["statement_equivalent"])
        self.assertEqual(attempt["statement"]["check_method"], "normalized_text")
        self.assertEqual(len(attempt["formal_statement_sha256"]), 64)
        self.assertIsNone(attempt["candidate_statement_ast_sha256"])
        self.assertIs(attempt["proof_kernel_accepted"], True)
        self.assertEqual(len(attempt["candidate_sha256"]), 64)

    def test_mismatched_statement_cannot_be_verified(self) -> None:
        record = self._run(
            "theorem demo : 1 + 1 = 2 := by norm_num",
            "theorem demo : 2 + 2 = 4 := by\n  norm_num\n",
        )
        self.assertEqual(record["status"], "awaiting_audit")
        attempt = record["attempt_log"][0]
        self.assertIsNone(attempt["statement_equivalent"])
        self.assertEqual(attempt["statement"]["check_status"], "undetermined")

    def test_wrong_theorem_name_is_a_deterministic_failure(self) -> None:
        record = self._run(
            "theorem demo : 1 + 1 = 2 := by norm_num",
            "theorem other : 1 + 1 = 2 := by\n  norm_num\n",
        )
        self.assertEqual(record["status"], "exhausted")
        attempt = record["attempt_log"][0]
        self.assertIs(attempt["statement_equivalent"], False)
        self.assertEqual(attempt["statement"]["check_status"], "theorem_name_mismatch")


class StatementAstExtractorInjectionTests(unittest.TestCase):
    """OI-M2-005: production path must persist canonical AST digests."""

    def test_extractor_injection_populates_ast_digest(self) -> None:
        problem = {
            "name": "ast_injected",
            "informal_statement": "x equals x",
            "formal_statement": "theorem ast_injected : True := by trivial",
        }
        source = "theorem ast_injected : True := by\n  trivial\n"

        def fake_extractor(text: str) -> dict[str, str]:
            return {"kind": "canonical", "text": text.split(":=")[0].strip()}

        record = run_autoformalization(
            problem,
            provider=ScriptedProvider([Candidate(source, None, "scripted")]),
            verifier=FakeVerifier(),
            enable_critic=False,
            enable_rollback=False,
            enable_symbol_prevalidation=False,
            statement_ast_extractor=fake_extractor,
        )

        attempt = record["attempt_log"][0]
        digest = attempt["candidate_statement_ast_sha256"]
        # The digest is persisted in the production record even when the
        # lexical path already proves equivalence; AST is only used as the
        # deciding method when normalized text differs.
        self.assertEqual(len(digest or ""), 64)
        self.assertEqual(attempt["statement"]["check_method"], "normalized_text")
        self.assertEqual(attempt["statement"]["check_status"], "deterministic_equivalent")

    def test_extractor_failure_falls_back_to_lexical(self) -> None:
        problem = {
            "name": "ast_failure",
            "informal_statement": "x equals x",
            "formal_statement": "theorem ast_failure : True := by trivial",
        }
        source = "theorem ast_failure : True := by\n  trivial\n"

        def failing_extractor(text: str) -> dict[str, str]:
            raise RuntimeError("extractor unavailable")

        with redirect_stderr(StringIO()):
            record = run_autoformalization(
                problem,
                provider=ScriptedProvider([Candidate(source, None, "scripted")]),
                verifier=FakeVerifier(),
                enable_critic=False,
                enable_rollback=False,
                enable_symbol_prevalidation=False,
                statement_ast_extractor=failing_extractor,
            )

        attempt = record["attempt_log"][0]
        self.assertIsNone(attempt["candidate_statement_ast_sha256"])
        self.assertEqual(attempt["statement"]["check_method"], "normalized_text")


if __name__ == "__main__":
    unittest.main()
