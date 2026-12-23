"""OI-M2-005: frozen external canonical Lean statement-AST extractor."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from mathlang.autoformalize import Candidate, run_autoformalization
from mathlang.lean_ast import LeanAstError, make_lean_ast_extractor
from mathlang.lean_verify import LeanVerificationResult
from mathlang.statement_equivalence import ast_digest, check_statement


class _OkVerifier:
    def find_missing_symbols(self, names: list[str]) -> set[str]:
        return set()

    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult:
        return LeanVerificationResult(
            ok=True, returncode=0, timed_out=False, duration_sec=0.01, stdout=""
        )


class _OneShotProvider:
    name = "ast_real_test"

    def __init__(self, source: str) -> None:
        self.source = source

    def generate(self, problem: dict, diagnostics=()) -> Candidate:
        return Candidate(self.source, None, "scripted")

_LEAN = os.environ.get("LEAN_BIN", r"D:\Lean4\lean-4.36.0-windows\bin\lean.exe")


@unittest.skipUnless(Path(_LEAN).is_file(), "Lean toolchain not available")
class LeanAstExtractorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.extract = staticmethod(make_lean_ast_extractor())

    def test_positive_formatting_unicode_binder_and_keyword_variants(self) -> None:
        base = "theorem demo : ∀ x : ℕ, x + 1 = 1 + x := by omega"
        variants = [
            "lemma demo : forall y : Nat, y + 1 = 1 + y := by trivial",
            "theorem demo :\n  ∀ z : Nat, z + 1 = 1 + z := by\n  omega\n",
            "-- comment\ntheorem demo : ∀ q : ℕ, q + 1 = 1 + q := by rfl",
        ]
        base_digest = ast_digest(self.extract(base))
        for variant in variants:
            with self.subTest(variant=variant):
                self.assertEqual(ast_digest(self.extract(variant)), base_digest)

    def test_positive_parameter_binder_variants(self) -> None:
        base = "theorem foo (a b : Nat) (h : a = b) : b = a := by omega"
        variant = "lemma foo (p q : Nat) (h2 : p = q) : q = p := by rfl"
        self.assertEqual(self.extract(base), self.extract(variant))

    def test_positive_exists_binder_variants(self) -> None:
        base = "theorem demo : ∃ x : ℕ, x + 1 = 1 + x := by omega"
        variant = "theorem demo : exists y : Nat, y + 1 = 1 + y := by trivial"
        self.assertEqual(self.extract(base), self.extract(variant))

    def test_negative_statement_changes_are_distinguished(self) -> None:
        base = ast_digest(self.extract("theorem demo : ∀ x : ℕ, x + 1 = 1 + x := by omega"))
        negatives = [
            "theorem demo : ∃ x : ℕ, x + 1 = 1 + x := by omega",
            "theorem demo : ∀ x : ℕ, x + 1 ≠ 1 + x := by omega",
            "theorem demo : ∀ x : ℕ, x * 1 = 1 * x := by omega",
            "theorem demo : ∀ x : ℤ, x + 1 = 1 + x := by omega",
            "theorem demo : ∀ x : ℕ, x + 2 = 2 + x := by omega",
        ]
        for negative in negatives:
            with self.subTest(negative=negative):
                self.assertNotEqual(ast_digest(self.extract(negative)), base)

    def test_proof_body_never_changes_the_digest(self) -> None:
        a = self.extract("theorem demo : ∀ x : ℕ, x = x := by rfl")
        b = self.extract("theorem demo : ∀ x : ℕ, x = x := by omega")
        self.assertEqual(a, b)

    def test_malformed_declaration_raises(self) -> None:
        with self.assertRaises(LeanAstError):
            self.extract("this is not a declaration")

    def test_production_path_persists_real_ast_digest(self) -> None:
        problem = {
            "name": "demo",
            "informal_statement": "x plus one equals one plus x",
            "formal_statement": "theorem demo : ∀ x : ℕ, x + 1 = 1 + x := by omega",
        }
        source = "theorem demo : forall y : Nat, y + 1 = 1 + y := by rfl"
        record = run_autoformalization(
            problem,
            provider=_OneShotProvider(source),
            verifier=_OkVerifier(),
            enable_critic=False,
            enable_rollback=False,
            enable_symbol_prevalidation=False,
            statement_ast_extractor=self.extract,
        )
        attempt = record["attempt_log"][0]
        digest = attempt["candidate_statement_ast_sha256"]
        self.assertEqual(len(digest or ""), 64)
        self.assertEqual(attempt["statement"]["check_method"], "ast")
        self.assertEqual(attempt["statement"]["check_status"], "ast_equivalent")

    def test_check_statement_uses_ast_for_textual_differences(self) -> None:
        frozen = "theorem demo : ∀ x : ℕ, x + 1 = 1 + x := by sorry"
        candidate = "theorem other_name : forall y : Nat, y + 1 = 1 + y := by omega"
        # Same signature: AST digests match even though theorem names differ.
        check = check_statement(
            frozen,
            candidate,
            theorem_name="other_name",
            candidate_ast=self.extract(candidate),
            frozen_ast=self.extract(frozen),
        )
        self.assertEqual(check.check_method, "ast")
        self.assertEqual(check.check_status, "ast_equivalent")
        self.assertTrue(check.statement_equivalent)
        self.assertEqual(len(check.candidate_statement_ast_sha256 or ""), 64)


if __name__ == "__main__":
    unittest.main()
