from __future__ import annotations

import unittest

from mathlang.statement_equivalence import (
    DeclarationNotFound,
    ast_digest,
    check_statement,
    extract_declaration,
    normalize_statement,
)


FROZEN = "theorem demo : ∀ x : ℕ, x + 1 = 1 + x := by\n  sorry\n"


class NormalizationTests(unittest.TestCase):
    def test_comments_and_whitespace_are_removed(self) -> None:
        text = "-- leading\ntheorem  demo  :  True  := by /- inner /- nested -/ tail -/\n  trivial"
        self.assertEqual(normalize_statement(text), "theorem demo : True := by trivial")

    def test_unicode_symbols_are_canonicalized(self) -> None:
        self.assertEqual(
            normalize_statement("∀ x, x ≠ x → False"),
            "forall x, x != x -> False",
        )
        self.assertEqual(
            normalize_statement("ℕ → ℤ ∧ ℚ ∨ ℝ"),
            "Nat -> Int /\\ Rat \\/ Real",
        )

    def test_extract_normalizes_lemma_to_theorem(self) -> None:
        declaration = extract_declaration("lemma demo : 1 = 1 := by rfl")
        self.assertEqual(declaration.name, "demo")
        self.assertEqual(declaration.text, "theorem demo : 1 = 1")

    def test_extract_requires_a_declaration(self) -> None:
        with self.assertRaises(DeclarationNotFound):
            extract_declaration("example : 1 = 1 := by rfl")


class StatementCheckTests(unittest.TestCase):
    def test_identical_declarations_are_equivalent(self) -> None:
        check = check_statement(FROZEN, FROZEN, theorem_name="demo")
        self.assertTrue(check.statement_equivalent)
        self.assertEqual(check.check_method, "normalized_text")
        self.assertEqual(check.check_status, "deterministic_equivalent")
        self.assertIs(check.theorem_name_preserved, True)
        self.assertEqual(len(check.formal_statement_sha256 or ""), 64)
        self.assertEqual(len(check.candidate_statement_sha256 or ""), 64)
        self.assertIsNone(check.candidate_statement_ast_sha256)

    def test_formatting_unicode_and_proof_differences_still_match(self) -> None:
        candidate = (
            "-- generated\n"
            "lemma demo : forall x : Nat, x + 1 = 1 + x := by\n"
            "  omega\n"
        )
        check = check_statement(FROZEN, candidate, theorem_name="demo")
        self.assertTrue(check.statement_equivalent)
        self.assertEqual(check.check_status, "deterministic_equivalent")

    def test_changed_theorem_name_is_a_deterministic_rejection(self) -> None:
        candidate = "theorem other : ∀ x : ℕ, x + 1 = 1 + x := by omega"
        check = check_statement(FROZEN, candidate, theorem_name="demo")
        self.assertFalse(check.statement_equivalent)
        self.assertEqual(check.check_status, "theorem_name_mismatch")
        self.assertIs(check.theorem_name_preserved, False)

    def test_changed_quantifier_is_undetermined_without_ast(self) -> None:
        candidate = "theorem demo : ∃ x : ℕ, x + 1 = 1 + x := by omega"
        check = check_statement(FROZEN, candidate, theorem_name="demo")
        self.assertIsNone(check.statement_equivalent)
        self.assertEqual(check.check_status, "undetermined")

    def test_ast_equality_accepts_a_textual_difference(self) -> None:
        frozen = "theorem demo : 1 + 1 = 2 := by norm_num"
        candidate = "theorem demo : 2 = 1 + 1 := by norm_num"
        ast = {"kind": "eq", "left": "2", "right": "1+1"}
        check = check_statement(
            frozen, candidate, theorem_name="demo", candidate_ast=ast, frozen_ast=ast
        )
        self.assertTrue(check.statement_equivalent)
        self.assertEqual(check.check_method, "ast")
        self.assertEqual(check.check_status, "ast_equivalent")
        self.assertEqual(check.candidate_statement_ast_sha256, ast_digest(ast))

    def test_ast_mismatch_is_a_deterministic_rejection(self) -> None:
        frozen = "theorem demo : 1 + 1 = 2 := by norm_num"
        candidate = "theorem demo : 2 = 1 + 1 := by norm_num"
        check = check_statement(
            frozen,
            candidate,
            theorem_name="demo",
            candidate_ast={"kind": "eq", "left": "2", "right": "1+1"},
            frozen_ast={"kind": "eq", "left": "1+1", "right": "2"},
        )
        self.assertFalse(check.statement_equivalent)
        self.assertEqual(check.check_status, "ast_mismatch")

    def test_missing_frozen_statement_keeps_legacy_path(self) -> None:
        check = check_statement(None, "theorem demo : True := by trivial")
        self.assertIsNone(check.statement_equivalent)
        self.assertEqual(check.check_status, "no_frozen_statement")
        self.assertIsNone(check.formal_statement_sha256)

    def test_candidate_without_declaration_is_rejected(self) -> None:
        check = check_statement(FROZEN, "example : True := by trivial")
        self.assertFalse(check.statement_equivalent)
        self.assertEqual(check.check_status, "candidate_declaration_not_found")

    def test_ast_digest_is_order_independent_for_mappings(self) -> None:
        self.assertEqual(
            ast_digest({"b": 2, "a": 1}), ast_digest({"a": 1, "b": 2})
        )
        with self.assertRaises(ValueError):
            ast_digest("   ")


if __name__ == "__main__":
    unittest.main()
