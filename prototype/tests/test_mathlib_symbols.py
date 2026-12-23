from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mathlang.lean_verify import LeanEnvironmentError, LeanSymbolConfirmation, LeanVerificationResult
from mathlang.mathlib_symbols import MathlibSymbolIndex, MathlibSymbolPrevalidation


TMP_ROOT = Path("F:/wb_tmp")


class MathlibSymbolIndexTests(unittest.TestCase):
    def test_lookup_resolves_declaration_inside_namespace(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem tendsto_sin_div_nhdsNE_zero : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )

            symbol = MathlibSymbolIndex(root / "Mathlib").lookup(
                "Real.tendsto_sin_div_nhdsNE_zero"
            )

        self.assertIsNotNone(symbol)
        self.assertEqual(symbol.name, "Real.tendsto_sin_div_nhdsNE_zero")
        self.assertEqual(symbol.kind, "theorem")
        self.assertEqual(symbol.line, 2)
        self.assertEqual(symbol.path, "Analysis/Trig.lean")

    def test_search_returns_close_real_declaration_for_unknown_symbol(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem tendsto_sin_pi_div_two : True := by trivial\n"
                "theorem tendsto_sin_div_nhdsNE_zero : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            index = MathlibSymbolIndex(root / "Mathlib")

            matches = index.search("Real.tendsto_sin_div_self", limit=1)

        self.assertEqual([item.name for item in matches], ["Real.tendsto_sin_div_nhdsNE_zero"])

    def test_prevalidation_reports_unknown_symbol_with_source_backed_suggestions(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Filter\n"
                "def Tendsto : True := by trivial\n"
                "end Filter\n"
                "namespace Real\n"
                "theorem tendsto_sin_div_nhdsNE_zero : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            index = MathlibSymbolIndex(root / "Mathlib")
            candidate = (
                "import Mathlib\n\n"
                "theorem limit : Filter.Tendsto Real.tendsto_sin_div_self := by\n"
                "  exact Real.tendsto_sin_div_self\n"
            )

            result = index.validate(candidate, confirm_unknown=lambda names: set(names))

        self.assertIsInstance(result, MathlibSymbolPrevalidation)
        self.assertFalse(result.ok)
        self.assertEqual(result.checked, ["Filter.Tendsto", "Real.tendsto_sin_div_self"])
        self.assertEqual([item.name for item in result.unknown], ["Real.tendsto_sin_div_self"])
        self.assertEqual(
            [item.name for item in result.unknown[0].suggestions],
            ["Real.tendsto_sin_div_nhdsNE_zero"],
        )
        self.assertIn("Analysis/Trig.lean:5", result.diagnostics[0])
        self.assertEqual(result.index_root, str((root / "Mathlib").resolve()))
        self.assertEqual(result.files_scanned, 1)

    def test_lean_environment_confirmation_prevents_source_index_false_positive(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Data" / "Nat.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Nat\n"
                "theorem other : True := by trivial\n"
                "end Nat\n",
                encoding="utf-8",
            )
            index = MathlibSymbolIndex(root / "Mathlib")

            result = index.validate(
                "import Mathlib\n\ntheorem t : True := by exact Nat.gcd 0 0\n",
                confirm_unknown=lambda names: set(),
            )

        self.assertTrue(result.ok)
        self.assertEqual(result.checked, ["Nat.gcd"])
        self.assertEqual(result.unknown, [])

    def test_index_miss_without_lean_confirmer_is_an_environment_error(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem other : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            index = MathlibSymbolIndex(root / "Mathlib")

            with self.assertRaises(LeanEnvironmentError):
                index.validate("import Mathlib\ntheorem t : True := by exact Real.missing\n")

    def test_rich_lean_confirmation_is_preserved_in_prevalidation_audit(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem other : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            index = MathlibSymbolIndex(root / "Mathlib")
            confirmation = LeanSymbolConfirmation(
                checked=["Real.missing"],
                missing={"Real.missing"},
                source="import Mathlib\n#check Real.missing\n",
                lean=LeanVerificationResult(
                    ok=False,
                    returncode=1,
                    timed_out=False,
                    duration_sec=0.01,
                    stderr="error: Unknown constant `Real.missing`",
                    command=["lake", "env", "lean", "SymbolCheck.lean"],
                ),
            )

            result = index.validate(
                "import Mathlib\ntheorem t : True := by exact Real.missing\n",
                confirm_unknown=lambda names: confirmation,
            )

        self.assertFalse(result.ok)
        self.assertEqual(result.confirmation["method"], "lean_check")
        self.assertIn("#check Real.missing", result.confirmation["source"])
        self.assertEqual(result.confirmation["returncode"], 1)

    def test_lean_confirmation_is_skipped_when_source_index_has_no_misses(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem tendsto_sin_div_nhdsNE_zero : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            index = MathlibSymbolIndex(root / "Mathlib")

            def unexpected_confirmation(names: list[str]) -> set[str]:
                raise AssertionError(f"Lean confirmation should not run for {names}")

            result = index.validate(
                "import Mathlib\n\ntheorem t : True := by exact Real.tendsto_sin_div_nhdsNE_zero\n",
                confirm_unknown=unexpected_confirmation,
            )

        self.assertTrue(result.ok)

    def test_prevalidation_supports_unicode_and_escaped_identifiers(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem α : True := by trivial\n"
                "theorem «odd name» : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            index = MathlibSymbolIndex(root / "Mathlib")

            result = index.validate(
                "import Mathlib\n"
                "theorem t : True := by\n"
                "  exact Real.α\n"
                "  exact Real.«odd name»\n"
            )

        self.assertTrue(result.ok)
        self.assertEqual(result.checked, ["Real.α", "Real.«odd name»"])

    def test_unknown_uppercase_namespace_is_confirmed_instead_of_ignored(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem known : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            index = MathlibSymbolIndex(root / "Mathlib")
            confirmed: list[list[str]] = []

            def confirm(names: list[str]) -> set[str]:
                confirmed.append(names)
                return set()

            result = index.validate(
                "import Mathlib.Analysis.Trig\n"
                "theorem t : True := by exact Other.unknown_root\n",
                confirm_unknown=confirm,
            )

        self.assertTrue(result.ok)
        self.assertEqual(result.checked, ["Other.unknown_root"])
        self.assertEqual(confirmed, [["Other.unknown_root"]])

    def test_prevalidation_ignores_comments_strings_and_unknown_roots(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            source = root / "Mathlib" / "Analysis" / "Trig.lean"
            source.parent.mkdir(parents=True)
            source.write_text(
                "namespace Real\n"
                "theorem tendsto_sin_div_nhdsNE_zero : True := by trivial\n"
                "end Real\n",
                encoding="utf-8",
            )
            index = MathlibSymbolIndex(root / "Mathlib")
            candidate = (
                "import Mathlib\n"
                "-- Real.fake_comment_symbol\n"
                '/- Real.fake_block_symbol -/'
                'theorem limit : True := by\n'
                '  have note := "Real.fake_string_symbol"\n'
                "  exact Real.tendsto_sin_div_nhdsNE_zero\n"
                "  exact other.unknown_root\n"
            )

            result = index.validate(candidate, confirm_unknown=lambda names: set(names))

        self.assertTrue(result.ok)
        self.assertEqual(result.checked, ["Real.tendsto_sin_div_nhdsNE_zero"])
        self.assertEqual(result.unknown, [])


if __name__ == "__main__":
    unittest.main()
