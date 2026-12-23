from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mathlang.lean_verify import (
    LeanEnvironmentError,
    LeanSymbolConfirmation,
    LeanVerifier,
)


TMP_ROOT = Path(os.environ.get("MATHLANG_TEST_TMP", "F:/wb_tmp"))
TMP_ROOT.mkdir(parents=True, exist_ok=True)


def make_fake_lake(directory: Path) -> Path:
    script = directory / "fake_lake.py"
    script.write_text(
        """import sys
import time
from pathlib import Path

if '--version' in sys.argv:
    print('fake lake version')
    raise SystemExit(0)

source_path = Path(sys.argv[-1])
source = source_path.read_text(encoding='utf-8')
if 'SLEEP' in source:
    time.sleep(1)
if 'STDOUT_FAIL' in source:
    print(f'{source_path}:1:1: error: fake stdout failure')
    raise SystemExit(1)
if 'FAIL' in source:
    print(f'{source_path}:1:1: error: fake Lean failure', file=sys.stderr)
    raise SystemExit(1)
print('ok')
""",
        encoding="utf-8",
    )
    return script


class LeanVerifierTests(unittest.TestCase):
    def test_environment_check_succeeds_when_both_commands_work(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            verifier = LeanVerifier(tmp, Path(tmp) / "work")

            def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                output = "lean 4.36.0\n" if command[0] == "lean" else "lake 4.36.0\n"
                return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

            with patch("mathlang.lean_verify.subprocess.run", side_effect=fake_run):
                environment = verifier.check_environment()

            self.assertTrue(environment["ok"])
            self.assertIn("4.36.0", str(environment["lean"]))
            self.assertIn("4.36.0", str(environment["lake"]))

    def test_environment_check_fails_when_lean_is_missing(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            verifier = LeanVerifier(tmp, Path(tmp) / "work")

            def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if command[0] == "lean":
                    raise FileNotFoundError("lean not found")
                return subprocess.CompletedProcess(command, 0, stdout="lake 4.20.0\n", stderr="")

            with patch("mathlang.lean_verify.subprocess.run", side_effect=fake_run):
                environment = verifier.check_environment()

            self.assertFalse(environment["ok"])
            self.assertIn("unavailable", str(environment["lean"]))
            self.assertIn("4.20.0", str(environment["lake"]))

    def test_environment_check_fails_on_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            verifier = LeanVerifier(tmp, Path(tmp) / "work")

            def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if command[0] == "lean":
                    return subprocess.CompletedProcess(command, 1, stdout="", stderr="broken lean")
                return subprocess.CompletedProcess(command, 0, stdout="lake 4.20.0\n", stderr="")

            with patch("mathlang.lean_verify.subprocess.run", side_effect=fake_run):
                environment = verifier.check_environment()

            self.assertFalse(environment["ok"])
            self.assertIn("exit 1", str(environment["lean"]))

    def test_rejects_sorry_before_running_lean(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            verifier = LeanVerifier(root, root / "work", lake_command=[sys.executable, str(make_fake_lake(root))])
            result = verifier.verify("theorem t : True := by sorry")
            self.assertFalse(result.ok)
            self.assertIsNotNone(result.rejected_reason)
            self.assertEqual(result.command, [])

    def test_accepts_source_when_fake_lean_succeeds(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            fake = make_fake_lake(root)
            verifier = LeanVerifier(root, root / "work", lake_command=[sys.executable, str(fake)])
            result = verifier.verify("theorem t : True := by trivial")
            self.assertTrue(result.ok)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.command[:3], [sys.executable, str(fake), "env"])

    def test_decodes_lean_output_as_utf8(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            fake = root / "fake_utf8_lake.py"
            fake.write_text(
                "import sys\n"
                "sys.stdout.buffer.write('Lean π ✓'.encode('utf-8'))\n",
                encoding="utf-8",
            )
            verifier = LeanVerifier(root, root / "work", lake_command=[sys.executable, str(fake)])
            result = verifier.verify("theorem t : True := by trivial")
            self.assertTrue(result.ok)
            self.assertIn("Lean", result.stdout)

    def test_parses_lean_error_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            verifier = LeanVerifier(root, root / "work", lake_command=[sys.executable, str(make_fake_lake(root))])
            result = verifier.verify("-- FAIL\ntheorem t : True := by trivial")
            self.assertFalse(result.ok)
            self.assertTrue(result.diagnostics)
            self.assertEqual(result.diagnostics[0]["severity"], "error")
            self.assertIn("fake Lean failure", result.diagnostics[0]["message"])

    def test_parses_lean_error_diagnostic_from_stdout(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            verifier = LeanVerifier(root, root / "work", lake_command=[sys.executable, str(make_fake_lake(root))])
            result = verifier.verify("-- STDOUT_FAIL\ntheorem t : True := by trivial")
            self.assertFalse(result.ok)
            self.assertTrue(result.diagnostics)
            self.assertEqual(result.diagnostics[0]["severity"], "error")
            self.assertIn("fake stdout failure", result.diagnostics[0]["message"])

    def test_lean_diagnostics_with_code(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            verifier = LeanVerifier(tmp, tmp)
            output = "Test.lean:7:4: error(lean.unknownIdentifier): Unknown identifier `x`"
            result = subprocess.CompletedProcess([], 1, stdout=output, stderr="")
            with patch("mathlang.lean_verify.subprocess.run", return_value=result):
                checked = verifier.verify("theorem t : True := by trivial")
            self.assertFalse(checked.ok)
            self.assertEqual(checked.diagnostics[0]["severity"], "error")
            self.assertEqual(checked.diagnostics[0]["message"], "Unknown identifier `x`")

    def test_find_missing_symbols_confirms_unknown_constants(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            fake = root / "fake_symbol_lake.py"
            fake.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                "source = Path(sys.argv[-1]).read_text(encoding='utf-8')\n"
                "assert '#check Nat.gcd' in source\n"
                "assert '#check Real.tendsto_sin_div_self' in source\n"
                "print('Nat.gcd (m n : Nat) : Nat')\n"
                "print('error: Unknown constant `Real.tendsto_sin_div_self`', file=sys.stderr)\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            verifier = LeanVerifier(
                root,
                root / "work",
                lake_command=[sys.executable, str(fake)],
            )

            missing = verifier.find_missing_symbols(["Nat.gcd", "Real.tendsto_sin_div_self"])

        self.assertEqual(missing, {"Real.tendsto_sin_div_self"})

    def test_find_missing_symbols_accepts_existing_symbols(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            fake = root / "fake_symbol_lake.py"
            fake.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                "assert '#check Nat.gcd' in Path(sys.argv[-1]).read_text(encoding='utf-8')\n"
                "print('Nat.gcd (m n : Nat) : Nat')\n",
                encoding="utf-8",
            )
            verifier = LeanVerifier(
                root,
                root / "work",
                lake_command=[sys.executable, str(fake)],
            )

            missing = verifier.find_missing_symbols(["Nat.gcd"])

        self.assertEqual(missing, set())

    def test_confirm_symbols_returns_auditable_lean_evidence(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            fake = root / "fake_symbol_lake.py"
            fake.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                "assert '#check Nat.gcd' in Path(sys.argv[-1]).read_text(encoding='utf-8')\n"
                "print('Nat.gcd (m n : Nat) : Nat')\n",
                encoding="utf-8",
            )
            verifier = LeanVerifier(
                root,
                root / "work",
                lake_command=[sys.executable, str(fake)],
            )

            confirmation = verifier.confirm_symbols(["Nat.gcd"])

        self.assertIsInstance(confirmation, LeanSymbolConfirmation)
        self.assertEqual(confirmation.missing, set())
        audit = confirmation.to_dict()
        self.assertEqual(audit["checked"], ["Nat.gcd"])
        self.assertTrue(audit["environment_ok"])
        self.assertIn("#check Nat.gcd", audit["source"])
        self.assertIn("Nat.gcd (m n : Nat) : Nat", audit["stdout"])

    def test_confirm_symbols_accepts_unicode_identifier(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            fake = root / "fake_unicode_lake.py"
            fake.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                "assert '#check Real.α' in Path(sys.argv[-1]).read_text(encoding='utf-8')\n"
                "sys.stdout.buffer.write('error: Unknown constant `Real.α`'.encode('utf-8'))\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            verifier = LeanVerifier(
                root,
                root / "work",
                lake_command=[sys.executable, str(fake)],
            )

            missing = verifier.find_missing_symbols(["Real.α"])

        self.assertEqual(missing, {"Real.α"})

    def test_unrequested_unknown_constant_is_not_hidden_as_expected_missing(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            fake = root / "fake_mixed_failure_lake.py"
            fake.write_text(
                "import sys\n"
                "print('error: Unknown constant `Requested.missing`')\n"
                "print('error: Unknown constant `Dependency.broken`', file=sys.stderr)\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            verifier = LeanVerifier(
                root,
                root / "work",
                lake_command=[sys.executable, str(fake)],
            )

            with self.assertRaises(LeanEnvironmentError) as caught:
                verifier.find_missing_symbols(["Requested.missing"])

        self.assertIn("Dependency.broken", caught.exception.args[0])

    def test_find_missing_symbols_rejects_identifier_injection(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            verifier = LeanVerifier(
                root,
                root / "work",
                lake_command=[sys.executable, str(make_fake_lake(root))],
            )

            with self.assertRaises(ValueError):
                verifier.find_missing_symbols(["Nat.gcd\n#eval IO.println 'bad'"])

    def test_find_missing_symbols_does_not_hide_infrastructure_failure(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            fake = root / "fake_broken_lake.py"
            fake.write_text(
                "import sys\n"
                "print('error: missing Mathlib.olean', file=sys.stderr)\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            verifier = LeanVerifier(
                root,
                root / "work",
                lake_command=[sys.executable, str(fake)],
            )

            with self.assertRaises(LeanEnvironmentError) as caught:
                verifier.find_missing_symbols(["Nat.gcd"])

        self.assertIn("missing Mathlib.olean", caught.exception.args[0])

    def test_times_out_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(dir=TMP_ROOT) as tmp:
            root = Path(tmp)
            verifier = LeanVerifier(
                root,
                root / "work",
                timeout_sec=0.05,
                lake_command=[sys.executable, str(make_fake_lake(root))],
            )
            result = verifier.verify("-- SLEEP\ntheorem t : True := by trivial")
            self.assertFalse(result.ok)
            self.assertTrue(result.timed_out)
