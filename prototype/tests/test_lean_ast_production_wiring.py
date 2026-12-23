"""OI-M2-005: production wiring must persist real canonical AST digests.

Complements the extractor unit tests: this module verifies that
``run_autoformalization`` actually writes a real Lean-derived digest into the
attempt log when the frozen extractor is supplied as a callback.
"""

from __future__ import annotations

import unittest

from mathlang.autoformalize import Candidate, run_autoformalization
from mathlang.lean_ast import make_lean_ast_extractor

try:
    from tests.test_autoformalize import FakeVerifier, ScriptedProvider
except ImportError:  # pragma: no cover - fallback for unittest discovery
    from test_autoformalize import FakeVerifier, ScriptedProvider


class RealExtractorProductionTests(unittest.TestCase):
    def test_real_lean_digest_is_persisted(self) -> None:
        frozen = "theorem demo : \u2200 x : \u2115, x = x := by rfl"
        candidate_source = "theorem demo : forall y : Nat, y = y := by\n  rfl\n"
        problem = {
            "name": "demo",
            "informal_statement": "x equals x",
            "formal_statement": frozen,
        }

        record = run_autoformalization(
            problem,
            provider=ScriptedProvider(
                [Candidate(candidate_source, None, "scripted")]
            ),
            verifier=FakeVerifier(),
            enable_critic=False,
            enable_rollback=False,
            enable_symbol_prevalidation=False,
            statement_ast_extractor=make_lean_ast_extractor(),
        )

        attempt = record["attempt_log"][0]
        digest = attempt["candidate_statement_ast_sha256"]
        self.assertEqual(len(digest or ""), 64)
        self.assertEqual(attempt["statement"]["check_method"], "ast")
        self.assertEqual(attempt["statement"]["check_status"], "ast_equivalent")
        self.assertIs(attempt["statement_equivalent"], True)


if __name__ == "__main__":
    unittest.main()
