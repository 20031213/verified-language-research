import unittest
from mathlang.local_repair import locate,patch_candidate


class TestLocalEdit(unittest.TestCase):
    d = "theorem t (x y : ℝ) : x = y := by"
    s = "import Mathlib\n\n" + d + "\n  have h : x = y := by\n    linarith\n  exact h"
    err = "line 3, column 4: linarith failed to find a contradiction"

    def test_nested(self):
        e=locate(self.s,self.d,self.err)
        self.assertEqual((e.line,e.column,e.start_line,e.end_line),(3,4,3,3))
        self.assertEqual(e.mask(self.s),self.s.replace('linarith','sorry'))
        self.assertEqual(e.replacement,'    nlinarith [sq_nonneg (x - y)]')
        new=self.s.replace('linarith','simp_all')
        self.assertEqual(patch_candidate(e,self.s,new),(new,'model'))

    def test_anchors(self):
        e=locate(self.s,self.d,self.err)
        for bad in [self.s,self.s.replace('x = y','x = x'),self.s.replace('exact h','simp'),
                    self.s.replace('linarith','sorry'),self.s.replace('linarith','simp\n  exact h')]:
            src,reason=patch_candidate(e,self.s,bad)
            self.assertTrue(reason.startswith('rule:'))
            self.assertEqual(src,self.s.replace('linarith',e.replacement.strip()))

    def test_stale_or_bad_position(self):
        e=locate(self.s,self.d,self.err)
        with self.assertRaises(ValueError):e.splice(self.s+' ',e.replacement)
        for err in ['missing', 'line 99, column 2: error','line 1, column 1: error']:
            with self.assertRaises(ValueError):locate(self.s,self.d,err)

    def test_multiline(self):
        s=self.d+'\n  rw [show x = y by\n    rfl]\n  exact h'
        e=locate(s,self.d,'line 3, column 4: Tactic `rfl` failed')
        self.assertEqual((e.start_line,e.end_line),(2,3))
        self.assertEqual(e.splice(s,e.replacement),s.replace('rfl','simp'))

    def test_redundant(self):
        s=self.d+'\n  simp\n  <;> rfl'
        e=locate(s,self.d,'line 3, column 6: No goals to be solved')
        self.assertEqual(e.splice(s,e.replacement),s[:-9])

    def test_unsolved_at_declaration(self):
        e=locate(self.s,self.d,'line 1, column 20: unsolved goals')
        self.assertEqual(e.start_line,4)
        self.assertIn('all_goals norm_num',e.replacement)

    def test_avoid_repeating_failing_strategy(self):
        for d,line,err in [
            ("theorem t (n : ℕ) : n = 0 := by","<;> omega","omega could not prove the goal"),
            (self.d,"nlinarith [sq_nonneg (x - y)]","linarith failed to find a contradiction")
        ]:
            s=d+"\n  "+line
            e=locate(s,d,"line 2, column 2: "+err)
            self.assertNotEqual(e.splice(s,e.replacement),s)
            self.assertIn("grind",e.replacement)

    def test_single_theorem_lean_result(self):
        from unittest.mock import Mock
        from mathlang.autoformalize import Candidate
        from mathlang.local_repair import generate_local_repair
        from mathlang.lean_verify import LeanVerificationResult
        result = LeanVerificationResult(False, 1, False, 0.2, diagnostics=[
            dict(severity="warning", line="1", col="0", message="warning"),
            dict(severity="error", line="5", col="4", message="linarith failed to find a contradiction")])
        provider = Mock()
        source = self.s.replace('linarith', 'simp')
        provider.generate.return_value = Candidate(source, None, "test")
        candidate, edit, origin = generate_local_repair(provider, {"formal_statement":self.d}, self.s, result)
        self.assertEqual((candidate.source, edit.line, origin), (source, 3, "model"))
        self.assertEqual(provider.generate.call_args.args[1][0], self.err)
        result.diagnostics[1]["line"] = "1"
        with self.assertRaises(ValueError):
            generate_local_repair(provider, {"formal_statement":self.d}, self.s, result)
        provider.generate.assert_called_once()
