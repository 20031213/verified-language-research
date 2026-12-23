import unittest
from mathlang.p1_tree import ScriptTree

def tree(body):
    return ScriptTree('theorem t : True := by\n'+body)


class OpportunityTests(unittest.TestCase):
    def test_nested_and_siblings(self):
        t=tree('  have x : True := by\n    have y : True := by\n      trivial\n    exact y\n  have z : True := by trivial\n  exact x')
        self.assertEqual(t.opportunity(4)['A_target'],1)
        self.assertEqual(t.opportunity(5)['A_parent_is_root'],1)
        self.assertEqual(t.opportunity(7)['weak_children'],2)
        self.assertFalse(t.opportunity(7)['B_exec'])

    def test_branch_container(self):
        t=tree('  cases n with\n  | zero => simp\n  | succ n =>\n    simp')
        self.assertEqual(t.opportunity(2)['B_targets'],[2,3])
        self.assertTrue(t.opportunity(5)['A_exec'])
        self.assertFalse(t.opportunity(5)['B_exec'])

    def test_root_but_not_statement(self):
        t=tree('  constructor\n  · trivial\n  · trivial')
        self.assertTrue(t.opportunity(2)['B_exec'])
        for line in (1,None,5):
            self.assertFalse(t.opportunity(line)['strategy_opportunity'])
        self.assertEqual(t.opportunity(None)['notes'],'diagnostic_unavailable')

    def test_comments_weak_and_calc_steps(self):
        t=tree('  -- · fake\n  /- · /- nested -/ -/\n  have x := h\n  calc\n    a = b := h\n    _ = c := g')
        self.assertEqual(len(t.nodes),2)
        self.assertFalse(t.opportunity(7)['strategy_opportunity'])

    def test_inline_bullet(self):
        t=tree('  · have h : True := by\n      trivial\n    exact h')
        self.assertEqual(t.opportunity(3)['node_depth'],2)
        self.assertEqual(t.opportunity(4)['node_depth'],1)

    def test_reject_multiple(self):
        with self.assertRaises(ValueError):tree(' trivial\ntheorem u : True := by trivial')

    def test_suffices(self):
        t=tree('  suffices h : True by\n    cases h\n    · trivial\n  trivial')
        self.assertTrue(t.opportunity(3)['A_exec'])
        self.assertFalse(t.opportunity(5)['A_exec'])
