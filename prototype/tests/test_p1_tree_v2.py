import unittest
from mathlang.p1_tree_v2 import ScriptTree

class SourceTreeTests(unittest.TestCase):
    def test_multiline_and_mask(self):
        s=('theorem test : True :=\n  by\n\thave h : True :=\n'
           '\t  /- outer /- := by -/ -/ by\n\t    have h2 : True := by trivial\n'
           '\t    exact h2\n\texact h')
        t=ScriptTree(s)
        self.assertEqual(t.body_marker,2)
        self.assertEqual(t.opportunity(5)['A_exec'],1)
        self.assertEqual(t.opportunity(7)['node'],0)
        (n,p,size),child=list(t.masks())
        self.assertEqual((n.first,n.header_end,n.last),(3,4,6))
        self.assertEqual(p,s.split('by\n\t    have')[0]+'by sorry\n\texact h')
        self.assertEqual(child[1],s.replace('by trivial','by sorry'))
        self.assertGreater(size,child[2])

    def test_negative(self):
        for rhs in ['f (a := by trivial)', '"abc := by"', 'byCases', 'f -- := by']:
            t=ScriptTree('example : True := by\n  have h := '+rhs+'\n  exact h')
            self.assertEqual(len(t.nodes),1)
        with self.assertRaises(ValueError):
            ScriptTree('example : True := by trivial\nlemma t : True := by trivial')
        t=ScriptTree('theorem t (h : True := by trivial : True := by\n  exact h')
        self.assertIsNone(t.body_marker)
        self.assertTrue(t.issues)

    def test_branch_policy(self):
        s='example : True ∧ True := by\n  constructor\n  . trivial\n  . trivial'
        self.assertFalse(ScriptTree(s).upper)
        self.assertEqual(ScriptTree(s,ascii_bullets=True).opportunity(2)['B_exec'],1)
        self.assertEqual(ScriptTree(s.replace('.','·')).opportunity(2)['B_exec'],1)
        t=ScriptTree('example : True := by\n  have a := by trivial\n  have b := by trivial\n  exact b')
        self.assertFalse(t.upper)

    def test_inline(self):
        t=ScriptTree('example : True := by\n  have h : True := by cases True.intro with\n    | intro => trivial\n  exact h')
        self.assertEqual(t.opportunity(2)['A_exec'],1)
        self.assertEqual(t.nodes[-1].kind,'branch')
        self.assertEqual(t.opportunity(4)['node'],0)
        self.assertTrue(all(p.endswith('  exact h') for _,p,_ in t.masks()))
