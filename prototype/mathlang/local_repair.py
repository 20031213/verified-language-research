"""Constrained, one-shot edits to an existing Lean tactic proof.

Locations use the first theorem line as line 1 and Lean columns as reported.
The edited block is conservative and indentation-based, not a Lean AST.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import re
import textwrap


@dataclass(frozen=True)
class Edit:
    line: int
    column: int
    start_line: int
    end_line: int
    start: int
    end: int
    digest: str
    reason: str
    replacement: str

    def splice(self, source, replacement):
        if sha256(source.encode()).hexdigest() != self.digest:
            raise ValueError("stale diagnostic")
        if not replacement.strip() and not self.reason == "redundant":
            raise ValueError("empty tactic")
        if re.search(r"(?m)^\S|\b(?:sorryAx|sorry|admit|axiom|unsafe|native_decide|run_tac|run_elab|set_option|theorem|def|lemma|example|import|namespace|end|macro|elab|syntax)\b|#|\bIO\.", replacement):
            raise ValueError("not a tactic fragment")
        return source[:self.start] + replacement + source[self.end:]

    def mask(self, source):
        old = source[self.start:self.end]
        return source[:self.start] + re.match(r" *", old)[0] + "sorry" + source[self.end:]

    def apply_model(self, source, proposed):
        """Only import the replacement between the exact immutable anchors."""
        prefix, tail = source[:self.start], source[self.end:]
        if not proposed.startswith(prefix) or not proposed.endswith(tail):
            raise ValueError("anchor mismatch")
        stop = len(proposed) - len(tail)
        if stop < self.start:
            raise ValueError("overlapping anchors")
        fragment = proposed[self.start:stop]
        if fragment.strip() == source[self.start:self.end].strip():
            raise ValueError("unchanged")
        if fragment and fragment.strip():
            pad = re.match(r" *", source[self.start:self.end])[0]
            if any(line.strip() and not line.startswith(pad) for line in fragment.splitlines()):
                raise ValueError("escaped tactic block")
        return self.splice(source, fragment)

    def instruction(self, source):
        strategy = self.replacement.strip() or "delete the redundant step"
        return (f"Lean error at theorem line {self.line}, column {self.column}. "
                f"Edit lines {self.start_line}-{self.end_line} only. "
                f"Reason: {self.reason}. Suggested replacement: {strategy}\n"
                "Fill only the marked hole, copying all surrounding code verbatim. "
                "Return the entire completed theorem.")


def _strategy(decl, old, message):
    low = message.lower()
    if 'goal was closed' in low or 'no goals to be solved' in low:
        return 'redundant', ''
    if 'unknown identifier' in low or 'unknown constant' in low:
        symbol = re.search(r"Unknown (?:identifier|constant) `([\w.']+)`", message, re.I)
        if symbol:
            name = symbol[1]
            if name.startswith('tendsto_'):
                return 'qualify', old.replace(name, 'Filter.' + name)
            if name == 'le_or_lt':
                return 'order', old.replace(name, 'le_or_gt')
        return 'unknown_symbol', 'simp_all'
    if 'rfl' in low and 'failed' in low:
        return 'nondefinitional', old.replace('rfl', 'simp') if 'rfl' in old else 'simp'
    if 'made no progress' in low or 'rewrite' in low:
        return 'simplify', 'simp_all'
    if 'linarith' in low or 'linarith' in old or 'positivity' in low:
        names = []
        for group in re.findall(r"\(([\w' ]+)\s*:\s*[ℝℤℚ]\s*\)", decl):
            names.extend(group.split())
        facts = [f'sq_nonneg ({a} - {b})' for a,b in combinations(names[:4],2)]
        tactic = 'nlinarith' + (' [' + ', '.join(facts) + ']' if facts else '')
        if 'linarith' in old:
            return 'nonlinear', re.sub(r'\bn?linarith\b(?!\s*\[)', lambda _: tactic, old)
        return 'nonlinear', tactic
    if 'ℕ' in decl or 'ℤ' in decl:
        return 'discrete', 'omega'
    if 'unsolved goals' in low:
        return 'remaining_goal', old + '\nall_goals norm_num'
    return 'normalize', 'ring_nf at *\nall_goals simp_all'


def locate(source, declaration, error):
    m = re.search(r"(?m)^line (\d+), column (\d+):", error)
    if not m:
        raise ValueError("missing Lean location")
    line, col = map(int, m.groups())
    base = re.search(r'(?m)^theorem\s',source)
    if not base:
        raise ValueError("missing theorem")
    code = source[base.start():]
    match = re.match(r'\s+'.join(map(re.escape, declaration.strip().split()))+r'(?=\s|$)', code)
    if not match or not declaration.strip().endswith(':= by'):
        raise ValueError("target mismatch")
    lines = code.split('\n')
    body = code[:match.end()].count('\n') + 1
    if body >= len(lines) or code[match.end():].split('\n',1)[0].strip():
        raise ValueError("requires multiline tactic block")
    if not 1 <= line <= len(lines):
        raise ValueError("location outside theorem")
    idx = line-1
    if idx < body:
        if 'unsolved goals' not in error.lower():
            raise ValueError("declaration diagnostic")
        idx = len(lines)-1
    def indent(i):
        return len(lines[i])-len(lines[i].lstrip())
    start = idx
    # Back up to a tactic that owns any open brackets at the failure point.
    stack = []
    for i in range(body,idx):
        for c in re.sub(r'"[^"]*"','',lines[i].split('--')[0]):
            if c in '([{⟨':stack.append(i)
            elif c in ')]}⟩' and stack:stack.pop()
    if stack:start=stack[0]
    while start>body and lines[start-1].rstrip().endswith(('<;>', '=>')):
        start-=1
    stop=idx+1
    while stop<len(lines) and (indent(stop)>indent(start) or
          lines[stop].lstrip().startswith('<;>') or lines[stop-1].rstrip().endswith('<;>')):
        stop+=1
    first=base.start()+sum(len(x)+1 for x in lines[:start])
    last=first+len('\n'.join(lines[start:stop]))
    old=source[first:last]
    if not old.strip() or not indent(start):
        raise ValueError("invalid tactic indentation")
    reason,tactic=_strategy(declaration,textwrap.dedent(old),error.split('\nline ')[0])
    pad=' '*indent(start)
    if old.lstrip().startswith('<;>') and tactic and not tactic.startswith('<;>'):
        tactic='<;> '+tactic
    elif old.lstrip().startswith('· ') and tactic and not tactic.startswith('· '):
        tactic='· '+tactic.replace('\n','\n  ')
    # Never recommend the same tactic block that produced this diagnostic.
    if tactic.strip() == textwrap.dedent(old).strip():
        leader = next((x for x in ("<;> ", "· ") if tactic.startswith(x)), "")
        alternate = "ring_nf at * <;> grind" if reason == "nonlinear" else "grind"
        if tactic[len(leader):].strip() == alternate:
            alternate = "simp_all"
        tactic = leader + alternate
        reason += "_alternative"
    return Edit(line,col,start+1,stop,first,last,sha256(source.encode()).hexdigest(),
                reason,textwrap.indent(tactic,pad))


def patch_candidate(edit, source, proposal):
    """Choose exactly one patch before verification. No verifier-guided selection."""
    try:
        return edit.apply_model(source, proposal), 'model'
    except ValueError as err:
        if str(err) == "stale diagnostic":
            raise
        return edit.splice(source, edit.replacement), 'rule: ' + str(err)


def theorem_diagnostics(source, lean_result):
    """Translate LeanVerifier line numbers for a file with one named theorem."""
    markers = list(re.finditer(r'(?m)^theorem\s', source))
    if len(markers) != 1 or lean_result.timed_out or lean_result.returncode != 1:
        raise ValueError("expected one theorem and a Lean compilation failure")
    offset = source.count("\n", 0, markers[0].start())
    messages = []
    for diagnostic in lean_result.diagnostics:
        if diagnostic["severity"] != "error":
            continue
        relative = int(diagnostic["line"]) - offset
        if relative <= 0 or relative > len(source.splitlines()) - offset:
            raise ValueError("diagnostic outside theorem")
        messages.append(f"line {relative}, column {diagnostic['col']}: {diagnostic['message']}")
    if not messages:
        raise ValueError("no located Lean errors")
    return "\n".join(messages)


def generate_local_repair(provider, problem, source, error):
    """Return a candidate, its edit and origin. The caller must verify the candidate.

    Accepts either a single-theorem LeanVerificationResult or relative diagnostics
    such as those extracted from a batch by the experiment harness.
    """
    from dataclasses import replace
    if not isinstance(error, str):
        error = theorem_diagnostics(source, error)
    edit = locate(source, problem["formal_statement"], error)
    request = dict(problem, previous=source, repair_skeleton=edit.mask(source))
    candidate = provider.generate(request, [error, edit.instruction(source)])
    patched, origin = patch_candidate(edit, source, candidate.source)
    return replace(candidate, source=patched), edit, origin
