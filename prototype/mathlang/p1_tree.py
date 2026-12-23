"""P1 proof-script opportunity audit. All spans are one-based and inclusive.

This is a source structure probe. It neither runs tactics nor observes the
internal Lean goal stack. The root is the candidate theorem, not the IR.
"""
from dataclasses import asdict, dataclass, field
import re


@dataclass
class Node:
    id: int
    kind: str
    first: int
    last: int
    indent: int
    parent: int | None
    depth: int
    children: list[int] = field(default_factory=list)


def _without_comments(source):
    # Preserve line/column indices for diagnostics, including nested comments.
    level = 0
    for line in source.expandtabs(2).splitlines():
        chars = list(line)
        quoted = False
        i = 0
        while i < len(line):
            pair = line[i:i+2]
            if not level and not quoted and pair == "--":
                chars[i:] = " " * (len(line)-i)
                break
            if not quoted and (pair == "/-" or (level and pair == "-/")):
                level += 1 if pair == "/-" else -1
                chars[i:i+2] = "  "
                i += 2
                continue
            if level:
                chars[i] = " "
            elif line[i] == '"' and (i == 0 or line[i-1] != "\\"):
                quoted = not quoted
            i += 1
        yield "".join(chars).rstrip()


def _kind(text):
    if text.startswith("·"):
        return "bullet"
    if re.match(r"(?:\|(?!\|)|case\b).*=>", text):
        return "branch"
    if re.match(r"have\b.*:=\s*by\b", text):
        return "have"
    if re.match(r"suffices\b.*\bby\b", text):
        return "suffices"
    if re.match(r"calc\b", text):
        return "calc"
    if re.match(r"(?:induction|cases|rcases|obtain|match)\b", text):
        return "container"
    return None


BRANCH = {"branch", "bullet"}


class ScriptTree:
    """Parse a single candidate declaration after removing any harness imports."""

    def __init__(self, source):
        self.lines = source.splitlines()
        lines = list(_without_comments(source))
        declarations = [i for i,s in enumerate(lines,1) if re.match(r'^\s*(theorem|lemma|example)\b',s)]
        if len(declarations) != 1:
            raise ValueError("expected one Lean declaration")
        first = declarations[0]
        self.body_marker = next((j for j in range(first,len(lines)+1)
                                 if re.search(r':=\s*by\b',lines[j-1])),None)
        self.nodes = [Node(0, "root", first, len(lines), -1, None, 0)]
        stack = [self.nodes[0]]
        if not self.body_marker:
            return
        for number in range(self.body_marker+1, len(lines)+1):
            line = lines[number-1]
            if not line.strip():
                continue
            text = line.lstrip()
            indent = len(line)-len(text)
            kind = _kind(text)
            while len(stack)>1 and stack[-1].indent >= indent:
                if (stack[-1].kind == "container" and kind in BRANCH
                        and stack[-1].indent == indent):
                    break
                stack.pop()
            for ancestor in stack[1:]:
                ancestor.last = number
            while kind:
                parent = stack[-1]
                node = Node(len(self.nodes),kind,number,number,indent,parent.id,parent.depth+1)
                parent.children.append(node.id)
                self.nodes.append(node)
                stack.append(node)
                if kind not in BRANCH:
                    break
                body = (text[1:] if kind == 'bullet' else text.split('=>',1)[1]).lstrip()
                indent += len(text)-len(body)
                text = body
                kind = _kind(text)

    def serialize(self):
        return dict(body_marker=self.body_marker,nodes=[asdict(n) for n in self.nodes])

    def opportunity(self, line):
        root = self.nodes[0]
        statement = (not self.body_marker or line is None or
                     line <= self.body_marker or line > root.last)
        n = root if statement else max((v for v in self.nodes if v.first <= line <= v.last),
                                       key=lambda v:v.depth)
        branches = [j for j in n.children if self.nodes[j].kind in BRANCH]
        weak = [j for j in n.children if self.nodes[j].kind in {'have','suffices'}]
        a = n.depth >= 2
        b = not statement and len(branches) >= 2
        return dict(layer='statement' if statement else 'subgoal' if n.depth else 'tactic-line',
                    node=n.id,kind=n.kind,node_depth=n.depth,parent=n.parent,
                    independent_children=len(branches),weak_children=len(weak),
                    A_exec_strict=int(n.depth>=1),A_parent_is_root=int(n.depth==1),
                    A_exec=int(a),B_exec=int(b),strategy_opportunity=int(a or b),
                    A_target=n.parent if a else None,B_targets=branches if b else [],
                    node_opportunity_probe=int(len(self.nodes)>1),node_opportunity_ir=None,
                    notes='diagnostic_unavailable' if line is None else '')
