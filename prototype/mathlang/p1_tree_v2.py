"""Source-level Lean opportunity audit V2. Coordinates: 1-based lines, 0-based
Python code-point columns. V1 remains available for frozen experiments."""
import re
from dataclasses import dataclass
from .p1_tree import Node, ScriptTree as V1, BRANCH, _without_comments

@dataclass
class SpanNode(Node):
    header_end: int = 0
    col: int = 0
    confidence: str = 'confirmed'

# Only top-level assignment counts. In particular (a := by ...) is an argument.
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|«[^»]*»|:=|=>|[\w\']+|\S')
OPEN = dict(zip('([{⟨⦃', ')]}⟩⦄'))
CLOSE = set(OPEN.values())

def _header(lines, i, col, indent, branch=False):
    stack = []
    assigned = False
    for j in range(i, len(lines)):
        s = lines[j]
        if not s.strip():
            continue
        if j > i and len(s)-len(s.lstrip()) <= indent:
            if not re.match(r'^\s*(?:by\b|:=|=>|[)\]}⟩])', s):
                return None
        for m in TOKEN.finditer(s, col if j == i else 0):
            t = m[0]
            if assigned:
                return (j, m.end()) if t == 'by' else None
            if t in OPEN:
                stack.append(OPEN[t])
            elif t in CLOSE:
                if not stack or stack.pop() != t:
                    return None
            elif not stack and t == ('=>' if branch else ':='):
                if branch:
                    return j, m.end()
                assigned = True
            elif not stack and j > i and t in ('have','suffices','theorem','lemma','exact','·','case','calc'):
                return None
    return None

class ScriptTree(V1):
    def __init__(self, source, *, ascii_bullets=False):
        self.lines = source.splitlines()
        # Preserve a map back to unexpanded tabs for masking.
        lines = list(_without_comments(source))
        decl = [i for i,s in enumerate(lines) if re.match(r'^\s*(theorem|lemma|example)\b',s)]
        if len(decl)!=1:
            raise ValueError('expected a single declaration')
        first = decl[0]
        root = SpanNode(0,'root',first+1,len(lines),-1,None,0)
        self.nodes = [root]
        self.issues = []
        self.body_marker = None
        start = _header(lines,first,0,-1)
        if not start:
            self.issues.append((first+1,'unknown declaration boundary'))
            root.confidence='unknown'
            return
        i,col = start
        self.body_marker = root.header_end = i+1
        root.col = col
        stack=[root]
        inline = True
        while i<len(lines):
            s=lines[i]
            if not inline:
                col=0
            inline=False
            col += len(s[col:])-len(s[col:].lstrip())
            text=s[col:]
            if not text:
                i+=1
                continue
            dot = bool(re.match(r'\.\s',text))
            if dot and not ascii_bullets:
                self.issues.append((i+1,'ambiguous dot'))
            is_branch = bool(re.match(r'(?:·|\|(?!\|)|case\b)',text)) or (dot and ascii_bullets)
            while len(stack)>1 and stack[-1].indent>=col:
                if stack[-1].kind=='container' and is_branch and stack[-1].indent==col:
                    break
                stack.pop()
            kind=None
            end=None
            if text.startswith('·') or (dot and ascii_bullets):
                kind='bullet'
                end=(i,col+1)
            elif is_branch:
                end=_header(lines,i,col,col,True)
                if end:
                    kind='branch'
                else:
                    self.issues.append((i+1,'unknown branch boundary'))
                    if len(stack)>1 and stack[-1].indent==col:
                        stack.pop()
            elif re.match(r'(?:have|suffices)\b',text):
                end=_header(lines,i,col,col)
                if end:
                    kind='have' if text.startswith('have') else 'suffices'
                elif ':=' not in text and re.search(r'(?:,\s*$|\bby\b)',text):
                    self.issues.append((i+1,'ambiguous local proof'))
            elif re.match(r'calc\b',text):
                kind='calc'
            elif re.match(r'(?:induction|cases|rcases|obtain|match)\b',text):
                kind='container'
            elif text.startswith('{'):
                self.issues.append((i+1,'unsupported brace block'))
            j,c=end or (i,col)
            for ancestor in stack[1:]:
                ancestor.last=j+1
            if kind:
                parent=stack[-1]
                node=SpanNode(len(self.nodes),kind,i+1,j+1,col,parent.id,parent.depth+1,
                              header_end=j+1,col=c,
                              confidence='recovered' if j!=i or text.startswith('.') else 'confirmed')
                self.nodes.append(node)
                parent.children.append(node.id)
                stack.append(node)
                if end and lines[j][c:].strip():
                    i,col=j,c
                    inline=True
                    continue
            i=j+1

    @property
    def upper(self):
        return int(any(n.depth>=2 or sum(self.nodes[j].kind in BRANCH for j in n.children)>=2
                       for n in self.nodes))

    def serialize(self):
        return dict(super().serialize(),issues=self.issues)

    def masks(self):
        """Yield (node, patched source, removed nonspace characters)."""
        if not self.upper:
            return
        for n in self.nodes:
            if n.kind not in BRANCH and not (n.kind=='have' and (n.depth>=2 or n.children)):
                continue
            raw=self.lines[n.header_end-1]
            c=n.col
            if '\t' in raw:
                c=next(k for k in range(len(raw)+1) if len(raw[:k].expandtabs(2))==n.col)
            removed=raw[c:]+'\n'+'\n'.join(self.lines[n.header_end:n.last])
            if not removed.strip():
                continue
            prefix=self.lines[:n.header_end-1]+[raw[:c]+' sorry']
            yield n,'\n'.join(prefix+self.lines[n.last:]),len(re.sub(r'\s','',removed))
