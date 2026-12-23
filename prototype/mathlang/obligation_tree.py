"""Lean owns goal discovery. Providers can only propose tactics at an authorized path."""
from dataclasses import dataclass, field, replace
from typing import Protocol
import json,re
from pathlib import Path

PROBE=Path(__file__).with_name('obligation_probe.lean').read_text(encoding='utf8')

@dataclass(frozen=True)
class Node:
    tactic: str
    children: tuple = ()

@dataclass(frozen=True)
class Request:
    path: tuple
    goal: str
    context: tuple
    feedback: str

class Provider(Protocol):
    def propose(self, request: Request) -> str: ...

def key(path):
    return 'r'+''.join('_'+str(i) for i in path)

def render(node,path=(),indent=2,trace=True):
    pad=' '*indent
    result=[]
    if trace: result.append(pad+'ob_snapshot "'+key(path)+'"')
    result.extend(pad+s for s in node.tactic.splitlines())
    if node.children:
        if trace: result.append(pad+'ob_snapshot "'+key(path)+'_split"')
        for i,child in enumerate(node.children):
            result.append(pad+'·')
            result.extend(render(child,path+(i,),indent+2,trace))
    return result

def parse(log):
    result={}
    for label,raw in re.findall(r'^OBDATA (\w+) (\[.*\])$',log,re.M):
        if label in result:raise ValueError('ambiguous snapshot')
        result[label]=json.loads(raw)
    return result

def dependency_graph(rows):
    """Edges point to prerequisites. External metavariables remain visible."""
    edges={r['id']:sorted(set(r['deps'])) for r in rows}
    def closure(start):
        pending=list(edges[start])
        seen=set()
        while pending:
            cur=pending.pop()
            if cur not in seen:
                seen.add(cur)
                pending.extend(edges.get(cur,()))
        return sorted(seen)
    reach={k:closure(k) for k in edges}
    return dict(edges=edges,reachable=reach,
                shared=sorted({v for k in reach for j in reach if k!=j
                               for v in set(reach[k]).intersection(reach[j])}))

def split(rows):
    # Reject every unresolved metavariable, including those in local definitions.
    return (len(rows)>=2 and len({x['id'] for x in rows})==len(rows)
            and not any(x['blocked'] or x.get('deps') for x in rows))

def lookup(tree,path):
    for i in path:
        if i<0 or i>=len(tree.children):raise ValueError('invalid path')
        tree=tree.children[i]
    return tree

def splice(tree,path,new):
    if not path:return new
    i=path[0]
    children=list(tree.children)
    children[i]=splice(children[i],path[1:],new)
    return replace(tree,children=tuple(children))

def plan(tree,states,failed,strategy):
    lookup(tree,failed)
    if strategy=='A' and len(failed)>=2:target=failed[:-1]
    elif strategy=='B' and failed:target=failed
    else:raise ValueError('no non-root target')
    for depth in range(len(failed)):
        parent=failed[:depth]
        rows=states[key(parent)+'_split']
        if len(rows)!=len(lookup(tree,parent).children) or not split(rows):
            raise ValueError('unsafe or incomplete split')
    row,=states[key(target)]
    if row['blocked']:raise ValueError('unresolved target')
    return target,row

def propose(tree,states,failed,strategy,provider,feedback):
    path,row=plan(tree,states,failed,strategy)
    patch=provider.propose(Request(path,row['goal'],tuple(row['context']),feedback))
    if not patch.strip() or re.search(r'\b(sorry|admit|sorryAx|axiom|run_tac|unsafe|theorem|import|set_option|native_decide|ob_snapshot)\b|#|/-|--',patch):
        raise ValueError('invalid tactic')
    return splice(tree,path,Node(patch))

def certified(result,name):
    if not result['ok'] or result['returncode']!=0:return False
    return allowed_axioms(result,name)

def allowed_axioms(result,name):
    match=re.search(r"^'"+re.escape(name)+r"' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$",result['stdout'],re.M)
    return bool(match and set((match[1] or '').split(', '))<={'','propext','Quot.sound','Classical.choice'})

def locate(body,result):
    """Match Lean's first error to the instrumented tactic, never to a guessed sibling."""
    err=next(x for x in result['diagnostics'] if x['severity']=='error')
    lines=body.splitlines()
    i=int(err['line'])-1
    if not 0<=i<len(lines):raise ValueError('outside proof')
    for line in reversed(lines[:i]):
        m=re.fullmatch(r'\s*ob_snapshot "r((?:_\d+)*)"',line)
        if m:return tuple(int(x) for x in m[1].split('_') if x)
        if 'ob_snapshot' in line or line.strip()=='·':break
    raise ValueError('not a tracked tactic')

def expand(tree,path,tactic,probe):
    """Obtain actual arity from a prefix replay before allocating any children."""
    if lookup(tree,path).children:raise ValueError('already expanded')
    trial=splice(tree,path,Node(tactic+'\nob_snapshot "pending"\nall_goals fail'))
    rows=probe(trial).get('pending',[])
    if not split(rows):raise ValueError('no verified independent split')
    return splice(tree,path,Node(tactic,tuple(Node('fail') for _ in rows)))
