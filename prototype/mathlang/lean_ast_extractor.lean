-- Frozen canonical statement-AST extractor for OI-M2-005.
-- Reads one Lean declaration from stdin, parses it as a command (NO
-- elaboration of the proof body), and prints a deterministic s-expression
-- for the declaration signature (parameters + result type).
--
-- Canonical invariants:
--   * SourceInfo / positions are discarded.
--   * Unicode and ASCII spellings of the same token map to one token.
--   * Bound variables are renamed to de Bruijn-style b0, b1, ... in the
--     order their binders appear; free/global identifiers keep their name.
--   * Whitespace and comments are irrelevant (handled by the Lean parser).
--   * Proof bodies never enter the digest.

import Lean

open Lean

namespace FrozenAst

def mapToken (s : String) : String :=
  match s with
  | "∀" => "forall"
  | "∃" => "exists"
  | "→" => "->"
  | "←" => "<-"
  | "↔" => "<->"
  | "∧" => "/\\"
  | "∨" => "\\/"
  | "¬" => "not"
  | "≠" => "!="
  | "≤" => "<="
  | "≥" => ">="
  | "∈" => "in"
  | "∉" => "notin"
  | "ℕ" => "Nat"
  | "ℤ" => "Int"
  | "ℚ" => "Rat"
  | "ℝ" => "Real"
  | "ℂ" => "Complex"
  | "⊢" => "|-"
  | _ => s

partial def collectIdents (stx : Syntax) : List String :=
  match stx with
  | .ident _ _ v _ => [v.toString]
  | .node _ _ args =>
      let step acc a := acc ++ collectIdents a
      args.foldl step []
  | _ => []

-- Only the identifier slots of a binder group are binder names; type
-- annotations inside the group are not.
partial def binderTargets (stx : Syntax) : List Syntax :=
  match stx with
  | .node _ kind args =>
      let k := toString kind
      if k == "Lean.explicitBinders" || k == "Lean.unbracketedExplicitBinders" ||
         k == "Lean.bracketedExplicitBinders" then
        binderTargets (args.getD 0 .missing)
      else if k == "null" then
        args.toList.filter (fun a =>
          match a with
          | .ident _ _ _ _ => true
          | .node _ kk _ => toString kk == "Lean.binderIdent"
          | _ => false)
      else
        [stx]
  | _ => [stx]

def binderNames (stx : Syntax) : List String :=
  (binderTargets stx).flatMap collectIdents

structure CS where
  next : Nat := 0
  scopes : List (List (String × String)) := []

def lookupVar (st : CS) (name : String) : Option String :=
  let rec go (scopes : List (List (String × String))) : Option String :=
    match scopes with
    | [] => none
    | scope :: rest =>
        match scope.find? (fun p => p.1 == name) with
        | some p => some p.2
        | none => go rest
  go st.scopes

def freshNamesAux (names : List String) (st : CS)
    (acc : List (String × String)) : (List (String × String)) × CS :=
  match names with
  | [] => (acc.reverse, st)
  | n :: ns =>
      let c := "b" ++ toString st.next
      let st' := { st with next := st.next + 1 }
      freshNamesAux ns st' ((n, c) :: acc)

def freshNames (names : List String) (st : CS) : (List (String × String)) × CS :=
  freshNamesAux names st []

-- Unicode and ASCII spellings can produce different node kind names.
def mapKind (k : String) : String :=
  match k with
  | "«term∃_,_»" => "termExists"
  | "term∃_,_" => "termExists"
  | "«termExists_,_»" => "termExists"
  | "termExists_,_" => "termExists"
  | _ => k

-- Self-contained binder terms: their scope is the node itself.
def selfBinderIdx (k : String) : Option Nat :=
  match k with
  | "Lean.Parser.Term.forall" => some 1
  | "Lean.Parser.Term.basicFun" => some 0
  | "termExists" => some 1
  | _ => none

-- Declaration parameter binders: scope extends over later params + result.
def paramBinderIdx (k : String) : Option Nat :=
  match k with
  | "Lean.Parser.Term.explicitBinder" => some 1
  | "Lean.Parser.Term.implicitBinder" => some 1
  | "Lean.Parser.Term.instBinder" => some 1
  | _ => none

def joinParts (parts : List String) : String :=
  let rec go acc ps :=
    match ps with
    | [] => acc
    | p :: rest =>
        let acc' := if acc.isEmpty then p else acc ++ " " ++ p
        go acc' rest
  go "" parts

partial def canon (stx : Syntax) (st : CS) : String × CS :=
  match stx with
  | .missing => ("MISSING", st)
  | .atom _ v => ("a{" ++ mapToken v ++ "}", st)
  | .ident _ _ v _ =>
      let name := v.toString
      match lookupVar st name with
      | some b => ("v{" ++ b ++ "}", st)
      | none => ("i{" ++ mapToken name ++ "}", st)
  | .node _ kind args =>
      let k := mapKind (toString kind)
      let step (accSt : (List String) × CS) (a : Syntax) : (List String) × CS :=
        let (parts, s) := accSt
        let (c, s') := canon a s
        (parts ++ [c], s')
      match selfBinderIdx k with
      | some idx =>
          let names := binderNames (args.getD idx .missing)
          let (mapping, st1) := freshNames names st
          let st2 := { st1 with scopes := mapping :: st1.scopes }
          let (parts, st3) := args.foldl step ([], st2)
          let st4 := { st3 with scopes := st3.scopes.drop 1 }
          ("n{" ++ k ++ "}(" ++ joinParts parts ++ ")", st4)
      | none =>
          let (parts, st1) := args.foldl step ([], st)
          ("n{" ++ k ++ "}(" ++ joinParts parts ++ ")", st1)

def canonDeclSig (stx : Syntax) (st : CS) : String × CS :=
  match stx with
  | .node _ kind args =>
      let k := mapKind (toString kind)
      let params := args.getD 0 .missing
      let ty := args.getD 1 .missing
      let paramArr :=
        match params with
        | .node _ _ a => a
        | _ => #[]
      let push (accSt : (List String) × CS) (p : Syntax) : (List String) × CS :=
        let (parts, s) := accSt
        let pk :=
          match p with
          | .node _ kk _ => toString kk
          | _ => ""
        let idx := paramBinderIdx pk
        let names :=
          match idx with
          | some i =>
              match p with
              | .node _ _ pa => binderNames (pa.getD i .missing)
              | _ => []
          | none => []
        let (mapping, s1) := freshNames names s
        let s2 := { s1 with scopes := mapping :: s1.scopes }
        let (pc, s3) := canon p s2
        (parts ++ [pc], s3)
      let (paramParts, sAfterParams) := paramArr.foldl push ([], st)
      let (tyPart, sAfterTy) := canon ty sAfterParams
      let sFinal := { sAfterTy with scopes := sAfterTy.scopes.drop paramArr.size }
      ("n{" ++ k ++ "}(" ++ joinParts (paramParts ++ [tyPart]) ++ ")", sFinal)
  | _ => canon stx st

partial def findDeclSig (stx : Syntax) : Option Syntax :=
  match stx with
  | .node _ kind args =>
      if (toString kind).endsWith "declSig" then some stx
      else
        let step found a :=
          match found with
          | some _ => found
          | none => findDeclSig a
        args.foldl step none
  | _ => none

def canonicalize (env : Environment) (input : String) : String :=
  let ctx := Parser.mkInputContext input "input.lean"
  let pmctx : Parser.ParserModuleContext := {
    env := env
    options := {}
    currNamespace := Name.anonymous
    openDecls := []
  }
  let (stx, _mps, msgs) := Parser.parseCommand ctx pmctx {} {}
  if msgs.hasErrors then
    "PARSE_ERROR"
  else
    match findDeclSig stx with
    | some sig => (canonDeclSig sig {}).1
    | none => "NO_DECLSIG"

def main (env : Environment) : IO Unit := do
  let input ←
    match ← IO.getEnv "LEAN_AST_FILE" with
    | some p => IO.FS.readFile p
    | none => (← IO.getStdin).readToEnd
  -- One Lean invocation can canonicalize many declarations; the Python
  -- wrapper joins them with <<<CASE>>> and reads one result line per case.
  for c in input.splitOn "<<<CASE>>>" do
    if !c.toList.all Char.isWhitespace then
      IO.println (canonicalize env c)

end FrozenAst

run_cmd do
  let env ← getEnv
  FrozenAst.main env
