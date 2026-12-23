import Lean
open Lean Meta Elab Tactic

elab "ob_snapshot " label:str : tactic => do
  let mut rows := #[]
  for g in ← getGoals do
    let row ← g.withContext do
      let target ← instantiateMVars (← g.getType)
      let mut deps ← getMVars target
      let mut blocked := target.hasMVar
      let mut ctx := #[]
      for decl in ← getLCtx do
        let ty ← instantiateMVars decl.type
        deps := deps ++ (← getMVars ty)
        blocked := blocked || ty.hasMVar
        if let some val := decl.value? then
          deps := deps ++ (← getMVars (← instantiateMVars val))
          if (← instantiateMVars val).hasMVar then blocked := true
        if !decl.isImplementationDetail then
          ctx := ctx.push s!"{decl.userName} : {← ppExpr ty}"
      return Json.mkObj [("goal", toJson (← ppExpr target).pretty),
        ("context", toJson ctx), ("blocked", toJson blocked),
        ("deps", toJson (deps.map fun m => toString m.name)),
        ("id", toJson (toString g.name))]
    rows := rows.push row
  logInfo m!"OBDATA {label.getString} {Json.compress (Json.arr rows)}"
