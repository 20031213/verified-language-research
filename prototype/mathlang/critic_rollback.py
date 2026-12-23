"""Critic-driven refinement and rollback for the unified intent IR.

The engine localizes failures, chooses between parent rollback, semantic
decomposition and re-elaboration, and appends an auditable trace to the tree.

【研究定位 / 中文注释】
这是"可审计正确性保障"的**执行引擎**。当 Lean 验证或 Critic 语义检查失败时，
它不重跑整条流水线，而是按下面三步做局部修复：

  1. localize_failure()：沿树下钻，找到**最深**的失败节点（只回退这一支）；
  2. choose_strategy()：选三策略之一——
       A 回退父节点：失败源于父意图冲突，或局部修复已用尽 → 父节点重新精化；
       B 语义分解：失败可拆成独立的语义子义务（定义域/量词/前提/结论） → 拆成子节点；
       C 局部重精化：失败是局部生成缺陷 → 保留树形，写入诊断让 LLM 定点重做。
  3. 执行策略 → 生成 RollbackEvent（含前后状态、置信度、义务/证据 id）
     → 追加到 tree.metadata["rollback_trace"]，审计链完整可回放。

关键设计：失败证据**不删**，新义务/证据都带 seq 编号；回退是增量追加而非覆盖，
因此任何时候都能回答"哪一步、因何失败、做了什么修复、结果如何"。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

from .diagnosis_policy import (
    candidate_reason_pool,
    primary_reason_code,
    strategy_set,
)
from .intent_ir import (
    Evidence,
    FormalHint,
    IntentNode,
    IntentTree,
    Obligation,
    SourceSpan,
)


# 证据分类标记：assess_node 用它们把失败的 evidence 归成"语法/编译错误"或"语义错误"。
LEAN_EVIDENCE_MARKERS = ("lean", "typecheck", "compile", "elaborator")   # → 走策略 C（重精化）
CRITIC_EVIDENCE_MARKERS = ("critic", "semantic", "intent")               # → 走策略 B（分解）或 A

# 这些义务类型是"可独立语义子问题"，出现 blocking 实例时偏向分解（策略 B）。
SEMANTIC_OBLIGATION_KINDS = {
    "domain_resolution",      # 定义域未定
    "domain_consistency",     # 定义域不一致
    "definition_mapping",     # 定义映射错误
    "quantifier_scope",       # 量词作用域
    "conjunction_scope",      # 合取作用域
    "premise_check",          # 前提检查
    "conclusion_check",       # 结论检查
    "semantic_equivalence",   # 源陈述与 Lean 命题等价性
    "relation_check",         # 关系检查
}

# 只有这四类节点允许分解（metadata 还可进一步标记 atomic / decomposable=False 禁止）。
DECOMPOSABLE_KINDS = {"claim", "definition", "proof_obligation", "lowering_obligation"}


@dataclass
class Diagnostic:
    """【诊断】一条失败事实。code 是机器可读类别，用于策略选择；expected/actual 便于审计。"""

    code: str                    # 诊断码：low_confidence / lean_compile_error / critic_semantic_error / blocking_obligation 等
    message: str                 # 人话说明
    source: str                  # 来源：policy / lean4 / critic / ir / 义务 owner
    node_id: str                 # 出问题的节点 id
    severity: str = "blocking"   # 严重度
    expected: str | None = None  # 期望值（如 ">= 0.85"、"discharged"）
    actual: str | None = None    # 实际值

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FailureAssessment:
    """【失败评估】某节点的所有诊断集合；下面几个 property 是策略选择的判定入口。"""

    node_id: str
    diagnostics: list[Diagnostic] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return bool(self.diagnostics)

    @property
    def has_lean_error(self) -> bool:
        return any(
            item.code in {"lean_compile_error", "mathlib_symbol_unknown"}
            for item in self.diagnostics
        )

    @property
    def has_semantic_error(self) -> bool:
        return any(
            item.code in {"critic_semantic_error", "parent_intent_conflict"}
            for item in self.diagnostics
        )

    @property
    def has_parent_conflict(self) -> bool:
        return any(item.code == "parent_intent_conflict" for item in self.diagnostics)

    @property
    def has_blocking_obligation(self) -> bool:
        return any(item.code == "blocking_obligation" for item in self.diagnostics)


@dataclass
class RollbackPolicy:
    """【策略旋钮】控制回退引擎的门槛、预算与三策略开关，便于实验时做受控对照。"""

    threshold: float = 0.85                   # 置信度门槛，低于它算失败
    max_reelaboration_attempts: int = 2       # 单节点最多重精化几次，超过就换策略
    max_steps: int = 8                        # 一次 rollback 调用最多几步，防死循环
    allow_parent_rollback: bool = True        # 是否允许策略 A
    allow_decomposition: bool = True          # 是否允许策略 B
    allow_reelaboration: bool = True          # 是否允许策略 C

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if self.max_reelaboration_attempts < 1:
            raise ValueError("max_reelaboration_attempts must be >= 1")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")


@dataclass
class RollbackEvent:
    """【回退事件】审计链的一条记录：哪一步(seq)、哪个节点、选了什么策略、前后状态如何。

    这是"可审计"的核心证据——回退不是黑盒修改，每一步都能回放与复核。
    """

    seq: int                              # 全局递增序号
    node_id: str                          # 被修复的失败节点
    strategy: str                         # A / B / C
    reason_code: str                      # 机器可读的选策理由
    reason: str                           # 人话理由
    diagnostics: list[Diagnostic]         # 触发本次回退的诊断
    before_status: str                    # 修复前节点状态
    after_status: str                     # 修复后（通常是 needs_refinement / blocked）
    before_confidence: float              # 修复前置信度
    after_confidence: float               # 修复后置信度
    parent_id: str | None                 # 失败节点的父 id
    children_added: list[str] = field(default_factory=list)    # 策略 B 新增的子节点
    obligation_ids: list[str] = field(default_factory=list)    # 本次新增/更新的义务
    evidence_ids: list[str] = field(default_factory=list)      # 本次新增的证据
    focus_after: str | None = None        # 下一步应聚焦的节点 id
    metadata: dict[str, Any] = field(default_factory=dict)     # 附加信息（如 attempt 次数）

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["diagnostics"] = [item.to_dict() for item in self.diagnostics]
        return data


@dataclass
class RollbackResult:
    """【回退结果】返回修改后的树 + 事件链 + 终止状态。

    status 的四种取值决定下一步谁该动手：
      resolved                 已无失败节点
      awaiting_reelaboration  等待 LLM 按诊断重精化（策略 C）
      awaiting_child_refinement 等待子节点独立精化（策略 B）
      exhausted                步数用尽，需人工介入
    """

    tree: IntentTree
    events: list[RollbackEvent]
    status: str
    focus_node_id: str
    message: str

    @property
    def changed(self) -> bool:
        return bool(self.events)


def assess_node(tree: IntentTree, node_id: str, threshold: float = 0.85) -> FailureAssessment:
    """把节点的五类失败信号汇总成诊断：低置信度 / Lean 错误 / Critic 语义错误 /
    blocking 义务未解 / 状态非法或缺少形式化目标。策略选择只读这些 code。"""
    node = tree.nodes[node_id]
    diagnostics: list[Diagnostic] = []

    if node.confidence < threshold:
        diagnostics.append(
            Diagnostic(
                code="low_confidence",
                message=(
                    f"confidence {node.confidence:.2f} is below threshold {threshold:.2f}"
                ),
                source="policy",
                node_id=node.id,
                expected=f">= {threshold:.2f}",
                actual=f"{node.confidence:.2f}",
            )
        )

    for item in node.evidence:
        if item.status != "fail" or not item.active:
            continue
        kind = item.kind.lower()
        details = item.details or item.artifact
        if "mathlib_symbol" in kind:
            code = "mathlib_symbol_unknown"
            source = "mathlib"
        elif any(marker in kind for marker in LEAN_EVIDENCE_MARKERS):
            code = "lean_compile_error"
            source = "lean4"
        elif any(marker in kind for marker in CRITIC_EVIDENCE_MARKERS):
            code = "critic_semantic_error"
            if "parent" in details.lower() and "conflict" in details.lower():
                code = "parent_intent_conflict"
            source = "critic"
        else:
            code = "evidence_failure"
            source = item.produced_by
        diagnostics.append(
            Diagnostic(
                code=code,
                message=details,
                source=source,
                node_id=node.id,
                expected=item.artifact,
                actual=details,
            )
        )

    for obligation in node.obligations:
        if obligation.severity == "blocking" and obligation.status in {"open", "blocked"}:
            diagnostics.append(
                Diagnostic(
                    code="blocking_obligation",
                    message=obligation.description,
                    source=obligation.owner,
                    node_id=node.id,
                    expected="discharged",
                    actual=obligation.status,
                )
            )

    if node.status in {"blocked", "fallback_required"}:
        diagnostics.append(
            Diagnostic(
                code="invalid_state",
                message=f"node status is {node.status}",
                source="ir",
                node_id=node.id,
                expected="ready_to_lower or verified",
                actual=node.status,
            )
        )

    if node.status == "ready_to_lower" and not (
        node.formal_hint.type_signature or node.formal_hint.lean_fragment
    ):
        diagnostics.append(
            Diagnostic(
                code="missing_formal_hint",
                message="ready_to_lower node has no formal target",
                source="ir",
                node_id=node.id,
                expected="type_signature or lean_fragment",
                actual="None",
            )
        )

    return FailureAssessment(node_id=node.id, diagnostics=diagnostics)


def localize_failure(
    tree: IntentTree, node_id: str, threshold: float = 0.85
) -> str | None:
    """Return the deepest failing node, so parents are not rolled back unnecessarily."""

    child_failures: list[str] = []
    for child_id in tree.nodes[node_id].children_ids:
        child_failure = localize_failure(tree, child_id, threshold=threshold)
        if child_failure is not None:
            child_failures.append(child_failure)
    if child_failures:
        return child_failures[0]
    if assess_node(tree, node_id, threshold=threshold).failed:
        return node_id
    return None


def is_decomposable(node: IntentNode, policy: RollbackPolicy) -> bool:
    """能否走策略 B：开关打开、节点未标 atomic、metadata 未禁分解、kind 属于可分解集合。"""
    if not policy.allow_decomposition:
        return False
    if node.metadata.get("atomic") is True:
        return False
    if node.metadata.get("decomposable") is False:
        return False
    return node.kind in DECOMPOSABLE_KINDS


def decomposition_dimensions(
    node: IntentNode, assessment: FailureAssessment
) -> list[str]:
    """从义务类型 + 诊断文本推断该按哪些"语义维度"拆分（定义域/定义/量词/前提/结论）。

    启发式：义务 kind 命中 SEMANTIC_OBLIGATION_KINDS 或文本含中英关键词即加一个维度；
    若一个都没有，语义错误兜底为 semantic_scope。已拆过的维度不重复拆。
    """
    dimensions: list[str] = []
    existing_roles = {
        tree_role
        for tree_role in (
            node.metadata.get("decomposition_dimensions", [])
        )
    }

    def add(name: str) -> None:
        if name not in dimensions and name not in existing_roles:
            dimensions.append(name)

    obligation_kinds = {item.kind for item in node.obligations}
    diagnostic_text = " ".join(item.message.lower() for item in assessment.diagnostics)

    if obligation_kinds & {"domain_resolution", "domain_consistency"} or (
        "domain" in diagnostic_text or "定义域" in diagnostic_text
    ):
        add("domain")
    if "definition_mapping" in obligation_kinds or "definition" in diagnostic_text:
        add("definition")
    if obligation_kinds & {"quantifier_scope", "conjunction_scope"} or (
        "quantifier" in diagnostic_text or "量词" in diagnostic_text
    ):
        add("quantifier")
    if "premise" in obligation_kinds or "premise" in diagnostic_text:
        add("premise")
    if "conclusion" in obligation_kinds or "conclusion" in diagnostic_text:
        add("conclusion")
    if assessment.has_semantic_error and not dimensions:
        add("semantic_scope")
    if not dimensions and node.kind in {"claim", "proof_obligation"}:
        add("semantic_scope")
    return dimensions


def choose_strategy(
    tree: IntentTree,
    node_id: str,
    assessment: FailureAssessment,
    policy: RollbackPolicy,
) -> str:
    """Choose from the frozen 11×3 table, never from provider confidence."""

    reason_code = _classify_reason(assessment)
    strategies = strategy_set(reason_code, tree.nodes[node_id], policy)
    if not strategies:
        raise ValueError(f"no mechanism strategy for {reason_code}")
    return strategies[0]


def _diagnostic_text(diagnostics: list[Diagnostic]) -> list[str]:
    lines: list[str] = []
    for item in diagnostics:
        prefix = f"{item.code}: "
        lines.append(item.message if item.message.startswith(prefix) else prefix + item.message)
    return lines


def _classify_reason(assessment: FailureAssessment) -> str:
    """把失败事实映射为可比较的细粒度原因，而不是统一的生成缺陷标签。"""

    if assessment.has_parent_conflict:
        return "parent_intent_conflict"

    text = " ".join(
        f"{item.code} {item.message} {item.actual or ''}".lower()
        for item in assessment.diagnostics
    )
    rules = (
        (("finish_reason=length", "generation truncated", "output truncated", "token limit"), "generation_truncated"),
        (("infrastructure", "connection error", "api error", "http 429", "environment error", "lake not found"), "infrastructure_error"),
        (("unexpected token", "parse error", "syntax error", "expected ','"), "syntax_error"),
        (("unknown constant", "unknown identifier", "unknown symbol", "mathlib_symbol_unknown"), "unknown_symbol"),
        (("hypothesis is missing", "missing hypothesis", "invalid field", "unknown hypothesis"), "hypothesis_missing"),
        (("type mismatch", "type error", "has type", "expected type"), "type_mismatch"),
        (("tactic failed", "no goals to be solved", "unsolved goals", "tactic_failure",
          "linarith failed to find a contradiction",
          "goal was closed before the tactic could be applied"), "tactic_failure"),
        (("quantifier", "量词"), "quantifier_scope"),
        (("domain", "定义域"), "domain_missing"),
        (("conclusion", "目标表达式", "结论"), "conclusion_mismatch"),
        (("theorem name", "import mathlib", "theorem signature", "定理名"), "theorem_structure"),
    )
    for markers, code in rules:
        if any(marker in text for marker in markers):
            return code

    for item in assessment.diagnostics:
        if item.code == "mathlib_symbol_unknown":
            return "unknown_symbol"
        if item.code not in {
            "low_confidence", "blocking_obligation", "invalid_state",
            "evidence_failure", "critic_semantic_error", "lean_compile_error",
        }:
            return item.code
    if any(item.code == "critic_semantic_error" for item in assessment.diagnostics):
        return "conclusion_mismatch"
    if assessment.has_blocking_obligation:
        return "conclusion_mismatch"
    return "theorem_structure"


def classify_failure_reason(assessment: FailureAssessment) -> str:
    """Public accessor for the frozen failure-to-reason classifier.

    The rollback engine and the C2/C2C/C2R diagnosis layer must agree on the
    real predicted reason, so callers reuse this instead of re-implementing it.
    """

    return _classify_reason(assessment)


def _reason_code(strategy: str, assessment: FailureAssessment) -> str:
    del strategy  # The reason is independent of the selected strategy.
    return _classify_reason(assessment)


def _rollback_to_parent(
    tree: IntentTree,
    node_id: str,
    assessment: FailureAssessment,
    seq: int,
) -> tuple[str, str, list[str], list[str], list[str]]:
    """策略 A 实现：给父节点加一条 blocking 的 rollback_review 义务并降级为
    needs_refinement，把失败子节点标为 blocked。属于"往上退一层重来"。"""
    node = tree.nodes[node_id]
    if node.parent_id is None:
        raise ValueError("cannot roll back a root node")
    parent = tree.nodes[node.parent_id]
    before_status = node.status

    obligation_id = f"obl.rollback.{node.id}.{seq}"
    obligation = Obligation(
        id=obligation_id,
        kind="rollback_review",
        description=(
            f"Child {node.id!r} failed and was rolled back; parent intent must be re-reviewed"
        ),
        status="open",
        severity="blocking",
        owner="critic",
        verification_plan=[
            "Compare parent formal_hint with failed child diagnostics",
            "Re-select decomposition or generation path",
        ],
        diagnostics=_diagnostic_text(assessment.diagnostics),
    )
    parent.obligations.append(obligation)
    parent.status = "needs_refinement"
    parent.confidence = min(parent.confidence, node.confidence)
    parent.evidence.append(
        Evidence(
            id=f"evd.rollback.{node.id}.{seq}",
            kind="rollback_signal",
            status="pending",
            produced_by="rollback_engine",
            artifact=f"rollback-event-{seq}",
            details=f"Failure localized at {node.id}",
        )
    )
    node.status = "blocked"
    node.metadata["rolled_back_to"] = parent.id
    for item in node.evidence:
        if item.status == "fail" and item.active:
            item.active = False
            item.superseded_by = parent.evidence[-1].id

    return (
        parent.id,
        before_status,
        [obligation_id],
        [parent.evidence[-1].id],
        [],
    )


def _decompose_node(
    tree: IntentTree,
    node_id: str,
    assessment: FailureAssessment,
    seq: int,
) -> tuple[str, str, list[str], list[str], list[str]]:
    """策略 B 实现：为每个语义维度造一个子节点（kind=ambiguity 或 proof_obligation，
    带 synthetic source_span、blocking 义务、低置信度），父节点挂一条 warning 级
    recompose 义务——等子义务全履行后再重新组合回父意图。"""
    node = tree.nodes[node_id]
    before_status = node.status
    dimensions = decomposition_dimensions(node, assessment)
    if not dimensions:
        dimensions = ["semantic_scope"]

    added: list[str] = []
    obligation_ids: list[str] = []
    evidence_ids: list[str] = []
    diagnostic_lines = _diagnostic_text(assessment.diagnostics)

    for dimension in dimensions:
        child_id = f"{node.id}.child.{dimension}"
        suffix = 2
        while child_id in tree.nodes:
            child_id = f"{node.id}.child.{dimension}.{suffix}"
            suffix += 1
        child_kind = "ambiguity" if dimension in {"domain", "definition"} else "proof_obligation"
        child_obligation = Obligation(
            id=f"obl.{child_id}.resolve",
            kind=dimension,
            description=f"Resolve {dimension} independently for {node.id}",
            status="open",
            severity="blocking",
            owner="critic",
            verification_plan=[
                "Produce a local formal hint",
                "Attach Critic or Lean evidence",
                "Discharge this obligation before recomposition",
            ],
            diagnostics=diagnostic_lines,
        )
        child = IntentNode(
            id=child_id,
            kind=child_kind,
            role=f"decomposed_{dimension}",
            summary=f"Independent {dimension} refinement for {node.summary}",
            source_span=replace(node.source_span, synthetic=True),
            formal_hint=FormalHint(
                level="ambiguous",
                preconditions=diagnostic_lines,
                notes=["Created by Critic-driven decomposition"],
            ),
            obligations=[child_obligation],
            confidence=node.confidence,
            parent_id=node.id,
            status="needs_refinement",
            metadata={"created_by": "decomposition", "dimension": dimension},
        )
        tree.nodes[child_id] = child
        node.children_ids.append(child_id)
        added.append(child_id)
        obligation_ids.append(child_obligation.id)

    recompose_id = f"obl.recompose.{node.id}.{seq}"
    node.obligations.append(
        Obligation(
            id=recompose_id,
            kind="recomposition",
            description="Recombine discharged child refinements into the parent intent",
            status="open",
            severity="warning",
            owner="compiler",
            verification_plan=["All blocking child obligations discharged", "Critic recheck"],
        )
    )
    obligation_ids.append(recompose_id)
    node.status = "needs_refinement"
    node.metadata["decomposition_dimensions"] = list(
        dict.fromkeys(
            list(node.metadata.get("decomposition_dimensions", [])) + dimensions
        )
    )
    evidence_ids.append(
        _append_pending_evidence(
            node,
            kind="decomposition_request",
            artifact=f"decomposition-event-{seq}",
            details=f"Decomposed into {', '.join(dimensions)}",
        )
    )
    return node.id, before_status, added, obligation_ids, evidence_ids


def _append_pending_evidence(
    node: IntentNode, kind: str, artifact: str, details: str
) -> str:
    evidence_id = f"evd.{kind}.{node.id}.{len(node.evidence) + 1}"
    node.evidence.append(
        Evidence(
            id=evidence_id,
            kind=kind,
            status="pending",
            produced_by="rollback_engine",
            artifact=artifact,
            details=details,
        )
    )
    return evidence_id


def _re_elaborate_node(
    tree: IntentTree,
    node_id: str,
    assessment: FailureAssessment,
    seq: int,
) -> tuple[str, str, list[str], list[str], list[str]]:
    """策略 C 实现：**树形不变**，只给本节点写一条 blocking 的 reelaboration 义务
    和 pending 证据，诊断信息交给 LLM 定点重做；attempts 计数控制预算。
    注意：这里只"发出请求"，真正的重精化由外部 provider 完成后再回填。"""
    node = tree.nodes[node_id]
    before_status = node.status
    attempts = int(node.metadata.get("reelaboration_attempts", 0)) + 1
    node.metadata["reelaboration_attempts"] = attempts
    diagnostic_lines = _diagnostic_text(assessment.diagnostics)

    obligation = next(
        (
            item
            for item in node.obligations
            if item.kind == "reelaboration" and item.status in {"open", "blocked"}
        ),
        None,
    )
    if obligation is None:
        obligation = Obligation(
            id=f"obl.reelaborate.{node.id}.{seq}",
            kind="reelaboration",
            description="Re-elaborate this node using the attached diagnostics",
            status="open",
            severity="blocking",
            owner="llm",
            verification_plan=[
                "Preserve source_span and parent intent",
                "Repair only the diagnosed formalization defect",
                "Attach new Lean or Critic evidence",
            ],
        )
        node.obligations.append(obligation)
    obligation.diagnostics = list(
        dict.fromkeys(list(obligation.diagnostics) + diagnostic_lines)
    )
    obligation.verification_plan = list(
        dict.fromkeys(
            list(obligation.verification_plan)
            + [f"Re-elaboration attempt {attempts}"]
        )
    )

    node.status = "needs_refinement"
    evidence_id = _append_pending_evidence(
        node,
        kind="reelaboration_request",
        artifact=f"reelaboration-event-{seq}",
        details=f"Attempt {attempts}: {'; '.join(diagnostic_lines)}",
    )
    return node.id, before_status, [], [obligation.id], [evidence_id]


def rollback(
    tree: IntentTree,
    node_id: str,
    policy: RollbackPolicy | None = None,
) -> RollbackResult:
    """【主循环】定位最深失败 → 评估 → 选策 → 执行 → 记事件，直到无失败、
    需要外部动作（B/C）或用尽步数。每步都校验树不变量，事件链写入审计轨迹。"""
    policy = policy or RollbackPolicy()
    tree.validate()
    if node_id not in tree.nodes:
        raise KeyError(f"unknown node id: {node_id}")

    events: list[RollbackEvent] = []
    current_id = node_id
    status = "exhausted"
    message = "Rollback step limit reached"

    for _ in range(policy.max_steps):
        focus_id = localize_failure(tree, current_id, threshold=policy.threshold)
        if focus_id is None:
            status = "resolved"
            message = "No failing node remains under the requested subtree"
            break

        focus = tree.nodes[focus_id]
        assessment = assess_node(tree, focus_id, threshold=policy.threshold)
        strategy = choose_strategy(tree, focus_id, assessment, policy)
        reason_pool = candidate_reason_pool(tree, focus_id, policy)

        seq = len(tree.metadata.get("rollback_trace", [])) + len(events) + 1
        before_status = focus.status
        before_confidence = focus.confidence

        if strategy == "A":
            next_id, _, obligation_ids, evidence_ids, _ = _rollback_to_parent(
                tree, focus_id, assessment, seq
            )
            children_added: list[str] = []
            reason_code = _reason_code(strategy, assessment)
            reason = "Roll back to the parent and re-select the generation path"
        elif strategy == "B":
            next_id, _, children_added, obligation_ids, evidence_ids = _decompose_node(
                tree, focus_id, assessment, seq
            )
            reason_code = _reason_code(strategy, assessment)
            reason = "Keep the current abstraction and split independent obligations"
        else:
            next_id, _, children_added, obligation_ids, evidence_ids = _re_elaborate_node(
                tree, focus_id, assessment, seq
            )
            reason_code = _reason_code(strategy, assessment)
            reason = "Keep the tree shape and request targeted re-elaboration"

        after = tree.nodes[next_id]
        event = RollbackEvent(
            seq=seq,
            node_id=focus_id,
            strategy=strategy,
            reason_code=reason_code,
            reason=reason,
            diagnostics=assessment.diagnostics,
            before_status=before_status,
            after_status=after.status,
            before_confidence=before_confidence,
            after_confidence=after.confidence,
            parent_id=focus.parent_id,
            children_added=children_added,
            obligation_ids=obligation_ids,
            evidence_ids=evidence_ids,
            focus_after=next_id,
            metadata={
                "attempt": int(focus.metadata.get("reelaboration_attempts", 0)),
                "primary_reason_code": primary_reason_code(reason_code),
                "candidate_reason_pool": reason_pool,
                "candidate_reason_pool_size": len(reason_pool),
                "available_strategies": list(
                    strategy_set(reason_code, focus, policy)
                ),
            },
        )
        events.append(event)

        if strategy == "A":
            status = "awaiting_reelaboration"
            message = "Failure rolled back; waiting for parent-intent re-elaboration"
            current_id = next_id
            break
        if strategy == "C":
            status = "awaiting_reelaboration"
            message = "Diagnostics written to obligations; waiting for LLM re-elaboration"
            current_id = next_id
            break
        if strategy == "B":
            status = "awaiting_child_refinement"
            message = "Child obligations created; waiting for independent refinement"
            current_id = next_id
            break
        current_id = next_id
    else:
        current_id = current_id

    if events:
        trace = tree.metadata.setdefault("rollback_trace", [])
        trace.extend(event.to_dict() for event in events)
    return RollbackResult(
        tree=tree,
        events=events,
        status=status,
        focus_node_id=current_id,
        message=message,
    )
