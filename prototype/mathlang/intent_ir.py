"""Target-neutral intent IR for math-language to Lean 4 formalization.

The tree is a decomposition of mathematical meaning and proof obligations,
not a mirror of the source AST.  Nodes are serializable, traceable and can be
locally refined or rolled back by a Critic-driven compiler.

【研究定位 / 中文注释】
本模块是整个"数学化通用编程语言与可审计编译"研究的**核心数据模型**。
它定义的 IntentTree 不是源代码的 AST，而是"数学意图 + 证明义务"的分解树：
- 每个节点是一个可独立验收的意图单元（一个命题、一个定义、一条约束……）；
- 节点带溯源（source_span）、形式化提示（formal_hint）、待办义务（obligations）
  与验证证据（evidence），因此Critic 能定位到失败节点并只回退那一支；
- can_lower() / requires_fallback() 把"能否送入 Lean"变成可机器判定的规则，
  这是"可审计正确性保障"的落点。

一句话记忆：节点 = 可独立验收的意图单元；树 = 意图的分解与回退边界。
下面每个字段都配了中文注释，取值集合见 NODE_KINDS / NODE_STATUSES 等常量。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


# schema 版本：序列化时写入，反序列化时校验，防止旧结构被误读为新结构。
SCHEMA_VERSION = "unified-intent-ir/0.1"

# 节点的语义种类（**封闭枚举**，__post_init__ 会校验）。
# 注意这里没有 if/call 这类 AST 节点——IR 描述的是"意图"不是"控制流"。
NODE_KINDS = {
    "claim",                # 待证明的数学命题（如"素数无限"）
    "definition",           # 定义（如 prime n、Nat.Prime）
    "domain_constraint",    # 定义域/取值约束（如 n : ℕ、x > 0）
    "assumption",           # 前提假设
    "proof_obligation",     # 证明义务：需要 Lean 完成证明的子目标
    "lowering_obligation",  # 降级义务：lowering 时必须满足的条件
    "ambiguity",            # 源文本歧义，需人工或 LLM 消歧
    "witness_plan",         #  witnesses/构造方案（如"取 p = n!+1 的素因子"）
}

# 节点总状态（封闭枚举）。成熟度大致沿此序列推进：
# draft → needs_refinement → fallback_required/blocked → ready_to_lower → lowered → verified
NODE_STATUSES = {
    "draft",               # 刚解析出来，未精化
    "needs_refinement",    # 信息不足，需继续精化
    "fallback_required",   # Critic 判定失败，需回退重精化
    "blocked",             # 被阻塞（如依赖未解决）
    "ready_to_lower",      # 可送入 Lean（等价于 can_lower 为真）
    "lowered",             # 已生成 Lean 代码
    "verified",            # Lean 类型检查通过
}

# 义务状态：open 未解、discharged 已履行、blocked 被阻塞、waived 豁免。
OBLIGATION_STATUSES = {"open", "discharged", "blocked", "waived"}

# 义务严重度：blocking 会**卡死** lowering；warning/info 不卡但要记录。
OBLIGATION_SEVERITIES = {"blocking", "warning", "info"}

# 证据状态：pass 通过、fail 失败、pending 待验证、unknown 未知。
EVIDENCE_STATUSES = {"pass", "fail", "pending", "unknown"}

# 形式化精化等级（**不是**一次性跳到顶，而是渐进阶梯）：
# ambiguous → surface → TYPED_SPEC → typed → elaborated → verified
# 其中 TYPED_SPEC 是 LLM 生成的初始规格：看着像类型化了，可能仍漏语义约束。
REFINEMENT_LEVELS = {
    "ambiguous",
    "surface",
    "typed",
    "TYPED_SPEC",
    "elaborated",
    "verified",
}


@dataclass
class SourceSpan:
    """【溯源】回答"这个节点从哪句话来"——Critic 靠它把失败定位回源码。"""

    doc_id: str          # 来源文档标识（数据集里通常是题目 id，如 mathd_algebra_48）
    start_line: int      # 起始行号（1-based）
    start_col: int       # 起始列号（1-based）
    end_line: int        # 结束行号（1-based）
    end_col: int         # 结束列号（1-based）
    text: str            # 对应的原文片段（如"对任意自然数 n，存在素数 p > n。"）
    synthetic: bool = False  # True = 人工/程序伪造的节点（如回退时插入的修复节点）

    def __post_init__(self) -> None:
        # 不变量：doc_id 非空、行列号为正且 end 不早于 start；
        # 非 synthetic 的 span 必须有原文——否则审计链断掉。
        if not self.doc_id:
            raise ValueError("source_span.doc_id must not be empty")
        if min(self.start_line, self.start_col, self.end_line, self.end_col) < 1:
            raise ValueError("source_span line/column values must be positive")
        if (self.end_line, self.end_col) < (self.start_line, self.start_col):
            raise ValueError("source_span end must not precede start")
        if not self.synthetic and not self.text:
            raise ValueError("non-synthetic source_span.text must not be empty")


@dataclass
class FormalHint:
    """【形式化提示】当前精化到什么程度——不是最终 Lean 代码，而是"线索"。"""

    target: str = "lean4"                       # 目标验证器，当前固定 lean4
    level: str = "surface"                      # 精化等级，见 REFINEMENT_LEVELS 阶梯
    type_signature: str | None = None           # 类型签名（如 theorem (n : ℕ) : ...），can_lower 的硬条件之一
    preconditions: list[str] = field(default_factory=list)  # 前置条件（如 n > 0）
    definitions: dict[str, str] = field(default_factory=dict)  # 需要引用的定义及其含义
    lean_fragment: str | None = None            # 已生成的 Lean 片段；与 type_signature 至少有一个，否则不能 lowering
    notes: list[str] = field(default_factory=list)           # 给人看的补充说明

    def __post_init__(self) -> None:
        # 只校验 target 非空与 level 属于封闭集合；内容正确性交给后续 Critic/Lean。
        if not self.target:
            raise ValueError("formal_hint.target must not be empty")
        if self.level not in REFINEMENT_LEVELS:
            raise ValueError(f"unknown refinement level: {self.level}")


@dataclass
class Obligation:
    """【义务】待办清单：必须履行的条件，severity=blocking 时会卡死 lowering。"""

    id: str                       # 义务编号（如 obl.root.statement_fidelity）
    kind: str                     # 义务类型（如 semantic_equivalence、proof_synthesis）
    description: str              # 人话说明：要验证什么
    status: str = "open"          # open/discharged/blocked/waived，见 OBLIGATION_STATUSES
    severity: str = "blocking"    # blocking 卡死 lowering；warning/info 只警告
    owner: str = "critic"         # 谁负责履行（critic / lean / human）
    verification_plan: list[str] = field(default_factory=list)  # 验证步骤（如"比较量词、定义域、谓词和关系"）
    diagnostics: list[str] = field(default_factory=list)        # 失败时的诊断信息；规范早期版本遗漏，代码已实现

    def __post_init__(self) -> None:
        if not self.id or not self.kind or not self.description:
            raise ValueError("obligation id/kind/description must not be empty")
        if self.status not in OBLIGATION_STATUSES:
            raise ValueError(f"unknown obligation status: {self.status}")
        if self.severity not in OBLIGATION_SEVERITIES:
            raise ValueError(f"unknown obligation severity: {self.severity}")
        if not self.owner:
            raise ValueError("obligation owner must not be empty")


@dataclass
class Evidence:
    """【证据】义务履行留下的记录。关键设计：失败的证据**不删**，只标记失活。"""

    id: str                         # 证据编号
    kind: str                       # 证据类型（如 critic_review / lean_check）
    status: str                     # pass/fail/pending/unknown，见 EVIDENCE_STATUSES
    produced_by: str                # 产出者（critic / lean / compiler）
    artifact: str                   # 证据存放处（文件路径或内联引用）
    details: str = ""               # 细节说明（如 Lean 诊断文本）
    score: float | None = None      # Critic 评分，0–1；None 表示未评分
    active: bool = True             # True = 当前有效。失败证据设 False 以免永久阻塞 lowering
    superseded_by: str | None = None  # 替代它的新证据 id——审计链可追溯"哪条证据被谁取代"

    def __post_init__(self) -> None:
        if not self.id or not self.kind or not self.produced_by or not self.artifact:
            raise ValueError("evidence id/kind/produced_by/artifact must not be empty")
        if self.status not in EVIDENCE_STATUSES:
            raise ValueError(f"unknown evidence status: {self.status}")
        if self.score is not None and not 0.0 <= self.score <= 1.0:
            raise ValueError("evidence score must be in [0, 1]")


@dataclass
class IntentNode:
    """【意图节点】一个可独立验收的意图单元——IR 的基本单位。

    字段分六组记忆：
      身份     id / kind / role / summary
      溯源     source_span
      形式化   formal_hint
      义务     obligations
      证据与状态 evidence / confidence / status
      树结构   parent_id / children_ids
    """

    # —— 身份 ——
    id: str                  # 节点唯一标识，稳定不漂移；回退与追踪全靠它
    kind: str                # 语义种类，封闭枚举 NODE_KINDS（代码会校验）
    role: str                # 在证明分解中的角色，自由文本，比 kind 更细（如 theorem_statement）
    summary: str             # 给人看的白话摘要（如"素数在自然数中无上界"）

    # —— 溯源与形式化 ——
    source_span: SourceSpan  # 从源码哪句话来
    formal_hint: FormalHint  # 当前精化到什么程度

    # —— 义务与证据 ——
    obligations: list[Obligation] = field(default_factory=list)  # 待办义务清单
    evidence: list[Evidence] = field(default_factory=list)       # 验证证据清单

    # —— 总评分与状态 ——
    confidence: float = 0.0            # 节点置信度 0–1；can_lower 的门槛默认 0.85
    status: str = "draft"              # 节点总状态，封闭枚举 NODE_STATUSES

    # —— 树结构 ——
    parent_id: str | None = None       # 父节点 id；根节点为 None
    children_ids: list[str] = field(default_factory=list)  # 子节点 id 列表；构成分解树

    metadata: dict[str, Any] = field(default_factory=dict)  # 扩展字段，不参与判定逻辑

    def __post_init__(self) -> None:
        # 不变量：枚举合法、置信度在 [0,1]、不能自为父、子节点不重复、
        # 单个节点内义务 id 与证据 id 各自唯一（否则审计链会串味）。
        if not self.id or not self.role or not self.summary:
            raise ValueError("node id/role/summary must not be empty")
        if self.kind not in NODE_KINDS:
            raise ValueError(f"unknown intent node kind: {self.kind}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("node confidence must be in [0, 1]")
        if self.status not in NODE_STATUSES:
            raise ValueError(f"unknown node status: {self.status}")
        if self.parent_id == self.id:
            raise ValueError("a node cannot be its own parent")
        if len(set(self.children_ids)) != len(self.children_ids):
            raise ValueError("children_ids must not contain duplicates")
        obligation_ids = [item.id for item in self.obligations]
        evidence_ids = [item.id for item in self.evidence]
        if len(set(obligation_ids)) != len(obligation_ids):
            raise ValueError("obligation ids must be unique within a node")
        if len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("evidence ids must be unique within a node")

    @property
    def blocking_obligations(self) -> list[Obligation]:
        """尚未履行的 blocking 义务——can_lower 只看这些，warning 不卡。"""
        return [
            item
            for item in self.obligations
            if item.severity == "blocking" and item.status in {"open", "blocked"}
        ]

    @property
    def open_obligations(self) -> list[Obligation]:
        """所有未解决义务（不分严重度）——高置信度节点仍可有 open 的 warning。"""
        return [item for item in self.obligations if item.status in {"open", "blocked"}]

    @property
    def has_failed_evidence(self) -> bool:
        """是否存在**仍生效**的失败证据；失活（active=False）的失败证据不算。"""
        return any(item.status == "fail" and item.active for item in self.evidence)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IntentNode":
        return cls(
            id=data["id"],
            kind=data["kind"],
            role=data["role"],
            summary=data["summary"],
            source_span=SourceSpan(**data["source_span"]),
            formal_hint=FormalHint(**data["formal_hint"]),
            obligations=[Obligation(**item) for item in data["obligations"]],
            evidence=[Evidence(**item) for item in data["evidence"]],
            confidence=data["confidence"],
            parent_id=data["parent_id"],
            children_ids=list(data["children_ids"]),
            status=data["status"],
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class IntentTree:
    """【意图树】分解树的容器与判定入口。

    不变量（validate() 每次结构变更都会重跑）：
      1. schema 版本一致；2. root_id 指向存在的节点；3. 字典 key 与 node.id 一致；
      4. 父子指针双向一致；5. 恰好一个根、无环、无孤立节点。
    这些不变量是"局部回退"正确性的前提——回退只动一个分支，不能破坏树。
    """

    root_id: str                                      # 根节点 id，唯一入口
    nodes: dict[str, IntentNode] = field(default_factory=dict)  # id → 节点，全量索引
    schema_version: str = SCHEMA_VERSION               # 结构版本，反序列化时校验
    metadata: dict[str, Any] = field(default_factory=dict)      # 题目级附加信息

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """重建/校验不变量，任何 add/attach 之后自动调用。"""
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version: {self.schema_version}")
        if self.root_id not in self.nodes:
            raise ValueError("root_id must reference an existing node")

        for key, node in self.nodes.items():
            if key != node.id:
                raise ValueError(f"node key {key!r} does not match node id {node.id!r}")
            if node.parent_id is not None:
                if node.parent_id not in self.nodes:
                    raise ValueError(f"unknown parent {node.parent_id!r} for {node.id!r}")
                if node.id not in self.nodes[node.parent_id].children_ids:
                    raise ValueError(f"parent {node.parent_id!r} does not list child {node.id!r}")
            for child_id in node.children_ids:
                if child_id not in self.nodes:
                    raise ValueError(f"unknown child {child_id!r} for {node.id!r}")
                if self.nodes[child_id].parent_id != node.id:
                    raise ValueError(f"child {child_id!r} has inconsistent parent_id")

        roots = [node.id for node in self.nodes.values() if node.parent_id is None]
        if roots != [self.root_id]:
            raise ValueError(f"tree must have exactly one root; found {roots!r}")

        # DFS 三色标记：active 用于检测环，visited 用于检测孤立节点。
        visited: set[str] = set()
        active: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in active:
                raise ValueError(f"cycle detected at {node_id!r}")
            if node_id in visited:
                return
            active.add(node_id)
            for child_id in self.nodes[node_id].children_ids:
                visit(child_id)
            active.remove(node_id)
            visited.add(node_id)

        visit(self.root_id)
        if visited != set(self.nodes):
            disconnected = sorted(set(self.nodes) - visited)
            raise ValueError(f"disconnected nodes: {disconnected!r}")

    def add_node(self, node: IntentNode) -> None:
        """加入节点；若带 parent_id 会同时挂到父节点的 children_ids。"""
        if node.id in self.nodes:
            raise ValueError(f"duplicate node id: {node.id}")
        self.nodes[node.id] = node
        if node.parent_id is not None:
            parent = self.nodes.get(node.parent_id)
            if parent is None:
                raise ValueError(f"unknown parent: {node.parent_id}")
            parent.children_ids.append(node.id)
        self.validate()

    def attach_child(self, parent_id: str, child_id: str) -> None:
        """把已存在的节点挂为子节点；已挂载则幂等返回。"""
        if parent_id not in self.nodes or child_id not in self.nodes:
            raise ValueError("parent and child must exist")
        parent = self.nodes[parent_id]
        child = self.nodes[child_id]
        if child_id in parent.children_ids:
            return
        if child.parent_id is not None:
            raise ValueError(f"child {child_id!r} already has a parent")
        parent.children_ids.append(child_id)
        child.parent_id = parent_id
        self.validate()

    def can_lower(self, node_id: str, min_confidence: float = 0.85) -> bool:
        """能否送入 Lean：五条**同时**满足（规范第 5 节的判定规则）。

        1. status == ready_to_lower
        2. confidence >= 门槛（默认 0.85）
        3. 没有未解决的 blocking 义务（warning 不算）
        4. 没有仍生效的失败证据（失活的不算）
        5. 有类型签名或 Lean 片段（否则没有形式化目标）
        注意：can_lower 为真 ≠ 证明完成，只说明"命题够清楚，可以送进 Lean"。
        """
        node = self.nodes[node_id]
        has_formal_target = bool(
            node.formal_hint.type_signature or node.formal_hint.lean_fragment
        )
        return (
            node.status == "ready_to_lower"
            and node.confidence >= min_confidence
            and not node.blocking_obligations
            and not node.has_failed_evidence
            and has_formal_target
        )

    def requires_fallback(self, node_id: str, min_confidence: float = 0.85) -> bool:
        """是否需要 Critic 回退：与 can_lower 近似互补（但不完全取反）。"""
        node = self.nodes[node_id]
        return (
            node.status in {"fallback_required", "blocked", "needs_refinement"}
            or node.confidence < min_confidence
            or bool(node.blocking_obligations)
            or node.has_failed_evidence
        )

    def lowerable_nodes(self, min_confidence: float = 0.85) -> list[str]:
        """全树中可 lowering 的节点 id 列表。"""
        return [
            node_id
            for node_id in self.nodes
            if self.can_lower(node_id, min_confidence=min_confidence)
        ]

    def fallback_nodes(self, min_confidence: float = 0.85) -> list[str]:
        """全树中需要回退的节点 id 列表。"""
        return [
            node_id
            for node_id in self.nodes
            if self.requires_fallback(node_id, min_confidence=min_confidence)
        ]

    def walk(self, node_id: str | None = None) -> Iterable[IntentNode]:
        """深度优先遍历；不传 node_id 则从根开始。"""
        current = self.root_id if node_id is None else node_id
        yield self.nodes[current]
        for child_id in self.nodes[current].children_ids:
            yield from self.walk(child_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "root_id": self.root_id,
            "metadata": self.metadata,
            "nodes": {node_id: node.to_dict() for node_id, node in self.nodes.items()},
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IntentTree":
        return cls(
            root_id=data["root_id"],
            nodes={
                node_id: IntentNode.from_dict(node_data)
                for node_id, node_data in data["nodes"].items()
            },
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, text: str) -> "IntentTree":
        return cls.from_dict(json.loads(text))
