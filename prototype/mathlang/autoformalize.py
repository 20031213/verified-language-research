"""Single-problem, auditable autoformalization loop.

The built-in rule provider handles simple algebra expansion without consulting
miniF2F reference proofs. OpenAI-compatible providers use the same auditable
Candidate/Critic/Lean seam; generic statements receive structural Critic checks.

【研究定位 / 中文注释】
把一道 miniF2F 题从"自然语言陈述"走成"经 Lean 验证的定理"的**可审计闭环**：

  provider.generate（LLM 或规则）→ Candidate
    → review_candidate（Critic 结构检查，不调 Lean）
    → _initial_tree / _apply_candidate（写入 IntentTree）
    → rollback（失败时按 A/B/C 策略修复）
    → Mathlib 符号预验证（索引检索 + Lean #check 权威确认）
    → verifier.verify（真调 Lean 4）
    → 成功则 verified，失败则带诊断重来

每一轮的 candidate / critic / mathlib_symbols / lean / rollback 都进 attempt_log，
最终连同 rollback_trace 和 final_tree 一起返回——这是"可审计"的证据。
注意边界：内置 rule provider 只覆盖一种代数展开句式；通用语句 Critic 只做
结构检查，自然语言等价性**未被独立证明**，文档里不能吹成已验证。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from .critic_rollback import RollbackPolicy, localize_failure, rollback
from .intent_ir import (
    Evidence,
    FormalHint,
    IntentNode,
    IntentTree,
    Obligation,
    SourceSpan,
)
from .lean_verify import LeanEnvironmentError, LeanVerificationResult
from .mathlib_symbols import MathlibSymbolIndex, find_mathlib_directory
from .statement_equivalence import StatementCheck, check_statement


_EXPANSION_RE = re.compile(
    r"Expand the following expression:\s*\$([^$]+)\$\s*"
    r"Show that it is\s*\$?([0-9A-Za-z+\-*/^(). ]+?)\$?\.",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(r"\b(?:sorry|admit|sorryAx)\b")


class Verifier(Protocol):
    def verify(self, source: str, stem: str = "Candidate") -> LeanVerificationResult: ...


class CandidateProvider(Protocol):
    name: str

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> "Candidate": ...


class SemanticReviewer(Protocol):
    def evaluate_semantics(self, informal_statement: str, lean_code: str) -> dict[str, Any]: ...


@dataclass
class Candidate:
    """【候选】provider 生成的一份 Lean 定理源代码 + 出处。

    confidence 仅保留给显式校准流程；普通 provider 不自报先验，使用 None。
    """

    source: str                    # Lean 源码（含 import Mathlib 与 theorem ... := by）
    confidence: float | None       # 显式校准值；未校准时为 None，不参与 Critic 门禁
    provider: str                  # 生成者标识（llm 模型名或规则 provider 名）
    notes: list[str] = field(default_factory=list)  # 生成说明（如"未使用参考证明"）
    confidence_source: str | None = None
    confidence_evidence: dict[str, Any] | None = None


@dataclass
class CriticReview:
    """【Critic 评审】在启动 Lean 之前的轻量结构检查，不含真正的语义等价证明。"""

    passed: bool                   # 所有 checks 通过才为 True
    confidence: float              # 实际 Critic 检查的通过比例
    diagnostics: list[str]         # 失败诊断，会喂给下一轮重精化
    checks: dict[str, bool]        # 各检查项：置信度/定理名/Mathlib/签名/无占位符/表达式保留


def _parse_expansion(statement: str) -> tuple[str, str]:
    match = _EXPANSION_RE.search(statement)
    if match is None:
        raise ValueError("unsupported informal statement: expected an algebra expansion")
    return match.group(1).strip(), match.group(2).strip()


def _math_to_lean(expression: str) -> str:
    compact = re.sub(r"\s+", "", expression)
    compact = re.sub(r"(?<=\d)(?=[A-Za-z(])", " * ", compact)
    compact = re.sub(r"(?<=\))(?=[(A-Za-z])", " * ", compact)
    compact = re.sub(r"\s*([+\-])\s*", r" \1 ", compact)
    return compact


def _canonical_expression(expression: str) -> str:
    return re.sub(r"[\s*]", "", expression)


def _theorem_signature(source: str, theorem_name: str) -> str | None:
    match = re.search(
        rf"(?ms)^\s*theorem\s+{re.escape(theorem_name)}\b(.*?)\s*:=",
        source,
    )
    return match.group(1).strip() if match is not None else None


def _typed_spec(
    statement: str,
    theorem_name: str,
    source: str,
) -> tuple[str | None, list[str], bool]:
    try:
        expression, target = _parse_expansion(statement)
    except ValueError:
        return _theorem_signature(source, theorem_name), [statement], True
    return (
        f"{_math_to_lean(expression)} = {_math_to_lean(target)}",
        [expression, target],
        False,
    )


class AlgebraExpansionProvider:
    """内置规则 provider：只处理"Expand the following expression: $...$ Show that it is $..."这一种句式。

    不看参考答案，靠正则抽出表达式/目标，生成 `theorem name (x : ℂ) : ... := by ring`。
    作用是让闭环在没有 LLM、没有 API key 的机器上也能跑通并测试——不是通用形式化器。
    """

    name = "rule_based_algebra_expansion"

    def generate(
        self,
        problem: dict[str, Any],
        diagnostics: Sequence[str] = (),
    ) -> Candidate:
        statement = str(problem.get("informal_statement", ""))
        expression, target = _parse_expansion(statement)
        variables = sorted(set(re.findall(r"[A-Za-z]", expression)))
        if len(variables) != 1:
            raise ValueError("algebra expansion provider supports exactly one variable")
        variable = variables[0]
        theorem_name = str(problem.get("name", ""))
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", theorem_name) is None:
            raise ValueError("problem name is not a valid Lean theorem identifier")

        left = _math_to_lean(expression)
        right = _math_to_lean(target)
        source = (
            "import Mathlib\n\n"
            "set_option maxHeartbeats 0\n\n"
            f"theorem {theorem_name} ({variable} : ℂ) :\n"
            f"  {left} = {right} := by\n"
            "  ring\n"
        )
        notes = ["Generated only from name and informal_statement; no reference proof used"]
        if diagnostics:
            notes.append(f"Re-generation diagnostics: {'; '.join(diagnostics)}")
        return Candidate(
            source=source,
            confidence=None,
            provider=self.name,
            notes=notes,
            confidence_source="not_reported",
        )


def create_provider(
    provider_name: str = "llm",
    *,
    model: str | None = None,
    base_url: str | None = None,
) -> CandidateProvider:
    """provider 工厂：`llm` = OpenAI 兼容服务（默认，可传 model/base_url），
    `rule` = 内置代数展开规则。CLI 的 --provider/--model/--base-url 走这里。"""

    if provider_name == "rule":
        return AlgebraExpansionProvider()
    if provider_name == "llm":
        from .llm_provider import LLMProvider

        return LLMProvider(model=model, base_url=base_url)
    raise ValueError(f"unknown provider: {provider_name}")


def review_candidate(
    problem: dict[str, Any],
    candidate: Candidate,
) -> CriticReview:
    """Critic 的结构检查：定理名、import、签名、占位符与表达式保留。

    provider 自报 confidence 不参与门禁；评审置信度只由实际检查的通过比例
    计算。结构检查通过不代表自然语言与 Lean 命题已经语义等价。
    """

    statement = str(problem.get("informal_statement", ""))
    name = str(problem.get("name", ""))
    checks: dict[str, bool] = {}
    diagnostics: list[str] = []

    checks["theorem_name_preserved"] = (
        re.search(rf"(?m)^\s*theorem\s+{re.escape(name)}\b", candidate.source)
        is not None
    )
    if not checks["theorem_name_preserved"]:
        diagnostics.append(f"candidate does not preserve theorem name {name!r}")

    checks["mathlib_imported"] = (
        re.search(r"(?m)^\s*import\s+Mathlib\s*$", candidate.source) is not None
    )
    if not checks["mathlib_imported"]:
        diagnostics.append("candidate must import Mathlib")

    checks["theorem_signature_present"] = _theorem_signature(candidate.source, name) is not None
    if not checks["theorem_signature_present"]:
        diagnostics.append("candidate must contain a theorem declaration with a proof")

    checks["no_proof_placeholders"] = _PLACEHOLDER_RE.search(candidate.source) is None
    if not checks["no_proof_placeholders"]:
        diagnostics.append("candidate contains a forbidden proof placeholder")

    try:
        expression, target = _parse_expansion(statement)
        canonical_source = _canonical_expression(candidate.source)
        checks["source_expression_preserved"] = (
            _canonical_expression(expression) in canonical_source
        )
        checks["target_expression_preserved"] = (
            _canonical_expression(target) in canonical_source
        )
    except ValueError:
        # Outside the narrow algebra family, Critic performs structural checks;
        # Lean checks the proof, but natural-language equivalence remains heuristic.
        pass

    if checks.get("source_expression_preserved") is False:
        diagnostics.append("candidate does not preserve the source expression")
    if checks.get("target_expression_preserved") is False:
        diagnostics.append("candidate does not preserve the requested target expression")

    passed = all(checks.values())
    confidence = sum(checks.values()) / len(checks) if checks else 0.0
    return CriticReview(
        passed=passed,
        confidence=confidence,
        diagnostics=diagnostics,
        checks=checks,
    )


def _initial_tree(
    problem: dict[str, Any],
    candidate: Candidate,
    review: CriticReview,
    *,
    critic_enabled: bool = True,
) -> IntentTree:
    """把第一份候选包装成可分解的语义 IntentTree。

    根节点保留跨节点的总义务与审计证据；定义/类型节点和 Lean 降级节点
    是两个独立子节点。后续可在子节点上定位父意图冲突，也可在根节点上按
    语义义务走细粒度分解，不再因为 atomic=True 把 A/B 路径堵死。
    """
    name = str(problem["name"])
    statement = str(problem.get("informal_statement", ""))
    root_id = f"intent.{name}"
    type_signature, preconditions, structural_mode = _typed_spec(
        statement, name, candidate.source
    )
    critic_status = "pass" if review.passed else "fail"
    semantic_description = (
        "Structural mapping reviewed; natural-language equivalence is not independently proven"
        if critic_enabled and structural_mode
        else "Preserve the source and target expressions from the informal statement"
        if critic_enabled
        else "Natural-language equivalence was not reviewed because Critic is disabled"
    )
    semantic_status = (
        "waived"
        if critic_enabled and structural_mode and review.passed
        else "discharged"
        if critic_enabled and review.passed
        else "blocked"
        if critic_enabled
        else "open"
    )
    obligations = [
        Obligation(
            id=f"obl.{name}.source_intent",
            kind="semantic_equivalence",
            description=semantic_description,
            status=semantic_status,
            severity="warning" if not critic_enabled or structural_mode else "blocking",
            owner="critic",
            verification_plan=(
                ["Structural theorem/import checks only; semantic equivalence not proven"]
                if critic_enabled and structural_mode
                else ["Compare canonical source and target expressions"]
                if critic_enabled
                else ["Not evaluated in this arm; enable Critic to assess source-intent mapping"]
            ),
            diagnostics=review.diagnostics,
        ),
        Obligation(
            id=f"obl.{name}.no_placeholders",
            kind="definition_mapping",
            description="Candidate must not contain sorry, admit, or sorryAx",
            status=(
                "discharged" if review.checks["no_proof_placeholders"] else "blocked"
            )
            if critic_enabled
            else "open",
            severity="blocking",
            owner="critic" if critic_enabled else "lean4",
            verification_plan=["Reject proof placeholders before invoking Lean"],
            diagnostics=review.diagnostics,
        ),
        Obligation(
            id=f"obl.{name}.lean_typecheck",
            kind="lowering_obligation",
            description="Lean 4 must accept the candidate without warnings treated as failures",
            status="open",
            severity="warning",
            owner="lean4",
            verification_plan=["Run lake env lean on the exact candidate source"],
        ),
    ]
    root = IntentNode(
        id=root_id,
        kind="claim",
        role="formalization_root",
        summary=statement,
        source_span=SourceSpan(
            doc_id=f"minif2f/{name}",
            start_line=1,
            start_col=1,
            end_line=1,
            end_col=len(statement) + 1,
            text=statement,
        ),
        formal_hint=FormalHint(
            target="lean4",
            level="TYPED_SPEC",
            type_signature=type_signature,
            preconditions=preconditions,
            lean_fragment=candidate.source,
            notes=candidate.notes,
        ),
        obligations=obligations,
        evidence=(
            [
                Evidence(
                    id=f"evd.{name}.critic.1",
                    kind="critic_semantic_review",
                    status=critic_status,
                    produced_by=candidate.provider,
                    artifact="candidate-1",
                    details="; ".join(review.diagnostics) or "all Critic checks passed",
                    score=review.confidence,
                )
            ]
            if critic_enabled
            else []
        ),
        confidence=review.confidence,
        status="ready_to_lower" if review.passed else "needs_refinement",
        metadata={
            "atomic": False,
            "decomposable": True,
            "candidate_provider": candidate.provider,
            "critic_mode": (
                "structural" if structural_mode else "algebra_expression"
            )
            if critic_enabled
            else "disabled",
        },
    )
    definition_id = f"definition.{name}"
    lowering_id = f"lowering.{name}.lean4"
    definition = IntentNode(
        id=definition_id,
        kind="definition",
        role="typed_definition",
        summary=type_signature or statement,
        source_span=SourceSpan(
            doc_id=f"minif2f/{name}",
            start_line=1,
            start_col=1,
            end_line=1,
            end_col=len(statement) + 1,
            text=statement,
            synthetic=True,
        ),
        formal_hint=FormalHint(
            target="lean4",
            level="typed",
            type_signature=type_signature,
            preconditions=preconditions,
        ),
        obligations=[
            Obligation(
                id=f"obl.{name}.definition_scope",
                kind="definition_mapping",
                description="Preserve the typed definitions and preconditions of the source claim",
                status="discharged" if review.passed else "open",
                severity="warning",
                owner="critic" if critic_enabled else "lean4",
            )
        ],
        confidence=review.confidence,
        status="ready_to_lower" if review.passed else "needs_refinement",
        parent_id=root.id,
        metadata={"atomic": False, "decomposable": False},
    )
    lowering = IntentNode(
        id=lowering_id,
        kind="lowering_obligation",
        role="lean_elaboration",
        summary=f"Elaborate {name} in Lean 4 without proof placeholders",
        source_span=definition.source_span,
        formal_hint=FormalHint(
            target="lean4",
            level="TYPED_SPEC",
            type_signature=type_signature,
            preconditions=preconditions,
            lean_fragment=candidate.source,
        ),
        obligations=[
            Obligation(
                id=f"obl.{name}.lowering_detail",
                kind="lowering_obligation",
                description="Lean 4 accepts the exact candidate source",
                status="open",
                severity="warning",
                owner="lean4",
            )
        ],
        confidence=review.confidence,
        status="ready_to_lower" if review.passed else "needs_refinement",
        parent_id=root.id,
        metadata={"atomic": False, "decomposable": False},
    )
    root.children_ids = [definition.id, lowering.id]
    return IntentTree(
        root_id=root.id,
        nodes={root.id: root, definition.id: definition, lowering.id: lowering},
    )


def _reelaboration_diagnostics(root: IntentNode) -> list[str]:
    return list(
        dict.fromkeys(
            line
            for obligation in root.obligations
            for line in obligation.diagnostics
        )
    )


def _apply_candidate(
    root: IntentNode,
    candidate: Candidate,
    review: CriticReview,
    attempt: int,
    *,
    critic_enabled: bool = True,
) -> None:
    root.formal_hint.lean_fragment = candidate.source
    type_signature, preconditions, _ = _typed_spec(
        root.summary, root.id.removeprefix("intent."), candidate.source
    )
    root.formal_hint.type_signature = type_signature
    root.formal_hint.preconditions = preconditions
    root.formal_hint.notes = candidate.notes
    root.metadata["candidate_provider"] = candidate.provider
    if not critic_enabled:
        root.confidence = candidate.confidence if candidate.confidence is not None else 0.0
        root.status = "ready_to_lower"
        return

    evidence_id = f"evd.{root.id}.critic.{attempt}"
    for item in root.evidence:
        if (
            item.kind in {"critic_semantic_review", "critic_semantic_error"}
            and item.status == "fail"
            and item.active
        ):
            item.active = False
            item.superseded_by = evidence_id
    root.evidence.append(
        Evidence(
            id=evidence_id,
            kind="critic_semantic_review",
            status="pass" if review.passed else "fail",
            produced_by=candidate.provider,
            artifact=f"candidate-{attempt}",
            details="; ".join(review.diagnostics) or "all Critic checks passed",
            score=review.confidence,
        )
    )
    root.confidence = review.confidence
    root.status = "ready_to_lower" if review.passed else "needs_refinement"
    for obligation in root.obligations:
        if obligation.kind == "semantic_equivalence":
            if root.metadata.get("critic_mode") == "structural":
                obligation.status = "waived" if review.passed else "blocked"
            else:
                obligation.status = "discharged" if review.passed else "blocked"
        elif obligation.kind == "definition_mapping":
            obligation.status = (
                "discharged" if review.checks["no_proof_placeholders"] else "blocked"
            )
        elif obligation.kind == "reelaboration" and review.passed:
            obligation.status = "discharged"
        if review.diagnostics:
            obligation.diagnostics = list(
                dict.fromkeys(list(obligation.diagnostics) + review.diagnostics)
            )


def _lean_feedback(result: LeanVerificationResult) -> list[str]:
    """Render Lean failures for retry-only and Critic-gate regeneration."""

    output = "\n".join(part for part in (result.stdout, result.stderr) if part)
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if not lines:
        lines = [result.rejected_reason or "Lean rejected the candidate"]
    return list(dict.fromkeys(f"lean_compile_error: {line}" for line in lines))


def _audit_record(
    problem: dict[str, Any],
    provider: CandidateProvider,
    tree: IntentTree,
    attempts: list[dict[str, Any]],
    candidate: Candidate,
    status: str,
) -> dict[str, Any]:
    return {
        "name": problem["name"],
        "provider": provider.name,
        "status": status,
        "error": (
            next(
                (
                    attempt.get("mathlib_symbols", {}).get("error")
                    for attempt in reversed(attempts)
                    if isinstance(attempt.get("mathlib_symbols"), dict)
                    and attempt["mathlib_symbols"].get("error")
                ),
                None,
            )
            if status == "error"
            else None
        ),
        "attempts": len(attempts),
        "candidate_source": candidate.source,
        "attempt_log": attempts,
        "rollback_trace": tree.metadata.get("rollback_trace", []),
        "final_tree": tree.to_dict(),
    }


_USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "reasoning_tokens",
    "total_tokens",
)


def _usage_snapshot(provider: Any) -> dict[str, int] | None:
    """Read the provider's cumulative usage counters, tolerantly.

    Providers in this codebase expose either a ``usage_totals`` mapping (the
    cumulative view) or a ``last_usage`` property (the most-recent-request
    view); both are optional.  We prefer ``usage_totals`` because
    :func:`_usage_delta` computes ``after − before`` and only the cumulative
    view yields a per-attempt delta when the same provider instance is reused
    across attempts.  A provider that reports nothing yields ``None`` so the
    audit column stays ``NULL`` instead of silently claiming zero tokens.
    """

    usage = getattr(provider, "usage_totals", None)
    if callable(usage):
        try:
            usage = usage()
        except Exception:
            usage = None
    if not isinstance(usage, Mapping):
        usage = getattr(provider, "last_usage", None)
        if callable(usage):
            try:
                usage = usage()
            except Exception:
                usage = None
    if not isinstance(usage, Mapping):
        return None
    snapshot = {
        key: value
        for key, value in usage.items()
        if key in _USAGE_KEYS and isinstance(value, int) and not isinstance(value, bool)
    }
    return snapshot or None


def _usage_delta(
    before: Mapping[str, int] | None, after: Mapping[str, int] | None
) -> dict[str, int] | None:
    """Per-call usage as ``after - before`` over the shared counters."""

    if after is None:
        return None
    if before is None:
        return dict(after)
    delta = {key: int(after.get(key, 0)) - int(before.get(key, 0)) for key in after}
    return {key: value for key, value in delta.items() if value >= 0}


def _provider_str_attr(provider: Any, attr_name: str) -> str | None:
    """Read an optional string attribute/property (e.g. ``last_finish_reason``)."""

    value = getattr(provider, attr_name, None)
    if callable(value):
        try:
            value = value()
        except Exception:
            return None
    return value if isinstance(value, str) and value else None


def run_autoformalization(
    problem: dict[str, Any],
    provider: CandidateProvider,
    verifier: Verifier,
    *,
    max_attempts: int = 2,
    symbol_index: MathlibSymbolIndex | None = None,
    enable_critic: bool = True,
    enable_rollback: bool = True,
    enable_symbol_prevalidation: bool = True,
    policy: RollbackPolicy | None = None,
    initial_tree: IntentTree | None = None,
    semantic_critic: SemanticReviewer | None = None,
    confidence_samples: int = 1,
    attempt_sink: list[dict[str, Any]] | None = None,
    diagnostic_hook: (
        Callable[[IntentTree, dict[str, Any], int, dict[str, Any]], Sequence[str]]
        | None
    ) = None,
    statement_ast_extractor: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """【闭环主控】最多 max_attempts 轮：生成 → 可选 Critic → 写树 → 可选 rollback
    → 可选 Mathlib 符号预验证 → Lean 验证 → 带诊断重来。每轮 attempt_log 记录
    candidate/critic/mathlib_symbols/lean/rollback 以及形式锚点（formal_statement_sha256、
    candidate_statement_ast_sha256、statement_equivalent、proof_kernel_accepted）。
    退出状态：verified / awaiting_audit / awaiting_reelaboration /
    awaiting_child_refinement / exhausted / error。当冻结 formal_statement 存在但
    确定性检查无法判定等价时，不得直接 verified，而以 awaiting_audit 交给盲化审计。
    返回值是 JSON 可序列化的完整审计记录，可直接写 jsonl。"""

    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if (
        isinstance(confidence_samples, bool)
        or not isinstance(confidence_samples, int)
        or confidence_samples < 1
    ):
        raise ValueError("confidence_samples must be an integer >= 1")
    if confidence_samples > 1 and not enable_critic:
        raise ValueError("confidence_samples > 1 requires a Critic-enabled arm")
    policy = policy or RollbackPolicy()
    if initial_tree is not None:
        initial_tree.validate()
    if symbol_index is None and enable_symbol_prevalidation:
        project_dir = getattr(verifier, "project_dir", None)
        mathlib_dir = find_mathlib_directory(project_dir) if project_dir is not None else None
        if mathlib_dir is not None:
            symbol_index = MathlibSymbolIndex(mathlib_dir)

    attempts: list[dict[str, Any]] = []
    diagnostics: list[str] = []
    candidate: Candidate | None = None
    tree: IntentTree | None = initial_tree
    status = "exhausted"
    abort_after_hook = False

    def _next_diagnostics(
        base: Sequence[str], *, attempt_no: int, attempt_log: dict[str, Any]
    ) -> list[str]:
        """Append arm-specific structured diagnostics for the next attempt."""

        nonlocal abort_after_hook
        merged = list(base)
        if diagnostic_hook is not None and tree is not None:
            merged.extend(diagnostic_hook(tree, problem, attempt_no, attempt_log))
            if attempt_log.get("diagnostic_terminal") is True:
                abort_after_hook = True
        return merged

    for attempt in range(1, max_attempts + 1):
        if abort_after_hook:
            status = "exhausted"
            break
        _usage_before = _usage_snapshot(provider)
        if enable_critic and confidence_samples > 1:
            from .self_consistency import calibrate_candidate

            candidate, _confidence_evidence = calibrate_candidate(
                provider,
                problem,
                diagnostics,
                samples=confidence_samples,
            )
        else:
            candidate = provider.generate(problem, diagnostics)
        _usage_after = _usage_snapshot(provider)
        review = (
            review_candidate(problem, candidate)
            if enable_critic
            else CriticReview(
                passed=True,
                confidence=(
                    candidate.confidence if candidate.confidence is not None else 0.0
                ),
                diagnostics=[],
                checks={"critic_enabled": False},
            )
        )
        pre_existing_failure = (
            tree is not None
            and attempt == 1
            and localize_failure(tree, tree.root_id, threshold=policy.threshold) is not None
        )
        if tree is None:
            tree = _initial_tree(
                problem, candidate, review, critic_enabled=enable_critic
            )
        elif not pre_existing_failure:
            _apply_candidate(
                tree.nodes[tree.root_id],
                candidate,
                review,
                attempt,
                critic_enabled=enable_critic,
            )
        root = tree.nodes[tree.root_id]
        theorem_name = str(problem.get("name") or "") or None
        candidate_ast = None
        frozen_ast = None
        if statement_ast_extractor is not None:
            try:
                candidate_ast = statement_ast_extractor(candidate.source)
                frozen_text = problem.get("formal_statement")
                if frozen_text is not None:
                    frozen_ast = statement_ast_extractor(str(frozen_text))
            except Exception:
                # A failed canonical AST extraction must not silently pass
                # statement equivalence; check_statement falls back to the
                # conservative lexical path with ast=None.
                candidate_ast = None
                frozen_ast = None
        statement_check: StatementCheck = check_statement(
            problem.get("formal_statement"),
            candidate.source,
            theorem_name=theorem_name,
            candidate_ast=candidate_ast,
            frozen_ast=frozen_ast,
        )
        frozen_statement_present = statement_check.check_status != "no_frozen_statement"
        statement_blocked = statement_check.statement_equivalent is False
        statement_unresolved = (
            frozen_statement_present
            and statement_check.statement_equivalent is None
        )
        attempt_log: dict[str, Any] = {
            "attempt_no": attempt,
            "candidate": asdict(candidate),
            "candidate_sha256": hashlib.sha256(
                candidate.source.encode("utf-8")
            ).hexdigest(),
            "prompt_sha256": (
                _provider_str_attr(provider, "last_prompt_sha256")
                if confidence_samples == 1
                else None
            ),
            "finish_reason": (
                _provider_str_attr(provider, "last_finish_reason")
                if confidence_samples == 1
                else None
            ),
            "statement": statement_check.to_dict(),
            "formal_statement_sha256": statement_check.formal_statement_sha256,
            "candidate_statement_ast_sha256": (
                statement_check.candidate_statement_ast_sha256
            ),
            "statement_equivalent": statement_check.statement_equivalent,
            "proof_kernel_accepted": None,
            "critic": asdict(review) if enable_critic else None,
            # Section 8.3 audit evidence: the diagnostics actually placed in
            # this prompt, and the per-call usage delta of this attempt.
            "diagnostics_used": list(diagnostics),
            "generation_state": "completed",
            "usage": _usage_delta(_usage_before, _usage_after),
            "mathlib_symbols": (
                None
                if enable_symbol_prevalidation and symbol_index is not None
                else {
                    "status": "disabled"
                    if not enable_symbol_prevalidation
                    else "unavailable",
                    "reason": "symbol prevalidation disabled for this evaluation arm"
                    if not enable_symbol_prevalidation
                    else "local Mathlib source directory was not found",
                }
            ),
            "lean": None,
            "rollback": [],
            "semantic_critic": None,
        }
        attempts.append(attempt_log)
        if attempt_sink is not None:
            attempt_sink.append(attempt_log)

        if pre_existing_failure:
            if not enable_rollback:
                status = "exhausted"
                break
            result = rollback(tree, tree.root_id, policy=policy)
            attempt_log["rollback"] = [event.to_dict() for event in result.events]
            status = result.status
            break

        if enable_critic and not review.passed:
            if enable_rollback:
                result = rollback(tree, tree.root_id, policy=policy)
                attempt_log["rollback"] = [event.to_dict() for event in result.events]
                status = result.status
                if result.status != "awaiting_reelaboration":
                    break
                if attempt == max_attempts:
                    status = "exhausted"
                    break
                diagnostics = _next_diagnostics(
                    _reelaboration_diagnostics(tree.nodes[tree.root_id]),
                    attempt_no=attempt,
                    attempt_log=attempt_log,
                )
                continue
            status = "exhausted" if attempt == max_attempts else "awaiting_reelaboration"
            if attempt < max_attempts:
                diagnostics = _next_diagnostics(
                    [f"critic_gate_error: {item}" for item in review.diagnostics]
                    or ["critic_gate_error: candidate failed the Critic gate"],
                    attempt_no=attempt,
                    attempt_log=attempt_log,
                )
                continue
            break

        if enable_symbol_prevalidation and symbol_index is not None:
            confirm_unknown = getattr(verifier, "confirm_symbols", None)
            if not callable(confirm_unknown):
                confirm_unknown = getattr(verifier, "find_missing_symbols", None)
            try:
                symbol_result = symbol_index.validate(
                    candidate.source,
                    confirm_unknown=confirm_unknown if callable(confirm_unknown) else None,
                )
            except (LeanEnvironmentError, OSError) as exc:
                source = "lean4" if isinstance(exc, LeanEnvironmentError) else "mathlib_symbol_index"
                attempt_log["mathlib_symbols"] = {
                    "status": "error",
                    "ok": False,
                    "error": str(exc),
                    "index_root": str(symbol_index.mathlib_dir),
                    "files_scanned": None,
                    "checked": [],
                    "unknown": [],
                    "diagnostics": [],
                    "confirmation": exc.to_dict() if isinstance(exc, LeanEnvironmentError) else None,
                }
                root.status = "needs_refinement"
                root.evidence.append(
                    Evidence(
                        id=f"evd.{root.id}.mathlib_symbols.{attempt}",
                        kind="mathlib_symbol_confirmation_error",
                        status="fail",
                        produced_by=source,
                        artifact=f"candidate-{attempt}",
                        details=f"Mathlib symbol prevalidation infrastructure error: {exc}",
                        score=0.0,
                    )
                )
                status = "error"
                break
            attempt_log["mathlib_symbols"] = symbol_result.to_dict()
            symbol_evidence_id = f"evd.{root.id}.mathlib_symbols.{attempt}"
            confirmation_method = (symbol_result.confirmation or {}).get("method", "not_needed")
            confirmation_source = (
                "lean4" if confirmation_method == "lean_check" else confirmation_method
            )
            for item in root.evidence:
                if (
                    item.kind == "mathlib_symbol_precheck"
                    and item.status == "fail"
                    and item.active
                ):
                    item.active = False
                    item.superseded_by = symbol_evidence_id
            root.evidence.append(
                Evidence(
                    id=symbol_evidence_id,
                    kind="mathlib_symbol_precheck",
                    status="pass" if symbol_result.ok else "fail",
                    produced_by=f"mathlib_symbol_index+{confirmation_source}",
                    artifact=f"candidate-{attempt}",
                    details="; ".join(symbol_result.diagnostics)
                    or (
                        "all checked Mathlib symbols were found"
                        if confirmation_method == "lean_check"
                        else "source index found all checked symbols; Lean confirmation not needed"
                    ),
                    score=1.0 if symbol_result.ok else 0.0,
                )
            )
            if not symbol_result.ok:
                root.status = "needs_refinement"
                if enable_rollback:
                    result = rollback(tree, tree.root_id, policy=policy)
                    attempt_log["rollback"] = [event.to_dict() for event in result.events]
                    status = result.status
                    if result.status != "awaiting_reelaboration":
                        break
                    if attempt == max_attempts:
                        status = "exhausted"
                        break
                    diagnostics = _next_diagnostics(
                        _reelaboration_diagnostics(tree.nodes[tree.root_id]),
                        attempt_no=attempt,
                        attempt_log=attempt_log,
                    )
                    continue
                else:
                    status = (
                        "exhausted" if attempt == max_attempts else "awaiting_reelaboration"
                    )
                    if attempt < max_attempts:
                        diagnostics = _next_diagnostics(
                            symbol_result.diagnostics
                            or ["mathlib_symbol_unknown: candidate contains unknown symbols"],
                            attempt_no=attempt,
                            attempt_log=attempt_log,
                        )
                        continue
                    else:
                        break

        lean_result = verifier.verify(candidate.source, stem=str(problem["name"]))
        lean_evidence_id = f"evd.{root.id}.lean.{attempt}"
        if lean_result.ok:
            for item in root.evidence:
                if (
                    item.kind == "lean_typecheck"
                    and item.status == "fail"
                    and item.active
                ):
                    item.active = False
                    item.superseded_by = lean_evidence_id
        root.evidence.append(
            Evidence(
                id=lean_evidence_id,
                kind="lean_typecheck",
                status="pass" if lean_result.ok else "fail",
                produced_by="lean4",
                artifact=f"candidate-{attempt}",
                details=(lean_result.stdout or lean_result.stderr or "Lean accepted candidate"),
                score=1.0 if lean_result.ok else 0.0,
            )
        )
        attempt_log["lean"] = lean_result.to_dict()
        attempt_log["proof_kernel_accepted"] = bool(lean_result.ok)
        semantic_rejected = False
        semantic_diagnostics: list[str] = []
        if lean_result.ok and semantic_critic is not None:
            semantic_result = semantic_critic.evaluate_semantics(
                str(problem.get("informal_statement", "")),
                candidate.source,
            )
            attempt_log["semantic_critic"] = semantic_result
            semantic_evidence_id = f"evd.{root.id}.semantic_critic.{attempt}"
            differences = semantic_result.get("differences", [])
            semantic_details = (
                "; ".join(differences)
                if differences
                else "Semantic critic accepted the informal-to-formal mapping"
                if semantic_result["semantic_equivalent"]
                else "Semantic critic rejected the informal-to-formal mapping"
            )
            if semantic_result["semantic_equivalent"]:
                for item in root.evidence:
                    if (
                        item.kind in {"critic_semantic_review", "critic_semantic_error"}
                        and item.status == "fail"
                        and item.active
                    ):
                        item.active = False
                        item.superseded_by = semantic_evidence_id
                root.evidence.append(
                    Evidence(
                        id=semantic_evidence_id,
                        kind="semantic_critic_review",
                        status="pass",
                        produced_by="semantic_critic",
                        artifact=f"candidate-{attempt}",
                        details=semantic_details,
                        # CRITICAL: critic_confidence is for audit only, NEVER as proof of correctness.
                        score=semantic_result["confidence"],
                    )
                )
                for obligation in root.obligations:
                    if obligation.kind == "semantic_equivalence":
                        obligation.status = "discharged"
            else:
                semantic_rejected = True
                semantic_diagnostics = [
                    f"critic_semantic_error: {semantic_details}"
                ]
                root.evidence.append(
                    Evidence(
                        id=semantic_evidence_id,
                        kind="critic_semantic_error",
                        status="fail",
                        produced_by="semantic_critic",
                        artifact=f"candidate-{attempt}",
                        details=semantic_details,
                        # CRITICAL: critic_confidence is for audit only, NEVER as proof of correctness.
                        score=semantic_result["confidence"],
                    )
                )

        if lean_result.ok and not semantic_rejected and statement_unresolved:
            # Deterministic text equality could not decide the declaration; the
            # frozen order requires the blinded audit before any success claim.
            root.status = "blocked"
            status = "awaiting_audit"
            break

        if (
            lean_result.ok
            and not semantic_rejected
            and not statement_blocked
        ):
            root.status = "verified"
            root.confidence = review.confidence
            for obligation in root.obligations:
                if obligation.kind == "lowering_obligation":
                    obligation.status = "discharged"
                elif not enable_critic and obligation.kind == "definition_mapping":
                    obligation.status = "discharged"
            status = "verified"
            break

        root.status = "needs_refinement"
        if enable_rollback:
            result = rollback(tree, tree.root_id, policy=policy)
            attempt_log["rollback"] = [event.to_dict() for event in result.events]
            status = result.status
            if result.status != "awaiting_reelaboration":
                break
            if attempt == max_attempts:
                status = "exhausted"
                break
            base_diagnostics = _reelaboration_diagnostics(tree.nodes[tree.root_id])
            if statement_blocked:
                base_diagnostics = [
                    f"formal_statement_mismatch: {statement_check.detail}"
                ] + base_diagnostics
            diagnostics = _next_diagnostics(
                base_diagnostics,
                attempt_no=attempt,
                attempt_log=attempt_log,
            )
        else:
            status = "exhausted" if attempt == max_attempts else "awaiting_reelaboration"
            if attempt < max_attempts:
                if semantic_rejected:
                    base_diagnostics = semantic_diagnostics
                elif statement_blocked:
                    base_diagnostics = [
                        f"formal_statement_mismatch: {statement_check.detail}"
                    ]
                else:
                    base_diagnostics = _lean_feedback(lean_result)
                diagnostics = _next_diagnostics(
                    base_diagnostics,
                    attempt_no=attempt,
                    attempt_log=attempt_log,
                )
            else:
                break

    assert tree is not None and candidate is not None
    return _audit_record(problem, provider, tree, attempts, candidate, status)
