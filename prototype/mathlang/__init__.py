"""Minimal math-inspired programming language prototype.

【包结构导览 / 中文注释】
本包有两层，理解研究时别把它们混为一谈：

第一层「原型编译器」：`syntax`(词法/AST/Parser) → `typecheck`(类型化 IR)
    → `lower`(确定性降级到 Python)。这条线证明"数学化语言可编译执行"。
第二层「可审计形式化」：`intent_ir`(意图树数据模型) → `critic_rollback`(A/B/C
    三策略局部修复) → `lean_verify`(真调 Lean 4 验证) → `autoformalize`(闭环)
    → `minif2f`(数据集) + `llm_provider`(LLM 生成后端)。
    这条线回答"自然语言→形式化命题如何可审计、可回退"。

CLI(`cli.py`) 是两层的统一入口。本 `__init__` 暴露的是常用公共 API。
"""

from .critic_rollback import (
    Diagnostic,
    FailureAssessment,
    RollbackEvent,
    RollbackPolicy,
    RollbackResult,
    assess_node,
    choose_strategy,
    localize_failure,
    rollback,
)
from .intent_ir import (
    Evidence,
    FormalHint,
    IntentNode,
    IntentTree,
    Obligation,
    SourceSpan,
)
from .lean_verify import LeanVerificationResult, LeanVerifier
from .lower import LowerResult, compile_source, lower_program
from .syntax import MathLangError, parse
from .typecheck import TypeCheckError, typecheck

__all__ = [
    "Diagnostic",
    "Evidence",
    "FailureAssessment",
    "FormalHint",
    "IntentNode",
    "IntentTree",
    "LeanVerificationResult",
    "LeanVerifier",
    "LowerResult",
    "MathLangError",
    "Obligation",
    "RollbackEvent",
    "RollbackPolicy",
    "RollbackResult",
    "SourceSpan",
    "TypeCheckError",
    "assess_node",
    "choose_strategy",
    "compile_source",
    "localize_failure",
    "lower_program",
    "parse",
    "rollback",
    "typecheck",
]

__version__ = "0.1.0"
