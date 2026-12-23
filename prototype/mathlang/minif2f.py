"""miniF2F smoke-test utilities.

This module does not generate proofs.  It verifies reference proofs so that the
Lean 4 toolchain, dataset adapter, and result schema are validated before an LLM
or Critic is connected.

【研究定位 / 中文注释】
数据集与工具链的"冒烟测试"层——**不生成证明**，只验三件基础设施是否就绪：
  1. Lean 4 工具链能不能跑（真调 lean，不是 mock）；
  2. miniF2F-v1 的老语法能不能被适配到当前 mathlib（_normalize_legacy_lean 干这事）；
  3. 结果 schema（name/status/attempts/...）能不能正确写出 jsonl。
理论基础：miniF2F 的题目来自 AIME/AMC/IMO 等，gold proof 是现成的；
先把它们跑通，才能确保后面 LLM/Critic 生成的候选失败时"错在生成器"而非"错在环境"。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from .lean_verify import LeanVerifier, LeanVerificationResult


# 老版 locale 声明（Lean 3 时代）需换成当前 `open scoped` 写法。
_LEGACY_LOCALES_RE = re.compile(
    r"open_locale big_operators\n"
    r"open_locale real\n"
    r"open_locale nat\n"
    r"open_locale topological_space"
)

# `:= by begin ... end` 和 `:= begin ... end` 是老版语法。
_LEGACY_BEGIN_RE = re.compile(r":=\s*(?:by\s*)?\nbegin\b")


def _normalize_calc_blocks(source: str) -> str:
    """Convert legacy inline ``calc`` chains to Lean 4.36 block syntax."""

    normalized: list[str] = []
    calc_indent: str | None = None
    for line in source.splitlines():
        start = re.match(r"^(\s*)calc\s+(.+)$", line)
        if start is not None:
            indent, expression = start.groups()
            normalized.extend((f"{indent}calc", f"{indent}  {expression}"))
            calc_indent = indent
            continue
        if calc_indent is not None:
            continuation = re.match(r"^\s*\.\.\.\s+(.+)$", line)
            if continuation is not None:
                normalized.append(f"{calc_indent}  _ {continuation.group(1)}")
                continue
            calc_indent = None
        normalized.append(line)
    return "\n".join(normalized) + "\n"


def _normalize_legacy_lean(source: str) -> str:
    """Adapt miniF2F-v1 syntax to current Lean/mathlib releases."""

    source = _LEGACY_LOCALES_RE.sub(
        "open scoped BigOperators Real Nat Topology",
        source,
    )
    source = _LEGACY_BEGIN_RE.sub(":= by\n", source)
    source = re.sub(r"\nend\s*$", "\n", source)

    for legacy, current in (
        ("real", "Real"),
        ("nat", "Nat"),
        ("complex", "Complex"),
        ("finset", "Finset"),
    ):
        source = re.sub(rf"\b{legacy}\.", f"{current}.", source)
    source = re.sub(r"\bequiv\b", "Equiv", source)
    source = re.sub(
        r"([∑∏])\s+([A-Za-z_][A-Za-z0-9_']*)\s+in\b",
        r"\1 \2 ∈",
        source,
    )
    source = re.sub(
        r"(?m)^(\s*(?:calc\s+)?[^\n]*?)\s+:\s+by\b",
        r"\1 := by",
        source,
    )
    source = re.sub(
        r"by\s*\{\s*congr\s*,\s*norm_num\s*\}",
        "by congr 1; norm_num",
        source,
    )
    source = re.sub(
        r"by\s*\{\s*rw\s+([^\s,}]+)\s*\}",
        r"by rw [\1]",
        source,
    )
    source = re.sub(r"by\s*\{\s*(norm_num)\s*\}", r"by \1", source)
    source = re.sub(r"\.to_fun\b", ".toFun", source)
    source = re.sub(r"(?m)^(\s*)symmetry,?\s*$", r"\1symm", source)
    source = re.sub(
        r"(?m)^(\s*have\s+[^:\n]+:\s*[^\n]+?),\s*\{\s*\n\s*exact\s+([^\n}]+)\s*\n\s*\},?",
        lambda match: (
            f"{match.group(1)} := by exact "
            f"{match.group(2).strip().rstrip(',').rstrip()}"
        ),
        source,
    )
    source = _normalize_calc_blocks(source)

    normalized: list[str] = []
    bracket_depth = 0
    for line in source.splitlines():
        stripped = line.rstrip()
        if bracket_depth == 0 and stripped.endswith(","):
            stripped = stripped[:-1].rstrip()
        rw_match = re.match(r"^(\s*)rw\s+(?!\[)(.*)$", stripped)
        if rw_match is not None:
            indent, arguments = rw_match.groups()
            at_match = re.match(r"^(.*?)(\s+at\s+.+)$", arguments)
            if at_match is None:
                stripped = f"{indent}rw [{arguments}]"
            else:
                rewrite, location = at_match.groups()
                stripped = f"{indent}rw [{rewrite}]{location}"
        normalized.append(stripped)
        bracket_depth += line.count("[") - line.count("]")

    normalized_source = "\n".join(normalized) + "\n"
    quadratic_migration = re.compile(
        r"(?m)^(?P<indent>[ \t]*)rw \[pow_two\]\n"
        r"(?P=indent)rw \[mul_sub\]\n"
        r"(?P=indent)rw \[sub_mul, sub_mul\]\n"
        r"(?P=indent)rw \[Real\.mul_self_sqrt _\]\n"
        r"(?P=indent)ring\n"
        r"(?P=indent)linarith$"
    )
    return quadratic_migration.sub(
        lambda match: (
            f"{match.group('indent')}rw [pow_two]\n"
            f"{match.group('indent')}ring_nf\n"
            f"{match.group('indent')}rw [Real.sq_sqrt (by norm_num)]\n"
            f"{match.group('indent')}ring"
        ),
        normalized_source,
    )


def load_problems(path: str | Path) -> list[dict[str, Any]]:
    """从 JSONL 加载题目；逐行校验 JSON 合法且必须有 name，坏数据直接报出行号。"""
    problem_path = Path(path)
    problems: list[dict[str, Any]] = []
    with problem_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {problem_path}:{line_number}: {exc}") from exc
            if not isinstance(item, dict) or not item.get("name"):
                raise ValueError(f"missing problem name at {problem_path}:{line_number}")
            problems.append(item)
    return problems


def candidate_source(problem: dict[str, Any]) -> str:
    """拼出待验证的 Lean 源码：优先用 gold 的 reference_lean，
    否则用 header + formal_statement + formal_proof 三段拼接；都过 _normalize_legacy_lean 适配。
    注意这是**验证参考证明**，跟 autoformalize 里"生成候选"是两码事。"""

    if problem.get("reference_lean"):
        return _normalize_legacy_lean(str(problem["reference_lean"]))

    header = str(problem.get("header", "import Mathlib\n"))
    statement = str(problem.get("formal_statement", "")).strip()
    proof = str(problem.get("formal_proof", "")).strip()
    if not statement:
        raise ValueError(f"{problem.get('name', '<unnamed>')}: missing formal_statement")

    if statement.endswith(":= by"):
        return _normalize_legacy_lean(f"{header.rstrip()}\n\n{statement}\n{proof}\n")
    if statement.endswith(":="):
        return _normalize_legacy_lean(f"{header.rstrip()}\n\n{statement} by\n{proof}\n")
    return _normalize_legacy_lean(f"{header.rstrip()}\n\n{statement}\n{proof}\n")


def run_smoke(
    problems: Iterable[dict[str, Any]],
    verifier: LeanVerifier,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """批量验证 gold 证明：每题记一条 record（含 Lean 诊断），异常也记成 ok=False
    而不是中断整批——保证审计链完整；最后汇总 total/passed/failed/通过率/耗时。"""

    selected = list(problems)
    if limit is not None:
        selected = selected[:limit]

    records: list[dict[str, Any]] = []
    total_duration = 0.0
    for problem in selected:
        name = str(problem["name"])
        try:
            source = candidate_source(problem)
            result: LeanVerificationResult = verifier.verify(source, stem=name)
            record = {
                "name": name,
                "split": problem.get("split"),
                "category": problem.get("category"),
                "informal_statement": problem.get("informal_statement", ""),
                **result.to_dict(),
            }
        except Exception as exc:  # keep batch execution auditable
            record = {
                "name": name,
                "split": problem.get("split"),
                "category": problem.get("category"),
                "informal_statement": problem.get("informal_statement", ""),
                "ok": False,
                "returncode": None,
                "timed_out": False,
                "duration_sec": 0.0,
                "stdout": "",
                "stderr": "",
                "diagnostics": [],
                "rejected_reason": f"runner error: {exc}",
                "command": [],
            }
        total_duration += float(record["duration_sec"])
        records.append(record)

    passed = sum(1 for item in records if item["ok"])
    total = len(records)
    summary = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 6) if total else 0.0,
        "total_duration_sec": round(total_duration, 6),
        "avg_duration_sec": round(total_duration / total, 6) if total else 0.0,
    }
    return records, summary


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
