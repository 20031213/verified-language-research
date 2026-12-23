"""Command-line interface for the mathlang prototype.

【命令导览 / 中文注释】
六条子命令，覆盖从"编译玩具语言"到"形式化验证"的两层能力：

  check                  解析 + 类型检查源码，报生成行数与追踪节点数
  compile <src> -o <out> 降级生成 Python 文件，--trace 额外写审计追踪 JSON
  run <src>              编译后立即执行，回显 stdout/stderr 与退出码
  verify-lean <file>     真调 Lean 4 类型检查一个 .lean 文件（--project-dir 必填）
  minif2f-smoke          批量验证 miniF2F 参考证明，测工具链/数据集/schema 是否就绪
  minif2f-autoformalize  单题跑"生成→Critic→回滚→Lean"闭环，输出完整审计记录

关键提醒：三条 Lean 命令的 --project-dir 必须指向 `mathlib-project`
（自带完整 .lake/build 依赖）；指向临时包装项目会卡在 GitHub 拉依赖/缺 Batteries.olean。
--provider 默认 llm，可切 rule（仅代数展开的一种句式，用于无 API key 时冒烟）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .autoformalize import create_provider, run_autoformalization
from .lean_verify import LeanVerifier
from .llm_provider import LLMProviderError, LLMTruncationError
from .lower import compile_source
from .minif2f import load_problems, run_smoke, write_jsonl
from .semantic_critic import (
    SemanticCriticError,
    create_semantic_critic,
    warn_if_semantic_model_matches_generator,
)
from .syntax import MathLangError


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORK_DIR = ROOT / "results" / "mathlang_lean"
DEFAULT_SMOKE_OUTPUT = ROOT / "results" / "minif2f_smoke_results.jsonl"
DEFAULT_AUTO_OUTPUT = ROOT / "results" / "minif2f_autoformalization.json"


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口：解析子命令 → 分派 → 统一异常转 exit code（1=可预期错误，2=兜底）。"""
    parser = argparse.ArgumentParser(prog="mathlang")
    sub = parser.add_subparsers(dest="command", required=True)

    check_cmd = sub.add_parser("check", help="parse and type-check a source file")
    check_cmd.add_argument("source")

    compile_cmd = sub.add_parser("compile", help="lower a source file to Python")
    compile_cmd.add_argument("source")
    compile_cmd.add_argument("-o", "--output", required=True)
    compile_cmd.add_argument("--trace", help="write the audit trace as JSON")

    run_cmd = sub.add_parser("run", help="compile and execute a source file")
    run_cmd.add_argument("source")

    verify_cmd = sub.add_parser("verify-lean", help="type-check one Lean 4 source file")
    verify_cmd.add_argument("source")
    verify_cmd.add_argument("--project-dir", required=True)
    verify_cmd.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    verify_cmd.add_argument("--timeout", type=float, default=120.0)

    smoke_cmd = sub.add_parser(
        "minif2f-smoke", help="verify miniF2F reference proofs as a toolchain smoke test"
    )
    smoke_cmd.add_argument("dataset")
    smoke_cmd.add_argument("--project-dir", required=True)
    smoke_cmd.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    smoke_cmd.add_argument("--output", type=Path, default=DEFAULT_SMOKE_OUTPUT)
    smoke_cmd.add_argument("--limit", type=int, default=None, help="only verify the first N problems; default: all")
    smoke_cmd.add_argument("--timeout", type=float, default=120.0)

    auto_cmd = sub.add_parser(
        "minif2f-autoformalize",
        help="run one miniF2F problem through candidate generation, Critic, and Lean",
    )
    auto_cmd.add_argument("dataset")
    auto_cmd.add_argument("--name", required=True)
    auto_cmd.add_argument("--project-dir", required=True)
    auto_cmd.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    auto_cmd.add_argument("--output", type=Path, default=DEFAULT_AUTO_OUTPUT)
    auto_cmd.add_argument("--timeout", type=float, default=180.0)
    auto_cmd.add_argument("--max-attempts", type=int, default=2)
    auto_cmd.add_argument(
        "--provider",
        choices=("llm", "rule"),
        default="llm",
        help="LLM provider (default) or the narrow algebra rule fallback",
    )
    auto_cmd.add_argument(
        "--model",
        default=None,
        help="model name; defaults to .env, MATHLANG_LLM_MODEL, or gpt-4o",
    )
    auto_cmd.add_argument(
        "--base-url",
        default=None,
        help=(
            "OpenAI-compatible API base URL; defaults to .env, "
            "MATHLANG_LLM_BASE_URL, OPENAI_BASE_URL, or https://api.openai.com/v1"
        ),
    )
    auto_cmd.add_argument(
        "--semantic-critic",
        action="store_true",
        help="run an independent semantic review after Lean accepts a candidate",
    )
    auto_cmd.add_argument(
        "--semantic-model",
        default=None,
        help="semantic critic model; defaults to the normal LLM model configuration",
    )
    auto_cmd.add_argument(
        "--semantic-base-url",
        default=None,
        help="OpenAI-compatible API base URL for the independent semantic critic",
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            result = compile_source(_read(args.source))
            summary = {
                "status": "ok",
                "generated_lines": len(result.code.splitlines()),
                "trace_nodes": len(result.trace),
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        if args.command == "compile":
            result = compile_source(_read(args.source))
            Path(args.output).write_text(result.code, encoding="utf-8")
            if args.trace:
                Path(args.trace).write_text(
                    json.dumps(result.trace, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            print(f"wrote {args.output}")
            if args.trace:
                print(f"wrote {args.trace}")
            return 0
        if args.command == "run":
            result = compile_source(_read(args.source))
            completed = subprocess.run(
                [sys.executable, "-c", result.code],
                text=True,
                capture_output=True,
                check=False,
            )
            if completed.stdout:
                print(completed.stdout, end="")
            if completed.stderr:
                print(completed.stderr, end="", file=sys.stderr)
            return completed.returncode
        if args.command == "verify-lean":
            verifier = LeanVerifier(
                project_dir=args.project_dir,
                work_dir=args.work_dir,
                timeout_sec=args.timeout,
            )
            result = verifier.verify(_read(args.source), stem=Path(args.source).stem)
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
            return 0 if result.ok else 1
        if args.command == "minif2f-smoke":
            verifier = LeanVerifier(
                project_dir=args.project_dir,
                work_dir=args.work_dir,
                timeout_sec=args.timeout,
            )
            problems = load_problems(args.dataset)
            records, summary = run_smoke(problems, verifier, limit=args.limit)
            write_jsonl(records, args.output)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            print(f"wrote {args.output}")
            return 0 if summary["failed"] == 0 else 1
        if args.command == "minif2f-autoformalize":
            provider = create_provider(
                args.provider,
                model=args.model,
                base_url=args.base_url,
            )
            if (args.semantic_model is not None or args.semantic_base_url is not None) and not args.semantic_critic:
                raise ValueError(
                    "--semantic-model and --semantic-base-url require --semantic-critic"
                )
            semantic_critic = None
            if args.semantic_critic:
                semantic_critic = create_semantic_critic(
                    model=args.semantic_model,
                    base_url=args.semantic_base_url,
                )
                warn_if_semantic_model_matches_generator(
                    getattr(provider, "model", None),
                    semantic_critic.model,
                )
            verifier = LeanVerifier(
                project_dir=args.project_dir,
                work_dir=args.work_dir,
                timeout_sec=args.timeout,
            )
            problem = next(
                (item for item in load_problems(args.dataset) if item["name"] == args.name),
                None,
            )
            if problem is None:
                raise ValueError(f"problem not found: {args.name}")
            record = run_autoformalization(
                problem,
                provider=provider,
                verifier=verifier,
                max_attempts=args.max_attempts,
                semantic_critic=semantic_critic,
            )
            Path(args.output).write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                json.dumps(
                    {
                        "name": record["name"],
                        "status": record["status"],
                        "attempts": record["attempts"],
                        "provider": record["provider"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            print(f"wrote {args.output}")
            return 0 if record["status"] == "verified" else 1
    except MathLangError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, LLMProviderError, LLMTruncationError, SemanticCriticError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
