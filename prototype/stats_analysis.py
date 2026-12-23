"""Statistical significance layer for the auditable autoformalization evaluation.

研究定位：eval_pipeline.py 只负责"跑出通过率"，本模块负责回答"这个通过率差异
站不站得住"。20:10 定稿方案要求配对 McNemar + bootstrap CI + Holm 校正，
此前代码一直缺失，故补此模块。

三个统计部件都刻意用纯标准库实现（项目 pyproject 的 dependencies=[]）：

1. 配对 McNemar 精确检验（双侧）：同一批题在两臂各跑一次，只看"结果翻转"的
   不一致对——b = 基线失败但处理臂成功，c = 基线成功但处理臂失败。
   原假设 H0: b = c，条件下 b ~ Binomial(b+c, 0.5)，双侧 p = 2*P(X <= min(b,c))。
   注意：本题库里常见的"a/b 臂成功率相减"是配对数据，不能用独立样本检验，
   否则会高估方差、把本来显著的效应判成不显著（或反之）。

2. 配对 bootstrap 置信区间：按题重采样，估计两臂通过率差 (b_arm - a_arm) 的
   百分位 CI。固定 seed 保证可复现；CI 跨 0 与 McNemar 不显著应大体一致。

3. Holm-Bonferroni step-down 校正：五臂两两比较共 10 个假设，不校正会把
   假阳性从 5% 抬到约 40%。Holm 比 Bonferroni 更有功效，仍是强控制。

本模块不做任何实验、不改任何结果文件；只读 results.json 并输出判断。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from itertools import combinations
from pathlib import Path
from statistics import fmean
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent
FIVE_ARMS = ("baseline", "retry_only", "symbols_only", "critic_gate_only", "full")


def _results_dir(name: str, env: str) -> Path:
    """实验目录默认落在仓库内 results/ 下；环境变量可覆盖，用于指向外部批次。"""
    override = os.environ.get(env)
    if override:
        return Path(override)
    return ROOT / "results" / name


DEFAULT_DEV_DIR = _results_dir("exp_dev_5arm", "MATHLANG_DEV_DIR")
DEFAULT_SMOKE_DIR = _results_dir("exp_smoke_5arm", "MATHLANG_SMOKE_DIR")
DEV_NOTE = (
    "Dev 主表基于单 seed，无跨 seed 方差证据，建议结合 Smoke 方差一同参考"
)


def mcnemar_exact(b: int, c: int) -> float:
    """配对 McNemar 双侧精确检验的 p 值。

    b: 基线失败、处理臂成功的题数（"救回"）
    c: 基线成功、处理臂失败的题数（"毁掉"）
    返回截断到 [0,1] 的双侧 p。b=c=0 时无不一致对，返回 1.0（无证据）。
    """
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k), X ~ Binomial(n, 0.5) = sum(comb(n,i) for i<=k) / 2**n
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2**n))


def discordant_counts(
    arm_a_statuses: Sequence[bool], arm_b_statuses: Sequence[bool]
) -> tuple[int, int]:
    """由两臂逐题成功标记算 (b, c)。a 为基线臂、b 为处理臂。"""
    if len(arm_a_statuses) != len(arm_b_statuses):
        raise ValueError("paired status sequences must have equal length")
    b = sum(1 for a, t in zip(arm_a_statuses, arm_b_statuses) if not a and t)
    c = sum(1 for a, t in zip(arm_a_statuses, arm_b_statuses) if a and not t)
    return b, c


def bootstrap_rate_diff_ci(
    arm_a_statuses: Sequence[bool],
    arm_b_statuses: Sequence[bool],
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261127,
) -> dict[str, Any]:
    """按题重采样，给出 (处理臂 - 基线臂) 通过率差的百分位 bootstrap CI。

    与 McNemar 一样按题配对：同一题在两臂的标记被一起抽出，保持配对结构。
    """
    if len(arm_a_statuses) != len(arm_b_statuses):
        raise ValueError("paired status sequences must have equal length")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    n = len(arm_a_statuses)
    if n == 0:
        raise ValueError("cannot bootstrap an empty sample")
    diffs = [int(t) - int(a) for a, t in zip(arm_a_statuses, arm_b_statuses)]
    rng = random.Random(seed)
    boot_sorted: list[float] = []
    for _ in range(n_resamples):
        # 有放回抽 n 道题，索引法保持配对
        sample_sum = 0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        boot_sorted.append(sample_sum / n)
    boot_sorted.sort()

    def quantile(q: float) -> float:
        pos = (len(boot_sorted) - 1) * q
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return boot_sorted[lo]
        return boot_sorted[lo] * (hi - pos) + boot_sorted[hi] * (pos - lo)

    lo_q = alpha / 2
    hi_q = 1 - alpha / 2
    return {
        "arm_b_minus_arm_a": round(sum(diffs) / n, 6),
        "ci_level": round(1 - alpha, 4),
        "low": round(quantile(lo_q), 6),
        "high": round(quantile(hi_q), 6),
        "n_resamples": n_resamples,
        "seed": seed,
        "excludes_zero": quantile(lo_q) > 0 or quantile(hi_q) < 0,
    }


def holm_adjust(
    p_values: dict[str, float], *, alpha: float = 0.05
) -> dict[str, dict[str, Any]]:
    """Holm-Bonferroni step-down 校正。

    输入 {比较名: 原始 p}，输出 {比较名: {p, p_holm, significant}}。
    显著判定用调整后 p < alpha，等价于 step-down 阈值，但更好解释。
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if not p_values:
        return {}
    for name, p in p_values.items():
        if not 0 <= p <= 1:
            raise ValueError(f"p value for {name!r} out of range")
    m = len(p_values)
    order = sorted(p_values, key=lambda k: p_values[k])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(order):
        val = (m - rank) * p_values[name]
        running = max(running, val)  # 保证单调不减
        adjusted[name] = min(1.0, running)
    return {
        name: {
            "p": p_values[name],
            "p_holm": adjusted[name],
            "significant": adjusted[name] < alpha,
        }
        for name in p_values
    }


def _status_flags(
    records: Sequence[dict[str, Any]],
) -> dict[str, bool]:
    """把 results.json 的 records 转成 {题名: 是否 verified}。"""
    flags: dict[str, bool] = {}
    for rec in records:
        name = rec.get("name")
        if not isinstance(name, str):
            raise ValueError("record missing string name")
        if name in flags:
            raise ValueError(f"duplicate task name in one arm: {name}")
        flags[name] = rec.get("status") == "verified"
    return flags


def compare_arms(
    document: dict[str, Any],
    arm_a: str,
    arm_b: str,
    *,
    n_resamples: int = 10000,
    seed: int = 20261127,
) -> dict[str, Any]:
    """从 results.json 文档取两臂逐题结果，做完整配对统计对比。

    arm_a 为基线（如 baseline），arm_b 为处理臂（如 full）。
    """
    task_results = document.get("task_results")
    if not isinstance(task_results, dict):
        raise ValueError("results document has no task_results object")
    if arm_a not in task_results or arm_b not in task_results:
        raise ValueError(
            f"arms must exist in task_results; got {arm_a!r}, {arm_b!r}; "
            f"available: {sorted(task_results)}"
        )
    flags_a = _status_flags(task_results[arm_a])
    flags_b = _status_flags(task_results[arm_b])
    if set(flags_a) != set(flags_b):
        raise ValueError("two arms have different task sets; not pairable")
    names = sorted(flags_a)
    a_seq = [flags_a[n] for n in names]
    b_seq = [flags_b[n] for n in names]
    b, c = discordant_counts(a_seq, b_seq)
    p = mcnemar_exact(b, c)
    ci = bootstrap_rate_diff_ci(
        a_seq, b_seq, n_resamples=n_resamples, seed=seed
    )
    passed_a = sum(a_seq)
    passed_b = sum(b_seq)
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_tasks": len(names),
        "arm_a_passed": passed_a,
        "arm_b_passed": passed_b,
        "arm_a_rate": round(passed_a / len(names), 6) if names else None,
        "arm_b_rate": round(passed_b / len(names), 6) if names else None,
        "b_recovered": b,
        "c_lost": c,
        "discordant": b + c,
        "mcnemar": {
            "p": p,
            "significant_at_0_05": p < 0.05,
            "method": "exact_binomial_two_sided",
        },
        "bootstrap_ci": ci,
        "dataset": document.get("dataset"),
    }


def load_document(path: str | Path) -> dict[str, Any]:
    """读 results.json，校验顶层结构。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("results file must contain a JSON object")
    return data


def _load_seed_arm(directory: Path, arm: str, seed: int) -> dict[str, Any]:
    path = directory / f"seed_{seed}_{arm}.json"
    document = load_document(path)
    summary = document.get(arm)
    task_results = document.get("task_results")
    if not isinstance(summary, dict):
        raise ValueError(f"result file has no {arm} summary: {path}")
    if summary.get("arm", arm) != arm:
        raise ValueError(f"result arm mismatch in {path}: expected {arm}")
    if summary.get("seed") != seed:
        raise ValueError(f"result seed mismatch in {path}: expected {seed}")
    if not isinstance(task_results, dict) or not isinstance(task_results.get(arm), list):
        raise ValueError(f"result file has no task_results.{arm} list: {path}")
    return document


def _document_pass_rate(document: dict[str, Any], arm: str) -> float:
    summary = document[arm]
    raw_rate = summary.get("compile_pass_rate")
    if isinstance(raw_rate, str) and raw_rate.strip().endswith("%"):
        rate = float(raw_rate.strip()[:-1]) / 100
    elif isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool):
        rate = float(raw_rate)
        if rate > 1:
            rate /= 100
    else:
        records = document["task_results"][arm]
        if not records:
            raise ValueError(f"cannot compute pass rate for empty arm: {arm}")
        rate = sum(record.get("status") == "verified" for record in records) / len(records)
    if not 0 <= rate <= 1:
        raise ValueError(f"compile_pass_rate out of range for {arm}: {raw_rate!r}")
    return rate


def build_dev_report(
    dev_dir: str | Path,
    *,
    seed: int = 42,
    arms: Sequence[str] = FIVE_ARMS,
    n_resamples: int = 10000,
    bootstrap_seed: int = 20261127,
) -> dict[str, Any]:
    """Build single-seed five-arm paired tests from per-arm result files."""

    directory = Path(dev_dir)
    documents = {arm: _load_seed_arm(directory, arm, seed) for arm in arms}
    paired = {
        "task_results": {
            arm: documents[arm]["task_results"][arm]
            for arm in arms
        }
    }
    pairwise: dict[str, Any] = {}
    raw_p: dict[str, float] = {}
    for arm_a, arm_b in combinations(arms, 2):
        key = f"{arm_b}_vs_{arm_a}"
        comparison = compare_arms(
            paired,
            arm_a,
            arm_b,
            n_resamples=n_resamples,
            seed=bootstrap_seed,
        )
        pairwise[key] = comparison
        raw_p[key] = comparison["mcnemar"]["p"]
    baseline_comparisons = {
        f"{arm}_vs_baseline": pairwise[f"{arm}_vs_baseline"]
        for arm in arms
        if arm != "baseline"
    }
    return {
        "title": DEV_NOTE,
        "note": DEV_NOTE,
        "seed": seed,
        "n_tasks": len(documents[arms[0]]["task_results"][arms[0]]),
        "n_resamples": n_resamples,
        "arm_pass_rates": {
            arm: round(_document_pass_rate(documents[arm], arm), 6)
            for arm in arms
        },
        "baseline_comparisons": baseline_comparisons,
        "pairwise": pairwise,
        "holm": holm_adjust(raw_p),
    }


def build_smoke_report(
    smoke_dir: str | Path,
    *,
    seeds: Sequence[int] = (42, 43, 44),
    arms: Sequence[str] = FIVE_ARMS,
) -> dict[str, Any]:
    """Summarize each arm's pass-rate mean and range across Smoke seeds."""

    if not seeds:
        raise ValueError("at least one Smoke seed is required")
    directory = Path(smoke_dir)
    arm_reports: dict[str, Any] = {}
    for arm in arms:
        documents = {
            seed: _load_seed_arm(directory, arm, seed)
            for seed in seeds
        }
        task_sets = [
            set(_status_flags(documents[seed]["task_results"][arm]))
            for seed in seeds
        ]
        if any(names != task_sets[0] for names in task_sets[1:]):
            raise ValueError(f"Smoke task set changes across seeds for arm: {arm}")
        rates = {
            str(seed): _document_pass_rate(documents[seed], arm)
            for seed in seeds
        }
        values = list(rates.values())
        arm_reports[arm] = {
            "per_seed_pass_rate": rates,
            "mean_pass_rate": round(fmean(values), 6),
            "pass_rate_range": round(max(values) - min(values), 6),
            "min_seed": min(rates, key=rates.get),
            "max_seed": max(rates, key=rates.get),
        }
    return {
        "title": "Smoke 跨 seed 通过率均值与极差",
        "seeds": list(seeds),
        "arms": arm_reports,
    }


NO_DATA_MESSAGE = "No data available for this suite"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _render_dev_markdown(dev: Any) -> list[str]:
    """Render a Dev section without assuming any nested key exists."""
    if not isinstance(dev, dict) or not dev:
        return []

    lines = [
        f"# {dev.get('title') or DEV_NOTE}",
        "",
        f"> {DEV_NOTE}",
        "",
        f"Dev seed：{dev.get('seed', 'N/A')}；"
        f"Bootstrap：{dev.get('n_resamples', 'N/A')} 次。",
    ]

    pass_rates = dev.get("arm_pass_rates")
    if isinstance(pass_rates, dict) and pass_rates:
        lines.extend(["", "| Arm | 通过率 |", "| --- | ---: |"])
        for arm, rate in pass_rates.items():
            formatted = f"{rate * 100:.1f}%" if _is_number(rate) else "N/A"
            lines.append(f"| {arm} | {formatted} |")
    else:
        lines.extend(["", NO_DATA_MESSAGE])

    pairwise = dev.get("pairwise")
    if isinstance(pairwise, dict) and pairwise:
        lines.extend(
            [
                "",
                "## Dev 配对比较",
                "",
                "| 比较 | McNemar p | Holm p | Bootstrap 95% CI |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        holm = dev.get("holm")
        if not isinstance(holm, dict):
            holm = {}
        rendered_rows = 0
        for key, comparison in pairwise.items():
            if not isinstance(comparison, dict):
                continue
            mcnemar = comparison.get("mcnemar")
            bootstrap_ci = comparison.get("bootstrap_ci")
            if not isinstance(mcnemar, dict) or not isinstance(bootstrap_ci, dict):
                continue
            p_value = mcnemar.get("p")
            ci_low = bootstrap_ci.get("low")
            ci_high = bootstrap_ci.get("high")
            holm_entry = holm.get(key)
            p_holm = (
                holm_entry.get("p_holm")
                if isinstance(holm_entry, dict)
                else None
            )
            p_text = f"{p_value:.6g}" if _is_number(p_value) else "N/A"
            holm_text = f"{p_holm:.6g}" if _is_number(p_holm) else "N/A"
            ci_text = (
                f"[{ci_low:.6f}, {ci_high:.6f}]"
                if _is_number(ci_low) and _is_number(ci_high)
                else "N/A"
            )
            lines.append(f"| {key} | {p_text} | {holm_text} | {ci_text} |")
            rendered_rows += 1
        if rendered_rows == 0:
            lines.append(NO_DATA_MESSAGE)

    return lines


def _render_smoke_markdown(smoke: Any) -> list[str]:
    """Render a Smoke section without assuming any nested key exists."""
    if not isinstance(smoke, dict) or not smoke:
        return []

    lines = [
        f"# {smoke.get('title') or 'Smoke 跨 seed 通过率均值与极差'}",
        "",
    ]
    arms = smoke.get("arms")
    if not isinstance(arms, dict) or not arms:
        lines.append(NO_DATA_MESSAGE)
        return lines

    lines.extend(
        [
            "| Arm | 各 seed 通过率 | 均值 | 极差 |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    rendered_rows = 0
    for arm, summary in arms.items():
        if not isinstance(summary, dict):
            continue
        per_seed = summary.get("per_seed_pass_rate")
        if isinstance(per_seed, dict) and per_seed:
            per_seed_text = ", ".join(
                f"{seed}: {rate * 100:.1f}%" if _is_number(rate) else f"{seed}: N/A"
                for seed, rate in per_seed.items()
            )
        else:
            per_seed_text = "N/A"
        mean_rate = summary.get("mean_pass_rate")
        rate_range = summary.get("pass_rate_range")
        mean_text = f"{mean_rate * 100:.1f}%" if _is_number(mean_rate) else "N/A"
        range_text = (
            f"{rate_range * 100:.1f} 个百分点"
            if _is_number(rate_range)
            else "N/A"
        )
        lines.append(
            f"| {arm} | {per_seed_text} | {mean_text} | {range_text} |"
        )
        rendered_rows += 1
    if rendered_rows == 0:
        lines.append(NO_DATA_MESSAGE)
    return lines


def _markdown_report(report: dict[str, Any]) -> str:
    """Render only available, non-empty Dev/Smoke sections.

    Missing or empty suite dictionaries are skipped. If neither suite contains
    renderable data, return a single explicit fallback line instead of raising
    KeyError/TypeError.
    """
    if not isinstance(report, dict) or not report:
        return NO_DATA_MESSAGE
    sections: list[str] = []
    for key, renderer in (
        ("dev", _render_dev_markdown),
        ("smoke", _render_smoke_markdown),
    ):
        rendered = renderer(report.get(key))
        if rendered:
            sections.append("\n".join(rendered))
    return "\n\n".join(sections) if sections else NO_DATA_MESSAGE


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=(
            "Paired significance tests for one results.json, or the five-arm "
            "Dev/Smoke result directories."
        )
    )
    parser.add_argument(
        "results",
        nargs="?",
        help="optional legacy results.json path; omit to analyze Dev and Smoke directories",
    )
    parser.add_argument("--arm-a", default="baseline", help="baseline arm name")
    parser.add_argument("--arm-b", default="full", help="treatment arm name")
    parser.add_argument("--all-pairs", action="store_true", help="compare all arm pairs with Holm")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--output", help="optional path to write JSON or Markdown report")
    parser.add_argument("--dev-dir", type=Path, default=DEFAULT_DEV_DIR)
    parser.add_argument("--smoke-dir", type=Path, default=DEFAULT_SMOKE_DIR)
    parser.add_argument("--dev-seed", type=int, default=42)
    parser.add_argument("--smoke-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--suite",
        choices=("combined", "all", "dev", "smoke"),
        default="combined",
        help="combined/all renders every available suite; dev/smoke renders only that suite",
    )
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args(argv)
    if args.suite == "all":
        args.suite = "combined"

    if args.results:
        document = load_document(args.results)
        task_results = document.get("task_results", {})
        if not isinstance(task_results, dict):
            raise ValueError("results document has no task_results object")

        if args.all_pairs:
            arms = sorted(task_results)
            report: dict[str, Any] = {
                "pairwise": {},
                "holm": None,
                "note": "Holm-corrected across all pairwise comparisons",
            }
            raw_p: dict[str, float] = {}
            for a, b in combinations(arms, 2):
                key = f"{b}_vs_{a}"
                comp = compare_arms(
                    document, a, b, n_resamples=args.resamples, seed=args.seed
                )
                report["pairwise"][key] = comp
                raw_p[key] = comp["mcnemar"]["p"]
            report["holm"] = holm_adjust(raw_p)
        else:
            comp = compare_arms(
                document, args.arm_a, args.arm_b,
                n_resamples=args.resamples, seed=args.seed,
            )
            report = {"pairwise": {f"{args.arm_b}_vs_{args.arm_a}": comp}}
    else:
        combined: dict[str, Any] = {}
        if args.suite in {"combined", "dev"}:
            try:
                combined["dev"] = build_dev_report(
                    args.dev_dir,
                    seed=args.dev_seed,
                    n_resamples=args.resamples,
                    bootstrap_seed=args.seed,
                )
            except FileNotFoundError:
                if args.suite == "dev":
                    raise
        if args.suite in {"combined", "smoke"}:
            try:
                combined["smoke"] = build_smoke_report(
                    args.smoke_dir,
                    seeds=args.smoke_seeds,
                )
            except FileNotFoundError:
                if args.suite == "smoke":
                    raise
        report = combined

    if args.format == "markdown":
        if args.results:
            raise ValueError("--format markdown requires Dev/Smoke directory analysis")
        text = _markdown_report(report)
    else:
        text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
