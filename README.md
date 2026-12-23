# 可验证自然语言编译研究

研究 Lean 证明故障定位、依赖感知修复与自然语言意图验证。

- `prototype/`：MathLang 原型、验证与测试代码。
- [论文一 v2.9](papers/v29/English.md) · [PDF](papers/v29/Lean-Localization.pdf) · [审稿账本](papers/v29/Review-ledgers.zip)。
- `research/`：研究路线、架构、实验设计与机制说明。
- `results/`：论文一对照及预算汇总。
- [Mathlib 顶层源码](third_party/mathlib4/) 收录了 [Mathlib v4.36.0](https://github.com/leanprover-community/mathlib4/tree/v4.36.0) 的 `Mathlib.lean`、`Mathlib/Init.lean` 和 `Mathlib/Tactic.lean`，附原始许可证与工具链版本。编译时仍需完整的上游库及其依赖。

## 运行

在 `prototype` 目录执行 `python -m pip install -e .`，随后运行 `python -m pytest tests`。部分测试需要 Lean 及其依赖环境。

## 数据边界

本仓库不包含凭据、原始人工标注、模型权重、第三方论文或完整运行日志。研究结果中的隔离率不能直接视为修复收益。部分文档中的原工作区链接需按本仓库目录重新定位。
