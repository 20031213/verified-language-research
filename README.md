# 可验证自然语言编译研究

研究 Lean 证明故障定位、依赖感知修复与自然语言意图验证。

- `prototype/`：MathLang 原型、验证与测试代码。
- 论文一 v29（公开版，已移除作者信息） · [正文](papers/v29/English.md) · [PDF](papers/v29/Lean-Localization.pdf) · [Word](papers/v29/Lean-Localization.docx) · [数据账本](papers/v29/ESM_1.zip) · [复现材料](papers/v29/ESM_2.zip) · [原始账本归档](papers/v29/Review-ledgers.zip)。
- `research/`：研究路线、架构、实验设计与机制说明。
- `results/`：论文一对照及预算汇总。
- [Mathlib 源码](third_party/mathlib4/) 收录了实验环境中 [Mathlib v4.36.0](https://github.com/leanprover-community/mathlib4/tree/v4.36.0) 的入口文件 `Mathlib.lean` 和 `Mathlib/` 下全部 8,712 个 Lean 模块，附原始许可证与工具链版本。构建缓存和外部依赖未收录。编译时请使用上游项目的 Lake 配置和依赖。

## 运行

在 `prototype` 目录执行 `python -m pip install -e .`，随后运行 `python -m pytest tests`。部分测试需要 Lean 及其依赖环境。

## 数据边界

本仓库不包含凭据、原始人工标注、模型权重、第三方论文或完整运行日志。研究结果中的隔离率不能直接视为修复收益。部分文档中的原工作区链接需按本仓库目录重新定位。
