# 论文一 · 有限验证预算下的 Lean 证明故障定位

[当前英文工作稿 v2.4（Word）](v24_jar/Lean-Localization.docx) · [PDF](v24_jar/layout.pdf) · [Markdown](v24_jar/English.md) · [排序对照结果](v24_jar/controls.csv)

[历史稿件与投稿材料](../论文一历史稿件/README.md) · [逐脚本错误定位](v23_dfs/locations.html)

## 实验与复算

[深度优先扫描与覆盖边界 v2.3](v23_dfs/README.md) · [分预算结果](v23_dfs/summary.csv)

[Direct 理论与单区域最小性审计](v22_theory/README.md) · [分预算配对结果](v22_theory/paired.csv)

[A/B/U 与 Direct 的证据链](v21_paper/README.md) · [227 份逐脚本记录](v21_paper/cases.csv)

[原生 Lean 语法树与多孔回溯对照](v20_backtrack/README.md) · [分预算结果](v20_backtrack/summary.csv)

[结构回溯对照与 Qwen 诊断](v18_compare/README.md) · [Qwen 输出适配模拟与 Lean 重放](v19_adapt/README.md)

[冻结方案 v1.7 · 三模型前瞻实验](v17_models/protocol.md) · [603 次请求计划](v17_models/requests.json) · [保留的单模型设计 v1.6](v16_design/README.md)

[诊断引导 DFS 与基线的历史回放](v15_dfs/README.md) · [查询预算曲线](v15_dfs/summary.csv)

**研究问题**　在给定 Lean 声明和失败证明的条件下，首错与全部带行号报错会遗漏哪些可隔离区域？使用源码结构生成候选并逐一遮蔽，能以多少次 Lean 查询、遮蔽多少源码找回这些区域？

**方法与评价**　解析证明源码，枚举支持的区域，每次只在原脚本上遮蔽一个区域。Lean 不再报错且出现预期占位警告时，记录该区域及其占比。比较首错、全部报错和全树搜索在相同查询预算下的脚本级隔离率、遮蔽比例和探测次数。用全量已测区域作为参照，单列不支持和未测试的脚本。隔离结果不能证明错误根因或真实补丁可行。

**证据边界**　[早期 208 份脚本](audit208.csv)用于说明诊断遗漏，统计口径见下文。投稿分析须区分[解析器 V2](../数据复核/解析器V2/README.md)与早期版本。[冻结验证](v14_method/validation01/README.md)中仅两份失败脚本有支持区域，Direct 与 G4 选区相同，分别查询 2 次和 3 次。该结果只能作为案例。

**后续分工**　论文二研究依赖感知的修复范围选择和重写策略。论文三研究自然语言需求与生成规格的对应关系。见[总体路线](../总体研究路线/README.md)。
