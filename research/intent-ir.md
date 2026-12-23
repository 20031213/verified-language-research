# 统一意图 IR 结构规范 v0.2：义务分解树

## 1. 设计定位

v0.2 的 IR 不是源代码的 AST 镜像，而是**数学定义、语义约束与证明义务的分解树**。树中的每个节点都表达一个可独立验证的意图单元，例如：

- 一个定义域承诺；
- 一个谓词定义；
- 一个量词作用域义务；
- 一个见证存在性义务；
- 一个 Lean lowering 义务。

Critic 可以在单个节点上记录证据、降低置信度、触发回退或继续细分，而不必重新解析整段源码。

## 2. 必需字段

每个 `IntentNode` 必须包含：

| 字段 | 类型 | 作用 |
|---|---|---|
| `id` | `str` | 节点稳定 ID |
| `kind` | `str` | 语义节点种类 |
| `role` | `str` | 节点在证明分解中的角色 |
| `summary` | `str` | 人类可读的意图摘要 |
| `source_span` | `SourceSpan` | 原始自然语言或数学语言片段 |
| `formal_hint` | `FormalHint` | 当前精化层次的形式化提示 |
| `obligations` | `list[Obligation]` | 待验证或已验证的义务 |
| `evidence` | `list[Evidence]` | Lean、Critic、编译器等证据 |
| `confidence` | `float` | `0.0` 到 `1.0` |
| `parent_id` | `str \| None` | 父节点，支持局部回退 |
| `children_ids` | `list[str]` | 子节点，支持细粒度分解 |
| `status` | `str` | 节点当前状态 |
| `metadata` | `dict` | 尝试编号、回退策略等 |

## 3. 节点种类

允许的 `kind`：

- `claim`：数学命题或定理声明；
- `definition`：类型、定义域或谓词定义；
- `domain_constraint`：定义域约束；
- `assumption`：假设；
- `proof_obligation`：证明义务；
- `lowering_obligation`：目标后端 lowering 义务；
- `ambiguity`：尚未消解的歧义；
- `witness_plan`：见证构造计划。

 deliberately 不包含 `binary`、`call`、`literal`、`if` 等源代码 AST 节点种类。

## 4. 子结构

### 4.1 SourceSpan

```python
@dataclass
class SourceSpan:
    doc_id: str
    start_line: int
    start_col: int
    end_line: int
    end_col: int
    text: str
    synthetic: bool = False
```

### 4.2 FormalHint

```python
@dataclass
class FormalHint:
    target: str = "lean4"
    level: str = "surface"
    type_signature: str | None = None
    preconditions: list[str] = field(default_factory=list)
    definitions: dict[str, str] = field(default_factory=dict)
    lean_fragment: str | None = None
    notes: list[str] = field(default_factory=list)
```

`level` 取值：

- `ambiguous`：无法唯一形式化；
- `surface`：仅识别表面语义；
- `typed`：已确定类型和定义域；
- `TYPED_SPEC`：LLM 生成的初始类型化规格，可能仍遗漏语义约束；
- `elaborated`：已完成定义展开和消歧；
- `verified`：已有目标后端验证证据。

### 4.3 Obligation

```python
@dataclass
class Obligation:
    id: str
    kind: str
    description: str
    status: str = "open"
    severity: str = "blocking"
    owner: str = "critic"
    verification_plan: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
```

> `diagnostics`：Critic 或后端验证失败时的诊断信息，用于回退策略 C 的针对性重精化（代码已实现，早期规范版本遗漏）。

`status`：`open`、`discharged`、`blocked`、`waived`。

`severity`：`blocking`、`warning`、`info`。

### 4.4 Evidence

```python
@dataclass
class Evidence:
    id: str
    kind: str
    status: str
    produced_by: str
    artifact: str
    details: str = ""
    score: float | None = None
    active: bool = True
    superseded_by: str | None = None
```

`active=False` 的历史失败证据仍被保留用于审计，但不再阻止 lowering；`superseded_by` 指向替代它的新证据。

`status`：`pass`、`fail`、`pending`、`unknown`。

## 5. 回退判定

一个节点可直接 lowering 到 Lean，当且仅当：

1. `status == "ready_to_lower"`；
2. `confidence >= 0.85`；
3. 没有未解决的 `blocking` 义务；
4. 没有 `fail` 证据；
5. 存在 `type_signature` 或 `lean_fragment`。

出现以下任一情况时触发回退：

- `status` 为 `fallback_required`、`blocked` 或 `needs_refinement`；
- `confidence < 0.85`；
- 存在未解决的 `blocking` 义务；
- 存在 `fail` 证据。

## 6. 素数命题的树结构

源陈述：

> 对任意自然数 n，存在素数 p > n。

高置信度树：

```text
claim.infinite_primes
├── definition.natural
│   └── domain_constraint.natural_includes_zero
├── definition.prime
│   └── domain_constraint.prime_domain
├── proof_obligation.statement_structure
│   ├── proof_obligation.universal_scope
│   ├── proof_obligation.existential_scope
│   └── proof_obligation.conjunction_scope
├── proof_obligation.witness
│   ├── proof_obligation.witness_prime
│   └── proof_obligation.witness_bound
└── lowering_obligation.lean_statement
```

低置信度树：

```text
claim.infinite_primes
├── ambiguity.natural_domain
├── ambiguity.quantifier_scope
├── ambiguity.prime_definition
├── proof_obligation.fallback_decomposition
│   ├── proof_obligation.clause_forall
│   ├── proof_obligation.clause_exists
│   └── proof_obligation.clause_relation
└── lowering_obligation.lean_statement
```

## 7. 高置信度与低置信度差异

| 维度 | 高置信度 | 低置信度 |
|---|---|---|
| 根节点 `confidence` | `0.97` | `0.38` |
| 根节点 `status` | `ready_to_lower` | `fallback_required` |
| `formal_hint.level` | `elaborated` | `ambiguous` |
| `type_signature` | 完整 Lean 命题 | `null` |
| blocking obligations | 全部 discharged | 多个 open |
| Critic evidence | `pass`，0.99 | `fail`，0.38 |
| Lean evidence | 命题类型检查通过 | 无，lowering 被阻塞 |
| 下一步 | 生成 Lean 命题 | 定义域优先回退，再分量词与谓词 |

高置信度只表示**命题可以被唯一 lowering**，不表示证明已经完成。证明义务仍可保持 `open + warning`。

## 8. 实现文件

- 数据类与树校验：`04_原型代码/mathlang_prototype/mathlang/intent_ir.py`
- 高置信度 JSON：`04_原型代码/mathlang_prototype/examples/infinite_primes_high_confidence.json`
- 低置信度 JSON：`04_原型代码/mathlang_prototype/examples/infinite_primes_low_confidence.json`
- 可审计 lowering 模拟：`04_原型代码/mathlang_prototype/examples/simulate_auditable_lowering.py`
- 测试：`04_原型代码/mathlang_prototype/tests/test_intent_ir.py`

## 9. 当前边界（2026-11-28 同步）

> 本节曾停留在 v0.2 初稿状态（"18 项测试、Critic/Lean/自动形式化均未实现"）。
> 11-27 的实现推进已使其中多项落地，现按代码与测试实际状态更新。

已实现：

- Python dataclass 数据模型（`mathlang/intent_ir.py`）；
- JSON 序列化与反序列化；
- 树连接、父节点一致性、环与孤立节点校验；
- lowering 与 fallback 判定；
- 高/低置信度完整示例；
- **Critic 驱动的三策略回退**（策略 A 父节点回退 / B 细粒度分解 / C 针对性重新精化），含失败定位、诊断写入 obligation、可审计 rollback_trace（`mathlang/critic_rollback.py`，规范见《Critic驱动精化回退算法.md》）；
- **Lean 4 后端验证器**（`mathlang/lean_verify.py`）：经 `lake env lean` 类型检查，拒绝 `sorry/admit/sorryAx` 占位，解析错误诊断，带超时；
- **单问题可审计自动形式化闭环**（`mathlang/autoformalize.py`）：候选生成 → Critic → 失败回退重精化 → Lean 验证 → 审计记录，provider 可插拔；
- **OpenAI 兼容 LLM provider**（`mathlang/llm_provider.py`）：纯标准库实现 Chat Completions 调用，从 `OPENAI_API_KEY` 取密钥（支持 `MATHLANG_LLM_BASE_URL`/`OPENAI_BASE_URL` 覆盖，默认 `https://api.openai.com/v1`），默认模型 `gpt-4o`（可由 `MATHLANG_LLM_MODEL` 或 `--model` 指定）。抽取 Markdown 代码块中的 Lean、要求 `import Mathlib`，诊断回送用于修复重生成，错误信息对 API key 脱敏。`create_provider("llm"|"rule")` 选择 LLM 或窄规则回退；CLI `minif2f-autoformalize` 默认走 `llm`，`--provider rule` 可切回规则版；
- **数据集体系**：minif2f smoke 13 题、dev 45 题（带 category）、A/B 触发探针 8 题、高考数学 477 题（2015–2026，`gaokao_math_2015_2026.jsonl`）；runner 为 `mathlang/minif2f.py`；
- CLI 命令：`check`、`compile`、`run`、`verify-lean`、`minif2f-smoke`、`minif2f-autoformalize`（后者新增 `--provider/--model/--base-url`，`mathlang/cli.py`）；
- **218 项测试**（2026-11-28 实测通过；11-27 21:30 快照为 159），覆盖旧六臂接口、审计字段、统计检验、语义评审模块与 A/B 触发样本；须用 `uv run --python 3.12 python -m unittest discover -s tests`（评测层依赖 numpy）；
- **真机 Lean 类型检查已验证**（2026-11-27 补记）：工具链位于 `D:\Lean4\lean-4.36.0-windows\bin`（Lean 4.36.0，Lake 5.0.0），mathlib 副本位于 `D:\Lean4\mathlib4-4.36.0`（含 `.lake/build` 的 `Mathlib.olean` 与 8 个依赖包）。`LeanVerifier.check_environment()` 返回 `ok: true`；以 `LEAN_PATH` 直连各 olean 目录的方式对 4 份候选（`calc_probe`、`normalized_mathd_algebra_48/182`、`normalized_amc12_2001_p9`）做真实 `lean` 类型检查，全部 `exit=0`。F 盘原项目已随复制验证完成切换并删除。

尚未实现（真实边界，不得据此宣称）：

- **通用**数学英语/LaTeX → IR 的 elaboration 仍未完成。规则 provider 仅覆盖"展开代数式"一类窄语句；LLM provider 已完成 pilot-v0.1 的 45 题 A0–A4 与 13 题 × 3 seed smoke，并冻结到 `results/archive/pilot-v0.1/`。pilot 中 Critic 几乎未激活、A/B 策略真实触发为 0，因此不能作为核心机制效果证据；v1.4 的 B0–B4 尚未实现。不能据此宣称通用形式化已解决；
- 证明搜索（当前只验证给定的 Lean 命题，不搜索证明）；
- 形式化的 IR 语义与端到端正确性证明；
- CLI 经 `lake env lean` 的端到端路径**已跑通，但必须用 `--project-dir mathlib-project`**（mathlib 自身即完整 Lake 项目，依赖已构建）。已实测 `verify-lean` 对 `calc_probe`、`normalized_mathd_algebra_48` 两份候选返回 `ok: true / returncode: 0`（各约 42–44 秒）。反例：若 `--project-dir` 指向临时包装项目 `F:/wb_tmp/mathlang_lean_project`，Lake 5.0 会重新解析依赖并拉取/重建到残缺副本，报 `Batteries.olean` 缺失或卡网络——**不要用它**。单元测试仍用 fake verifier 覆盖流水线逻辑；
- 高置信度只表示命题可被唯一 lowering 到 Lean，**不表示证明已完成**——证明义务仍可保持 `open + warning`；
- **A/B 策略在真实题目上从未触发**：pilot-v0.1 的 A4 在 45 题 dev 集上记录 16 次 rollback，全部为策略 C；13 题 smoke 的 8192 结果里 7 次回退也全为策略 C，A/B 各 0 次（根节点 `atomic=True`）。已有合成 fixture 让单元测试覆盖 A/B，但“三策略自适应”在真实命题上尚未获得实证；
- `review_candidate()` 是五项**结构**检查，不是语义判断；`semantic_critic.py` 已实现但默认关闭，自审偏差与置信度校准未验证。
