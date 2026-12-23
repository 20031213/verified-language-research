# Critic 驱动的精化回退算法

## 1. 目标

给定统一意图 IR 中的一个节点，判断其是否满足 lowering 条件；若不满足，则选择三种策略之一：

- **策略 A：回退到父节点**。当前分解或生成路径不可信，回到更高层意图重新选择路径。
- **策略 B：细粒度分解**。当前层意图基本正确，但包含多个独立语义义务，拆成子节点分别精化。
- **策略 C：重新精化**。树结构正确，失败是局部生成缺陷，将诊断写入 `obligations`，请求 LLM 重新 elaboration。

每次回退都写入 `rollback_trace`，记录诊断、策略、前后状态、新增子节点和义务，保证可审计。

## 2. 输入与输出

### 输入

```python
rollback(
    tree: IntentTree,
    node_id: str,
    policy: RollbackPolicy,
) -> RollbackResult
```

### 输出

```text
RollbackResult
├── tree             更新后的 IR 树
├── events           本次回退事件
├── status           resolved / awaiting_reelaboration /
│                    awaiting_child_refinement / exhausted
├── focus_node_id    当前需要继续处理的节点
└── message          可审计说明
```

## 3. 失败判定

节点失败条件：

1. `confidence < threshold`，默认 `threshold = 0.85`；
2. `evidence` 中存在 `fail`：
   - Lean 编译、类型检查或 elaborator 失败；
   - Critic 语义检查失败；
   - 父意图冲突；
3. 存在未 discharged 的 `blocking` obligation；
4. 节点状态为 `blocked` 或 `fallback_required`；
5. `ready_to_lower` 节点没有 `type_signature` 或 `lean_fragment`。

算法首先执行**失败定位**：从输入节点向下寻找最深的失败节点，避免因为一个子节点失败而回退整棵树。

## 4. 策略优先级

```text
1. 父意图冲突                         → A
2. 语义歧义可分解为独立义务           → B
3. 局部 Lean 类型错误，重试次数未耗尽  → C
4. 重试次数耗尽，但节点仍可分解       → B
5. 节点不可分解，且存在父节点         → A
6. 根节点无法回退                    → B 或 C
```

### 为什么 A 优先于 B

如果 Critic 已经指出“当前子节点与父意图冲突”，说明错误不在子节点内部，而在于父节点选择了错误的分解或生成路径。此时继续拆分当前节点只会放大错误，应回到父节点重新审视。

### 为什么语义歧义优先于 Lean 类型错误

Lean 类型错误可能只是表面症状。若节点同时存在定义域、量词或前提歧义，先固定语义结构，再修复类型错误，避免在错误形式上反复修补。

## 5. 高级伪代码

```python
def rollback(tree, node_id, policy):
    events = []
    current = node_id

    for step in range(policy.max_steps):
        focus_id = localize_deepest_failure(tree, current, policy.threshold)

        if focus_id is None:
            return RollbackResult(
                tree, events, "resolved", current,
                "No failing node remains"
            )

        focus = tree.nodes[focus_id]
        assessment = assess(focus, policy.threshold)
        strategy = choose_strategy(tree, focus, assessment, policy)

        before = capture_state(focus)

        if strategy == "A":
            # 回退到父节点
            parent = require_parent(focus)
            write_diagnostics_to_obligation(parent, assessment)
            mark_child_blocked(focus, rolled_back_to=parent.id)
            mark_parent_needs_refinement(parent)
            current = parent.id

        elif strategy == "B":
            # 保持当前层，拆分独立语义义务
            dimensions = infer_dimensions(focus, assessment)
            children = create_child_obligations(focus, dimensions)
            attach_children(focus, children)
            add_recomposition_obligation(focus)
            mark_needs_refinement(focus)
            current = focus.id

        else:
            # 保持树结构，请求针对性重新精化
            attempt = increment_reelaboration_attempt(focus)
            write_diagnostics_to_obligation(
                focus,
                kind="reelaboration",
                owner="llm",
                diagnostics=assessment,
            )
            append_pending_evidence(focus, "reelaboration_request")
            mark_needs_refinement(focus)
            current = focus.id

        event = RollbackEvent(
            seq=next_seq(tree),
            node_id=focus.id,
            strategy=strategy,
            diagnostics=assessment.diagnostics,
            before_status=before.status,
            after_status=tree.nodes[current].status,
            before_confidence=before.confidence,
            after_confidence=tree.nodes[current].confidence,
            parent_id=focus.parent_id,
            children_added=...,
            obligation_ids=...,
            evidence_ids=...,
            focus_after=current,
        )
        events.append(event)

        if strategy == "C":
            return RollbackResult(
                tree, events, "awaiting_reelaboration", current,
                "Diagnostics written; waiting for LLM"
            )

        if strategy == "B":
            return RollbackResult(
                tree, events, "awaiting_child_refinement", current,
                "Child obligations created"
            )

    return RollbackResult(
        tree, events, "exhausted", current,
        "Rollback step limit reached"
    )
```

## 6. 具体决策树

### 6.1 Lean 4 类型错误

```text
Evidence: lean_compile / typecheck = fail
│
├─ 失败是否能定位到某个子节点？
│  └─ 是 → 只处理该子节点，不回退父节点
│
├─ Critic 是否报告 parent intent conflict？
│  └─ 是 → 策略 A：回退父节点
│
├─ 当前节点是否同时存在未解决的语义歧义？
│  └─ 是 → 策略 B：先分解定义域/量词/前提
│
├─ 当前节点是否为原子节点，且诊断信息明确？
│  └─ 是 → 策略 C：把 Lean 诊断写入 reelaboration obligation
│
├─ 策略 C 重试次数是否已耗尽？
│  ├─ 否 → 再次策略 C
│  └─ 是
│     ├─ 节点可分解 → 策略 B
│     └─ 节点不可分解且有父节点 → 策略 A
│
└─ 根节点且不可分解 → 策略 C，并标记 blocked/exhausted
```

典型 Lean 类型错误：

- `Nat.Prime p` 中 `p` 类型不是 `ℕ`；
- `p > n` 两侧类型不一致；
- 量词变量未绑定；
- 定义未导入或名称错误；
- 命题与证明类型不匹配。

这些错误通常是局部 elaboration 缺陷，优先 C；如果诊断表明父节点给出了错误类型或定义域，则升级为 A。

### 6.2 Critic 语义错误

```text
Evidence: critic_semantic_check = fail
│
├─ 是否明确为 parent intent conflict？
│  └─ 是 → 策略 A
│
├─ 错误是否涉及多个独立语义维度？
│  ├─ 定义域 → 子节点 domain
│  ├─ 谓词定义 → 子节点 definition
│  ├─ 量词作用域 → 子节点 quantifier
│  ├─ 前提 → 子节点 premise
│  └─ 结论 → 子节点 conclusion
│  └─ 是 → 策略 B
│
├─ 是否只有一个局部语义偏移，且树结构正确？
│  └─ 是 → 策略 C：带诊断重新精化
│
├─ 策略 C 重试次数耗尽？
│  ├─ 节点可分解 → 策略 B
│  └─ 有父节点 → 策略 A
│
└─ 根节点 → 策略 B；若不可分解则保持 blocked
```

典型 Critic 语义错误：

- 源语言是“正实数”，形式化却使用 `0 ≤ x`；
- 源语言是 `∀n∃p`，形式化却变成 `∃p∀n`；
- 遗漏前提；
- 增加前提；
- 结论强弱发生变化；
- 自定义 `Prime` 被静默替换成 `Nat.Prime`。

这些错误通常优先 B，因为它们是意图分解问题，不是单点生成问题。

## 7. 策略 A 与策略 B 的选择边界

| 情况 | 选择 | 原因 |
|---|---|---|
| 子节点形式化与父意图冲突 | A | 父级抽象或生成路径错误 |
| 父节点传入错误定义域 | A | 子节点无法修复继承来的错误 |
| 同一原子节点 C 重试耗尽 | A 或 B | 可分解则 B，否则 A |
| 定义域、量词、谓词多个独立歧义 | B | 拆分后可并行验证 |
| 父意图正确，但当前节点打包了太多义务 | B | 降低单点复杂度 |
| Lean 类型错误，诊断明确，节点原子 | C | 树结构无需改变 |
| 单一语义偏移，上下文完整 | C | 只需针对性重新生成 |
| 根节点语义不完整 | B | 无法回退到父节点 |

简化记忆：

> **A 修结构，B 修分解，C 修生成。**

## 8. 诊断写入 obligation

策略 C 不直接修改源语义，而是把失败证据转成新的 `reelaboration` 义务：

```json
{
  "id": "obl.reelaborate.claim.infinite_primes.3",
  "kind": "reelaboration",
  "description": "Re-elaborate this node using the attached diagnostics",
  "status": "open",
  "severity": "blocking",
  "owner": "llm",
  "verification_plan": [
    "Preserve source_span and parent intent",
    "Repair only the diagnosed formalization defect",
    "Attach new Lean or Critic evidence"
  ],
  "diagnostics": [
    "lean_compile_error: type mismatch at p > n"
  ]
}
```

LLM 下一次输入应包括：

- 当前节点完整 IR；
- 父节点 `formal_hint`；
- 未解决 obligations；
- 失败 evidence；
- 允许修改的范围；
- 禁止静默改变定义域、量词和结论。

## 9. 回退轨迹

每次事件记录：

```text
seq
node_id
strategy
reason_code / reason
diagnostics
before_status / after_status
before_confidence / after_confidence
parent_id
children_added
obligation_ids
evidence_ids
focus_after
metadata
```

轨迹追加到：

```python
tree.metadata["rollback_trace"]
```

因此可以回答：

- 哪个节点触发了回退；
- 为什么选择 A/B/C；
- 回退前置信度是多少；
- 新增了哪些子节点；
- 哪些义务被写入；
- 下一步焦点在哪里。

## 10. 终止性

算法保证有限步终止：

- `max_steps` 限制回退次数；
- 策略 C 受 `max_reelaboration_attempts` 限制；
- 策略 B 后立即返回 `awaiting_child_refinement`，等待子节点处理；
- 策略 A 沿父链上升，根节点不会被回退；
- 每次事件都写入 trace，不会静默循环。

## 11. 实现与测试

实现文件：

- `04_原型代码/mathlang_prototype/mathlang/critic_rollback.py`
- `04_原型代码/mathlang_prototype/mathlang/intent_ir.py`
- `04_原型代码/mathlang_prototype/examples/simulate_auditable_lowering.py`

测试文件：

- `04_原型代码/mathlang_prototype/tests/test_critic_rollback.py`

当前测试覆盖：

- 高置信度节点不回退；
- 低置信度语义节点分解；
- Lean 类型错误触发重新精化；
- 父意图冲突回退父节点；
- 重试耗尽后转为分解；
- 失败定位到最深子节点；
- 回退轨迹 JSON 序列化；
- blocking obligation 阻止 lowering。

全部 218 项项目测试已于 2026-11-28 实测通过；上述回退测试包含在 `tests/test_critic_rollback.py` 中。需要注意：pilot-v0.1 的真实任务里 A/B 策略触发均为 0，A/B 目前只有合成 fixture 与单元测试证据，不能据此声称真实题目上的三策略自适应已经成立。
