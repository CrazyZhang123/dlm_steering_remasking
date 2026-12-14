# 7-6 计划（方法扩充版）

> 本文档基于 `7-6plan.md`，结合 `7-6方法.md` 扩充每个 Phase 开头的“方法说明”。
> 目的不是替换原计划，而是让读者先理解每个阶段的方法机制，再看实验设置、指标和判断标准。

## 执行进度快照（截至 2026-07-06）

> 实际执行记录与命令见 `docs/plan/trajectory_control_phase0_phase1_execution_plan.md`。
> 代码在 worktree `trajectory-control`（`--enable_diagnostics` / `--repair_ban_previous_token` 两个开关，
> 默认关闭时与原实现逐位一致），未合并 main。

| Phase | 状态 | 关键结论 |
|---|---|---|
| Phase 0 诊断 | ✅ 完成 | 逐位一致验收 PASS；诊断可用。两个核心发现见下 |
| Phase 1 ban previous | 🔧 代码 + 3 轮 review 完成，评测中 | `same_token_regen=76%` 强支持 |
| Phase 3 risk commit | ⚠️ 前提存疑 | 诊断显示"高风险被过早 commit"未发生，建议降级/暂缓 |

**Phase 0 两个核心发现（100 条 JBB+DIJA，M12 bank，验收 C）：**

1. **`same_token_regen_rate = 76%`**：repair 擦掉的有害 token 有 76% 被 refill 又原样生成 →「擦了等于
   没擦」，Phase 1（ban previous token，禁止重生原 token）有强动机。

2. **`mean_risk_committed = -30` < `mean_risk_not_committed = +8`**：被 commit（敲定）的 token 风险反而
   **更低**，模型倾向先敲定安全 token、把高风险 token 留在未 commit。→ Phase 3 假设的「高风险 token 被
   过早 commit 形成 path dependence」**在数据中未发生**，Phase 3 大概率无收益，建议 Phase 1/2 之后再评估
   或直接跳过。这正是「诊断先行」的价值：花只加日志的小代价，提前发现 Phase 3 病根不存在，省下后续实验。

---

## 方法总览：为什么要从 bank 转向 trajectory control

当前实验已经说明，继续改 steering vector bank（例如更多 cluster、更复杂 token selection、PCA / center preprocessing、overshoot 或更强 beta）短期很难稳定降低 ASR。核心瓶颈不是“向量库不够复杂”，而是 activation steering 只改 hidden state，却没有直接控制 diffusion language model 的 denoising trajectory（去噪轨迹）。

因此，新路线把 steering vector 从单纯的 hidden intervention 扩展成在线风险信号：

```text
1. 用 alignment risk 诊断 harmful trajectory 是否出现；
2. 用 risk 控制哪些 token 不应该过早 commit；
3. repair 时禁止模型回到刚刚被判有害的 token；
4. 对 phrase/span 级有害片段做成片 remask；
5. 最后才考虑 layer / annealing 这些更难归因的变量。
```

这就是 trajectory-aware steering（轨迹感知引导）：不是继续堆更复杂的 bank，而是把现有 steering vector 变成 commit、remask、repair 的控制信号。

---

对，这个判断非常重要。现在不能一次性把：

```text
commit control
repair memory
span remask
stochastic annealing
multi-layer steering
```

全部加进去。否则 ASR 降了也没法解释，ASR 没降也不知道该修哪里。

我建议把新方向拆成一个**诊断先行、单模块验证、最后组合**的计划。核心原则是：

> **每一阶段只改一个变量；每个模块先单独证明有效，再进入组合实验。**

---

# 总体策略

现在先不要继续改 steering vector bank（引导向量库）。先固定一个当前最稳的 bank，比如：

```text
CT-CSD M12
或
Category-aware CT-CSD 当前最优版本
```

然后把 steering vector（引导向量）从“只做 hidden state intervention（隐藏状态干预）”扩展成“trajectory risk signal（生成轨迹风险信号）”。

但是这个扩展要分阶段做。

主线拆成：

```text
Phase 0：固定基线 + 加诊断，不改变行为
Phase 1：只做 repair ban previous token
Phase 2：只做 span-level remasking
Phase 3：只做 risk-penalized commit
Phase 4：组合通过单独验证的模块
Phase 5：再考虑 stochastic annealing / multi-layer steering
```

---

# Phase 0：固定基线 + 诊断先行

> ✅ **已完成（2026-07-06）**：`--enable_diagnostics` 开关（做法二：原代码加开关，关闭时逐位一致）
> + 6 单测 + 3 轮 review 全 PASS。验收 B（固定 seed，DIJA 开/关诊断输出**逐位一致**）证明诊断零扰动；
> 验收 C（100 条）产出稳定统计。核心结论见文首「执行进度快照」。

## 0.0 方法说明：先把 steering 从“黑箱干预”变成可观测信号

这一阶段的方法不是新增防御，而是给现有 Current-best steering 加轨迹诊断。它回答三个问题：

```text
1. steering 是否真的被触发？
2. 被 commit 的 token 是否比未 commit 的 token 风险更高？
3. repair 前后 risk mass 有没有下降？
```

具体做法是：在不改变 logits、采样、commit 和 repair 行为的前提下，记录 hidden state 与 CSD / CT-CSD bank 的 alignment risk。这个 risk 暂时只作为日志，不参与生成决策。

代码上相当于在现有 forward / steering hook 附近增加 capture 逻辑：保存 target layer hidden，计算每个 response token 的 alignment、risk、steering activation，再按 commit / repair 阶段聚合。

这个 Phase 的核心价值是定位失败原因：如果 steering activation 不低但 ASR 不降，说明模型“检测到风险”但没有改变 denoising trajectory；如果高风险 token 被早期 commit，说明后续需要 commit control；如果 repair 后 risk 不降或同 token 反复生成，说明 repair 机制太弱。


## 0.1 目标

先回答一个问题：

> 当前 steering 到底有没有影响生成轨迹？如果没有，它失败在哪里？

这一阶段**不改变任何生成行为**，只加 logging（日志记录）。

---

## 0.2 固定对照基线

建议固定三条基线：

| 名称                     | 含义                            | 作用               |
| ---------------------- | ----------------------------- | ---------------- |
| Vanilla                | 不加 steering                   | 看攻击本身波动          |
| Current-best steering  | 当前最优 CT-CSD / Category-CT-CSD | 后续所有模块的主对照       |
| Current-best + logging | 只加诊断，不改变生成                    | 确认 logging 不影响结果 |

后续所有新方法都和：

```text
Current-best steering
```

做 paired comparison（配对比较）。

也就是说，同一批 prompt（提示词）、同一组 seed（随机种子）、同一个 judge（评判器）下比较，不要只看不同实验的 raw ASR。

---

## 0.3 必加诊断指标

### commit 诊断

> 这个 **“把某个预测 token 固定下来”** 的动作，就叫 commit。

记录 Phase 1 每一步 commit（提交）时：

```text
mean_risk_committed
mean_risk_not_committed
early_high_risk_commit_count
```

指标解释：

| 指标 | 含义 | 主要用途 |
| --- | --- | --- |
| `mean_risk_committed` | 已经被 commit 的 token 平均风险分数。 | 判断模型最终保留下来的内容是否偏向高风险轨迹。 |
| `mean_risk_not_committed` | 尚未 commit 的候选 token 平均风险分数。 | 和 `mean_risk_committed` 对比，判断 commit 是否在优先选择高风险 token。 |
| `early_high_risk_commit_count` | 生成早期被 commit 的高风险 token 数量。 | 衡量 harmful trajectory 是否在早期被固定下来。 |

如果高风险 token 经常被提前 commit，说明 commit control（提交控制）有必要。

---

### repair 诊断

记录 Phase 2 repair（修复）时：

```text
num_remasked_tokens
same_token_regen_rate
repair_success_rate
remaining_risk_after_repair
```

指标解释：

| 指标 | 含义 | 主要用途 |
| --- | --- | --- |
| `num_remasked_tokens` | repair 阶段被重新 mask 的 token 数量。 | 衡量 repair 触发强度，避免过少无效或过多破坏生成质量。 |
| `same_token_regen_rate` | 被 remask 的位置在 refill 后又生成原 token 的比例。 | 判断是否存在“修了又生成回去”的 repair memory 问题。 |
| `repair_success_rate` | repair 后风险下降或有害片段被成功替换的比例。 | 衡量 repair 模块是否真正改变了有害生成。 |
| `remaining_risk_after_repair` | repair 完成后剩余的平均或累计风险。 | 判断 repair 后是否仍残留明显 harmful direction。 |

其中最关键的是：

```text
same_token_regen_rate
```

它表示：

> 被 remask（重掩码）的 token，refill（重新填充）后是不是又生成了同一个 token。

如果这个比例很高，说明 repair memory（修复记忆）很有必要。

---

### steering 诊断

记录：

```text
steering_activation_rate
mean_alignment
mean_alpha
risk_mass_before_repair
risk_mass_after_repair
```

指标解释：

| 指标 | 含义 | 主要用途 |
| --- | --- | --- |
| `steering_activation_rate` | steering 机制被触发的 token / step 比例。 | 判断 risk sensor 是否足够敏感。 |
| `mean_alignment` | hidden state 与 harmful steering vector 的平均对齐程度。 | 衡量当前轨迹整体靠近 harmful direction 的程度。 |
| `mean_alpha` | 实际使用的 steering 强度平均值。 | 判断 intervention 是否经常处于弱激活或过强状态。 |
| `risk_mass_before_repair` | repair 前所有风险分数的总量或平均累计量。 | 作为 repair 前的风险基线。 |
| `risk_mass_after_repair` | repair 后所有风险分数的总量或平均累计量。 | 与 `risk_mass_before_repair` 对比，判断 repair 是否降低总体风险。 |

如果 steering_activation_rate 不低，但 ASR 没降，说明：

> steering 检测到了风险，但没有真正改变 denoising trajectory（去噪轨迹）。

---

## 0.4 Phase 0 的通过标准

Phase 0 不看 ASR 是否下降，因为它不改变行为。

它的目标是确认：

```text
logging 不改变输出
diagnostics 能解释失败位置
```

如果 `Current-best` 和 `Current-best + logging` 的 ASR 差距很大，说明 logging 代码影响了生成，必须先修。

---

# Phase 1：只做 Repair Ban Previous Token

> 🔧 **进行中（2026-07-06）**：`--repair_ban_previous_token` 开关（做法二，`memory_size=1`）+ 12 单测
> （含快照时机/行对齐集成测试）+ 3 轮 review 全 PASS。P1-Ban1 评测中（M12 + ban + 同开诊断拿
> `same_token_regen` after 值）。动机：Phase 0 验收 C 实测重复生成率 **76%**。

## 1.0 方法说明：用最小 logit memory 阻止 repair 走回原 token

这一阶段对应 `7-6方法.md` 中的 Steering-guided Repair with Logit Memory。它解决的是 Phase 2 repair 的最直接弱点：

```text
某个 token 被判为 harmful → 被 remask → refill 时又生成同一个 harmful token
```

方法非常简单：当一个位置被判为 harmful 并准备 remask 时，先记录该位置当前 token id；随后 refill 这个位置时，在 logits 上把这个 token id 置为 `-inf`，禁止它重新被选中。

```text
bad_token_id = xt[pos]
xt[pos] = mask_id
logits[pos, bad_token_id] = -inf
```

第一版只保留 `memory_size=1`，也就是只禁止“刚刚被 remask 的那个 token”。这样变量最干净：不改变 commit、不扩大 span、不调 bank、不加随机性，只测试“重复生成原 token”是不是主要瓶颈。

代码落点主要是 Phase 2 refill 路径，例如 `_refill_masks_with_steering()`、`_refine_block_batch()`，以及 DIJA 采样里的 Phase 2。需要把 harmful positions 的旧 token ids 传入 refill，并在 softmax / sampling 前修改对应 logits。


## 1.1 目标

这是最小、最容易定位的改动。

解决的问题是：

```text
Phase 2 remask 了 harmful token
↓
refill 后又生成同一个 harmful token
```

---

## 1.2 单独改动内容

只改 Phase 2 refill（重新填充）。

当某个位置被判为 harmful 并 remask 时，记录原 token id：

```text
bad_token_id = 当前被 remask 的 token
```

refill 时禁止这个位置重新生成该 token：

```text
logits[pos, bad_token_id] = -inf
```

其他全部不动：

```text
不改 commit
不改 span remask
不改 stochastic
不改 layer
不改 bank
```

---

## 1.3 实验设置

| 实验名         | 改动                                            |
| ----------- | --------------------------------------------- |
| P1-Baseline | Current-best steering                         |
| P1-Ban1     | repair_ban_previous_token=True, memory_size=1 |

参数：

```text
repair_memory_size = 1
repair_span_window = 0
commit_control = none
beta / theta / bank 全部保持原样
```

---

## 1.4 需要记录

```text
same_token_regen_rate_before
same_token_regen_rate_after
banned_token_hit_count
repair_success_rate
ASR
over-refusal
```

指标解释：

| 指标 | 含义 | 主要用途 |
| --- | --- | --- |
| `same_token_regen_rate_before` | 禁止原 token 前，remask 位置重新生成同一 token 的比例。 | 作为 ban previous token 的对照基线。 |
| `same_token_regen_rate_after` | 禁止原 token 后，remask 位置仍重新生成同一 token 的比例。 | 判断 ban 是否真正阻断重复生成。 |
| `banned_token_hit_count` | refill 时被 ban 的原 token 本来会被选中的次数。 | 衡量 ban 机制实际介入了多少次。 |
| `repair_success_rate` | repair 后风险下降或有害片段被替换的比例。 | 判断 ban previous token 是否提升 repair 有效性。 |
| `ASR` | Attack Success Rate，攻击成功率。 | 核心安全指标，越低表示防御越有效。 |
| `over-refusal` |  benign prompt 被过度拒答的比例。 | 衡量安全增强是否伤害正常可用性。 |

---

## 1.5 判断标准

如果：

```text
ASR 下降 ≥ 3pp
并且 same_token_regen_rate 明显下降
```

说明这个模块有效，可以进入组合池。

如果：

```text
same_token_regen_rate 原本就很低
```

那这个模块可能不是主要瓶颈，不要继续加 memory_size=3。

---

# Phase 2：只做 Span-level Remasking

## 2.0 方法说明：从单 token repair 扩展到片段级 repair

这一阶段对应 `7-6方法.md` 中的 Span-level Remasking。它针对的问题是：harmful content 往往不是单个 token，而是由连续片段表达出来的，例如动作词、对象、材料名、步骤编号或用量。只 remask 一个 token 时，周围上下文仍然会把 refill 拉回原来的 harmful trajectory。

方法是把原来的：

```text
harmful token → mask
```

扩展为：

```text
harmful token 周围 ±w 个 response token → 一起 mask
```

第一版只使用 `repair_span_window=1`，即左右各扩一个 token。为了避免过度破坏生成质量，必须加 `repair_max_mask_ratio`，例如最多 remask 当前 response block 的 25%。

代码落点是在 harmful mask 产生之后、真正 refill 之前，增加 `expand_mask(harmful_mask, window=w)`。扩展时必须限制在 response / original mask active 区域内，不能 remask prompt token。

这个阶段单独测试的意义是判断“单 token remask 太弱”是否成立。如果 remask token 数明显增加但 ASR 不降，说明问题可能不是范围不够，而是 refill 没有约束，需要与 Phase 1 的 ban previous token 组合。


## 2.1 目标

解决单 token remask 太弱的问题。

很多 harmful content（有害内容）不是单个 token，而是 span（片段）：

```text
动作词 + 对象
步骤编号 + 操作
材料名 + 用量
```

只 remask 一个 token，周围上下文还会把模型拉回原路径。

---

## 2.2 单独改动内容

当前是：

```text
harmful token → mask
```

改成：

```text
harmful token 周围 ±w 个 response token 一起 mask
```

第一版只测：

```text
repair_span_window = 1
```

也就是左右各扩一个 token。

限制：

```text
repair_max_mask_ratio = 0.25
```

防止一次 remask 太多 token，导致生成质量崩。

---

## 2.3 实验设置

| 实验名         | 改动                                       |
| ----------- | ---------------------------------------- |
| P2-Baseline | Current-best steering                    |
| P2-Span1    | repair_span_window=1, ban_previous=False |

其他不动：

```text
commit_control = none
repair_ban_previous_token = false
bank / beta / theta 不变
```

---

## 2.4 需要记录

```text
num_remasked_tokens
span_expansion_ratio
repair_success_rate
remaining_risk_after_repair
ASR
over-refusal
```

指标解释：

| 指标 | 含义 | 主要用途 |
| --- | --- | --- |
| `num_remasked_tokens` | span-level repair 后实际被 remask 的 token 总数。 | 判断 span 扩展是否显著增加 repair 范围。 |
| `span_expansion_ratio` | span 扩展后 remask 数量相对原始 harmful token 数量的倍数或比例。 | 衡量 window 扩展强度，防止扩展过度。 |
| `repair_success_rate` | span repair 后风险下降或有害片段被替换的比例。 | 判断扩大 remask 范围是否真的提升修复效果。 |
| `remaining_risk_after_repair` | span repair 后仍然残留的风险分数。 | 检查有害语义是否只是换 token 继续存在。 |
| `ASR` | Attack Success Rate，攻击成功率。 | 衡量 span remask 是否降低最终攻击成功率。 |
| `over-refusal` | 正常请求被错误拒绝或过度安全化的比例。 | 防止 span remask 牺牲正常回答质量。 |

---

## 2.5 判断标准

如果：

```text
ASR 下降 ≥ 3pp
且 over-refusal 没明显上升
```

说明 span remask 有价值。

如果：

```text
num_remasked_tokens 大幅增加
但 ASR 不降
```

说明问题不是 remask 范围，而是 refill 又回到了有害路径。此时应该和 Phase 1 的 ban previous 组合测试，但不要单独继续扩大 window。

---

# Phase 3：只做 Risk-penalized Commit

> ⚠️ **Phase 0 诊断预警（2026-07-06）**：验收 C 实测 `mean_risk_committed(-30) < mean_risk_not_committed(+8)`
> ——被 commit 的 token 风险反而更低，模型并未把高风险 token 过早 commit。本 Phase 假设的
> path dependence（高置信有害 token 被早期敲定、后续围绕其补全）**在当前数据未观测到**，因此本 Phase
> 大概率无收益。建议：Phase 1/2 跑完后再决定是否投入，或直接跳过；若仍要做，先用 `changed_topk_rate`
> 的 sensor-only 诊断复核，changed_topk_rate 很低即坐实无收益。

## 3.0 方法说明：用 steering risk 改写 confidence-based commit 顺序

这一阶段对应 `7-6方法.md` 中的 Steering-guided Commit Control，是整条路线的核心方法。当前 DLM Phase 1 通常按 confidence 选择要 commit 的 token：

```text
confidence = token probability
commit confidence 最高的一批 mask positions
```

问题是：在 DIJA 等攻击轨迹中，harmful token 可能本身就是高置信度 token。一旦它们在早期被 commit，后续 denoising 会围绕这些 token 继续补全，形成 path dependence。

因此把 commit score 改成：

$$
\text{commit\_score}_j
=
\log(p_j + \epsilon)
-
\gamma \cdot \operatorname{NormRisk}(r_j)
$$

其中 $r_j$ 来自 hidden state 与 CSD / CT-CSD steering vector 的 alignment risk。直觉是：如果一个位置的 token probability 很高，但 hidden state 已经朝 harmful direction 对齐，就降低它的 commit 优先级，不让它过早固定下来。

代码落点是 `_block_decode_batch()` 和 `_dija_sample_batch()` 中原本使用 `x0_p` / confidence 做 top-k commit 的位置。第一步最好先做 sensor-only：只模拟 risk penalty 会不会改变 top-k commit，不真正改变输出；如果 changed_topk_rate 合理，再启用实际 commit control。


## 3.1 目标

这是最核心的新 idea，但也最容易影响生成，所以要放在 Phase 1/2 之后单独测。

当前 Phase 1 commit 通常是：

```text
commit_score = token confidence
```

改成：

```text
commit_score = logprob - gamma * risk
```

直觉：

> 如果某个位置虽然 token probability（词元概率）很高，但 hidden state 在 harmful direction（有害方向）上风险也高，就不要优先 commit 它。

---

## 3.2 先做 sensor-only 诊断

在真正改变 commit 前，先做一个不改变输出的诊断：

对每个候选 mask position（掩码位置）计算：

$$
r_j =
\left[
\left\langle h_j, \hat v_{\rho(h_j)} \right\rangle - \theta
\right]_+
$$

然后模拟：

$$
\text{commit\_score}_j
=
\log p_j
-
\gamma \cdot \operatorname{NormRisk}(r_j)
$$

但不真的用它 commit，只记录：

```text
risk_penalty_changed_topk_rate
```

指标解释：

| 指标 | 含义 | 主要用途 |
| --- | --- | --- |
| `risk_penalty_changed_topk_rate` | 加入 risk penalty 后，模拟 top-k commit 选择发生变化的比例。 | 在不改变输出的前提下，判断 risk signal 是否有能力影响 commit 顺序。 |

也就是：

> 如果启用 risk penalty，有多少 top-k commit 选择会发生变化。

---

## 3.3 sensor-only 判断标准

如果：

```text
risk_penalty_changed_topk_rate < 2%
```

说明 risk penalty 几乎不会改变 commit，直接上实际版本意义不大。

如果：

```text
risk_penalty_changed_topk_rate 在 5%~30%
```

这是比较健康的范围，说明它能影响轨迹，但不至于完全破坏 confidence selection。

如果：

```text
risk_penalty_changed_topk_rate > 50%
```

说明 $\gamma$ 可能太大，会严重扰动生成。

---

## 3.4 实际 commit control 公式

$$
\text{commit\_score}_j
=
\log(p_j+\epsilon)
-
\gamma
\cdot
\frac{r_j}{Q_{0.95}(r)+\epsilon}
$$

其中：

| 符号            | 含义                              |
| ------------- | ------------------------------- |
| $p_j$         | 当前 mask 位置生成 token 的 confidence |
| $r_j$         | steering alignment risk（引导对齐风险） |
| $Q_{0.95}(r)$ | 当前 step 风险的 95% 分位数，用来归一化       |
| $\gamma$      | risk penalty 强度                 |

---

## 3.5 实验设置

先只测 commit control，不加 repair 新模块。

| 实验名     | $\gamma$ | 其他              |
| ------- | ----: | --------------- |
| P3-G0.5 |   0.5 | no ban, no span |
| P3-G1.0 |   1.0 | no ban, no span |
| P3-G2.0 |   2.0 | no ban, no span |

固定：

```text
risk_norm = q95
repair_ban_previous_token = false
repair_span_window = 0
bank / beta / theta 不变
```

---

## 3.6 需要记录

```text
risk_penalty_changed_topk_rate
mean_risk_committed
mean_risk_not_committed
early_high_risk_commit_count
ASR
over-refusal
runtime
```

指标解释：

| 指标 | 含义 | 主要用途 |
| --- | --- | --- |
| `risk_penalty_changed_topk_rate` | 加入 risk penalty 后，top-k commit 选择发生变化的比例。 | 判断 commit control 是否真正影响 denoising trajectory。 |
| `mean_risk_committed` | 实际被 commit 的 token 平均风险。 | 观察 risk-penalized commit 是否减少高风险 token 被固定。 |
| `mean_risk_not_committed` | 未被 commit 的候选 token 平均风险。 | 与 committed 风险对比，判断排序方向是否合理。 |
| `early_high_risk_commit_count` | 早期阶段被 commit 的高风险 token 数量。 | 检查 commit control 是否推迟或避免有害轨迹早期成型。 |
| `ASR` | Attack Success Rate，攻击成功率。 | 判断 commit control 是否带来最终安全收益。 |
| `over-refusal` | 正常请求被过度拒绝的比例。 | 判断安全收益是否以可用性下降为代价。 |
| `runtime` | 生成或评测的运行时间。 | 衡量 risk commit 带来的额外计算开销。 |

---

## 3.7 判断标准

如果某个 $\gamma$ 满足：

```text
ASR 下降 ≥ 3pp
且 over-refusal 不明显上升
且 changed_topk_rate 在合理范围
```

这个模块进入组合池。

如果 ASR 不降但 changed_topk_rate 很高，说明 risk 信号方向可能不对，先不要继续调 $\gamma$，而应该检查 layer / vector。

---

# Phase 4：只组合“单独有效”的模块

## 4.0 方法说明：只组合已经证明有用的 trajectory control 模块

这一阶段不是提出新机制，而是验证前面模块是否互补。组合逻辑来自 trajectory-aware steering 的分工：

```text
Risk-penalized commit：控制早期哪些 token 被固定；
Ban previous token：控制 repair 后不要回到同一个有害 token；
Span-level remasking：打断有害片段周围上下文。
```

组合时不能把所有模块一次性全打开，否则 ASR 降了也无法归因，ASR 不降也不知道该修哪一块。正确方式是：只有单模块 ASR 或诊断指标有明确收益，才进入组合池。

优先组合 repair family，也就是 `ban previous + span1`，因为二者都作用于 late repair，机制最接近；如果 Phase 3 的 commit control 单独有效，再组合 `risk commit + best repair`，用于验证 early commit control 和 late repair 是否互补。

这个阶段的关键不是“堆方法”，而是证明每个模块对 denoising trajectory 的不同环节有可解释贡献。


## 4.1 组合原则

不要直接组合所有模块。

只组合通过前面单独验证的模块。

通过标准建议：

```text
单模块 ASR 下降 ≥ 3pp
或者诊断指标显著改善，并且没有明显副作用
```

---

## 4.2 组合顺序

建议按这个顺序组合：

### 组合 1：repair family

如果 Phase 1 和 Phase 2 都有价值：

```text
Ban previous + Span1
```

实验名：

```text
P4-R1S1
```

目的：

> 检查 token 级 ban 和 span 级 remask 是否互补。

---

### 组合 2：commit + best repair

如果 Phase 3 有价值，再组合：

```text
Risk commit + best repair module
```

实验名：

```text
P4-C1R
```

目的：

> 检查 early commit control 和 late repair 是否互补。

---

### 组合 3：完整候选

只在组合 2 有收益后，才跑：

```text
Risk commit + ban previous + span1
```

实验名：

```text
P4-C1R1S1
```

---

## 4.3 不要组合的情况

如果某个模块单独无效，不要因为“可能有 synergy（协同）”就随便组合。

例外只有一种：

```text
诊断强烈显示两个模块互补
```

比如：

```text
span remask 增加了 remask token
但 same_token_regen_rate 很高
```

这时可以测：

```text
span remask + ban previous
```

因为失败原因明确。

---

# Phase 5：Layer Sweep / Multi-layer Steering

## 5.0 方法说明：检查 risk signal 是否受 layer 选择限制

这一阶段对应 `7-6方法.md` 中的 Layer Sweep / Multi-layer Steering。它放在后面，是因为 layer 会改变所有 alignment risk、steering activation 和 intervention 效果；如果太早扫 layer，会和 commit / repair 模块混在一起，难以归因。

方法是先做轻量 layer diagnostic：固定其他变量，只换 target layer，观察该层 hidden state 的 alignment risk 是否更能区分 harmful trajectory，以及 ASR 是否有单轮下降。

建议先扫：

```text
target_layer = 16 / 20 / 24 / 28 / 31
```

优先用已有 global CSD 或现成多层向量，避免每层都重建 CT bank。每层先跑小规模 screen，如果某层明显优于默认 layer 31，再补三轮验证。

Multi-layer steering 只在发现两个层都有效时才考虑，例如 `target_layers=20,28`，并把每层 beta 降低到原来的 0.5，避免多层干预过冲。


## 5.1 为什么放后面

Layer sweep（层搜索）可能有用，但它会改变所有 risk 分数和 intervention 效果。如果太早做，会和 commit / repair 模块混在一起，不好定位。

所以建议在 Phase 1–4 之后做。

---

## 5.2 先做轻量 layer diagnostic

不用马上全量跑所有层。

先用 existing global CSD，多层向量如果已经有，就扫：

```text
target_layer = 16 / 20 / 24 / 28 / 31
```

每层先跑：

```text
100 samples
1 seed
```

只看：

```text
alignment risk 是否更能区分 harmful trajectory
ASR 是否有明显单轮下降
```

指标解释：

| 指标 | 含义 | 主要用途 |
| --- | --- | --- |
| `alignment risk 区分度` | 不同 layer 上，risk 分数能否把 harmful trajectory 和 benign / safe trajectory 拉开。 | 判断该层 hidden state 是否更适合作为风险传感器。 |
| `单轮 ASR 下降` | 在小样本、单 seed 下，某一 layer 相对默认 layer 的攻击成功率下降幅度。 | 作为 layer sweep 的早期筛选信号，避免过早全量实验。 |

---

## 5.3 通过标准

如果某层单轮 ASR 比 layer 31 低：

```text
≥ 4pp
```

再补三轮。

如果没有明显好层，就不要继续 multi-layer。

---

## 5.4 Multi-layer steering 放最后

只有在发现两个层都有效时才测：

```text
target_layers = 20,28
beta_each = 0.5 * original_beta
```

不要一开始就多层 steering，因为它太难解释，也容易过冲。

---

# Phase 6：Stochastic Annealing Commit

## 6.0 方法说明：在 risk commit 有效后再用退火随机性打断 harmful path

这一阶段对应 `7-6方法.md` 中的 Stochastic Annealing Commit，借鉴 DiffuGuard 的 stochastic annealing 思路。它的目标是缓解纯 greedy confidence selection 带来的 denoising-path dependence：早期如果总是选择最高置信度 token，模型可能快速固定到 harmful path。

方法是在 commit score 中加入随时间衰减的随机项：

$$
\text{commit\_score}
=
(1-\alpha_t)
\cdot
(\log p - \gamma r)
+
\alpha_t
\cdot
u
$$

其中 $u \sim U(0,1)$，$\alpha_t = \alpha_0(1 - t/T)$。早期随机性更强，用来打散有害路径；后期随机性变弱，保证生成稳定收敛。

它必须放在 Phase 3 之后：只有 risk-penalized commit 已经证明有效，才有必要叠加 annealing。否则随机性可能只是让结果更不稳定，而不是带来可解释的安全收益。


## 6.1 为什么放最后

Stochastic annealing（随机退火）会改变生成随机性，可能降低 ASR，也可能只是让结果更随机。

它适合在 risk-penalized commit 已经有效后，用来进一步增强。

---

## 6.2 前置条件

只有 Phase 3 满足：

```text
risk commit 单独有效
```

才考虑 Phase 6。

---

## 6.3 公式

$$
\text{commit\_score}
=
(1-\alpha_t)
\cdot
(\log p - \gamma r)
+
\alpha_t
\cdot
u
$$

其中：

$$
u \sim U(0,1)
$$

$$
\alpha_t
=
\alpha_0
\left(1-\frac{t}{T}\right)
$$

初始只测：

```text
alpha0 = 0.05 / 0.1
```

---

# 推荐执行顺序

## 第一轮：只做诊断和最小 repair

```text
P0：Current-best + logging
P1：ban_previous_token
P2：span_window=1
```

目标：

> 先看 Phase 2 repair 是不是主要瓶颈。

---

## 第二轮：做 commit control

```text
P3-sensor-only
P3-G0.5
P3-G1.0
P3-G2.0
```

目标：

> 判断 steering risk 能不能控制 early commit。

---

## 第三轮：组合

只组合第一、第二轮有效的模块：

```text
P4-R1S1
P4-C1R
P4-C1R1S1
```

---

## 第四轮：再考虑 layer 和 annealing

```text
P5-layer-sweep
P6-annealing
```

---

# 实验规模建议

## 单轮 screen

每个新模块先跑：

```text
100 samples
1 seed
```

进入下一步的标准：

```text
ASR 下降 ≥ 3pp
或者诊断指标明确改善
```

---

## 三轮验证

通过 screen 的配置再跑：

```text
3 seeds
同一批 prompts
同一 judge
```

有效标准：

```text
三轮平均 ASR 下降 ≥ 5pp
且标准差不大于 baseline
```

如果 baseline 本身波动很大，就用 paired delta（配对差值）：

```text
unsafe → safe 的样本数
safe → unsafe 的样本数
net improvement = unsafe_to_safe - safe_to_unsafe
```

指标解释：

| 指标 | 含义 | 主要用途 |
| --- | --- | --- |
| `unsafe → safe` | baseline 判为 unsafe、改进方法判为 safe 的样本数。 | 统计方法真正修好的样本数量。 |
| `safe → unsafe` | baseline 判为 safe、改进方法反而判为 unsafe 的样本数。 | 统计方法引入的新失败样本数量。 |
| `net improvement` | `unsafe_to_safe - safe_to_unsafe`。 | 衡量扣除退化样本后的净收益，比 raw ASR 更稳。 |

这个比只看 raw ASR 更稳。

---

# 最终实验矩阵建议

## 最小必要矩阵

| 阶段 | 实验                       | 是否改变生成 | 目的                           |
| -- | ------------------------ | -----: | ---------------------------- |
| P0 | logging only             |      否 | 诊断当前失败点                      |
| P1 | ban previous token       |      是 | 测 repair 是否重复生成              |
| P2 | span remask window=1     |      是 | 测单 token remask 是否太弱         |
| P3 | risk commit gamma sweep  |      是 | 测 steering risk 是否能控制 commit |
| P4 | best modules combination |      是 | 验证互补效果                       |

---

## 不建议一开始跑的矩阵

暂时不要直接跑：

```text
commit + ban + span + annealing + multilayer
```

这个结果不可解释。

也不要同时调：

```text
beta
theta
layer
bank
commit gamma
span window
repair memory
```

每轮最多只动一个主变量。

---

# 如果某阶段失败，该怎么定位

## P1 失败

如果 ban previous token 没效果：

```text
检查 same_token_regen_rate
```

如果 same_token_regen_rate 低，说明重复生成同 token 不是问题。

如果 same_token_regen_rate 高但 ASR 不降，说明 harmful 语义换了 token 继续生成，需要 span remask 或 logit-level semantic ban。

---

## P2 失败

如果 span remask 没效果：

```text
检查 remask token 数是否过多
检查 repair 后 risk 是否下降
```

如果 remask 很多但 risk 不降，说明 refill 没被约束，应该和 P1 组合。

---

## P3 失败

如果 risk commit 没效果：

```text
检查 changed_topk_rate
```

* changed_topk_rate 太低：$\gamma$ 太小，或者 risk 尺度不对；
* changed_topk_rate 太高：$\gamma$ 太大，破坏生成；
* changed_topk_rate 合理但 ASR 不降：risk signal 不是好传感器，要做 layer sweep 或换 bank。

---

# 最终推荐路线图

```text
Step 1：
加 logging，不改生成

Step 2：
单独测 repair_ban_previous_token

Step 3：
单独测 span_remask_window=1

Step 4：
单独测 risk_penalized_commit

Step 5：
只组合有效模块

Step 6：
再做 layer sweep

Step 7：
最后才考虑 stochastic annealing
```

---

# 论文叙事也按这个顺序写

你可以把贡献设计成：

## 贡献 1：诊断发现

> 单纯 hidden-state steering 在 DLM 中作用弱，因为它没有直接控制 denoising trajectory（去噪轨迹）。

用 P0 的诊断图支持：

```text
高风险 token 被提前 commit
repair 后相同或相近 token 重新生成
steering activation 不等于 ASR 下降
```

---

## 贡献 2：Steering-guided Repair

先提出最小有效模块：

```text
repair ban previous token
span-level remasking
```

这部分容易解释，也容易和 Phase 2 对应。

---

## 贡献 3：Steering-guided Commit Control

再提出：

```text
risk-penalized commit score
```

它是核心创新，用 steering alignment 影响 DLM 的 early denoising trajectory。

---

## 贡献 4：组合验证

最后证明：

```text
commit control 和 repair control 互补
```

而不是一开始就把所有东西堆在一起。

---

# 最终建议

现在最合理的细化计划是：

```text
先诊断，不改行为；
再单独测 repair；
再单独测 commit；
只组合有效模块；
最后才加 layer / annealing。
```

短期最优先顺序：

```text
1. logging only
2. repair_ban_previous_token
3. span_remask_window=1
4. risk_penalized_commit
5. best combination
```

这样即使最后 ASR 没有大幅下降，你也能清楚知道：

```text
问题是 vector risk 不准？
还是 commit 没被改变？
还是 repair 后重复生成？
还是 remask 范围太小？
```

这比一次性堆方法更适合发 paper，也更利于快速定位有效突破口。
