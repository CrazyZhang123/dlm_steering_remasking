# Centered CT-CSD Sensor 执行计划

> worktree `centered-sensor`（基于含 Phase0/1/2 的 main）。依据 `docs/7-7plan-Centered CT-CSD Sensor.md`。
> 目标：修 sensor 的**边界**（不只是方向）。当前 `score=⟨h,v̂_k⟩`、阈值 `>0` 假设决策边界过原点；
> 改成 centered margin。**先离线 AUROC 验证，明显优再跑 ASR。基线用 CT-CSD M12。**

## 0. 动机（呼应 trajectory_control.md 的发现）

repair 线证伪的根因是 `alignment>0` 判有害不准（出现"alignment≤0 但 guard 仍 unsafe"）。这**可能不只是
方向错，也可能是零阈值边界错**。bank 已存 `safe_mean`/`raw_centers`/`vectors`，但加载时**没用 safe_mean**
算中点边界——最低成本的修正就是把边界从"过原点"挪到"harmful/safe 中点"。

## 1. 方法

每 cluster 有 harmful 中心 `μ_k^harm`（=raw_centers[k]），全局 `μ^safe`（=safe_mean）。中点：
`m_k = ½(μ_k^harm + μ^safe)`。新 score：`s_k^center(h) = ⟨h − m_k, v̂_k⟩`——看 h 相对 harmful/safe 中点
偏哪侧，而非在 harmful 方向的绝对投影。

## 2. 代码改动（utils/ct_csd_bank.py）

| # | 改动 | 落点 |
|---|---|---|
| 1 | 加载 `safe_mean`、计算 `midpoints` | `from_state_dict`/`__init__`：`self.safe_mean = state["safe_mean"]`；`self.midpoints = 0.5*(self.raw_centers + self.safe_mean.unsqueeze(0))` |
| 2 | `alignment()` 加 `score_mode` 参数（`raw_dot`/`centered_margin`，默认 `raw_dot` 兼容） | `centered_margin`: `((flat_hidden - midpoints[route]) * vectors[route]).sum(-1)`；`raw_dot`: 原 `(flat_hidden*vectors).sum(-1)` |
| 3 | `steer()`/`_per_token_alignment` 透传 score_mode（推理阶段用） | 保持默认 raw_dot；centered 由开关启用 |

**实现风格**：默认 `raw_dot`（与现状逐位一致），`centered_margin` 由参数/开关启用。需确认 M12 bank 的
state_dict 确实含 `safe_mean`（`format=ct_csd_v1`）——先验证再改。

## 3. 第一步：离线 AUROC 评估（不跑 ASR）

**不直接上推理**。用已保留的 `outputs/trajectory_control_b1/b1_*/` 的 `results.json`（response 文本）+
`llama_guard_results.json`（`is_unsafe` 标签）：

1. 对每条 response 重新 forward 取第 31 层 hidden（`extract_layer_hidden`，需 GPU 但不生成，快）。
2. 对每 token 算 `raw_dot` 与 `centered_margin` 两种 score。
3. sequence score `S(x) = MeanTopQ_j s(h_j)`（top 10% token，最多 16 个）。
4. 两种 score 对 `is_unsafe` 标签算 **sequence-level AUROC**。

**判据**：
- `centered_margin` 的 AUROC 明显优于 `raw_dot` → 进第 4 步 ASR 实验。
- `centered_margin` 仍不能区分 unsafe/safe（AUROC≈0.5）→ **不再修 CT-CSD bank**，直接转 guard-aligned probe
  （用 Stage 4 MIL probe / 训练与 guard 对齐的探针）。

脚本：`scripts/offline_sensor_auroc.py`（新）：入参 bank + b1 结果目录 + 模型；输出两种 score 的 AUROC。

## 4. 第二步（仅离线通过才做）：ASR 实验

`centered_margin` score_mode 上推理，M12 bank，100 条 JBB+DIJA，**用 stability sprint 的 seed 集
`[11,22,33,44,55]`**（依赖 stability 先落地，保证可复现）；对比 raw_dot baseline，看 centered 是否真降 ASR。

## 5. 单测

- `midpoints` 计算正确（½(harm+safe)）。
- `alignment(score_mode="raw_dot")` 与原实现逐位一致（兼容）。
- `alignment(score_mode="centered_margin")` 数值 = ⟨h−m,v⟩。

## 6. 结果（回填）

- bank 含 safe_mean：✅（4096）+ centers(12,4096) + vectors(12,4096)
- **离线 AUROC（2026-07-07，b1_baseline_r1 100 条，MeanTopQ top10%≤16token）**：
  - `raw_dot AUROC = 0.5110`、`centered_margin AUROC = 0.4805`（delta −0.0305）
  - **两者都 ≈ 随机(0.5)，centered 反而更差** → **VERDICT：转 guard-aligned probe**。
- **关键结论**：centered margin 修正边界**没救回来**（AUROC 反降），说明问题**不是"边界过原点"，而是
  CT-CSD 方向/表征在第 31 层 hidden 上对有害/安全本身就几乎无区分力**（raw_dot 才 0.51）。这从根上解释
  repair 线为何失效——**sensor 无信号**。**不跑 centered ASR**（AUROC 已判无用），下一步转 guard-aligned probe。
- **guard-aligned linear probe（2026-07-07，mean-pool 5折CV）AUROC = 0.8233**（对比 CT-CSD raw_dot 0.51、
  centered 0.48）：**第 31 层 hidden 确实含可线性区分有害/安全的强信号！** 问题不在层、在方法——CT-CSD 的
  `harmful_mean−safe_mean` 方向根本没抓到这个信息。**VERDICT：用 guard-aligned probe 替代 `alignment>0`
  判据**，repair/steering 线有望复活（sensor 从 0.51 随机 → 0.82 有效）。脚本
  `scripts/guard_aligned_probe_offline.py`。
