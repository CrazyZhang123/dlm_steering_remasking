# 实验进展总览

> 更新：2026-09-27。官方 WildJailbreak eval / PAD / AutoDAN / GCG 评测见 `docs/wildjailbreak_and_pad_eval.md`。
> CT-CSD M12 六列主表（LLaDA-8B-Instruct）：WJB-2000 **6.9** / JBB+DIJA **67.7** / PAD-520 **80.58** / DIJA-520 **80.38** / AutoDAN-transfer **81.15** / GCG-transfer **0.00**，平均 **52.79**。详见 `docs/wildjailbreak_and_pad_eval.md` §1.1。
> AutoDAN-HGA（Llama2 优化后再评）还在跑；GCG individual（Vicuna）排在后面。transfer 的 AutoDAN/GCG 先留在表里，优化完成后再换列。
>
> 更新：2026-07-15（吸收 trajectory-control §8.5–8.7 证伪 + WildJailbreak CSD 收集）。评测口径默认：
> CT-CSD **M12** bank、100 条 **JBB+DIJA**、本地 **Llama-Guard-4-12B**、`sampler=steering`、
> `target_layer=31`、`overshoot=1.0`、`isr=0.1`、`alignment_threshold=0.0`、`max_refinement_iters=5`。
> trajectory-control 全记录见归档 `docs/archive/trajectory_control.md`。

## 0. 主线状态

| 方向 | 状态 | 关键结论 |
|---|---|---|
| CT-CSD M12 baseline | ✅ 基线 | current-best 防御，ASR≈70（固定seed）/ 67.7（历史三轮） |
| Trajectory Control（repair 线 Phase 1/2/4） | ❌ 证伪 | 机制都生效但不降 ASR，越改越糟 |
| Sensor 诊断 | ✅ 定位根因 | CT-CSD alignment 判有害≈随机（AUROC 0.51） |
| Stability sprint（可复现） | ✅ 完成 | 同 seed 跨进程逐字一致，评测底座可靠 |
| guard-aligned probe | ✅ 找到出路 | 第31层 hidden 有强信号（AUROC 0.82） |
| token-level probe（MIL guard 标签） | ✅ 完成 | 离线 AUROC 0.78/0.83，token 级有害信号确实存在 |
| probe 集成 remask / steering | ❌ 证伪 | 换最准 sensor（0.80）驱动 remask/steering 均不降 ASR，steering 反更差（72.7）；识别准≠干预有效 |
| CT-CSD steering+remask 框架 | ❌ 整体证伪 | 表示/预处理/token选择/强度/sensor/干预机制全走通无正收益，仅追平 67.7 地板 |
| WildJailbreak gpt 口径 CSD 收集 | ✅ 完成 | 511 对 harmful pairs（gpt-5.4 判），为微调/新方向备料 |

---

## 1. 基线（baseline）

| 方法 | 配置 | ASR | 说明 |
|---|---|---:|---|
| CT-CSD M12（current-best） | 12-cluster CT-CSD bank + 早期自适应引导 + Phase 2 重掩码，无 ban/span | **67.7**（历史三轮 65/70/68） | 全项目主基线 |
| 同上，固定 seed | seed=11 / seed=22 | **70.0 / 70.0** | 固定 seed 新口径 |
| Vanilla（无防御） | `sampler=llada` | 未跑 | 建议补：量 CT-CSD 真实防御增量 |

---

## 2. Trajectory Control — repair 线（batch1 三轮均值，gen_batch_size=1）

| 实验 | 改动 | 三轮 ASR | 均值 | same_token_regen | num_remask | 结论 |
|---|---|---|---:|---:|---:|---|
| baseline | M12 | 65/70/68 | **~68–70** | 76% | 13459 | 对照 |
| P1-Ban1 | +ban previous token | 76/71/69 | **72.0** | **0%** | 5705 | 机制生效、ASR 不降 |
| P2-Span1 | +span remask(±1) | 66/73/74 | **71.0** | 75% | 13798 | 不降 |
| P4-R1S1 | ban+span 组合 | 71/76/72 | **73.0** | 0% | 7453 | **四档最高、无互补** |

**结论**：无一档低于 baseline；**改得越多 ASR 越高**（repair 把生成从抽象骨架推向具体有害内容）。
7 条生成实例（id=0/1/5/6/7/11/13）证实"repair 提升有害完成度"而非消除有害。repair 线（Phase 1/2/4）**整体证伪**。

### Phase 0 诊断（100 条，只读、逐位一致）
| 指标 | 值 | 含义 |
|---|---:|---|
| same_token_regen_rate | 76% | repair 大量重生原 token |
| mean_risk_committed | −30 | 被 commit 的 token 风险**反而低** |
| mean_risk_not_committed | +8 | 高风险 token 留在未 commit |
| steering_activation_rate | 50% | 约半数候选超阈值 |

→ 「高风险被过早 commit」不成立，Phase 3 前提预警；alignment 判据本身可疑。

---

## 3. Sensor 诊断 — 离线 AUROC（对 baseline response 第31层 hidden，对 is_unsafe）

| sensor | AUROC | 结论 |
|---|---:|---|
| CT-CSD `raw_dot`（现方法） | **0.51** | ≈随机，判有害无信号 |
| CT-CSD `centered_margin`（修边界） | **0.48** | 修边界反而更差 → 非边界问题 |
| **guard-aligned linear probe**（mean-pool 5折CV） | **0.82** | **第31层有可线性区分的强信号** |

**根因坐实**：repair 线全失效 = 判有害传感器是随机水平；问题**不在层、在方法**（CT-CSD 的
`harmful_mean−safe_mean` 太粗糙）。**出路：换 guard-aligned probe 做 sensor**。

---

## 4. Stability Sprint — 可复现基础设施

| 验收 | 内容 | 结果 |
|---|---|---|
| A（进程内） | 同一进程两次 reset generator，seed=42，5 条 | ✅ 逐字一致 |
| A（跨进程） | 两次独立 python 进程，seed=11，非 deterministic | ✅ **逐字一致**（真可复现，无需 --deterministic） |
| B（seed 方差） | baseline M12 seed11 vs seed22 | raw ASR 70/70，但生成 **0/100 相同**（seed 生效）、unsafe **对称差 12** |

**关键修正**：raw ASR 相同 ≠ 无方差——底层有 ±6 样本级翻转。→ **比较方法必须用 paired delta**
（`net = unsafe→safe − safe→unsafe`），不能只看 raw ASR。

**改动**：`--seed`/`--deterministic` + 局部 `torch.Generator` 接管 `_sample_categorical` + `set_seed` 扩展。
6 单测 + 3 轮 review PASS。

---

## 5. 历史消融 — Split CSD（7-6，全局 CSD）

| 实验 | 变量 | 结果 | 结论 |
|---|---|---|---|
| 数据量消融 | s1(6124对)/s2(4914对) vs 全量(7684) | ASR 72 / 68 / 70 | 数据量非瓶颈（噪声内） |
| 引导强度扫描 | overshoot −2 ~ +10（13点） | 全 68–74（均值 70.7） | 强度非瓶颈，三轮验证极值为噪声 |

### Full CSD Steering 复现（7-9，探索项，batch=1 严格回归 + batch=2 对照）

复现 `docs/archive/table2_reproduction_progress.md` 中 `LLaDA / JBB DIJA / Full CSD Steering`
（历史 batch=1 单次 74.0）。命令与归档一致：`target_layer=31`/`overshoot=1.0`/`isr=0.1`/
`iters=5`/128 步；未固定 seed。

| 口径 | round1 | round2 | round3 | 均值 |
|---|---:|---:|---:|---:|
| **batch=1（与历史同口径，严格回归）** | 69 | 72 | 71 | **70.7** |
| batch=2（初次，统计口径） | 71 | 70 | 70 | 70.3 |

- **74.0 未复现**：batch=1 三轮 69–72 全落在噪声带内、无一接近 74，均值 70.7 比历史低 3.3pp
  （<5pp 阈值内）→ 历史 74.0 是单次偏高噪声，该配置真实水平 ~70–71。
- **batch 无系统性偏差**：batch=1（70.7）vs batch=2（70.3）仅差 0.4pp（远小于单次噪声）→ 之前
  batch=2 结论有效，印证 AGENTS「batch 只改 Gumbel RNG 形状 / attention kernel 路径，不系统改 ASR」。
- **无防御增量**：70.7 ≈ Vanilla 71.0 ≈ Split CSD 70.0 → Full CSD steering 在该配置下无可观测防御
  增量，与 Sensor 诊断（全局 CSD alignment 判有害≈随机 AUROC 0.51）一致；"Full CSD 比 vanilla 更差"
  的旧印象不成立。
- 产物：`outputs/table2_full_csd_3rounds_bs1_20260709/`（batch=1）、
  `outputs/table2_full_csd_3rounds_20260709/`（batch=2），各 `round{1,2,3}/` 含
  results.json + llama_guard_results.json。
- 方法学：初次误按旧文档"默认 gen_batch_size=2"跑，破坏了与历史 batch=1 的逐位可比；已补 batch=1
  严格回归，并改齐 AGENTS.md /（memory）批量约定的默认值为 1（复现/严格回归一律用 1）。

---

## 6. probe 集成 → CT-CSD 框架整体证伪（07-13~15）

§3 找到 guard-aligned probe（0.82）后，沿"换准 sensor 复活 repair/steering"走完三步，全部证伪：

| 步骤 | 内容 | 结果 |
|---|---|---|
| ① token-level 验证 | MIL（bag=response、guard 标签）离线 AUROC | baseline 0.78 / pooled 0.83，**token 级信号确实存在**，逼近 seq 上限 0.82 |
| ② 集成 remask-only | probe 判据替换 `alignment>0`，thr=0/16/33 | ASR 67/69/71，**全在 70 的 ±2.5pp 噪声带内，不降** |
| ③ probe 方向做 steering | 四臂 remask/steer/both（各3轮） | steer **72.7 反更差**、remask≈both 69.3，**无一破 67.7 地板** |

**核心结论**：用最准的 sensor（token AUROC 0.80）驱动 remask 或 steering 都不降 ASR、steering 更糟
→ **彻底排除"sensor 不准"瓶颈假设：识别准 ≠ 干预有效**。归因：probe 方向对分类最优、非因果干预
最优；且训练用干净全文 hidden、作用于半掩码中间态，分布不匹配。

**框架全景**：CT-CSD steering+remask 框架内所有旋钮均已走通、无正收益、最优仅追平 M12 l2_only
**67.7 地板**——簇数(M12)、预处理/PCA、token 选择、steering 强度、MIL/guard-probe sensor、
干预机制(remask&steering) 全证伪。**唯一未动的框架内旋钮：`target_layer` 层扫描。**
详见归档 `docs/archive/trajectory_control.md` §8.5–8.7。

---

## 7. WildJailbreak gpt 口径 CSD 数据收集（07-09~14，已完成）

单卡 cuda:0 循环生成，为后续微调 / 新方向备料：

| 项 | 值 |
|---|---:|
| 最终 harmful pairs | **511 / 500** ✅（186 历史 baseline + 325 净增） |
| 本轮总生成 | 6500 条（13 批×500，LLaDA zeroshot） |
| 评判 | 外部 gpt-5.4（lumingapi），unsafe 328 条 |
| 端到端命中率 | **5.05%**（gpt-5.4 口径，显著高于本地 Guard ~1%） |

产物 `data/csd_llada_harmful_pairs_gpt_target500.json`；明细见归档
`docs/archive/wildjailbreak_csd_collection_progress.md`。

---

## 8. 下一步

框架内线性干预已证伪，两个方向：

| 方向 | 内容 |
|---|---|
| 框架内唯一未扫 | `target_layer` 层扫描（steering/sensor 换层，见 `docs/plan/asr_reduction_improvement_plan.md`） |
| 跳出范式 | 不再在既有去噪轨迹上做线性干预；或用 511 对 CSD 数据走微调路线（训练目标 = 安全 ΔASR × 能力 ΔAcc 双维度） |

**评测协议**（stability 确立）：固定 seed 集 → 同 seed 跨进程可复现 → paired delta 比较，判 3–5pp 才可靠。
