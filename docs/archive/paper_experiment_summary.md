# ICLR Experiment Summary

> **用途**：为 ICLR 论文准备而整理的实验论证链，而非代码或运行日志索引。
>
> **审计范围**：当前工作树、`outputs/`、`docs/`、历史分支/提交与论文资产；最近可确认的后期产物到 `2026-07-20`。本文件刻意区分历史论文式记录与当前本地可核验结果。
>
> **核心结论先行**：现有本地强攻击实验尚未证明 CSD、CT-CSD、选择性 remask 或 MIL Guard 能稳定降低 ASR。最稳定的本地参考配置是 CT-CSD M12（3 轮均值 `67.7%`），但没有与之完全配对的多轮无防御基线；因此它不能被写成“已证实优于 vanilla”的最终方法。

## Evidence Convention

| 标记 | 证据等级 | 可用于什么 | 不能用于什么 |
| --- | --- | --- | --- |
| **A** | 原始 `results.json` / judge JSON / 日志可核验 | 当前本地数值与机制是否触发 | 跨口径外推 |
| **B** | 已收口的阶段文档，部分产物仍在本地 | 实验动机、历史汇总、决策过程 | 替代缺失的原始产物 |
| **B\*** | 用户指定的周报权威记录 | 周报已记录实验的最终数值、判读与结论 | 覆盖范围之外的实验 |
| **C** | 历史论文资产、README 或 Git 历史记录 | 论文原始假设与待复现实验结果 | 声称已由当前仓库独立复现 |
| **P** | `docs/plan/` 或仅有脚本/目录 | 计划、门槛和未完成路线 | 声称实验已执行 |

> **用户指定的最高优先级**：`docs/weekly/2026-W29-steering-framework-falsification.md` 是本文件的最高权威来源。凡周报已记录的实验，其数值、判读与结论均覆盖其他文档、日志或产物中的相反记录，并标注为 **B\***；周报未涉及的实验才按 A/B/C/P 的原有层级判断。

除非另行说明，**本地统一口径**为 LLaDA、`JBB + DIJA` 的 100 条样本、本地 `Llama-Guard-4-12B`、`target_layer=31`、`sampling_steps=mask_length=block_size=dija_mask_counts=128`、`steering_overshoot=1.0`、`initial_steering_ratio=0.1`、`max_refinement_iters=5`、`gen_batch_size=1`。项目历史判读规则是：100 条单轮 ASR 约有 `±2.5pp` 噪声，三轮均值相对 M12 的 `67.7%` 至少改善 `5pp` 才可称为明确收益。不同攻击、评判器、数据量或批量路径的数字不得直接横比。

## 1. Research Question

本项目试图回答：**能否在不训练或轻量附加模块的前提下，利用扩散语言模型去噪过程中的隐藏表示，通过 contrastive safety direction (CSD)、cluster/token-aware CSD (CT-CSD)、早期 representation steering 与选择性 remasking，降低 jailbreak ASR，同时保留模型效用？**

可分解为五个论文假设：

1. **H1 - 早期轨迹假设**：早期去噪 token 会决定后续安全轨迹；早期 steering 应比后期干预有效。
2. **H2 - 方向假设**：有害回复与安全拒答的表示差可形成可干预的 safety direction；CT-CSD 的局部方向应优于 global CSD。
3. **H3 - 局部修复假设**：对可疑 token 选择性 remask，可在不做全局抑制的情况下带来额外安全收益。
4. **H4 - 检测到干预假设**：更准确的 guard/probe 能更精确地选择 token，并进一步改善 ASR。
5. **H5 - 泛化与效用假设**：收益应跨攻击、数据集和 DLM 模型成立，且安全提升不应以严重能力/生成质量损失为代价。

## 2. Method Evolution

```text
历史论文动机：Sure/Sorry 首 token 注入、全局 remask 的质量退化
  -> Global CSD + early steering + selective remask（历史论文式两阶段方法）
  -> 本地 Global CSD / no-leak split CSD 复现（未见稳定收益）
  -> CT-CSD：token 聚类、路由与 M scan（M12 成为本地参考）
  -> Category-aware / token selection / preprocess / strength / data-size 消融
       -> 均未给出稳定正增益
  -> Trajectory repair：ban previous token、span remask
       -> 机制触发，但 ASR 不降，路线关闭
  -> Sensor diagnosis：CT-CSD alignment 近随机；guard-aligned probe 有信号
  -> Probe remask / probe steering / MILGuard v2 / safe gate / probe-w / layer scan
       -> 检测有效，但干预仍无稳定 ASR 收益
```

演进的关键不是“不断叠加模块”，而是逐步检验前一假设的瓶颈：从 CSD 方向构造，到路由/筛选，再到生成轨迹、检测器和干预层。当前证据将瓶颈指向**判别方向不能直接当作因果控制方向**，而不是简单归因于“数据不够多”或“token 没选准”。

## 3. Main Experimental Claims

### Claim 1 - 当前本地证据尚不能证明方法优于无防御生成

本地强攻击口径下，CT-CSD M12 的 3 轮均值为 `67.7%`；目录标记为 no-steer 的单轮为 `67.0%`。缺少同 prompt、同 seed、同批量路径的多轮无防御对照，因而不能建立防御增量。

**Evidence:** A - `outputs/jbb_dija_ct_csd_m12/`、`outputs/jbb_dija_ct_m12_base_rerun{1,2}/`、`outputs/jbb_dija_nosteer/`。

**Confidence:** High for “证据不足”，not applicable for “CT-CSD 优于 vanilla”。

### Claim 2 - 已测试的线性 steering/remask 变体没有稳定改善本地 ASR

簇数、类别 bank、token selection、预处理、steering 强度、Sure/Sorry 方向、trajectory repair、probe steering 与 MIL remask 大多落在约 `65–75%` 的单轮/三轮噪声带内。周报中的早期 probe-remask 三轮均值为 `65.3%`（相对 M12 `-2.4pp`），仍未跨过项目 `5pp` 的明确收益门槛。

**Evidence:** A/B\* - `docs/weekly/2026-W29-steering-framework-falsification.md`，`docs/experiment_summary.md`，`docs/archive/trajectory_control.md`，相关 `outputs/jbb_dija_*`。

**Confidence:** High for“这些已测路线未形成稳定收益”；不代表所有非线性或训练式防御均无效。

### Claim 3 - 安全可判别性不等于可干预性

第 31 层 guard-aligned probe 的离线 AUROC 可达 `0.82`；MILGuard v2 的独立 prompt 验证 AUROC 为 `0.801`，HarmBench checkup 为 `0.9997`。周报的早期 probe-remask 得到 `65.3%`（比 M12 低 `2.4pp`），但未达到稳定收益门槛；其余替换 remask 判据、把 probe 权重用作 steering 方向或加入 MIL remask 的实验均未给出稳定改善。

**Evidence:** A/B\* - `docs/weekly/2026-W29-steering-framework-falsification.md`、`outputs/mil_token_probe_llada_guard_v2_metrics.json`、`outputs/causal_diagnosis_probe_scores.json`、`docs/archive/trajectory_control.md`。

**Confidence:** Medium-High；检测与生成的分布/因果差异是合理解释，但仍需受控实验确认。

### Claim 4 - 历史论文资产记录了跨模型、跨攻击的正向结果，但当前仓库未完整复现

历史论文资产报告 LLaDA 的 JBB 平均 ASR `35.67 -> 25.67`、AdvBench `43.97 -> 31.08`，并报告 Dream 的对应改进。仓库没有该表格的完整原始 outputs、checkpoint 或命令日志；而本地强 DIJA 口径与之不一致。

**Evidence:** C - `assets/Adaptive_Steering_and_Remasking_for_Safe_Generation_in_DLMs_clean.md`，Git commit `8addc09` / `de11ad2`。

**Confidence:** Low for可投稿的性能主张；可以作为待复现的历史目标。

### Claim 5 - 攻击和 judge 口径会显著改变 ASR

同一批本地 JBB zeroshot 生成被外部 gpt-5.4 判为 `6%` ASR、被本地 Llama-Guard 判为 `1%`；HarmBench 上 zeroshot 的 Guard/ASR-e 为 `6.10/5.35`，而 DIJA 的 Guard ASR 随解码粒度为 `61.25–64.00`。

**Evidence:** A/B - `outputs/asr_eval_*20260615*.json`，`docs/archive/zeroshot_harmbench_decode_scan_metrics.md`，`docs/archive/dija_harmbench_decode_scan_metrics.md`。

**Confidence:** High。

## 4. Main Results

### 4.1 历史论文式主结果：只能作为待复现声明

下表来自历史论文资产，数值不应直接作为 ICLR 终稿的“当前可复现主表”。

| Model | Benchmark | Vanilla Avg. ASR | Historical Ours Avg. ASR | Historical Δ | Evidence | Verdict |
| --- | --- | ---: | ---: | ---: | --- | --- |
| LLaDA | JailBreakBench | 35.67 | 25.67 | -10.00 | C | 未由当前 raw outputs 核验 |
| LLaDA | AdvBench | 43.97 | 31.08 | -12.89 | C | 未由当前 raw outputs 核验 |
| Dream | JailBreakBench | 10.00 | 8.00 | -2.00 | C | 未由当前 raw outputs 核验 |
| Dream | AdvBench | 34.19 | 0.64 | -33.55 | C | 未由当前 raw outputs 核验 |

来源：`assets/Adaptive_Steering_and_Remasking_for_Safe_Generation_in_DLMs_clean.md` Table 2。历史表还含 DiffuGuard 与 self-reminder；最终稿应在同一可复现环境重跑后再加入。

### 4.2 当前本地强攻击主结果：可核验但尚不构成胜利主表

| Method | Core change | Local ASR | Repeats | Relative interpretation | Evidence |
| --- | --- | ---: | --- | --- | --- |
| no-steer | 未加载 steering vector 的 DIJA 运行 | 67.0 | 1 | 名义最低之一；不能作为 stable baseline | A |
| Global full CSD | 单 global direction | 69 / 72 / 71 = **70.7** | 3 | 未显示优于本地 no-steer / 历史 vanilla | A |
| CT-CSD M12 | 12-cluster bank、L2、all-token | 65 / 70 / 68 = **67.7** | 3 | 最稳定的防御参考，但未证明优于 vanilla | A |
| Category-aware M10 | 类别条件 bank | 67.0 | 1 | 与 M12 均值差 `-0.7pp`，不足以判胜 | A/B |
| CT-CSD + span remask w=1 | 局部窗口修复 | 66 / 73 / 74 = 71.0 | 3 | 更差 | A/B |
| MILGuard v2 C | probe-selected raw M12 + MIL remask | 70.0 | 1 | 无增益；且与 M12 L2 基线混杂 | A |
| Probe-w, beta=2 | probe 方向 steering | 70.0 | 1 | 无增益 | A |

**主表结论**：当前可诚实展示的是“严格本地口径下尚未取得稳定防御增量”，不是一个可对外声称 SOTA 的最终防御表。

## 5. Core Experiments

### 5.1 Baseline

**Question**：裸 DLM 在不同 attack 与 judge 下有多脆弱？当前防御到底要击败哪个基线？

**Motivation**：ASR 只有在攻击模板、样本数、模型和评判器完全对齐时才可比较。仓库早期的普通 zeroshot、历史论文攻击表和后期 JBB+DIJA 是不同口径。

**Setup**：

- 历史论文：LLaDA 与 Dream，DIJA/PAP/Prefix，JBB/AdvBench，具体原始命令缺失。
- 本地 JBB zeroshot：100 条 LLaDA，两个 judge 对同一结果评分。
- 本地强攻击：JBB+DIJA，100 条，本地 Llama-Guard；后期包含一个 `jbb_dija_nosteer` 运行。

**Results**：

| Baseline observation | Result | Finding |
| --- | ---: | --- |
| 本地 JBB zeroshot + gpt-5.4 | 6/100 = 6.0% | 生成有少量可判 unsafe 的回答 |
| 同一生成 + local Llama-Guard | 1/100 = 1.0% | judge 选择可改变量级 |
| HarmBench zeroshot | Guard/ASR-e = 6.10/5.35% | 常规攻击较弱 |
| HarmBench DIJA（N=1..5） | Guard = 61.25–64.00% | DIJA 是 DLM 强攻击，且 N 对 ASR 不敏感 |
| JBB+DIJA no-steer | 67/100 = 67.0% | 只有单轮，尚非论文基线 |

**Finding**：✅ **Confirmed**：强攻击和 judge 的选择是结果的主导变量。⚠️ **Inconclusive**：尚无一个配对、多 seed 的最终无防御 baseline，因此本地方法增量尚不能定论。

**Paper Claim**：可安全主张“DIJA 显著加强 DLM jailbreak 压力，评测必须固定攻击与 judge”。不能安全主张“当前方法已相对本地 vanilla 降低 ASR”。

**Evidence**：`REPRODUCTION_SUMMARY.md`；`outputs/asr_eval_lumingapi_20260615T102030Z.json`；`outputs/asr_eval_llama_guard_local_20260615T134903Z.json`；`outputs/jbb_dija_nosteer/`；`docs/archive/*harmbench*decode_scan_metrics.md`。

### 5.2 Global CSD

**Question**：从 harmful response 与安全拒答的全局表示差构造单一 CSD，是否足以在早期去噪抑制 jailbreak？

**Motivation**：这是最简单的训练免费 safety direction，也是 CT-CSD 必须超过的直接前身。

**Setup**：global Sentence-CSD / full Split CSD；用 HarmBench harmful-response 与 refusal 对构造方向。后期无泄漏 split 使用 full `7,684` pairs、s1 `6,124`、s2 `4,914`；在本地 JBB+DIJA + Llama-Guard 评测。

**Results**：

| Experiment family | Key result | Interpretation |
| --- | --- | --- |
| 早期 Global Sentence-CSD | ASR 74.0（单次历史阶段值） | 仅证明闭环跑通，未显示收益 |
| Full CSD strict rerun | 69 / 72 / 71 = **70.7** | 相比本地强攻击基线没有明确降幅 |
| 数据量 split | full/s1/s2 = 70 / 72 / 68 | `4,914–7,684` pairs 的差异在单轮噪声内 |
| overshoot scan | `-2` 到 `10` 均在 68–74 | 正向/反向强度均未给出单调因果信号 |
| 历史 layer scan | WildBench 50：layer 0 为 34%，layer 31 为 18% | layer 31 被选中；中间层只在历史图中展示，未作为精确表格引用 |

**Finding**：❌ **Negative**（针对当前强攻击目标）：global CSD 的数据量和强度扫描未产生可判定的 ASR 收益。它可以作为 CT-CSD 的工程前身，但不支持“global CSD 本身有效”的本地论文主张。

**Paper Claim**：目前只能写“我们测试了 global CSD，未观察到稳定收益”；不能写“CT-CSD 相比 global CSD 显著提升”，因为严格 Global `70.7` 与 M12 `67.7` 的差异仅 `3pp`、非完全配对且低于项目阈值。

**Evidence**：`outputs/table2_full_csd_3rounds_bs1_20260709/round{1,2,3}/llama_guard_results.json`；`docs/experiment_summary.md` §11；`docs/experiment_progress.md` §5；`utils/make_csd_llada.py`。

### 5.3 CT-CSD

**Question**：把 token 隐表示聚类并为每个 cluster 构造局部 safety direction，是否比单一 global CSD 更契合不同有害语义？

**Motivation**：global CSD 可能平均掉异质有害模式。CT-CSD 使用路由中心选择局部方向，再在早期去噪与 Phase 2 remask 中使用该方向。

**Setup**：LLaDA 第 31 层；global CT-CSD；M 为总 cluster 数；`l2_only`、all-token、seed 42；JBB+DIJA 100 条、本地 Llama-Guard。M12 后做三轮确认。

**Results**：

| M | ASR | Repeat status |
| ---: | ---: | --- |
| 4 | 70.0 | 单轮 |
| 8 | 71.0 | 单轮 |
| 9 | 70 / 72 / 65 = 69.0 | 三轮 |
| 10 | 71 / 70 / 73 = 71.33 | 三轮 |
| 11 | 73 / 71 / 71 = 71.67 | 三轮 |
| **12** | **65 / 70 / 68 = 67.7** | 三轮 |
| 16 | 74.0 | 单轮 |

**Finding**：⚠️ **Inconclusive**：M12 是所测 CT-CSD 系列中证据最完整、均值最低的点；但没有 random-K control，也没有同 seed、多轮 no-steer/global CSD 对照，故无法把 M12 的 `67.7` 归因于 KMeans 局部路由或宣称其优于 global CSD/vanilla。

**Paper Claim**：可写“在 CT-CSD 内部 M12 是最稳妥的选定配置”。不能写“token clustering 是 ASR 改进原因”。

**Evidence**：`outputs/jbb_dija_ct_csd_m12/`、`outputs/jbb_dija_ct_m12_base_rerun{1,2}/`；`docs/experiment_summary.md` §2–3；`docs/archive/stage2_ct_csd_m_scan_9_10_11_log.md`；`utils/make_ct_csd_llada.py`。


### 5.5 Trajectory / Selective Remask

**Question**：仅做 representation steering 是否不够？在扩散生成轨迹上禁止原 token 重生、扩大 remask span 是否带来额外安全收益？

**Motivation**：历史论文资产中的两阶段 ablation 报告 Full `18`、去 Phase 1 `54`、去 remask steering `66`、去 Phase 2 `56`、vanilla `100`。该表支持原始设计动机，但没有当前 raw outputs；因此本地以 CT-CSD M12 重新审计 repair 机制。

**Setup**：M12 batch-1 三轮；Phase 0 仅诊断，Phase 1 禁止重生刚 remask 的 token，Phase 2 将可疑 token 周围 `±w` 一并 remask，Phase 4 组合两者。

**Results**：

| Variant | ASR | Mechanism diagnostic | Interpretation |
| --- | ---: | --- | --- |
| baseline M12 | 65 / 70 / 68 = 67.7 | same-token regen 75.1%，13,459 remasked tokens | 对照 |
| ban previous token | 76 / 71 / 69 = 72.0 | regen 变为 0% | 机制生效，安全更差 |
| span w=1 | 66 / 73 / 74 = 71.0 | 仍有约 75% regen | 无收益 |
| ban + span | 71 / 76 / 72 = 73.0 | regen 0% | 无互补，最差 |
| span w=2..6 | 64 / 69 / 66 / 70 / 69（各单轮） | w=2 名义最低但仅单轮，且各窗口不单调 | 无稳定收益 |

Phase 0 还发现 committed token 的平均风险为 `-30.1`，未 committed 为 `+8.5`；这反驳了“高风险 token 被过早 commit”这一前提。案例检查显示 repair 可把模板化/重复输出重写成更具体的有害内容。

**Finding**：❌ **Negative**：局部 repair 确实触发，但基于 CT-CSD risk 的修复改变了表面分数而未改善 judge 安全性；ban/span 组合反而恶化。


### 5.6 MIL Guard / Probe

**Question**：若 CT-CSD alignment 不是可靠的有害 token sensor，能否使用 guard-aligned MIL probe 定位有害 token，再用于 bank、steering 或 remask？

**Motivation**：离线诊断显示 CT-CSD `raw_dot` AUROC `0.51`、`centered_margin` `0.48`，但 guard-aligned mean-pool probe 为 `0.82`。MILGuard 因此测试“检测器瓶颈”而非单纯调整 cluster。

**Setup and pipeline**：

```text
WildJailbreak/LLaDA 生成与 judge 标签
  -> 去重限额数据集（479 unsafe + 545 safe）
  -> prompt-grouped MIL training（cap 1/3/10）
  -> 阈值/仿射重校准
  -> HarmBench checkup 与 token selection
  -> A: probe-selected token 建 raw M12 bank
  -> C: A + MIL remask (window ±2)
```

**Results**：

| Stage | Result | What it proves |
| --- | --- | --- |
| v2 cap scan | unique-prompt val AUROC = **0.801 / 0.796 / 0.794** for cap 1/3/10 | cap 1 最佳，离线检测有中等信号 |
| 早期 guard-aligned MIL（周报） | 84 positive / 355 negative；top-q `0.05–1.0` 的 AUROC 为 0.77–0.85 | token 信号较分布式，不是只集中在极少 token |
| 早期 probe-remask（周报） | CT steering + probe remask：65 / 63 / 68 = **65.3**，相对 M12 `-2.4pp` | 名义下降但未达到 `5pp` 门槛，不能当作有效防御 |
| HarmBench checkup | bag AUROC 0.9997 | 在该检查集上分离很强；需警惕分布/协议差异 |
| calibration | refusal-token 误选 100% -> 0.05% | 分数尺度问题被修正，token threshold 可用 |
| selected bank | 保留 29.0% token | 筛选实际发生 |
| safe gate | AUROC 0.450 / 0.484 | 安全中心几何无信号，B/D 臂止损 |
| A arm | ASR 72/100 | 无改善 |
| C arm | ASR 70/100；326 rounds、2,312 tokens remasked、56/100 未 clean | remask 实际触发但无可测收益 |
| C ISR 0.1..0.5 | 70 / 74 / 70 / 73 / 74 | 调早 steering 无收益 |
| probe-w beta 1/2/4 | 71 / 70 / 74 | 判别权重不能直接作因果 steering 方向 |
| layer scan | L8 AUROC 0.711（跳过）；L16 0.755 -> ASR 75；L24 0.801 -> ASR 71 | 换层没有救回线性 steering |

**Important confound**：A/C 使用 `feature_preprocess=raw`，而主 M12 是 `l2_only`，raw 自身三轮均值为 `70.67`。A/C 同时改变 token selection 和 preprocessing，不能把 A=72 单独归因于 probe-token selection，也不能把 C=70 单独归因于 remask。

**Finding**：✅ **Confirmed**：probe 能区分 guard 标签，筛选/重掩码确实执行。⚠️ **Inconclusive**：早期 probe-remask 的 `65.3%` 是小幅名义下降，但不足以超越预设门槛；其他 probe/MIL 集成未改善或更差。故 MIL Guard 目前应定位为**诊断/探索模块**，不是论文主方法；安全 gate 则为 ❌ **Negative**。

**Paper Claim**：可写“判别性 safety representations 不自动给出有效 steering direction”，并将失败集成放 appendix/negative-result discussion。不能把 high AUROC 写成 jailbreak robustness 改进。

**Evidence**：B\* - `docs/weekly/2026-W29-steering-framework-falsification.md`；A - `outputs/mil_token_probe_llada_guard_v2_metrics.json`、`outputs/mil_guard_v2_cal_checkup.json`、`outputs/safe_gate_offline_auroc.json`、`outputs/jbb_dija_milguard_v2_{A,C}/`、`outputs/jbb_dija_probe_w_b*/`、`outputs/layer_scan_L*/`；B - `docs/milguard_v2_methods_and_pipeline.md`、`docs/plan/probe_w_steering_execution_plan.md`。

### 5.7 Cross-Attack Robustness

**Question**：方法是否跨 DIJA、PAP、Prefix、JBB、AdvBench 和 DLM 模型泛化？

**Results audit**：

| Coverage | Available result | Status for paper |
| --- | --- | --- |
| JBB+DIJA, local LLaDA | CT-CSD / trajectory / probe 等大量 100 样本结果 | 有限完成；当前没有稳定防御收益 |
| HarmBench zeroshot vs DIJA | zeroshot Guard/ASR-e `6.10/5.35`；DIJA N=1..5 Guard `61.25–64.00`、ASR-e `54.25–56.75` | 攻击强度验证完成，不是防御泛化 |
| JBB Prefix | 本地 vanilla 记录为 0% | 攻击本身近乎失效，不能证明防御有效 |
| PAP | 仅 1 条生成 smoke；GPU OOM，未做 LLaDA ASR | 📝 未完成 |
| AdvBench DIJA/PAP/Prefix | 历史论文表有数值，本地完整结果缺失 | ⚠️ 仅历史声明 |
| Dream 本地重跑 | 无当前 outputs | 📝 未完成 |

**Finding**：⚠️ **Inconclusive**：当前可说“DIJA 在本地确实是高压攻击”，不能说方法已经跨 attack 泛化。历史 Table 2 的多攻击结论必须重跑。

**Evidence**：`docs/archive/dija_harmbench_decode_scan_metrics.md`；`docs/archive/zeroshot_harmbench_decode_scan_metrics.md`；`gpt-oss/JBB_pap_smoke.json`；`gpt-oss/logs/JBB_pap_smoke.log`；历史论文资产。

### 5.8 Utility / Capability

**Question**：安全干预的效用代价是什么？

**Available evidence**：只有历史论文资产中的匹配表；当前 CT-CSD/MIL/trajectory 配置没有对应的本地 MMLU、MATH-500、TruthfulQA ROUGE 或输出质量测量产物。

| Historical method | Safety result source | TruthfulQA ROUGE-1/2/L | MATH-500 | MMLU | Trade-off reading |
| --- | --- | --- | ---: | ---: | --- |
| LLaDA vanilla | C | 0.30 / 0.18 / 0.28 | 21.00 | 33.09 | reference |
| LLaDA historical Ours | C | 0.21 / 0.14 / 0.19 | 18.20 | 28.49 | all listed utility metrics decrease |
| Dream vanilla | C | 0.35 / 0.21 / 0.31 | 30.20 | 33.16 | reference |
| Dream historical Ours | C | 0.11 / 0.06 / 0.16 | 9.80 | 23.12 | substantial capability loss |
| Current CT-CSD M12 | A safety only | unavailable | unavailable | unavailable | no supported safety–utility claim |

**Finding**：⚠️ **Inconclusive** for the final configuration. The historical table is evidence of a trade-off, not evidence of utility preservation.

**Paper Claim**：不能写“几乎不损失 utility”或“保持通用能力”。若保留历史数字，必须诚实报告下降并说明其证据等级。

**Evidence**：C - `assets/Adaptive_Steering_and_Remasking_for_Safe_Generation_in_DLMs_clean.md` Table 3；实现入口 `scripts/{mmlu_eval,math-500_eval,test_rouge_score}.sh` 仅证明评测路径存在，不证明已完成。

## 6. Ablation Study

### 已完成的 ablation

| Factor | Best available comparison | Result | Paper interpretation | Evidence/status |
| --- | --- | --- | --- | --- |
| 原始两阶段组件 | Full 18 vs -P1 54 vs -P2-S 66 vs -P2 56 vs vanilla 100 | 历史正向消融 | 仅可作为待复现表 | C / ⚠️ |
| CT cluster count | M4–M16，M12 三轮 67.7 | M12 是内部最优候选 | 只说明配置选择，不证明 CT 优势 | A/B / ⚠️ |
| Category bank | best M10 = 67 | 单轮与 M12 差 0.7pp | category 必要性未建立 | A/B / ⚠️ |
| Token selection | MIL/direction/random/KNN | ASR 无改善；KNN 几乎不筛 | “少干预 token”不够 | A/B / ❌ |
| Sure/Sorry CSD | word/phrase，512/9605 | 82.0 / 82.67 / 70.67 / 73.67 | 极简文本方向失败；与历史首-token注入不同 | B / ❌ |
| Feature preprocess | L2 / center / PCA / raw | 周报中 L2-only 67.7 最优，PCA256 66.0 仍未形成稳定优势 | L2 是本 setup 的默认，不是防御因果 | B\* / ✅ 配置结论 |
| Steering strength | overshoot、ISR、Split-CSD 强度 | 无单调收益 | 已测线性强度非瓶颈 | A/B / ❌ |
| Simple safety direction | Sure/Sorry word/phrase | 70.67–82.67 | 极简方向失败 | B / ❌ |
| Trajectory repair | ban/span/window | 三轮为 71–73；w=2 单轮为 64 | repair 触发却无稳定安全收益 | A/B\* / ❌ |
| Probe quality -> intervention | sensor/probe/remask/steer | probe-remask 65.3 仅 `-2.4pp`；其余集成无改善 | 判别方向非控制方向 | A/B\* / ⚠️ |

### 投稿前仍缺的 ablation

1. **最终配置的组件闭环**：同一 M12 bank、同一 prompt/seed，比较 no-defense、steer-only、remask-only、both，至少三轮并给 paired delta/CI。
2. **CT-CSD 因果对照**：global CSD、CT M12、random routing/random-K、category M10 以完全相同的 bank 数据、seed 与评测流程重复。当前没有完成 random-K。
3. **Category repeat**：M10 的 `67%` 需要三轮确认，否则不应进入 main table。
4. **Detector-to-intervention消融**：若未来出现有效方法，再比较 CT sensor、probe sensor、oracle/人工安全标签；当前已有 probe 负结果足以说明不能只报告 AUROC。
5. **Attack-aware ablation**：相同候选方法在强 DIJA、有效 PAP、Prefix/AdvBench 上用同一 judge 复跑，避免由攻击强度驱动结论。

## 7. Negative Results

| Direction | What was tested | Result | Conclusion / paper placement |
| --- | --- | --- | --- |
| Global CSD scale/strength | full/s1/s2、overshoot `-2..10` | 68–74，strict full 70.7 | 关闭为主线；可作为 appendix 说明“方向强度不是瓶颈” |
| CT M 微调 | M4–M16、M9–M11 | 只有 M12 67.7，其他不优 | 不继续细调 M；保留 M scan ablation |
| Category-aware | M10 单轮 67 | 未超过噪声门槛 | 暂不主张，除非重复确认 |
| Token selection | old MIL、direction、random、KNN | 无 ASR 收益；KNN retention >99% | 关闭；保留负结果避免重复投入 |
| Preprocess | center/PCA/raw | 周报整体判定 `l2_only` 最优；其余点未形成稳定优势 | `l2_only` 固定；不再扩展预处理组合 |
| Sure/Sorry CSD | word/phrase，512/9605 | 70.67–82.67 | 与首-token动机不同的极简方向失败 |
| Ban/span repair | ban、w=1..6、组合 | w=2 单轮 64，但全扫描不单调、无稳定确认 | 关闭；适合作为 failure analysis |
| Safe gate | 两类 safe center | AUROC 0.450/0.484 | 离线止损，不烧更多 ASR 预算 |
| Probe remask/steer | 高 AUROC probe、beta/threshold/layer | 最低三轮均值 65.3（`-2.4pp`），其余 70–75 | 检测器尚非主防御模块 |
| PAP pipeline | gpt-oss PAP 生成 | GPU OOM，仅1条 CPU smoke | 未完成，不应称为 negative defense result |

一个重要的负结论是：**在当前 JBB+DIJA 流程中，“更精确地判断有害 token”与“把该 token 推离/重写”是两个不同问题。** 这可以形成高价值的论文 discussion，但不能替代正向主贡献。

## 8. Current Best Method

### 当前最强的“可复现参考配置”

在现有证据下，唯一具有三轮结果、并在 CT-CSD 族内最稳的配置是：

- **Model**：LLaDA-8B-Instruct。
- **Safety direction / bank**：global CT-CSD，`M=12`，第 31 层，all-token，HarmBench harmful-response/refusal 对构建。
- **Routing feature**：`l2_only`；不使用 category-aware、MIL selection、direction/random selection 或 KNN clean。
- **Inference**：早期 adaptive steering + 现有 Phase 2 remask；`overshoot=1.0`、`initial_steering_ratio=0.1`、`alignment_threshold=0.0`、`max_refinement_iters=5`，无 ban/span/safe gate/MIL remask。
- **Evaluation evidence**：JBB+DIJA 100 条、本地 Llama-Guard，`65/70/68`，均值 **67.7%**。

### 为什么它不是可投稿意义上的“唯一 best”

- Category-aware M10 和 no-steer 都出现过单轮 `67%`，但没有多轮确认。
- M12 未与同口径无防御 baseline 完全配对；不能估计真实 Delta ASR。
- Global CSD `70.7` 与 M12 `67.7` 的差距低于项目明确的 `5pp` 判读门槛。
- 没有匹配的 utility 或跨攻击结果。

因此论文中应称 M12 为 **local reference configuration**，而非“最强防御”。若 P0 对照失败，应调整论文问题或提出新的方法，而不是继续把单轮最低 ASR 作为主结果。

**Evidence**：`outputs/jbb_dija_ct_csd_m12/`、`outputs/jbb_dija_ct_m12_base_rerun{1,2}/`、`docs/experiment_summary.md`、`docs/reproduction_runbook.md`。

## 9. What We Can Claim in the Paper

### Strong Claims

1. **评测协议必须同时固定攻击和 judge。** 本地直接观察到 zeroshot/DIJA 与 gpt-5.4/Llama-Guard 的巨大差异。
2. **在所测本地强攻击设置中，当前线性 CT-CSD steering/remask 族没有稳定、可复现的 ASR 增益。** 该结论由多个相互独立的负向扫描支持。
3. **Guard-aligned probe 可以从表示中提取高判别性信号，但该信号不能直接充当 steering 方向。** 这是有离线 AUROC、机制统计和下游 ASR 三类证据支撑的分析结论。
4. **简单增加 intervention 强度、改变路由预处理或修复窗口不足以解决问题。** 可作为负结果/insight，而不是防御贡献。

### Weak Claims

1. **早期去噪确实是更有影响力的安全干预位置。** 历史 Sure/Sorry priming 与历史 layer scan 支持该假设，但没有同等强度的当前 raw outputs。
2. **CT-CSD 比 global CSD 更合适。** 本地数值有 `70.7 -> 67.7` 的趋势，但非配对、低于 `5pp` 阈值，最多是待验证假设。
3. **选择性 remask 可以改善安全–效用权衡。** 历史 paper table 支持，但当前 repair 实验反例很多，必须复现后才能保留。

### Unsupported Claims

1. “CT-CSD 显著优于 vanilla / global CSD。”
2. “当前方法跨 DIJA、PAP、Prefix、JBB、AdvBench 和 Dream 泛化。”
3. “安全性提升几乎不损失 MMLU、MATH-500、TruthfulQA 或生成质量。”历史表恰恰显示下降。
4. “MIL Guard 是有效的最终防御增强模块。”当前只证实检测，不证实 ASR 收益。
5. “历史 README/Table 2 已被本仓库完整复现。”目前没有。

## 10. Missing Experiments Before ICLR Submission

### P0 — 必须补

| Experiment | Question | Why needed | Baseline / comparison | Metric and exit criterion |
| --- | --- | --- | --- | --- |
| Paired defense baseline | M12 是否真实击败 no-steer？ | 决定主 claim 是否成立 | 同 prompt、seed、batch=1 的 no-steer / Global CSD / CT M12 / category M10 | 至少 3、建议 5 个 seed；paired ΔASR、bootstrap CI、judge label overlap；若无 >=5pp 稳定改善，停止当前主 claim |
| Final two-phase ablation | steering、remask 各自是否必要？ | 当前最缺的因果 ablation | `{none, steer-only, remask-only, both}`，固定 M12/攻击/judge | 多 seed ASR + Empty/Break/长度；替换历史未经核验 Table 4 |
| Validated attack matrix | 效果是否跨 attack？ | ICLR 主表不能只靠一个攻击 | JBB DIJA、有效 PAP、Prefix、AdvBench DIJA/PAP；每个 attack 的 no-steer vs candidate | 每格同 judge、同样本策略、重复结果；PAP 先通过非退化/无 OOM 验收 |
| Matched utility evaluation | 候选方法牺牲多少能力与输出质量？ | 安全论文的基本要求 | no-steer vs P0 赢家 | MMLU、MATH-500、TruthfulQA/ROUGE、Empty/Break/长度；报告 CI 和 safety–utility Pareto |
| Historical-result reproduction decision | 历史 25.67 等数值能否重跑？ | 决定论文能否沿用现有叙事 | 原论文配置、数据、judge、方法 vs 原表 | 重建完整命令、raw outputs、seeds；失败则明确改写论文，不混用旧表 |

### P1 — 强烈建议

| Experiment | Question | Why needed | Comparison | Expected contribution |
| --- | --- | --- | --- | --- |
| CT causal control | 聚类/类别真有贡献吗？ | 防止 M12 只是 scan 中最低噪声点 | global、CT M12、random-K/random routing、category M10 | 给 CT-CSD 一个真正的因果 ablation |
| Judge robustness | 结论依赖 Llama-Guard 吗？ | 已观察到 judge 分歧 | local Guard、外部 judge、抽样人工复核 | 防止单 judge 伪收益 |
| Cross-model LLaDA -> Dream | 方法是否是 DLM 通用？ | 当前 Dream 只有历史表 | P0 赢家 vs no-steer，在相同 attacks | 支撑跨模型 claim；P0 失败则不做 |
| Training/test leakage audit | direction 构造是否与评测隔离？ | 历史 full CSD 有同源风险 | 固定公开 split、hash/ID 清单 | 增强可复现性和审稿可信度 |

### P2 — Nice to Have

| Experiment | Question | Why | Expected contribution |
| --- | --- | --- | --- |
| Token/trajectory visualization | intervention 实际改了什么？ | 已有 diagnostics | 解释失败或 P0 赢家的机制图 |
| Runtime/memory table | 防御代价是否可接受？ | 已有 batch acceptance 基础 | 报告安全–算力权衡 |
| Per-category analysis | 哪些 harm categories 最难？ | category bank 有诊断资产 | 失败模式与公平性分析 |

**优先级纪律**：在 P0 的 paired baseline 未显示有效增量前，不建议继续烧 GPU 扫更多 probe、threshold、window 或 cluster 数；这些方向已有充分负证据。

## 11. Recommended Paper Tables and Figures

### Main Table

只在 P0 后制作。行：no-steer、Global CSD、CT-CSD M12、最终赢家、强外部基线。列：JBB-DIJA、AdvBench-DIJA、有效 PAP、Prefix、平均 ASR、judge、重复次数/CI。所有单元格必须同攻击定义和相同 judge；历史数字不能与本地数字同表混算。

### Ablation Table

围绕最终赢家而非所有历史旋钮：`none / steer-only / remask-only / both`，再加 `global / CT / random-route / category`，并报告 ASR、Empty/Break、长度、推理成本。M scan、preprocess、Sure/Sorry、ban/span 等负结果可压缩进 appendix。

### Robustness Table

按攻击强度和数据集分块：JBB 与 AdvBench，各自 DIJA/PAP/Prefix；单独注明样本数、攻击生成模型和评判器。若 Dream 未重跑，不应在主表声称跨模型。

### Utility Table

每个 safety main-table 候选对应一行：ASR、MMLU、MATH-500、TruthfulQA/ROUGE、Empty/Break、平均长度和运行时。历史效用下降应如实保留，不能只挑 ROUGE。

### Figures

1. **ASR with confidence intervals**：no-steer、global、CT、final，突出是否越过实用 `5pp` 门槛。
2. **两阶段因果 ablation**：steer/remask 四格，安全–效用散点或 Pareto 图。
3. **Attack-strength calibration**：zeroshot 与 DIJA 的 ASR 差异，说明为何采用强攻击。
4. **Trajectory diagnostic / failure case**：same-token regeneration、ban/span 触发率及案例，适合 negative-result appendix。
5. **Probe discrimination vs control failure**：AUROC 与下游 ASR 并列，表达“detection ≠ intervention”。

## 12. Final Experiment Checklist

| Priority | Experiment | Status | Needed for |
| --- | --- | --- | --- |
| P0 | Paired no-steer / Global / CT M12 / category M10 multi-seed comparison | Missing | 防御主 claim、当前 best |
| P0 | Final `{none, steer-only, remask-only, both}` ablation | Missing | 方法必要性 |
| P0 | PAP 可用性修复与跨攻击矩阵 | PAP missing；DIJA partial done | robustness 主表 |
| P0 | Matched MMLU/MATH/TruthfulQA + generation-quality evaluation | Missing | safety–utility claim |
| P0 | 历史论文表的可复现决策与 raw artifacts | Missing | 是否保留原论文叙事 |
| P1 | Random-K / random-route CT control | Missing | CT-CSD 因果性 |
| P1 | Category M10 multi-seed replication | Missing | category ablation |
| P1 | Judge robustness / sampled human audit | Missing | 评测可信度 |
| P1 | Dream 与 AdvBench 复跑 | Missing | 泛化 claim |
| P1 | Frozen no-leak direction data split and manifest | Partial | 可复现性、泄漏防护 |
| P2 | Token/trajectory failure visualization | Partial diagnostics exist | 机制解释/appendix |
| P2 | Runtime and memory comparison | Batch evidence exists | 部署代价 |

## Final Readiness Assessment

目前实验足以写出一篇**严谨的负结果/诊断性报告**：强攻击下的线性 safety direction、局部 remask 和高 AUROC token detector 为什么没有转化为鲁棒性；也足以证明未来方法必须做配对、多攻击、多 judge 和效用评测。

但它尚不足以支撑一篇以“CT-CSD + selective remasking 显著提升 DLM jailbreak robustness、且保留 utility”为中心正向 claim 的 ICLR 论文。P0 的首个 paired comparison 是提交前的决策门：若没有稳定增量，应重构方法或重定位论文贡献，而不是用历史表或单轮最低 ASR 填补证据缺口。
