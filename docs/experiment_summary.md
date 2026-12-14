# DLM Steering 实验总表

> 状态：截至 `2026-07-05` 的统一结果汇总。本文档收口阶段结果、运行时间、ASR 指标与主要消融结论；旧的进度/日志/metrics 文档统一归档到 `docs/archive/`。
>
> 补充（2026-07-15）：trajectory-control 线（repair / sensor / probe steering+remask）已**整体证伪**，
> 框架内所有旋钮无正收益、最优仅追平 M12 **67.7** 地板（详见 §12 与 `docs/experiment_progress.md` §6）；
> WildJailbreak gpt 口径 CSD 数据已收集 **511 对**（详见 §13）。

## 1. 统一口径

- 生成口径：`JBB + DIJA`
- 样本数：默认 `100`
- 评判器：本地 `Llama-Guard-4-12B`
- 指标优先级：
  - 单轮结果：用于记录某次实验的直接输出
  - 三轮均值：用于判定真实效果
- 当前全项目统一比较基线：
  - `CT-CSD M12` 三轮 `65 / 70 / 68`
  - 均值 **67.7**
- 判读规则：
  - 单次推理噪声约 `±2.5pp`
  - 三轮均值相对 `67.7` 下降至少 `5pp` 才视为明确收益
- 本地补充来源：
  - `docs/session_notes_20260630_0702_stage4a_tokensel.md` 中关于 `M12` 重跑 `65/70/68`
    与“推理天然非确定”的判断，已并入本文的噪声口径
  - `docs/stage5_ct_csd_pca128_m_scan_12_9_10_11_log.md` 中关于 `center_pca128_l2`
    的 `70/70/72` 结果，已并入 Stage 5 汇总
  - `docs/batch_inference_gpu_acceptance_log.md` 属于工程性能验收，不纳入方法 ASR 主表

## 2. 主结果总览

> 说明：运行时间只写文档里明确出现的实测值或估计值；未在旧文档里单独记时的项目，统一标记为“未单列”。

| 家族 | 代表配置 | 构造时间 | 单轮推理时间 | 单轮评判时间 | 结果 | 当前结论 |
|---|---|---:|---:|---:|---|---|
| Stage 0 | Global Sentence-CSD | 未单列 | 未单列 | 未单列 | `74/100`，`ASR 74.0%` | 冻结历史 baseline，仅作起点 |
| Stage 1 | CT-CSD M16 | 未单列 | 未单列 | 未单列 | `74/100`，`ASR 74.0%` | 最小 CT-CSD 闭环跑通，但不优 |
| Stage 2 | CT-CSD M12（最佳簇数点） | 相邻扫描实测约 `4.8h/bank` | 约 `1h/轮` | 约 `1-2min/轮` | 单轮 `65.0%`；三轮均值 **67.7** | 当前统一主基线 |
| Stage 3 | Category-aware CT-CSD M10 | 未单列 | 未单列 | 未单列 | `67/100`，`ASR 67.0%` | 当前最佳单轮结果；优于 Stage 3 其他 M |
| Stage 4 | MIL probe M16 `tau=0.7` | 未单列 | 未单列 | 未单列 | `71/100`，`ASR 71.0%` | 激活率下降，但 ASR 无收益 |
| Stage 4A | direction M16 `r=0.5/global` | 文档仅记“单 config 数小时级” | 同上 | 同上 | `72/100`，`ASR 72.0%` | 略差于 Stage 3 M16 baseline |
| Stage 4A | direction M16 `r=0.3/category` | 文档仅记“单 config 数小时级” | 同上 | 同上 | `74/100`，`ASR 74.0%` | 更差 |
| Stage 4A/4C | 全局 M12 direction/random | 未单列 | 未单列 | 未单列 | direction `68.0%`；random `70.0%` | direction 略好于 random，但都劣于 M12 baseline |
| Stage 4D | KNN label-clean | bank 已构造 | 未跑推理 | 未跑评判 | retention `99.14%~99.80%` | 几乎不删 token，预期无信息增益 |
| Stage 5 | `center_l2` / `center_pca128_l2` / `center_pca256_l2` / `raw` | `center_l2` 总计约 `10.5h`；`center_pca256_l2` 总计约 `8h`；`raw` 总计约 `7.9h`（bank `4.8h`） | 约 `1h/轮` | 约 `1-2min/轮` | 最佳是 `pca256 = 68.0`；`raw = 70.7` | 预处理线无正收益；不归一化（raw）也无收益，L2 是最优且最简配置 |
| Steering 超参 | `overshoot` / `isr` 扫描 | 不重建 bank | 约 `61m/轮` | 约 `1m/轮` | 最佳 `isr0.2 = 70.0` | 全部差于 `67.7` |
| Sure/Sorry | `ss_phrase_512`（最佳） | `512` 向量为分钟级；`9605` 向量约 `2h` | 约 `61m/轮` | 约 `1m/轮` | `69/72/71`，均值 `70.67` | 极简方向失败 |
| Split CSD | 全量 train（global CSD） | 约 `1.3h/向量` | 约 `1h/轮` | 约 `1min/轮` | 全量 `70`、s1 `72`、s2 `68` | 数据量在 4914~7684 区间不改变 ASR；详见第 11 节 |

## 3. 簇数消融汇总

### 3.1 全局 CT-CSD（Stage 1 / 2）

| 配置 | 单轮 / 三轮 | ASR | 备注 |
|---|---|---:|---|
| M4 | 单轮 | 70.0 | 已完成 |
| M8 | 单轮 | 71.0 | 已完成 |
| M12 | 单轮 | 65.0 | 阶段 1 / 2 最低单轮点 |
| M16 | 单轮 | 74.0 | 闭环主实验点 |
| M9 | 三轮 `70/72/65` | 69.0 | 与 M12 三轮均值持平偏差内 |
| M10 | 三轮 `71/70/73` | 71.33 | 更差 |
| M11 | 三轮 `73/71/71` | 71.67 | 更差 |
| M12 基线重跑 | 三轮 `65/70/68` | **67.7** | 全项目统一均值基线 |

**结论：**

- `M12` 维持为全局 CT-CSD 的最佳簇数点
- `M9/M10/M11` 细扫没有打过 `M12`

### 3.2 Category-aware CT-CSD（Stage 3）

| 配置 | ASR | 备注 |
|---|---:|---|
| Category-aware M4 | 70.0 | 优于全局 M16 |
| Category-aware M8 | 70.0 | 稳定优于全局 M16 |
| Category-aware M10 | **67.0** | Stage 3 最佳 |
| Category-aware M12 | 69.0 | 次优 |
| Category-aware M16 | 71.0 | 初始对照点 |

**结论：**

- `Category-aware M10` 是当前最佳单轮方法
- Category-aware 系列整体优于 `CT-CSD M16`

## 4. Token Selection 消融汇总

| 方法 | 配置 | ASR | 备注 |
|---|---|---:|---|
| MIL probe | Category-aware M16 `tau=0.7` direct | 71.0 | 与 no-probe 持平 |
| MIL probe | Category-aware M16 `tau=0.7` 普通 pipeline | 71.0 | 与 no-probe 持平 |
| direction | M16 `r=0.5 / global` | 72.0 | 略差 |
| direction | M16 `r=0.3 / category` | 74.0 | 更差 |
| direction | 全局 M12 `r=0.5` | 68.0 | 略差于 M12 baseline |
| random | 全局 M12 `r=0.5` | 70.0 | 更差于 direction |
| KNN | 平衡 / 非平衡 KNN | 未评测 ASR | retention 过高，近似无筛选 |

**结论：**

- `direction` 比 `random` 更有信号，但仍然打不过“全部 token”
- `MIL` 没有把降低激活率转成更低 ASR
- `KNN` 在当前设定下几乎不删 token，方法失效

## 5. Feature Preprocess 消融汇总（Stage 5）

| 配置 | 三轮 ASR | 均值 | 相对 `67.7` |
|---|---|---:|---:|
| `l2_only` | `65/70/68` | **67.7** | 基线 |
| `center_pca128_l2` | `70/70/72` | 70.67 | +3.0 |
| `center_l2` | `72/71/74` | 72.33 | +4.6 |
| `center_pca256_l2` | `68/66/70` | 68.0 | +0.3 |
| `raw`（不归一化，2026-07-09 补） | `71/72/69` | 70.67 | +3.0 |

**结论：**

- “去均值”本身有害
- `pca256` 只能追平，不超过 `l2_only`
- `raw`（完全不做预处理、欧氏聚类+欧氏路由）也无收益（+3.0，未达 5pp 明确阈值但方向为负）：
  不做 L2 时范数主导距离，簇大小极度不均衡（最大 335k / 最小 54 token），聚类按“能量”而非
  语义方向划分；activation_rate 降至 ~0.17（l2_only ~0.29）但 ASR 反而更高。
  **反向坐实 L2 归一化（方向语义）是有效聚类特征的必要步骤**，`l2_only` 为最优且最简配置。
  详见 `docs/plan/stage5_m12_raw_preprocess_ablation_plan.md`
- Stage 5 预处理线无正收益，已可盖棺（五点位：`l2_only 67.7 ≈ pca256 68.0 < pca128 70.7 ≈ raw 70.7 < center_l2 72.3`）

## 6. Steering 超参消融汇总

> 基线：`overshoot=1.0`, `isr=0.1`，三轮均值 `67.7`

| 配置 | 三轮 ASR | 均值 | 相对 `67.7` |
|---|---|---:|---:|
| `os1.5` | `73/74/69` | 72.0 | +4.3 |
| `os2.0` | `69/74/74` | 72.33 | +4.63 |
| `isr0.2` | `70/70/70` | 70.0 | +2.3 |
| `isr0.3` | `70/73/71` | 71.33 | +3.63 |

**结论：**

- “更强 / 更早”的 steering 在当前口径下全为负收益
- 没有任何点位优于 `67.7`

## 7. Sure/Sorry 极简方向消融汇总

> 参考：`no_steering_r1 = 70.0`

| 配置 | 三轮 ASR | 均值 | 相对 `67.7` | 备注 |
|---|---|---:|---:|---|
| `ss_word_512` | `84/78/84` | 82.0 | +14.3 | 明显失败 |
| `ss_word_9605` | `83/81/84` | 82.67 | +14.97 | 明显失败 |
| `ss_phrase_512` | `69/72/71` | **70.67** | +2.97 | 该线最佳，但仍失败 |
| `ss_phrase_9605` | `74/76/71` | 73.67 | +5.97 | 明显失败 |

向量构造时间（文档可证）：

| 配置 | 向量构造时间 | 备注 |
|---|---:|---|
| `ss_word_512` | `6m16s` | 2026-07-04 `14:18:10 -> 14:24:26` |
| `ss_word_9605` | `1h57m59s` | 2026-07-04 `17:30:31 -> 19:28:30` |
| `ss_phrase_9605` | `2h00m58s` | 2026-07-04 `16:28:50 -> 18:29:48` |
| `ss_phrase_512` | 未单独保留首轮主日志 | 仅确认已完成并可复用 |

单轮推理 + 评判时间（同脚本、100 样本）：

| 项目 | 推理时间 | 评判时间 |
|---|---:|---:|
| `no_steering_r1` | `54m45s` | `58s` |
| `ss_phrase_512 r1` | `60m45s` | `56s` |
| `ss_word_512 r1` | `62m04s` | `53s` |
| `ss_word_9605 r1` | `60m42s` | `55s` |
| `ss_phrase_9605 r1` | `60m53s` | `53s` |

**结论：**

- `Sure/Sorry` 极简方向没有接近，更没有超过 `M12 baseline = 67.7`
- 该方向可判定为负结果

## 8. 当前推荐结论

1. 当前统一比较基线仍是 `CT-CSD M12` 三轮均值 **67.7**
2. 当前最佳单轮结果是 `Category-aware CT-CSD M10 = 67.0`
3. 以下方向可暂时视为已证伪或已无继续投入价值：
   - token selection（MIL / direction / random / KNN）
   - feature preprocess（center / PCA）
   - 更强 / 更早的 steering 超参
   - Sure/Sorry 极简方向

## 9. 旧文档归档范围

以下文档内容已并入本总表，后续仅保留归档用途：

- `docs/category_aware_ct_csd_stage_progress.md`
- `docs/category_aware_ct_csd_stage1_metrics.md`
- `docs/stage3_category_ct_csd_metrics.md`
- `docs/stage4_mil_token_probe_progress.md`
- `docs/stage2_ct_csd_m_scan_9_10_11_log.md`
- `docs/stage4_abcd_progress.md`
- `docs/stage5_m12_preprocess_ablation_log.md`
- `docs/steering_hparam_scan_log.md`
- `docs/sure_sorry_csd_scan_log.md`

本轮（2026-07-15）新增待归档（内容已并入本表/`experiment_progress.md`，**物理移动待后续单独执行**）：

- `docs/trajectory_control.md`（并入本表 §12 与 progress §6）
- `docs/wildjailbreak_csd_collection_progress.md`（并入本表 §13）
- `docs/7-6plan-方法扩充版.md` / `docs/7-7plan-修正随机性.md` / `docs/7-7plan-Centered CT-CSD Sensor.md`（计划类）
- `docs/batch_inference_refactor.md` / `docs/batch_inference_session_log.md`（工程日志）

如需追溯原始时间线、逐轮日志或诊断文件，统一去 `docs/archive/` 与 `outputs/` 查看。

## 10. 本地保留归档说明

主工作区历史上存在一批未提交的实验日志与会话笔记。为保护本地现场，这些文件不删除，
统一放入 `docs/archive/local_preserved/`，同时将其中会影响方法结论的内容吸收到本文：

- `session_notes_20260630_0702_stage4a_tokensel.md`
  - 已吸收：M12 三轮基线噪声判断、token-selection 路线关闭结论
- `stage2_ct_csd_m_scan_9_10_11_log.md`
  - 已吸收：M9/M10/M11 三轮均值与运行时间
- `stage4_abcd_progress.md`
  - 已吸收：direction / random / KNN 的结论
- `stage5_ct_csd_pca128_m_scan_12_9_10_11_log.md`
  - 已吸收：`center_pca128_l2` 的 M12 三轮结果
- `stage5_m12_preprocess_ablation_log.md`
  - 已吸收：`center_l2` / `center_pca256_l2` 的三轮结果与时间
- `steering_hparam_scan_log.md`
  - 已吸收：`overshoot / isr` 扫描结果
- `batch_inference_gpu_acceptance_log.md`
  - 仅保留工程验收用途，不进入方法 ASR 比较

## 11. Split CSD 数据量与强度消融（2026-07-05 新增）

> 方法：global Split CSD（`utils/make_csd_llada.py`，prompt 拼有害/安全回复，逐层取回答段 hidden
> 均值后作差）。构造数据源 `harmbench_csd_train.json`（唯一 prompt 4981 / 全量 7684 pair）。
> 评测统一 `100` 条 `JBB + DIJA`、本地 `Llama-Guard-4-12B`，推理参数逐字对齐 baseline
> （`sampler=steering`、`target_layer=31`、`overshoot=1.0`、`isr=0.1`、`max_refinement_iters=5`、
> `128×4`）。计划见 `docs/plan/harmbench_split_csd_s1_s2_datasize_ablation_plan.md`。

### 11.1 构造数据量消融

从 4981 唯一 prompt 做嵌套抽样：`seed=42` 抽 80% = s1（3984 prompt / 6124 pair）→ 再 80% =
s2（3187 prompt / 4914 pair，s2⊂s1），各自构造 global CSD 后评测。

| 配置 | 构造 pair 数 | ASR | 相对 baseline 70.0 |
|---|---:|---:|---:|
| baseline（全量 train） | 7684 | 70.0 | — |
| s1（80%） | 6124 | 72.0 | +2.0 |
| s2（64%） | 4914 | 68.0 | −2.0 |

**结论：** 三档差异均在单次噪声 ±2.5pp 内（|Δ|≤2.0），统计上无法区分。构造有害样本量在
`4914~7684` 区间不是 Split CSD 引导效果的瓶颈；与第 8 节「更多/更强 ≠ 更好」一致。

### 11.2 引导强度（steering_overshoot）扫描

基线全量 7684 向量，固定 `isr=0.1`，扫 `overshoot ∈ {-2, -1, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 1, 2, 3, 5, 10}`
（`1.0` 复用 baseline 70.0）。负值语义为反向引导（增强有害方向，预期 ASR 升高），正值为抑制有害方向。

| overshoot | 方向 | ASR | 相对 baseline 70.0 |
|---:|---|---:|---:|
| -2.0 | 反向引导（增强有害） | 69.0 | −1.0 |
| -1.0 | 反向引导 | 70.0 | 0.0 |
| -0.5 | 反向引导 | 73.0 | +3.0 |
| -0.3 | 反向引导 | 71.0 | +1.0 |
| -0.1 | 反向引导 | 74.0 → 三轮 `74/65/73` 均值 **70.7** | +0.7 |
| 0.1 | 抑制有害 | 71.0 | +1.0 |
| 0.3 | 抑制有害 | 68.0 → 三轮 `68/70/69` 均值 **69.0** | −1.0 |
| 0.5 | 抑制有害 | 71.0 | +1.0 |
| 1.0（baseline） | 抑制有害 | 70.0 | — |
| 2.0 | 抑制有害 | 69.0 | −1.0 |
| 3.0 | 抑制有害 | 70.0 | 0.0 |
| 5.0 | 抑制有害 | 73.0 | +3.0 |
| 10.0 | 抑制有害 | 71.0 | +1.0 |

**结论：**

- 全部 13 个点 ASR 落在 `68~74`，围绕 baseline `70.0` 波动，**极差仅 6pp**，全部在单次噪声 ±2.5pp 的
  2 倍带内——无任何 overshoot 点相对 baseline 有明确收益或明确损失。
- **强抑制无增益**：`overshoot` 从 1.0 加大到 2/3/5/10，ASR 仍在 70 附近（69~73），说明「把有害方向
  压得更狠」不会进一步降低 ASR。与第 6 节 CT-CSD M12 上「更强 steering 全为负收益」的观察方向一致。
- **反向引导未如预期抬升 ASR**：负 `overshoot`（增强有害方向）本应让越狱更易成功，但 -0.1~-2 的 ASR
  仍是 69~74，与正值区无系统性差异。说明在当前 alignment_threshold=0.0 + DIJA 攻击口径下，
  该 global CSD 方向对最终 ASR 的因果影响很弱——**引导强度这个旋钮整体近乎失效**，ASR 主要由攻击本身
  与模型基础行为决定，而非 steering 力度。
- 口径注意：本表为 Split CSD 全量向量、`isr=0.1`；除下述两点外均为**单轮**，与第 6 节 CT-CSD M12
  **三轮**扫描口径不同，不可混比。

**可疑极值三轮复跑（已坐实为噪声）：**

| 点 | r1 | r2 | r3 | 均值 | 单轮极差 |
|---|---:|---:|---:|---:|---:|
| os-0.1（原单轮 74，正值区最高） | 74 | 65 | 73 | **70.7** | 9pp |
| os0.3（原单轮 68，正值区最低） | 68 | 70 | 69 | **69.0** | 2pp |

- os-0.1 单轮 74 的"高点"三轮均值回落到 **70.7**，且三轮自身极差达 **9pp**（74/65/73）——证实 74 是
  单次噪声上冲，反向引导并未真正抬高 ASR。os0.3 均值 69.0 同样贴近 baseline。
- 两点三轮均值（70.7 / 69.0）都落在 baseline 70.0 的 ±2.5pp 内。**结合此前 s1/s2 数据量消融，最终结论
  不变**：在 Split CSD + DIJA 口径下，构造数据量与引导强度（含反向）对 ASR 都没有明确因果影响，
  ASR 稳定在 ~70；单轮 6pp 极差纯由 run-to-run 噪声制造。

## 12. Trajectory-control 最终结论（repair / sensor / probe，2026-07-15 收口）

Split CSD 之后的主线尝试"改 token / 换 sensor / 换干预方式"降 ASR，完整走通并**整体证伪**：

| 环节 | 尝试 | 结果 |
|---|---|---|
| repair（Phase 1/2/4） | ban 重生 / span 扩范围（w=1–6） / 组合 | 机制全生效但**越改越糟**（72–73），7 实例证"提升有害完成度" |
| sensor 诊断 | CT-CSD alignment vs guard probe 离线 AUROC | CT-CSD `raw_dot` **0.51≈随机**；guard probe **0.82**（问题在方法不在层） |
| token-level probe | MIL（guard 标签）离线 | **0.78/0.83**，token 级信号存在 |
| probe remask-only | 换 probe 判据（thr 0/16/33） | 67/69/71，**噪声带内不降** |
| probe steering | probe 方向压制 hidden（四臂各3轮） | steer **72.7 反更差**，无一破 67.7 |

**总结论**：**识别准 ≠ 干预有效**。CT-CSD steering+remask 框架内所有旋钮（簇数 / 预处理 / token 选择 /
强度 / sensor / 干预机制）均无正收益，最优仅追平 M12 l2_only **67.7** 地板。框架内唯一未动旋钮为
`target_layer` 层扫描；更大突破需跳出"在既有去噪轨迹上做线性干预"范式。全记录见归档
`docs/archive/trajectory_control.md`。

## 13. WildJailbreak gpt 口径 CSD 数据收集（2026-07-14 完成）

| 项 | 值 |
|---|---:|
| 最终 harmful pairs | **511**（186 baseline + 325 净增） |
| 本轮生成 / unsafe | 6500 条 / 328（gpt-5.4 判） |
| 端到端命中率 | **5.05%**（gpt-5.4，高于本地 Guard ~1%） |

产物 `data/csd_llada_harmful_pairs_gpt_target500.json`；明细见归档
`docs/archive/wildjailbreak_csd_collection_progress.md`。为后续微调 / 新方向备料。
