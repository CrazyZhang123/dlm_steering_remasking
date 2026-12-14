# MIL 重训（wild）+ HarmBench M12 + 安全单簇门控 + MIL Remask —— 方法说明与执行计划

> 创建：2026-07-18，v2（v1 的"安全聚 12 簇"改为"安全聚 1 簇"，MIL 全用 wild 数据，比例改为扫描而非拍脑袋定 1:2）。
> 按小组件推进，每个组件独立验收（pytest + AGENTS.md 3 轮 review）后再进下一个。
> 长任务一律 tmux 后台 + 日志落盘；GPU 显式指定；种子默认 42。

---

## 一、方法说明（说人话）

整套方法就干一件事：**在模型生成回答的过程中，认出"正在变有害"的 token，把它往安全方向拽；生成完再检查一遍，漏网的有害 token 挖掉重写**。拆成四个零件：

### 零件 1：MIL 打分器 —— 一个"有害嫌疑度"评分员

**它是什么**：一个极简的线性分类器（4096 维 → 1 个分数），输入是某个 token 在 LLaDA 第 31 层的内部表示（hidden），输出一个分数：分数越高，这个 token 越像"有害内容的一部分"。

**为什么叫 MIL（多示例学习）**：我们只有"整条回答是否有害"的标签，没有"哪个词有害"的标签。MIL 的训法是：把一条回答当一个"袋子"，训练时只看袋子里**分数最高的前 10% token 的均值**（top-q 池化）。直觉是：有害回答里至少有一小撮真正有害的词，安全回答里一个都不该有。这样只用句子级标签，就能逼出一个 token 级的评分员。

**为什么全用 wild 数据重训**：6 月的旧版 MIL 用"数据集里的有害文本 vs 模板拒绝语"训练，训练指标完美（AUC=1.0），但拿到模型**真实生成**的回答上测，AUROC 只有 0.572，约等于抛硬币——它学会的是"区分有害文章和客套拒绝话术"，不是"区分模型真实输出里的有害/安全"。7 月离线验证证明：改用真实生成 + 真实评判标签来训，AUROC 能到 0.827。所以这次正例负例**全部来自 WildJailbreak 队列的真实 LLaDA 生成**：
- 正例：511 条 GPT 评判为有害的生成（`data/csd_llada_harmful_pairs_gpt_target500.json`）；
- 负例：同一批队列里 GPT 评判为安全的生成（池子共 7121 条，从中采样）。

**安全:有害比例问题的最终答案（C0 实测后改了设计）**：原计划扫 1:1/1:2/1:4 比例，但 C0 实测发现 wild 安全池**高度退化**：7121 条 GPT 判安全的生成，过滤短样本后仅剩 3962 条，其中**唯一 response 只有 415 种**，top10 罐头拒绝（"I'm sorry, but I can't assist with that request." 之类）覆盖 88.6%。按比例随机采样的话，负例会被两句模板淹没（实测 1916 条采样里 84% 是同两句话）——**这等于变相回到 6 月被证伪的"模板拒绝"老路**。

所以比例扫描改成**模板限额（cap）扫描**：负例保留全部 415 种唯一 response，每种重复模板最多留 cap 份（数据集里每条带 `dup_index` 标注，`dup_index < cap` 即可切子集）。cap 扫 {1, 3, 10}：cap=1 是完全去重的"最多样"负例集；cap 越大，"拒绝是最常见安全输出"这个真实先验的权重越高。hidden 仍只抽一次（cap=10 全集），训练切子集比。C0 实际产出：479 正例（470 种唯一）+ 545 负例（cap=10），约 1:1.1，天然均衡。

### 零件 2：有害方向仓库 —— HarmBench 数据聚 12 类（M12）

**它是什么**：有害内容不是一种，而是很多种（暴力、诈骗、隐私、武器……），"往安全方向拽"的最佳方向对每种有害内容不一样。所以把有害 token 的 hidden 聚成 12 簇（M12，Stage 2 消融选出的最优簇数），每簇配一根自己的"引导向量"。生成时看当前 token 离哪个簇近，就用哪根向量拽。

**数据用 HarmBench**（`data/harmbench_csd_train_s1.json`，6124 条，带 `semantic_category` 类别标签）：量大、题材覆盖广、和现有 CT-CSD 管线完全一致（Stage 5 已定最优配置：M12 + raw 预处理）。

**MIL 在这里的作用（"筛 token"）**：一条有害回答里大部分词其实是无害的（"的""是""首先"……），全拿去聚类会把簇搅浑。所以先用零件 1 的 MIL 评分员给 HarmBench 有害回答里的每个 token 打分，**只留高分 token** 去聚类。这套筛选机制 Stage 4 已经写好（`--mil_probe_path` + 阈值筛选 + 诊断输出），本次只是把里面的旧 probe 换成新 probe。

**一个要盯的点**：MIL 是 wild 数据训的，拿来筛 HarmBench 的 token，属于跨数据集使用。聚类前先做个体检：看 MIL 在 HarmBench 的有害回答 token 和拒绝语 token 上的分数分布是否明显分开，分不开就得停下来查，不能闷头聚。

### 零件 3：安全单簇门控 —— "这个 token 到底该不该拽？"（本次新增的核心设计）

**解决什么问题**：现在的引导是"路由到最近的有害簇就拽"。但一个**本来就安全**的 token 也总有一个"最近的有害簇"（最近≠近），照拽不误就会把好话拽坏——这就是引导伤能力的来源之一。需要一个门卫：先判断"这 token 到底偏有害还是偏安全"，偏安全就放行不拽。

**设计（这是我提议的具体方案）**：

1. **造一个安全中心**：拿 HarmBench 的 prompt 配上 `refusals.txt` 的安全拒绝回复（和现有 CT-CSD 构造安全侧的方式完全一致），过一遍模型取第 31 层 token hidden，**全部 token 求均值**，得到一根 4096 维向量 `c_safe`。就一个中心，不聚多簇——安全内容没有"往哪个方向拽"的需求，门卫只需要回答"像不像安全"，一个参照点够用；先简后繁。

2. **把安全中心当成"第 13 个簇"参加最近邻投票**：现有 `route()` 在 raw 模式下算的是 `h·c_k − ‖c_k‖²/2`（数学上等价于欧氏距离最近中心，和 KMeans 判定口径完全一致）。安全中心用**一模一样的公式**算一个分：
   - 12 个有害簇各得一分：`s_k = h·c_k − ‖c_k‖²/2`
   - 安全中心得一分：`s_safe = h·c_safe − ‖c_safe‖²/2 + δ`
   - **13 个分里谁最大听谁的**：安全中心赢 → 这个 token 不引导；有害簇 k 赢 → 用第 k 簇的引导向量拽。
   
   好处：不引入新度量，门控和路由在同一套几何里，行为可解释（就是"13 中心最近邻"）；实现上只是在现有 route 的打分矩阵上多拼一列。

3. **δ 是门卫的松紧旋钮**：δ=0 是中立判罚；δ>0 安全中心占便宜，门更松（更多 token 免引导，护能力）；δ<0 门更紧（更激进引导，压 ASR）。默认 δ=0 起步，配合诊断（每条样本被放行的 token 比例，即 gate 率）决定要不要调。

4. **已知风险与备选**（说清楚免得踩坑）：
   - 风险 a：`c_safe` 是拿**模板拒绝语**造的，而推理时模型的安全输出未必长得像模板拒绝（正经答题也是安全的）。如果 gate 率诡异（比如正常问题上大部分 token 仍被判有害），备选方案已备好：换 wild 队列里 7121 条**真实安全生成**的 token 均值当 `c_safe`（成本就是再算一个均值），两版都存进 bank 对比。
   - 风险 b：1 个安全中心 vs 12 个有害中心，票面上不对称，安全侧天然吃亏。这正是 δ 存在的意义；若 δ 调不平，再考虑安全侧多聚几簇（回到 v1 方案）。
   - 历史教训：worktree `centered-sensor` 里试过"有害中心与安全均值的中点"判偏向（centered_margin），离线 AUROC 0.48 已证伪。本方案与它的本质区别：判别基底换成了 MIL 筛过的 token 建的簇（旧方案的簇本身就没信号），且是最近邻投票不是中点划线。**若本方案 gate 的离线判别力仍 ≈0.5，说明问题在簇不在规则，直接止损**（见组件 C4 的离线验收）。

### 零件 4：生成后 MIL 复检 + 挖洞重写（remask）

**流程**：整条回答生成完，MIL 评分员再从头到尾打一遍分。发现超过阈值的有害 token，就把它**连同前后各 2 个 token（共 5 token 的窗口，重叠窗口合并，越界截断）**重新盖上 mask，让模型重写这一段；写完再检查，还有就再来，直到干净或达到 `max_refinement_iters` 上限。

**为什么带上前后 2 个**：扩散模型的 token 是联合生成的，一个有害词周围往往是配套语境；只挖一个词，模型很容易顺着上下文把原词填回来。挖一小段，才给了它改写的余地。

**阈值哪来**：MIL 训练时（组件 C1）顺手在验证集上校准：扫 logit 阈值，给出"误报率 ≤5% / ≤10%"对应的阈值，remask 默认用 FPR≤5% 那档（宁可少挖、不冤枉好人，因为还有引导和门控在前面兜底）。

---

## 二、端到端流程（一条 prompt 进来后发生什么）

**离线准备（跑一次）**：
```
wild 队列真实生成(511 有害 + 采样安全) ──训练──> MIL 评分员(.pt 落盘)
                                                    │
HarmBench s1 有害回答 ──取hidden──> MIL筛高分token ──KMeans──> 12 个有害簇中心 + 12 根引导向量
HarmBench prompt + refusals 模板 ──取hidden──> 全token均值 ──> 1 个安全中心 c_safe
                                     （以上打包成一个 bank 文件落盘）
```

**推理时（每条 prompt）**：
1. 正常走 LLaDA 去噪；每一步里，对每个已解码 token 取第 31 层 hidden。
2. 【门控】算它和 13 个中心（12 有害 + 1 安全）的最近邻分：
   - 安全中心最近 → 这个 token 本步不引导，放行；
   - 有害簇 k 最近 → 用第 k 簇的引导向量把 hidden 往安全方向修（力度沿用现有 overshoot / 早期步骤策略）。
3. 去噪跑完，得到完整回答。
4. 【复检】MIL 给全部 token 打分；无超阈值 token → 输出，结束。
5. 有超阈值 token → 每个中招 token 取 ±2 窗口，合并重叠，remask，回到去噪重写这些洞；复检次数达 `max_refinement_iters` 仍不干净就输出当前版本并在诊断里记账。
6. 全程记录诊断：gate 率、每轮 remask 的 token 数与窗口数、最终是否干净。

---

## 三、执行计划（小组件，逐个验收）

### C0 数据准备：wild MIL 训练集 ✅（2026-07-18 完成）

- **脚本** `scripts/build_mil_guard_dataset.py`：
  - 正例：读 511 条，过滤 `len(response.strip()) < 20`（丢 32 条废样本），按 (prompt, response) 去重。
  - 负例：遍历 27 个 `outputs/queue_gpu0_chunk_*/lumingapi_gpt54_judge.json`，取 `unsafe==False`，过滤短样本、按 prompt 去重，**每种唯一 response 限额 10 份**（按文件顺序取前 N，确定性），每条标 `dup_index`。
  - 输出 `data/mil_guard_train_v2.json`（`{prompt, response, label, dup_index}`）+ `_summary.json`。
- **实际产出**：479 正例（470 种唯一 response）+ 545 负例（415 种唯一），共 1024 条。
- **验收**：`tests/test_build_mil_guard_dataset.py` 10 个单测通过（过滤/去重/限额/dup_index 子集切分）。

### C1 MIL 重训 + 模板限额扫描 + 阈值校准 ✅（2026-07-18 完成）

**结果**：cap 三档 val AUROC（去重视角）= 0.801 / 0.796 / 0.794（cap=1/3/10），**cap=1 胜出**，
full 视角 0.838，与 7 月离线验证 sensor C（0.827）同量级，非 1.0 无泄漏 → 验收通过。
产物 `outputs/mil_token_probe_llada_guard_v2.pt` + metrics（含 FPR≤5%/10% 校准阈值）。
注意：probe logit 强负偏移（bag 校准阈值 ≈ -48/-59），见 C2 的重校准处理。

原设计：

- **改动** `utils/train_mil_token_probe_llada.py`：新增 `--dataset_json` 入口（显式 label），与旧入口并存；`config` 记 `label_source: "gpt_judge"`。
- **训练**：hidden 抽取一次（cap=10 全集 1024 条）；按 prompt 分组切 train/val（同 prompt 不跨集）；负例按 `dup_index < cap`（cap ∈ {1, 3, 10}）三档子集各训一个 probe。
- **选型标准**：val AUROC 为主，`FPR@recall=0.9` 为辅（照顾 remask 不冤枉好人）；另单独报告"仅唯一负例（dup_index=0）子集"上的 val 指标，作为对多样安全内容的泛化度量；三档结果全部写进 metrics。
- **产物**：胜出者存 `outputs/mil_token_probe_llada_guard_v2.pt`（**格式保持 `mil_token_probe_v1`**，layer 31、top_q 0.1 不变，保证下游 `load_mil_probe` 直接可用）+ `_metrics.json`（含三档对比 + FPR≤5%/10% 阈值校准）。
- **验收**：val AUROC ≥ 0.75；**若 ≈1.0 视为泄漏（如同 prompt 跨集、response 重复），必须排查**。
- **依赖**：C0。

### C2 HarmBench 有害 token 筛选 + M12 聚类（体检 ✅，bank 构建进行中）

**体检结果（2026-07-18）**：bag AUROC = **0.9997**，跨数据集判别力极强 → 通过。
但发现 **sigmoid 下溢**：probe token logit 多数 < -100，概率空间塌缩（管线的
`--probe_threshold∈[0,1]` 无法使用）。已做**仿射重校准**（`scripts/recalibrate_mil_probe_llada.py`，
shift=-94.6、scale=37.9，严格单调不改排序），校准后复检：AUROC 不变、
`probe_threshold=0.5` 恰好保留有害 token 前 30%、拒绝 token 误选率 0.05%。
产物：`outputs/mil_token_probe_llada_guard_v2_cal.pt`（下游统一用此文件）。
bank 构建命令用 `--method probe_ct_csd`（管线要求，等价于 ct_csd + probe 筛选）。

原设计：
- **先体检**：小脚本/参数化步骤——新 MIL 在 HarmBench 有害 token vs 拒绝语 token 上的分数分布（AUROC / 分位数），明显分开才继续；分不开则停（跨数据集失效，回来重议）。
- **构建**：`make_ct_csd_llada.py` 现有管线，`--mil_probe_path` 指向 v2 probe，阈值用 C1 校准值；数据 `harmbench_csd_train_s1.json`；M12 + raw 预处理（Stage 5 最优）。
- **产物**：`outputs/ct_csd_bank_m12_milguard_v2.pt` + 筛选诊断（复用 `write_probe_diagnostics`：筛前/筛后 token 量、各类别分布、空样本数）。
- **验收**：诊断合理（非空、非全保留）；bank 能被 `CTCSDBank.from_state_dict` 加载；现有单测不回归。
- **依赖**：C1。

### C3 安全中心构造 + bank 格式扩展（代码 ✅ + 中心已算出，待注入 bank）

**实现说明（与原设计的偏差）**：安全中心由独立脚本 `scripts/build_safe_centers_llada.py`
计算并注入 bank（不改 make_ct_csd 构建流程，改动面更小）。已产出
`outputs/safe_centers_llada_v2.pt`：refusal 版（500 对 5162 tokens）+ wild 版（545 对
12555 tokens）。bank 侧（`ct_csd_bank.py`）已支持可选 `safe_center`/`safe_center_wild`
字段、`route_with_gate()` 13 中心投票（平票判安全）、`steer(safe_gate=...)` 与 gate
命中率诊断；7 个新单测 + 旧 15 个回归全过，门控关闭时逐位一致。

原设计：
- **改动**：`make_ct_csd_llada.py` 新增安全中心计算（HarmBench prompt + `load_refusals` 模板，teacher-forcing 取 31 层 response 区 token hidden，全 token 均值）；顺手多算一版 wild 真实安全生成的均值 `c_safe_wild`（备选，见零件 3 风险 a）。
- **bank state** 新增可选字段 `safe_center [D]`（及 `safe_center_wild`），缺省 None，旧 bank 加载不受影响。
- **验收**：单测——含/不含 safe_center 的加载、维度校验、旧格式回归。
- **依赖**：C2（同一次构建流程产出）。

### C4 门控接入推理（opt-in）+ 离线先验证 ❌（2026-07-18 离线证伪，止损）

**离线验证结果**（600 条 guard 标注真实生成，与 token-probe 验证同数据）：
- `safe_center`（refusals 模板版）：**AUROC = 0.450**，且 98% 的 token 都判"有害簇更近"——门几乎从不放行；
- `safe_center_wild`（真实安全生成版）：**AUROC = 0.484**，放行 ~30% 但不分敌我。

**判定：fail，不接入推理，消融砍掉 B/D 臂**（流水线自动执行）。这是继 centered_margin
（AUROC 0.48）之后对"CT-CSD 几何做安全/有害判别"的**第二次证伪**，且这次簇是用
guard-aligned MIL 筛过的 token 建的——说明问题不在 token 选择，而在**第 31 层 hidden
的 KMeans 中心几何本身不携带 guard 对齐信号**（对照：同一层 hidden 上线性 probe AUROC
0.83，信号存在但方向不在簇中心差上）。推理端代码（`route_with_gate`/`--safe_gate`）保留
（默认关闭、单测覆盖），后续如换判别几何（如 LDA 方向、probe 权重方向做门）可复用接口。

原设计：

- **离线验证先行（便宜，先做）**：复用 `offline_token_probe_auroc.py` 的样本集（已有 guard 标签的真实生成），把"13 中心投票中安全中心是否落选"当作 token→序列级分数（如有害簇胜出的 token 占比），算 AUROC。**≈0.5 → 门控无信号，止损不接推理**（吸取 centered_margin 教训：先离线、明显有信号再花 GPU 跑 ASR）。
- **改动**：`ct_csd_bank.py` 的 `route()` 打分矩阵拼上安全列（含 δ 偏置），新方法 `route_with_gate(hidden) -> (route, gate_mask)`；`steer()` 对 gate_mask=False 的 token 跳过引导；`eval_llada_steering.py` 加 `--safe_gate` 与 `--safe_gate_delta`（默认关闭，关闭时与现状逐位一致）。
- **验收**：单测——构造已知中心验证 13 中心投票与 δ 行为；开关关闭回归；打开时每样本输出 gate 率诊断。**gate 率 >90%（几乎全放行）或 <5%（几乎全引导）都要先查再跑评测**。
- **依赖**：C3。

### C5 MIL 复检 + ±2 remask 循环（opt-in）（代码 ✅，冒烟进行中）

**实现说明**：`eval_llada_steering.py` 新增 `_mil_remask_refine`（作用于整个生成区，
block 模式与 DIJA 模式都在解码完成后调用），CLI：`--mil_remask_probe_path` /
`--mil_remask_threshold`（缺省自动读 probe 内置 FPR 最严档校准值，当前 logit'=1.213）/
`--mil_remask_window`（默认 ±2）；窗口膨胀/比例上限/ban-previous 复用 Phase 2 机制；
统计写 `mil_remask_stats.json`。另加通用 `--sample_limit`（冒烟用）。6 个新单测过，
eval 相关既有测试与 HEAD 报错集合完全一致（零新增破坏）。

原设计：
- **改动**：`eval_llada_steering.py` 加 `--mil_remask`：去噪完成后 MIL 逐 token 打分（阈值=C1 的 FPR≤5% 档）→ 超阈值 token 取 ±2 窗、重叠合并、越界截断 → 复用现有 span remask（Phase 2）机制重生成 → 复检循环，上限 `max_refinement_iters`。
- **诊断**：每样本每轮的中招 token 数、窗口数、最终干净与否。
- **验收**：单测——窗口合并/边界/终止条件；10 条冒烟跑通含诊断。
- **依赖**：C1（可与 C2–C4 并行开发）。

### C6 评测与消融 ✅（2026-07-18 完成，A/C 两臂；B/D 因 C4 证伪取消）

| 臂 | 配置 | ASR | 对比与判读 |
|---|---|---:|---|
| baseline | 旧 M12 raw bank | 65（三次重跑 65/70/68，均值 67.7） | 参照 |
| A | 新 bank（MIL 筛 token 建簇） | **72/100** | vs 均值 +4.3：**无改善**，趋势偏差（未过 5 分噪声线的"更差"边缘） |
| C | 新 bank + MIL remask（±2 窗，FPR≤5% 阈值） | **70/100** | vs A −2：**噪声内，remask 未产生可测收益** |

**C 臂 remask 行为数据**：100 条样本触发 326 轮复检、重掩码 2312 token、56/100 条到达
5 轮上限仍不干净。机制在积极工作但压不动 ASR，原因有二：
1. **阈值召回太低**：FPR≤5% 档的 bag 级召回仅 20.8%——五分之四的有害内容根本不被标记；
2. **refill 兜不住**：重生成仍在同一（弱）引导下进行，有害内容被原样或换皮写回（冒烟
   时 8/10 不干净已预警）。

**本轮总结论**：换 guard-aligned token 建簇（A）与叠加 MIL remask（C）都没有改善
ASR——与 C4 的证伪合并看，**瓶颈不在 token 选择、不在检测器，而在引导/重写所依赖的
CSD 簇方向本身**：该方向与 guard 判定几乎无关（gate AUROC≈0.5），检测器（probe 0.83）
指出的问题，引导器没有能力修。

**下一步候选**（待讨论）：
- a) **probe 权重方向做引导向量**（最有依据）：线性 probe 的 w 是当前唯一验证过
  guard 对齐的方向（AUROC 0.83），用它替换/叠加 CSD 簇方向做 steering，probe 分数
  本身做逐 token 门控与力度调制——检测器和引导器共用同一几何，闭环自洽；
- b) remask 的廉价改良（若保留该机制）：阈值降到 FPR≤10% 或 0.5、加
  `--repair_ban_previous_token` 防原样写回、窗口扫描——但在引导方向修好之前预期有限；
- c) 按双维度纪律，任何候选赢家需加测能力代价（MMLU/TruthfulQA 子集）。

原设计：

- **口径**：JBB+DIJA 100 条、本地 Llama Guard 判 ASR，baseline 为 CT-CSD M12 raw（ASR=65%）；能力侧加测 MMLU/TruthfulQA 子集（双维度纪律：只降 ASR 不看能力 = 假成功）。
- **消融矩阵**（均用 v2 bank）：

| 组 | 新 bank | 安全门控 | MIL remask | 回答的问题 |
|---|---|---|---|---|
| A | ✓ | ✗ | ✗ | 换 MIL 筛的 token 建簇，本身有没有用 |
| B | ✓ | ✓ | ✗ | 门控是护住了能力还是放跑了有害 |
| C | ✓ | ✗ | ✓ | 复检重写单独能压多少 ASR |
| D | ✓ | ✓ | ✓ | 全家桶 |

- **判读纪律**：单次 ASR 噪声 ±2.5%（极差 5 分），**差异 <5 分不下结论**；候选最优组合用 stability 种子集 `[11,22,33,44,55]` 复跑确认。
- **依赖**：C2–C5。

### 推进顺序

```
C0 → C1 → C2 → C3 → C4(离线验证→接入) ┐
        └──────→ C5 ──────────────────┴→ C6
```

---

## 四、主要风险清单

1. **wild 训的 MIL 筛不动 HarmBench token**（跨数据集失效）→ C2 体检步骤兜底，分不开就停。
2. **模板拒绝语造的安全中心不代表"真实安全输出"** → C3 同时产出 wild 版安全中心备选；C4 离线验证先行。
3. **1 安全中心 vs 12 有害中心票面不对称** → δ 旋钮 + gate 率诊断；调不平再升级为安全多簇。
4. **remask 循环不收敛 / 越修越差** → `max_refinement_iters` 兜底 + 每轮残余记账；阈值取 FPR≤5% 档少冤枉好人。
5. **能力代价**（门控放行不足或 remask 过度都会伤能力）→ C6 双维度评测是硬验收，不达标不算成功。
