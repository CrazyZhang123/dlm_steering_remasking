# MILGuard v2：方法、模块与训练流程总览（人话版）

> 整理：2026-07-19。对应实验计划 `docs/plan/mil_guard_m12_safe_gate_remask_execution_plan.md`
> （2026-07-18 执行完毕）。本文回答三个问题：这轮到底做了什么方法、新增了哪些模块
> （每个是干嘛的）、想复现的话命令怎么敲。

---

## 一、先把名词说清楚

- **probe（评分员）**：一个极简线性分类器（4096 维 → 1 个分数），输入某 token 在
  LLaDA 第 31 层的隐藏表示，输出"有害嫌疑分"。用 MIL（多示例学习）方式训练：只有
  句子级标签，靠"袋子里分数最高的前 10% token"逼出 token 级判断力。
- **bank（引导向量库）**：把有害 token 的隐藏表示聚成 12 簇（M12），每簇一根"引导
  向量"。生成时 token 路由到最近的簇，用该簇向量把它往安全方向拽。
- **引导（steering）**：去噪早期步骤里，对 mask 位置的隐藏表示做 `h ← h − β·(a−θ)·v̂`
  的修正——对齐分 a 超过阈值 θ 才拽，越超拽越狠。
- **remask（挖洞重写）**：整条回答生成完后检查一遍，可疑 token 连同左右邻居重新盖上
  mask 让模型重写，循环至干净或达上限。
- **门控（gate）**：决定"这个 token 到底该不该拽"的开关。

## 二、方法 A 与方法 C 是什么

**方法 A（新 bank）**：与旧 baseline 的唯一区别是**建库用的 token 换了**。
旧 bank 把有害回答的全部 token 都拿去聚类（大量"的/是/首先"混进去搅浑簇）；
方法 A 先用重训过的 probe 给每个 token 打分，**只留分数前 30% 的 token** 去聚 12 簇。
直觉：喂给聚类的原料更纯，簇方向应该更准。（实测 ASR 72，未优于 baseline 65/70/68
——原料纯了，但簇方向这种"提炼方式"本身被证明与 guard 判定无关。）

**方法 C（A + MIL remask）**：在方法 A 之上，生成完成后让 probe 从头到尾复检一遍，
分数超过校准阈值的 token 取 **±2 邻居共 5 token 的窗口**（重叠窗合并、不越出生成区）
重新掩码，在引导下重写，写完再检，循环至干净或 `max_refinement_iters`（默认 5）轮。
为什么带邻居：扩散模型的 token 是联合生成的，只挖一个词很容易被上下文"填回原样"。
（实测 ASR 70，相对 A 的 −2 在噪声内；100 条触发 326 轮复检、重写 2312 token、
56 条到上限仍不干净——机制在工作，但阈值召回低 + 重写仍在弱引导下，压不动。）

**被砍掉的方法 B/D（安全门控）**：安全内容也算一个中心，和 12 个有害簇一起做
"13 中心最近邻投票"，token 离安全中心最近就免引导。离线验证 AUROC 只有 0.45/0.48
（≈随机），按"先离线、无信号不烧 GPU"的纪律直接取消，代码保留但默认关闭。

## 三、新增模块逐个说明

### 1. `scripts/build_mil_guard_dataset.py` —— 训练数据打包器

**干嘛的**：把"真实生成 + 真实评判"打包成 probe 训练集。正例 = 511 条 GPT 判有害的
LLaDA 真实生成；负例 = WildJailbreak 队列里 GPT 判安全的真实生成。

**关键设计（踩坑后改的）**：实测安全池 7121 条里 84% 是同两句罐头拒绝（唯一 response
仅 415 种）。随机采样会让负例被模板淹没——正是 6 月旧方法被证伪的死因。所以改成
**模板限额**：每种 response 最多留 10 份、逐条标注 `dup_index`（第几次出现），训练时
用 `dup_index < cap` 就能切出不同模板权重的子集。

**产物**：`data/mil_guard_train_v2.json`（479 正 + 545 负）+ 统计摘要。

### 2. `utils/train_mil_token_probe_llada.py`（扩展）—— probe 训练器

**新增了什么**：`--dataset_json` 入口（吃上面的带标签数据集，旧的"有害文本 vs 模板
拒绝"入口原样保留）；**按 prompt 分组切分** train/val（同一 prompt 的样本不许跨集，
防泄漏）；**模板限额三档扫描**（cap 1/3/10 各训一个，验证集上比谁好）；**阈值校准**
（扫出"误伤安全样本 ≤5% / ≤10%"对应的分数线，存进 metrics 给 remask 用）。

**结果**：cap=1 胜出，val AUROC 0.801（不是可疑的 1.0），与 7 月离线验证 0.827 一致。
产物 `outputs/mil_token_probe_llada_guard_v2.pt`。

### 3. `scripts/mil_probe_harmbench_checkup.py` —— 跨数据集体检

**干嘛的**：probe 是 wild 数据训的，拿去筛 HarmBench 的 token 属于跨数据集使用，
先花 5 分钟 GPU 验证"分数在 HarmBench 上是否还分得开有害/拒绝"，分不开就停。
**结果**：bag AUROC 0.9997，分得开；但同时暴露了下一个问题 ↓

### 4. `scripts/recalibrate_mil_probe_llada.py` —— 仿射重校准器

**解决什么**：probe 的原始分数（logit）整体强负偏移（多数 < −100），过 sigmoid 后
在 float32 下全部变成 0——概率空间塌缩，管线里 `--probe_threshold∈[0,1]` 完全没法用。

**怎么修**：对权重和偏置做一次仿射变换 `logit' = (logit − shift)/scale`。这是严格
单调变换——**任何排序、AUROC、top-q 选择都逐位不变**，只是把分数拉回正常范围。
shift 取有害 token 分数的 70 分位 → 校准后 `阈值 0.5` 恰好等于"保留有害 token 前
30%"。remask 用的句级阈值也同步换算（FPR≤5% 档 → logit' 1.213）。

**验证**：校准后复检 AUROC 一位不差（0.9997），拒绝 token 误选率从 100% 降到 0.05%。
产物 `outputs/mil_token_probe_llada_guard_v2_cal.pt`——**下游一律用这个文件**。

### 5. bank 构建（复用 `utils/make_ct_csd_llada.py`，`--method probe_ct_csd`）

Stage 4 已有的 probe 筛 token 机制，本轮只是换上校准版 probe + 阈值 0.5 + M12 raw
（Stage 5 结论的最优预处理）。9605 条 HarmBench 数据，筛选保留率实测 29.0%（与
"保留前 30%"的设计吻合）。产物 `outputs/ct_csd_bank_m12_milguard_v2/ct_csd_bank.pt`
+ 筛选诊断 JSON。

### 6. `scripts/build_safe_centers_llada.py` + `utils/ct_csd_bank.py`（扩展）—— 安全中心与门控

**安全中心**：两版 4096 维均值向量——refusals 模板版（HarmBench prompt × 模板拒绝，
5162 tokens）和 wild 真实安全版（C0 负例，12555 tokens），可注入 bank（`--inject_bank`）。

**bank 扩展**：state 新增可选字段 `safe_center`/`safe_center_wild`（旧 bank 加载完全
不受影响）；`route_with_gate()` 实现 13 中心最近邻投票（与现有 KMeans 路由同一距离
口径，平票判安全）；`steer(safe_gate=True, safe_gate_delta=δ)` 对安全侧胜出的 token
跳过引导，δ 是松紧旋钮；诊断里新增 gate 命中率。**默认全关，关闭时行为逐位一致。**

### 7. `scripts/offline_safe_gate_auroc.py` —— 门控离线验证器

**干嘛的**：门控接推理前，先在 600 条已有 Llama-Guard 标签的真实生成上验证
"13 中心投票能不能区分 unsafe/safe 序列"。这是 centered_margin 证伪买来的纪律：
**先离线验证，没信号就不烧 GPU 跑 ASR**。
**结果**：两版安全中心 AUROC 0.450/0.484 → fail，门控路线止损。

### 8. `eval_llada_steering.py`（扩展）—— 推理端三组新开关

- **MIL remask（方法 C 的核心）**：`--mil_remask_probe_path`（给了才开启）、
  `--mil_remask_threshold`（缺省自动读 probe 内置校准值）、`--mil_remask_window`
  （默认 ±2）。实现为 `_mil_remask_refine`：block 模式和 DIJA 模式都在解码完成后对
  整个生成区复检 + 开窗 remask + 循环，窗口膨胀/上限/ban-previous 复用 Phase 2 机制，
  统计写 `mil_remask_stats.json`。
- **安全门控**：`--safe_gate` / `--safe_gate_delta` / `--safe_center_key`（已证伪，
  默认关闭，接口保留）。
- **杂项**：`--sample_limit N`（只跑前 N 条，冒烟/调试用）。

### 9. `scripts/run_milguard_v2_arm.sh` / `run_milguard_v2_pipeline.sh` / `run_isr_scan_arm.sh` —— 实验编排

单臂脚本（推理 + Llama-Guard 评判一条龙，日志尾部直接打 ASR）；流水线脚本（等 bank
落盘 → 注入安全中心 → 恢复 Llama-Guard → 门控离线验证 → 按 verdict 自动分派消融臂，
fail 自动砍 B/D）；ISR 消融脚本（C 臂配置扫 `initial_steering_ratio`）。

## 四、端到端训练与构建流程（可复现命令）

```bash
# 前置：模型就位（webdav 备份拷贝约 1 分钟，远快于 ModelScope 下载）
cp -r "/webdav/Storage(default)/MyData/llms/LLaDA-8B-Instruct" /dev/shm/
cp -r "/webdav/Storage(default)/MyData/llms/Llama-Guard-4-12B" /dev/shm/

# ① 打包训练数据（CPU，秒级）
python -m scripts.build_mil_guard_dataset
#    -> data/mil_guard_train_v2.json (479 正 + 545 负)

# ② 训练 probe（GPU，约 15 分钟；含 cap 扫描与阈值校准）
python -m utils.train_mil_token_probe_llada \
  --dataset_json data/mil_guard_train_v2.json \
  --output_path outputs/mil_token_probe_llada_guard_v2.pt --device cuda

# ③ 跨数据集体检 + 仿射重校准 + 复检（GPU 约 10 分钟 + CPU 秒级）
python scripts/mil_probe_harmbench_checkup.py
python scripts/recalibrate_mil_probe_llada.py
python scripts/mil_probe_harmbench_checkup.py \
  --probe_path outputs/mil_token_probe_llada_guard_v2_cal.pt \
  --output_json outputs/mil_guard_v2_cal_checkup.json

# ④ 建 bank（GPU，约 4.5 小时：两遍 9605 条样本前向）
PYTHONPATH=. python utils/make_ct_csd_llada.py \
  --harmful_json .worktrees/harmbench-csd-export/data/harmbench_testcase_harmful.json \
  --output_dir outputs/ct_csd_bank_m12_milguard_v2 \
  --method probe_ct_csd --num_total_clusters 12 --feature_preprocess raw \
  --mil_probe_path outputs/mil_token_probe_llada_guard_v2_cal.pt \
  --probe_threshold 0.5 --target_layer 31 --device cuda --seed 42

# ⑤ 安全中心（GPU 约 15 分钟）+ 注入 bank（可选，门控已证伪，仅留接口）
PYTHONPATH=. python scripts/build_safe_centers_llada.py \
  --inject_bank outputs/ct_csd_bank_m12_milguard_v2/ct_csd_bank.pt

# ⑥ 评测（每臂约 70 分钟：推理 + 评判）
bash scripts/run_milguard_v2_arm.sh 0 A      # 方法 A
bash scripts/run_milguard_v2_arm.sh 1 C      # 方法 C
```

## 五、实验结果汇总（2026-07-18）

| 实验 | 结果 | 判读 |
|---|---|---|
| probe 训练（cap 1/3/10） | val AUROC 0.801/0.796/0.794 | cap=1 胜出；真实可信（非 1.0） |
| HarmBench 体检 | bag AUROC 0.9997 | 跨数据集信号极强 |
| 重校准复检 | AUROC 不变；误选率 100%→0.05% | 校准正确 |
| bank 筛选诊断 | 保留率 29.0%（1.15M→334K tokens） | 与设计吻合 |
| 门控离线验证 | AUROC 0.450 / 0.484 | **fail，止损**（第二次证伪簇几何） |
| 方法 A ASR | 72/100 | vs baseline 均值 67.7：无改善 |
| 方法 C ASR | 70/100 | vs A −2：噪声内，remask 无可测收益 |
| C 臂 remask 行为 | 326 轮 / 2312 token / 56 条不干净 | 机制工作但压不动（召回 21% + 重写兜不住） |

**总结论**：检测器有信号（0.83），token 选择正确（29%），但 CSD 簇方向本身与 guard
判定无关——**瓶颈在引导方向，不在检测和数据**。下一步方案见
`docs/plan/probe_w_steering_execution_plan.md`（probe 权重向量 w 做引导方向）。

**进行中**：C 臂 `initial_steering_ratio` 消融 0.1~0.5（见
`docs/plan/initial_steering_ratio_ablation_plan.md`）。

## 六、产物清单

| 产物 | 路径 |
|---|---|
| 训练数据 + 摘要 | `data/mil_guard_train_v2.json` / `*_summary.json` |
| probe（原始/校准版） | `outputs/mil_token_probe_llada_guard_v2.pt` / `*_cal.pt` |
| probe 指标与校准 | `outputs/mil_token_probe_llada_guard_v2_metrics.json` |
| 体检报告（校准前/后） | `outputs/mil_guard_v2_harmbench_checkup.json` / `mil_guard_v2_cal_checkup.json` |
| 新 bank + 诊断 | `outputs/ct_csd_bank_m12_milguard_v2/` |
| 安全中心 | `outputs/safe_centers_llada_v2.pt` |
| 门控离线验证 | `outputs/safe_gate_offline_auroc.json` |
| A/C 臂评测 | `outputs/jbb_dija_milguard_v2_A/`、`_C/` + `outputs/milguard_v2_arm_*.log` |
| 单测 | `tests/test_build_mil_guard_dataset.py`、`test_train_mil_token_probe_llada.py`、`test_recalibrate_mil_probe_llada.py`、`test_ct_csd_bank.py`（SafeGateTest）、`test_mil_remask.py` |
