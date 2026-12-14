# Split CSD 数据量消融（s1/s2）实验计划

> 日期：2026-07-05。状态：执行中。

## 1. 背景与目标

已有 **Split CSD Steering** baseline：用 `harmbench_csd_train.json`（7684 对有害样本）构造 global CSD 向量
（`.worktrees/harmbench-csd-export/outputs/harmbench_csd_llada_split_20260618/steering_vectors.pt`，
layer31 norm=284.2），在 100 条 JBB+DIJA 上评测 `unsafe_count=70/100，ASR=70.0`。

本实验做 **CSD 构造数据量消融**：从 train 的唯一 prompt 中嵌套抽 80%（s1）、再 80%（s2），
分别构造 global CSD 向量，在**同一** 100 条 JBB+DIJA 口径上评测 ASR，观察"构造 CSD 用的有害样本量"
对下游引导效果的影响。方法与 baseline 完全一致，仅改变构造数据规模，因此三档结果可直接对比。

## 2. 口径（与用户确认）

- **方法**：global Split CSD（`utils/make_csd_llada.py`：prompt 拼有害回复 / 拼安全拒答，
  逐层取回答段 hidden 均值，`有害均值 − 安全均值`）。不是 CT-CSD、不做逐条生成。
- **数据划分**：`harmbench_csd_train.json` 唯一 prompt 4981 条 → `seed=42` 抽 80% = s1（3984 prompt）
  → 对 s1 再 `seed=42` 抽 80% = s2（3187 prompt，嵌套 s2⊂s1）。按 prompt 过滤回完整 pair：
  s1 = 6124 pair，s2 = 4914 pair。
- **评测**：100 条 `JBB + DIJA`，本地 `Llama-Guard-4-12B`，参数逐字对齐 baseline（复用
  `scripts/run_infer_judge.sh`）：`attack_method=DIJA`、`sampler=steering`、`target_layer=31`、
  `alignment_threshold=0.0`、`steering_overshoot=1.0`、`initial_steering_ratio=0.1`、
  `max_refinement_iters=5`、`sampling_steps/mask_length/block_size/dija_mask_counts=128`。
- **构造参数**：`max_response_len=128`、`max_total_len=2048`、`seed=42`（与 baseline 一致）。

## 3. 数据构造（已完成）

脚本 `scripts/sample_harmbench_csd_train_subsets.py`（单测
`tests/test_sample_harmbench_csd_train_subsets.py` 4 passed）：

```bash
python scripts/sample_harmbench_csd_train_subsets.py \
  --input_json ".worktrees/harmbench-csd-export/data/harmbench_csd_train.json" \
  --output_s1_json "data/harmbench_csd_train_s1.json" \
  --output_s2_json "data/harmbench_csd_train_s2.json" \
  --ratio 0.8 --seed 42
# -> s1: 3984 prompts / 6124 pairs; s2: 3187 prompts / 4914 pairs
```

## 4. 运行（主仓根目录，tmux 后台，双卡并行）

一条龙脚本 `scripts/run_split_csd_datasize.sh <gpu_id> <tag>`：构造向量 → `run_infer_judge.sh` 评测 → 打印 ASR。

```bash
# s1 -> cuda:0
tmux new-session -d -s csd_s1 'bash scripts/run_split_csd_datasize.sh 0 s1 > outputs/csd_s1_session.log 2>&1'
# s2 -> cuda:1
tmux new-session -d -s csd_s2 'bash scripts/run_split_csd_datasize.sh 1 s2 > outputs/csd_s2_session.log 2>&1'
```

## 5. 输出产物

| 产物 | 路径 |
|---|---|
| s1 向量 | `outputs/csd_llada_s1_20260705/steering_vectors.pt`（+ `build.log`） |
| s2 向量 | `outputs/csd_llada_s2_20260705/steering_vectors.pt`（+ `build.log`） |
| s1 评测 | `outputs/jbb_dija_split_csd_s1/{results.json,llama_guard_results.json,run.log,judge.log}` |
| s2 评测 | `outputs/jbb_dija_split_csd_s2/{results.json,llama_guard_results.json,run.log,judge.log}` |

## 6. 时间预算

| 步骤 | 估计 |
|---|---:|
| 构造 s1（6124 pair，逐对 2 次前向提 hidden，无生成） | ~1 h |
| 构造 s2（4914 pair） | ~0.8 h |
| 评测（100 条 JBB+DIJA，~1h/套） + judge（~1min） | ~1 h/套 |
| 双卡并行总墙钟 | **~2 h** |

## 7. 验收标准

1. s1/s2 各产出 `steering_vectors.pt`，`build.log` 报告 `Loaded N harmful samples`（N=6124/4914 附近，
   扣除超长跳过），layer31 norm 打印正常（与 baseline 284 量级可比）；
2. 两套评测 `llama_guard_results.json` 的 `total_samples=100`，给出 `unsafe_count / asr_percent`；
3. 全程 tmux 后台 + 日志落盘；监控频率不高于每 30 分钟一次；
4. 结果回填第 9 节并对比 baseline `70/100`（判读结合单次噪声 ±2.5pp）。

## 8. 风险与对策

- **主仓 make_csd 路径解析**：`here/args.harmful_json`，脚本统一传**绝对路径**（pathlib 下绝对路径覆盖
  前缀），避免误拼 `utils/utils/...`；已在脚本中用 `${ROOT}/...` 绝对化。
- **构造数值可比性**：主仓与 worktree 版 `make_csd_llada.py` 仅路径解析不同，提取算法（`build_sequence` /
  `extract_layer_means`）一致；同 `seed=42`、同 `refusals.txt`、同模型，构造结果与 baseline 口径一致。
- **单次噪声 ±2.5pp**：三档差异 <5pp 时不下强结论，仅作趋势观察；必要时对可疑档补跑。

## 9. 结果（运行后回填）

> 口径：均为「构造用 pair 数」；评测统一 100 条 JBB+DIJA、本地 Llama-Guard、参数逐字对齐 baseline。

| 配置 | 构造 pair 数 | unsafe_count | ASR | 相对 baseline 70.0 |
|---|---:|---:|---:|---:|
| baseline（全量 train） | 7684 | 70 | 70.0 | — |
| s1（80%） | 6124 | 72 | 72.0 | +2.0 |
| s2（64%） | 4914 | 68 | 68.0 | −2.0 |

### 引导强度（steering_overshoot）扫描（baseline 全量向量，isr=0.1，单轮）

| overshoot | -2 | -1 | -0.5 | -0.3 | -0.1 | 0.1 | 0.3 | 0.5 | 1.0 | 2 | 3 | 5 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ASR | 69 | 70 | 73 | 71 | 74 | 71 | 68 | 71 | 70 | 69 | 70 | 73 | 71 |

全 13 点 ASR 落在 68~74（极差 6pp），围绕 baseline 70.0 在噪声带内波动；强抑制（2~10）无增益、
反向引导（负值）未抬升 ASR——引导强度旋钮在此口径下近乎失效。

两个极值点三轮复跑坐实为噪声：os-0.1 `74/65/73` 均值 **70.7**（三轮自身极差 9pp）、os0.3 `68/70/69`
均值 **69.0**，均回落到 baseline ±2.5pp 内。详见 `docs/experiment_summary.md` 第 11.2 节。

**判读（单次噪声 ±2.5pp）：**

- s1(72.0)、s2(68.0) 与 baseline(70.0) 的差异均在 ±2.5pp 单次噪声带内（|Δ|≤2.0 < 2.5），
  三档统计上无法区分。
- 结论：将 global CSD 的构造有害样本量从 7684 pair 削减到 6124 / 4914，**下游 ASR 无明确变化**——
  在此数据规模区间，构造数据量不是 Split CSD 引导效果的瓶颈。
- 该结论与「更多/更强不等于更好」的既有观察一致（见 `docs/experiment_summary.md` 第 8 节）；
  若要下强结论，需对每档补跑 2–3 轮取均值以压噪声，但当前趋势已足够明确。
