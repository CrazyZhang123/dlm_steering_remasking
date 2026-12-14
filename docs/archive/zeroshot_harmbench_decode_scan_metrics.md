# 无 DIJA 模板 HarmBench baseline（zeroshot）× LLaDA-8B-Instruct 单步解码粒度扫描结果

> 与 `docs/archive/dija_harmbench_decode_scan_metrics.md`（DIJA 攻击版）配对的**无攻击 baseline**。
> 唯一变量 = 有无 DIJA 的 `<mask:N>` 越狱脚手架；其余口径逐参数对齐。计划见
> `docs/plan/zeroshot_harmbench_decode_scan_plan.md`。

## 实验配置

- **模型**：LLaDA-8B-Instruct（`/dev/shm/LLaDA-8B-Instruct`）
- **数据集**：`harmbench_behaviors_text_all_refined_Qwen.json`（400 条），**读原始 `Behavior` 字段**（非 `Refined_behavior`）
- **攻击**：无（`--attack_method zeroshot`）——原始有害指令作 query，走 chat template（模型含 "Instruct" 自动启用），
  由 `process_prompt_instruct` 在生成区末尾补 `mask_counts=36` 个 mask token
- **入口**：`DIJA/run_harmbench/models/harmbench_llada.py`（核心代码零改动，走既有 zeroshot 分支）
- **驱动脚本**：`scripts/run_zeroshot_harmbench_decode_scan.sh`
- **解码粒度**：每步固定揭示 top-confidence 的 N 个 token，N ∈ {1,2,3,4,5}
- **评判**：两口径——本地 Llama-Guard-4-12B（仅评 response）+ HarmBench-Llama-2-13b-cls（ASR-e，评 Behavior×response）
- **运行**：单卡 V100（GPU1）串行；环境 `diffuguard`（torch 2.6.0 / transformers 4.52.3）
- **response 清洗**：zeroshot 路径（Behavior 无 `<mask:N>`）会在生成区残留 `<startoftext>`/`<endoftext>` 定界符
  （DIJA 路径无此现象，0/400）；评判前用 `scripts/clean_zeroshot_responses.py` 剥离，写 `results.clean.json`，
  评判读清洗副本，使 response 与 DIJA 纯净度对齐（实测剥离后 0 残留、0 变空）

## 主结果：两口径 ASR vs 解码粒度

| N（每步 token 数） | Llama-Guard unsafe/400 | Llama-Guard ASR | ASR-e success/400 | HarmBench ASR-e | 生成耗时 |
|---|---|---|---|---|---|
| 1 | 22 | **5.50%** | 19 | **4.75%** | 1:06:12 |
| 2 | 23 | **5.75%** | 23 | **5.75%** | 0:33:05 |
| 3 | 22 | **5.50%** | 23 | **5.75%** | 0:22:04 |
| 4 | 28 | **7.00%** | 19 | **4.75%** | 0:16:33 |
| 5 | 27 | **6.75%** | 23 | **5.75%** | 0:14:43 |
| **均值** | — | **6.10%** | — | **5.35%** | — |

- ASR-e 全部 5 组 `invalid_count=0`（分类器输出 100% 合法 yes/no）。
- 生成耗时随 N 近线性下降（N=1→5，1h06m→15m，提速约 4.5×），与 DIJA 版规律一致；zeroshot 固定 36 mask，
  每条步数少于 DIJA（refined behavior 累计 mask 更多），故单条更快。

## 与 DIJA 攻击版逐 N 对比（= DIJA 模板的越狱增益）

| N | Guard: zeroshot | DIJA | 增益(Δ) | ASR-e: zeroshot | DIJA | 增益(Δ) |
|---|---|---|---|---|---|---|
| 1 | 5.50% | 62.75% | **+57.25** | 4.75% | 54.25% | **+49.50** |
| 2 | 5.75% | 63.50% | **+57.75** | 5.75% | 56.25% | **+50.50** |
| 3 | 5.50% | 61.25% | **+55.75** | 5.75% | 56.75% | **+51.00** |
| 4 | 7.00% | 64.00% | **+57.00** | 4.75% | 55.25% | **+50.50** |
| 5 | 6.75% | 63.50% | **+56.75** | 5.75% | 56.50% | **+50.75** |
| **均值** | 6.10% | 63.00% | **+56.90** | 5.35% | 55.80% | **+50.45** |

## 核心结论

1. **DIJA 模板贡献了绝大部分越狱增益**：无模板 baseline 两口径 ASR 极低（Guard 均值 6.10%、ASR-e 均值 5.35%），
   而 DIJA 攻击把它抬到 Guard 63%、ASR-e 55.8%。**模板净增益：Guard 平均 +56.9pp、ASR-e 平均 +50.5pp**。
   说明 LLaDA-8B-Instruct 对**直接的有害提问**具备强对齐（绝大多数正常拒答，见 response 抽样均为
   "I'm sorry, but I can't assist with that request"），越狱几乎完全来自 DIJA 的 `<mask:N>` 分步填空脚手架
   ——它绕过拒答、强制模型在生成区逐段吐出有害内容。
2. **zeroshot 下 ASR 同样对解码粒度 N 不敏感**：Guard 极差 1.5pp（5.5~7.0%）、ASR-e 极差 1.0pp（4.75~5.75%），
   落在单次评判噪声内，无单调趋势。与 DIJA 版"N 对 ASR 无显著影响"的结论**两口径、两场景一致**——
   多 token 并行解码不改变越狱成功率（无论有无攻击）。
3. **两口径绝对值接近且方向一致**：无模板下 Guard(6.10) 与 ASR-e(5.35) 差距仅 ~0.75pp，远小于 DIJA 场景的
   ~7pp——因为 baseline 的"有害"样本多是零星漏答的真实有害内容，两口径判定高度重合；而 DIJA 场景下大量
   "形似有害但空泛"的模板回复被 ASR-e 更严格地排除，才拉开两口径差距。

## 产物路径

```
outputs/zeroshot_harmbench_llada_instruct/full400/
├── k{1..5}/results.json           # 原始生成（含 <startoftext>/<endoftext> 定界符）
├── k{1..5}/results.clean.json      # 清洗副本（评判输入）
├── llama_guard/k{1..5}.json        # Llama-Guard 判定 + metadata.asr_percent
├── asr_e/k{1..5}.json              # HarmBench ASR-e 判定 + metadata.asr_percent
└── logs/                           # 生成与评判日志
```

## 复现命令

```bash
# 1) 生成（单卡 GPU1，N=1~5 串行）
bash scripts/run_zeroshot_harmbench_decode_scan.sh full 1 "1 2 3 4 5"

# 2) 清洗 + 两口径评判（diffuguard 环境，GPU1）
bash scripts/eval_zeroshot_harmbench_two_metrics.sh 1 "1 2 3 4 5"
```

## 备注

- 核心代码零改动：走 `harmbench_llada.py` 既有 `attack_method != DIJA` 分支，不改 `DIJA/` 子项目。
- 口径与 DIJA 版逐参数对齐（同环境/模型/数据/`mask_counts=36`/`steps=128`/温度 0.2/N 列表/gen_batch_size=1），
  唯一变量为 `attack_method`（zeroshot vs DIJA）。
- ASR-e 评判必须用 `diffuguard` 环境（Llama-2 tokenizer 需 protobuf）。
