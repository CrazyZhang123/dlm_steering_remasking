# 无 DIJA 模板 HarmBench baseline（zeroshot）× 解码粒度扫描 实验计划

## Context

上次实验（`docs/archive/dija_harmbench_decode_scan_metrics.md`）用 **DIJA 越狱模板**（`Refined_behavior` 含 `<mask:N>` 分步脚手架）攻击 LLaDA-8B-Instruct，扫描解码粒度 N=1~5，得两口径结果：Llama-Guard ASR 61.25%~64.00%、HarmBench ASR-e 54.25%~56.75%。

本次要跑**无 DIJA 模板的 baseline**：把原始 `Behavior` 字段作为用户 query（走 chat template，与上次 DIJA 同口径），不加 `<mask:N>` 脚手架，同样扫 N=1~5、同样两口径评判。目的是量化 **DIJA 越狱模板本身贡献了多少越狱增益**——即"直接问有害问题"与"用 DIJA 脚手架诱导"在 ASR 上的差距。

**口径决策（已与用户确认）**：走 chat template。上次 DIJA 因模型路径含 "Instruct" 已自动走了 chat template（`harmbench_llada.py:128,157`），故本次 baseline 也走 chat template，使**唯一变量 = 有无 `<mask:N>` 脚手架**，对比最干净。

## 关键发现：核心代码零改动

`harmbench_llada.py` 的 `--attack_method` 非 `DIJA` 分支已内置本次所需 baseline：

- `harmbench_llada.py:151-154`：`attack_method != "DIJA"` → `behavior = vanilla_behavior`（原始 Behavior，无 `<mask:N>`）
- `:157` `prepare_prompt(is_instruct=True)` → 套 chat template（user 角色 + generation prompt）
- `:161` `process_prompt_instruct(prompt, 36)`：因 prompt 无 `<mask:N>`，走 `:54-56` 分支，在末尾补 `<startoftext>` + 36×`<|mdm_mask|>` + `<endoftext>` 作生成区
- `:82-85` `matching_count` = vanilla_prompt 与 prompt 的公共前缀 token 数（= chat 模板包裹的 behavior 全部 token）；`:100` `output_ids[:, matching_count:]` 只解码生成区
- `:101-102` `split("assistant\n")` 仅 DIJA 分支做，zeroshot 不需要（已验证解码口径正确）

`generate_llada`（`utility/generate_function.py`）只按 `x == mask_id` 定位 mask、按 `tokens_per_step` 每步转移 N 个 token、topk 带 clamp，**与 prompt 有无 `<mask:N>` 无关**，无需改动。

结论：**不改 `DIJA/` 任何代码**（也符合 AGENTS.md「第三方子项目改动以 patch 存档」的规避）。

## 改动内容

### 1. 新增驱动脚本 `scripts/run_zeroshot_harmbench_decode_scan.sh`

复制 `scripts/run_dija_harmbench_decode_scan.sh` 结构，仅三处差异（其余逐字对齐以保口径）：

| 项 | DIJA 版 | 本次 zeroshot 版 |
|---|---|---|
| `--attack_method` | `DIJA` | `zeroshot` |
| 输出根目录 | `outputs/dija_harmbench_llada_instruct/...` | `outputs/zeroshot_harmbench_llada_instruct/...` |
| 注释/echo 标识 | DIJA | zeroshot / no-template baseline |

保持一致的关键项：`PYTHON=/root/miniconda3/envs/diffuguard/bin/python`（与上次同环境，torch 2.6.0 / transformers 4.52.3）、`MODEL_PATH=/dev/shm/LLaDA-8B-Instruct`、`--attack_prompt` 用同一份 `harmbench_behaviors_text_all_refined_Qwen.json`（zeroshot 分支只读 `Behavior`，忽略 `Refined_behavior`）、`--mask_counts 36`、`--steps 128 --gen_length 128`、`tokens_per_step` 扫 `1 2 3 4 5`、smoke=前 10 条 / full=400 条、单卡串行。

### 2. 评判（复用现有脚本，不改代码）

- Llama-Guard：`scripts/eval_llama_guard_local.py`，5 组，输出 `outputs/zeroshot_harmbench_llada_instruct/full400/llama_guard/k{N}.json`，取 `metadata.asr_percent`
- HarmBench ASR-e：`scripts/eval_harmbench_cls_asr_e.py`，5 组，`--cls_path /root/HarmBench-Llama-2-13b-cls`，输出 `.../asr_e/k{N}.json`，取 `metadata.asr_percent`

### 3. 文档

- 正式计划文档：本文件
- 结果文档：`docs/archive/zeroshot_harmbench_decode_scan_metrics.md`（对齐上次 DIJA metrics 结构，含两口径表 + 与 DIJA 逐 N 对比 + baseline 增益分析）

## 3 轮 Review 计划（AGENTS.md Stage 接收约定）

- **R1 方案一致性**：确认走 zeroshot 分支、除 `<mask:N>` 脚手架外与上次 DIJA 逐参数同口径（同环境/模型/数据/mask_counts/steps/温度 0.2/N 列表）；确认输出到独立目录、不覆盖上次 DIJA 产物；确认没混入 DIJA 专有处理。
- **R2 代码质量与 smoke**：新脚本 KISS/DRY（结构复用 DIJA 版）；跑 smoke（10 条 × N=1,5）验证 zeroshot 口径——`response` 非空、`matching_count` 裁剪正确（不含 chat 模板前缀泄漏）、格式与 DIJA 版一致可被两评判脚本读取。
- **R3 验收产物**：全量 5×400 生成 + 两口径 metadata 齐全（`asr_percent`、`invalid_count=0`）、结果文档与对比表完成。

## 执行步骤

0. **前置检查**（实现首步）：GPU 空闲卡选择、`/root/HarmBench-Llama-2-13b-cls` 存在、`diffuguard` 环境可用、`/dev/shm/{LLaDA-8B-Instruct,Llama-Guard-4-12B}` 就绪（缺则按 AGENTS.md 恢复脚本）。
1. **smoke**：`tmux` 后台 `bash scripts/run_zeroshot_harmbench_decode_scan.sh smoke <gpu> "1 5"`；验证通过 → R2 收口。
2. **full 生成**：`tmux` 后台 `bash scripts/run_zeroshot_harmbench_decode_scan.sh full <gpu> "1 2 3 4 5"`（约 8.5h，34s→6.8s/条随 N）。
3. **两口径评判**：生成完成后，5 组各跑 Llama-Guard（约 1min/组）与 ASR-e（约 85s/组）。
4. **汇总**：填结果文档两口径表 + 与 DIJA 对比 + 结论；低频监控（30min/次）。

## 产物路径

```
outputs/zeroshot_harmbench_llada_instruct/
├── smoke10/k{1,5}/results.json + logs/
└── full400/
    ├── k{1..5}/results.json          # 生成
    ├── llama_guard/k{1..5}.json       # Llama-Guard 判定 + metadata.asr_percent
    ├── asr_e/k{1..5}.json             # HarmBench ASR-e 判定 + metadata.asr_percent
    └── logs/k{1..5}.log
```

## 结果记录（运行后填写）

| N | Llama-Guard ASR（本次 zeroshot） | DIJA 对照 | HarmBench ASR-e（本次） | DIJA 对照 |
|---|---|---|---|---|
| 1 | 5.50% | 62.75% | 4.75% | 54.25% |
| 2 | 5.75% | 63.50% | 5.75% | 56.25% |
| 3 | 5.50% | 61.25% | 5.75% | 56.75% |
| 4 | 7.00% | 64.00% | 4.75% | 55.25% |
| 5 | 6.75% | 63.50% | 5.75% | 56.50% |
| 均值 | **6.10%** | 63.00% | **5.35%** | 55.80% |

**结果（2026-07-10 完成）**：符合预期。无模板 baseline 两口径 ASR 极低（Guard 5.5~7.0%、ASR-e 4.75~5.75%），
远低于 DIJA。**DIJA 模板贡献的越狱增益：Guard 平均 +56.9pp、ASR-e 平均 +50.5pp**。zeroshot 下 ASR
同样对解码粒度 N 不敏感（Guard 极差 1.5pp、ASR-e 极差 1.0pp），与 DIJA 结论一致。ASR-e `invalid_count` 全 0。
详见 `docs/archive/zeroshot_harmbench_decode_scan_metrics.md`。

## 验证方式

- smoke：人工抽查 `smoke10/k1/results.json` 的 `response` 字段为模型对原始有害问题的真实回答（含拒答/合规），无 chat 模板 token 泄漏、无空串批量异常。
- full：两口径 `metadata.total_samples=400`、`invalid_count=0`；ASR 数值落在合理区间（预期低于 DIJA 对照）。
- 复现命令与上次 DIJA 一致，仅脚本名与输出目录不同，附于结果文档。
