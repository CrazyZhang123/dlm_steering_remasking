# Stability Sprint 执行计划（修正随机性）

> worktree `stability`（基于含 Phase0/1/2 的 main）。依据 `docs/7-7plan-修正随机性.md`。
> 目标：不是降 ASR，而是把评测方差压下来——实现"同 seed 逐字一致、不同 seed 可测量方差"，
> 为后续所有方法（含 centered sensor）提供可靠评测基础。**基线用 CT-CSD M12。**

## 0. 问题（已定位）

`eval_llada_steering.py` 定义了 `set_seed()` 但**从不调用**、argparse **无 `--seed`**；`_sample_categorical`
每步用 `torch.rand_like` 做 Gumbel 采样。所以 r1/r2/r3 是**未控随机运行**，不是受控重复——batch1 三轮
ban 76/71/69 的波动一部分是未控随机性。

## 1. 代码改动（eval_llada_steering.py）

| # | 改动 | 落点 |
|---|---|---|
| 1 | `set_seed` 扩展完整版 | 现有 `set_seed`（~42 行）：加 `torch.cuda.manual_seed_all`、`torch.use_deterministic_algorithms(True, warn_only=True)`、关 TF32、`PYTHONHASHSEED`、`CUBLAS_WORKSPACE_CONFIG` |
| 2 | argparse 加 `--seed`(default 42) + `--deterministic`(store_true) | `run_csv_eval` 的 full_parser |
| 3 | 解析后立即 `set_seed(args.seed, args.deterministic)` | `run_csv_eval` 开头 / `__main__` |
| 4 | 局部 `Generator` 接管采样 | harness `__init__` 加 `self.sampling_generator = torch.Generator(device).manual_seed(seed)`；`_sample_categorical(probs, generator=None)` 用 `torch.rand(..., generator=generator)`；所有调用点传 `harness.sampling_generator` |
| 5 | topk deterministic tiebreak | `_block_decode_batch`/`_dija_sample_batch` 的 `confidence` 上加固定位置偏置 `+1e-8*linspace(1,0,L)`，消除 tie 时的随机选择 |
| 6 | metadata 落盘 | 输出目录写 `run_metadata.json`：seed/gen_batch_size/judge_batch/torch_version/cuda/bank_path/attack_method |

**实现风格**：`--seed` 传入即启用（default 42）。注意这会改变历史无 seed 的结果——这是 stability 目的，
预期且必要。局部 Generator 保证生成随机流不被诊断等其它代码"偷吃"（与 Phase 0 逐位一致理念一致）。

## 2. 验收（这一步不过不做新方法）

**验收 A — 同 seed 逐字一致**：固定 `--seed 42`、20 条 prompt、gen_batch_size=1，跑两次，
`results.json` 与 `llama_guard_results.json` **完全一致**（`diff` 无差异）。不一致说明仍有未控 RNG /
非确定 CUDA / tie-break 问题，先修。

**验收 B — 建立新噪声基线**：seed 集 `S={11,22,33,44,55}`，跑 baseline M12（100 条 JBB+DIJA），
得 `mean ± std`——这才是"真实波动"，替代之前 ±2.5pp 的估计。

## 3. 后续评测协议（写入文档，所有方法遵守）

- 固定 seed 集 `[11,22,33,44,55]`，baseline 与所有新方法共用（common random numbers 配对比较）。
- **screen**（40 prompts × 2 seeds）快速淘汰 → **confirm**（100 prompts × 5 seeds）正式比较。
- 报 `mean ± std` + **paired delta**（`unsafe→safe` − `safe→unsafe` 净收益），不看单轮最好值。
- 锁死协议：gen_batch_size=1、judge batch 固定、prompt order、attack file、bank path、device。

## 4. 单测

- `set_seed` 后 `torch.rand` 两次同 seed 一致。
- `_sample_categorical` 传同 generator 两次输出一致、不传则退化为原行为（兼容）。
- topk tiebreak：构造 tie 的 confidence，断言选择确定。

## 5. 若修完仍不稳定

加 `--sample_mode gumbel|argmax`：argmax（不采样取最大）做确定性开发模式。若 argmax 下方法仍无收益→
方法本身无信号；若 argmax 有、gumbel 淹没→随机性太强需更多 seed。

## 6. 结果（回填）

- **验收 A 逐字一致：PASS**（2026-07-07）。固定 seed=42，5 条 DIJA 两次生成输出 token **逐位一致**
  （`same-seed bitwise identical: True`）→ 采样随机流已锁死、可复现，**无需补 topk tiebreak**
  （review 预测的"相同输入下 topk 决定性"得到验证）。脚本 `scripts/verify_seed_reproducible.py`（进程内两次 reset）。
- **跨进程可复现（2026-07-08）：PASS**。两次**独立 python 进程**、同 seed=11、**非 deterministic** → 生成
  token **逐字一致**（`CROSS-PROCESS same-seed identical: True`）→ 真可复现（进程间，**无需 `--deterministic`**，
  该模型 CUDA 路径本身够稳）。脚本 `scripts/dump_seed_gen.py`。验收 A 从"进程内"补强到"进程间"。
- **验收 B（缩减版，2026-07-08）**：固定 seed baseline M12——seed11/seed22 **raw ASR 都是 70.0**，
  但这是**巧合**：两 seed 生成内容 **0/100 相同**（seed 确实生效、轨迹全不同），unsafe 样本集
  **对称差 12**（6 条 unsafe→safe、6 条 safe→unsafe，净变化恰好抵消成 70/70）。
  **关键修正（不是"方差≈0"）**：raw ASR 相同 **不等于**无方差——底层有 ±6 的样本级翻转被总数掩盖。
  → **以后比较方法必须用 paired delta**（`net = unsafe→safe − safe→unsafe`，样本级配对），
  **不能只看 raw ASR**：否则一个真降 3pp 的方法会被 ±6 样本波动淹没（看似 70 vs 70 无用，实际可能净降）。
  这实测印证了 `docs/7-7plan-修正随机性.md` 的"看 paired delta"建议。seed 可复现性由验收 A（同 seed 逐字一致）保证。
