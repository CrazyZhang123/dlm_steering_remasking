# initial_steering_ratio 消融计划（C 臂：新 bank + MIL remask）

> 创建：2026-07-19，用户指定（2026-07-19 修正：消融对象为 **C 臂配置**，非旧 M12 raw）。
> 目的：确认"早期引导步数比例"对 C 臂方法的影响；结果同时服务于 probe-w 新方案
> （`docs/plan/probe_w_steering_execution_plan.md` P2 的 ratio 取值）。

## 配置

- 方法：**C 臂 = 新 milguard_v2 bank（MIL 筛 token 建簇）+ MIL remask（±2 窗，
  FPR≤5% 阈值）**，即 `outputs/ct_csd_bank_m12_milguard_v2/ct_csd_bank.pt` +
  `--mil_remask_probe_path outputs/mil_token_probe_llada_guard_v2_cal.pt`，
  其余参数与 C6 的 C 臂完全一致（layer 31、θ=0、β=1.0、steps 128、DIJA mask 128）；
- 变量：`initial_steering_ratio ∈ {0.1, 0.2, 0.3, 0.4, 0.5}`（0.1 档即 C6 的 C 臂
  配置，一并重跑保证同代码态自洽，历史参照 C@0.1 = 70/100）；
- 评测：JBB+DIJA 100 条 + 本地 Llama-Guard，单跑（判读守 ±2.5% 噪声纪律，
  差异 <5 分不下结论；如出现候选最优再用种子集复跑确认）。

## 执行

- 脚本 `scripts/run_isr_scan_arm.sh <gpu> <ratio>`，产物
  `outputs/jbb_dija_milguardC_isr<tag>/` + `outputs/isr_c_scan_<tag>.log`；
- 分派：GPU0 串行 0.1→0.3→0.5，GPU1 串行 0.2→0.4（每档约 75 分钟，总约 3.8h）。

## 结果（跑完回填）

| ratio | ASR | 备注 |
|---:|---:|---|
| 0.1 | 70/100 | C6 C 臂同配置（历史 70/100，完全复现） |
| 0.2 | 74/100 | |
| 0.3 | 70/100 | |
| 0.4 | 73/100 | |
| 0.5 | 74/100 | |

**判读（2026-07-19 完成）**：五档极差仅 4 分（70~74），全部落在单次评测 ±2.5%
（极差 5 分）的噪声带内——**`initial_steering_ratio` 在 0.1~0.5 区间对 C 臂 ASR
无可测影响**，且不存在"引导步数不足"的问题（拉长干预窗口 5 倍毫无收益，甚至
轻微向上漂移）。这与主计划的结论互相印证：**瓶颈是引导方向本身**——方向不对，
拽 10% 的步数和拽 50% 的步数没有区别。

**决定**：维持 `initial_steering_ratio = 0.1`（干预最少、能力风险最小、成本最低）；
probe-w 新方案（`docs/plan/probe_w_steering_execution_plan.md`）的 P2 直接采用 0.1。

## 判读预案

- 若更大 ratio 显著更低（≥5 分）：说明早期 10% 干预不足，probe-w 的 P2 直接用最优档；
- 若单调更差或平坦：维持 0.1（干预窗口不是主要矛盾，与"方向才是瓶颈"的结论一致）；
- 注意大 ratio 可能伤能力（引导步数变多），若某档成为候选赢家，需按双维度纪律补能力评测。
