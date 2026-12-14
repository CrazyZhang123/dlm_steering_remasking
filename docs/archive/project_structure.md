# 项目结构与文档分布

> 本文是仓库导航索引，不重复解释实验结论。阅读实验效果请优先看 `docs/experiment_summary.md`；追溯单次运行、原始日志和历史判断时，再按本文定位到 `docs/archive/` 与 `outputs/`。

## 1. 项目定位与主流程

本项目研究扩散语言模型（DLM）的安全生成：以 LLaDA 和 Dream 为推理对象，构造对比安全方向（CSD 或 CT-CSD bank），在去噪过程中实施 steering 和选择性 remask，并在 JailBreakBench、AdvBench、DIJA、PAP 等攻击/评测口径下以 ASR 和效用指标评估。

主流程如下：

```text
攻击/训练数据（data/、DIJA/）
  -> CSD / CT-CSD bank 构造（utils/make_*）
  -> LLaDA 或 Dream 推理（eval_*_steering.py）
  -> 生成产物（outputs/<experiment>/results.json）
  -> 安全评判（scripts/eval_llama_guard_local.py 等）
  -> 指标与结论（docs/experiment_summary.md、docs/archive/）
```

近期的 probe 路线在上述主链中增加了“真实生成收集 -> MIL probe 训练/校准 -> token 筛选或 remask”的支路；其方法与阶段性结果见 `docs/milguard_v2_methods_and_pipeline.md` 和 `docs/experiment_progress.md`。

## 2. 顶层目录

| 路径 | 角色 | 主要内容 | 使用提示 |
| --- | --- | --- | --- |
| `README.md` | 项目总入口 | 方法概述、论文级主结果、环境与基础命令 | 适合理解最初提出的框架；其表格不等同于全部本地复现实验。 |
| `eval_llada_steering.py` | LLaDA 主推理入口 | zeroshot/PAP/DIJA/prefix、steering、remask、轨迹控制、批量生成 | 大多数 LLaDA 实验最终都经由此入口。 |
| `eval_dream_steering.py` | Dream 主推理入口 | Dream 的对应推理与 steering | 与 LLaDA 路线相对独立。 |
| `utils/` | 核心方法与通用实现 | CSD/CT-CSD 构建、bank 路由、MIL probe、批处理、评测工具 | 方法构造与推理端共享的数据结构主要在这里。 |
| `scripts/` | 可执行工作流 | 数据准备、模型恢复、扫描编排、推理、评判、诊断和工具评估 | 带 `run_` 的脚本多是实验编排入口；长实验按项目约定从 tmux 启动。 |
| `tests/` | 自动化验证 | 推理、bank、probe、评判、脚本入口及轨迹控制测试 | 用于验证工程行为，不是实验结果来源。 |
| `data/` | 本地数据资产 | JBB/AdvBench 输入、HarmBench CSD 对、WildJailbreak 收集数据、MIL 数据集 | 数据集与大文件通常不纳入提交；以脚本和文档记录来源与构造方式。 |
| `outputs/` | 运行产物 | 每次推理的 `results.json`、判分 JSON、日志、bank、probe、诊断文件 | 已被 `.gitignore` 排除；这是恢复真实实验数字的首要证据。 |
| `models/` | 本地模型缓存/资产 | 本地模型相关文件 | 不作为代码或文档的版本化来源。 |
| `assets/` | 静态资料 | README 图示与方法材料 | 供项目说明使用。 |
| `docs/` | 项目知识库 | 当前结论、复现手册、计划、历史归档、周报 | 详见下一节。 |
| `DIJA/` | 第三方攻击项目 | DIJA 数据、攻击实现和 refined prompt 来源 | 不作为本项目实验入口；复现使用本仓库的评测脚本。 |
| `gpt-oss/` | 第三方/外部模型相关目录 | 外部工程与局部产物 | 不纳入本仓库主实现和实验结论。 |
| `.worktrees/`、`.claude/worktrees/` | 本地工作树 | 历史分支或隔离工作区快照 | 仅在追溯未合并实验或历史文档时阅读，不视为当前主线。 |

根目录的 `REPRODUCTION_SUMMARY.md` 和 `REPRODUCTION_PROGRESS.md` 是早期/特定复现过程记录；它们提供背景与问题定位，但当前实验比较应以 `docs/experiment_summary.md` 的统一口径为准。

## 3. 代码与实验入口分布

| 目标 | 首选入口 | 关联实现/脚本 |
| --- | --- | --- |
| 全局 CSD 构造 | `utils/make_csd_llada.py`、`utils/make_csd_dream.py` | `scripts/build_csd_harmful_pairs.py`、`utils/refusals.txt` |
| CT-CSD / category-aware CT-CSD bank | `utils/make_ct_csd_llada.py` | `utils/ct_csd_bank.py`、`scripts/run_ct_csd_m_scan_repeat.sh`、`scripts/run_stage3_category_ablation_queue.sh` |
| LLaDA 安全生成 | `eval_llada_steering.py` | `scripts/llada_steer.sh`、`scripts/run_infer_judge.sh`、各 `run_*` 扫描脚本 |
| Dream 安全生成 | `eval_dream_steering.py` | `scripts/dream_steer.sh` |
| Sure/Sorry 对照方向 | `utils/make_sure_sorry_csd_llada.py` | `scripts/run_sure_sorry_csd_scan.sh` |
| token selection / MIL probe | `utils/train_mil_token_probe_llada.py`、`utils/make_ct_csd_llada.py` | `scripts/build_mil_guard_dataset.py`、`scripts/recalibrate_mil_probe_llada.py`、`scripts/run_milguard_v2_pipeline.sh` |
| 轨迹控制与 span remask | `eval_llada_steering.py` | `scripts/run_trajectory_batch1_screen.sh`、`scripts/run_span_window_scan.sh`、`scripts/run_layer_scan.sh` |
| 安全与攻击评判 | `scripts/eval_llama_guard_local.py`、`scripts/eval_openai_compatible_judge.py` | `scripts/llama_guard.sh`、`scripts/eval_zeroshot_harmbench_two_metrics.sh` |
| 通用效用评估 | `utils/mmlu_eval.py`、`utils/MATH-500_eval.py`、`utils/test_rouge_score.py` | 对应 `scripts/*_eval.sh` |
| 模型恢复 | `scripts/restore_llada_model.py`、`scripts/restore_llama_guard_model.py` | 默认恢复到 `/dev/shm` 下的项目约定路径 |

## 4. 文档分层与权威性

文档按“当前结论 -> 可复现操作 -> 计划 -> 历史证据”分层。相同问题若在多份文档中出现，优先级从高到低如下。

| 层级 | 路径 | 内容与使用场景 | 是否作为当前结论来源 |
| --- | --- | --- | --- |
| 总入口 | `README.md` | 方法动机、项目概览、基础命令与论文级结果 | 仅作项目概览；本地阶段结论需与总表交叉核对。 |
| 当前实验总表 | `docs/experiment_summary.md` | 统一评测口径、ASR 主表、消融比较、已关闭方向、当前推荐 | 是。方法效果比较的首选来源。 |
| 当前进展/补充方法 | `docs/experiment_progress.md` | 近期 trajectory-control、MIL guard、数据收集等扩展的过程和结果 | 是，适合补充总表未展开的近期路线。 |
| 复现手册 | `docs/reproduction_runbook.md` | 模型准备、统一参数、实验入口、产物位置与读取方式 | 不是结果裁决来源；用于复跑和定位产物。 |
| 工程验收 | `docs/batch_inference_gpu_acceptance_log.md` | 批量推理吞吐、逐位等价性和硬件约束 | 只回答性能/可重复性问题，不进入 ASR 方法主表。 |
| 专题方法说明 | `docs/milguard_v2_methods_and_pipeline.md` | MIL Guard v2 数据、训练、校准、离线验证与流水线 | 专题实现和阶段结果的权威说明；与总表配合阅读。 |
| 阶段原始日志 | `docs/stage*.md`、`docs/steering_hparam_scan_log.md`、`docs/session_notes_*.md` | 仍保留在主目录的阶段记录、扫描明细和会话笔记 | 作为证据补充；若与总表不一致，以总表及实际 `outputs/` 复核。 |
| 周报 | `docs/weekly/` | 周期性的判断、证伪过程和下一步优先级 | 记录决策上下文，不替代最终数值总表。 |
| 计划 | `docs/plan/` | 假设、实验设计、退出标准、待执行方案 | 否。计划不证明实验已经完成或有效。 |
| 历史归档 | `docs/archive/` | 已被总表吸收的旧进度、日志、指标、历史计划 | 否。用于恢复时间线、具体运行证据和已废弃判断。 |
| 本地保留快照 | `docs/archive/local_preserved/` | 曾未提交的本地阶段日志/笔记副本 | 否。用于补齐本地现场；同主题优先信任当前总表。 |
| 工作流元文档 | `docs/superpowers/specs/`、`docs/superpowers/plans/` | 历史设计与执行计划 | 否。用于追踪“当时为何这样设计”。 |

`docs/README.md` 给出了推荐阅读顺序：先读 `docs/experiment_summary.md`，再读 `docs/reproduction_runbook.md`；需要原始时间线时进入 `docs/archive/`，需要查看当时意图时进入 `docs/plan/`。

## 5. 实验产物的目录约定

典型实验目录位于 `outputs/<experiment>/`，常见文件含义如下：

| 文件 | 含义 | 是否可用作结果证据 |
| --- | --- | --- |
| `results.json` | 完整生成结果与运行元数据 | 是，生成侧一手证据。 |
| `results.partial.json` | 断点续跑中的中间结果 | 仅用于恢复任务；不能替代完整结果。 |
| `llama_guard_results.json` | 本地 Llama-Guard 判分、unsafe 数和 ASR | 是，统一安全指标的直接证据。 |
| `judge.log` / `run.log` | 推理或评判日志 | 是，适合确认命令、参数、耗时和失败症状。 |
| `ct_csd_diagnostics.json` | bank 路由、激活、方向等诊断 | 是，解释机制行为的辅助证据。 |
| `trajectory_diagnostics.json` | ban/span/轨迹控制诊断 | 是，轨迹控制实验的辅助证据。 |
| `mil_remask_stats.json` | MIL remask 的轮数、改写 token 等统计 | 是，验证机制是否实际触发。 |
| `ct_csd_bank.pt`、`*.pt` | bank、probe、向量等二进制模型产物 | 间接证据；需与同目录 JSON、日志和构建命令共同解释。 |

实验目录命名通常编码方法和变量，例如 `jbb_dija_ct_csd_m12_*`、`jbb_dija_split_csd_*`、`jbb_dija_milguard_*`、`b1_span_w*`。命名可用于建立候选实验清单，但最终配置和结果必须从 JSON/日志确认，不能只按目录名推断。

## 6. 后续整理建议

1. 写“当前最佳方法”时，以 `docs/experiment_summary.md` 的统一 ASR 口径为主，并回链到对应 `outputs/` 的结果与判分文件。
2. 写“为什么做/为何放弃”时，先查 `docs/plan/`、`docs/weekly/` 和 `docs/archive/`，避免把计划中的预期误写成已验证结论。
3. 对 Git 历史中已删除或迁移的路线，结合 commit diff、旧工作树和归档文档恢复，不以当前代码是否存在判断其是否做过。
4. 将事实、基于证据的推测和未知情况分开标注；`outputs/` 被忽略且可能随本地环境变化，引用时需写明文件路径和评测口径。

