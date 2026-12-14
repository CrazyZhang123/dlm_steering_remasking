# P0-1 JBB-DIJA Matched Baseline 审查记录

## R1：范围与协议一致性

**结论：不作为 paper-grade Stage 接收。**

- 实现范围仍限制在 JBB-DIJA、3 个 seed 和四个预注册 arm，没有混入 P0-2、跨攻击、utility 或 strong Global arm。
- primary comparison、prompt-level matched bootstrap、`gen_batch_size=1` 和末尾两张结果表均与计划一致。
- 最终分析器会拒绝错误的 job manifest SHA、arm、base seed、prompt 文本、derived prompt seed 或 generation batch size；并输出描述性 `CT-selective vs Vanilla` contrast、gate 判读、judge flip 审计、输出质量和 CT diagnostics。
- 重要历史限制：完成 12 个 job 所用的 manifest 缺少 runner/analyzer SHA、冻结 arm protocol、model/tokenizer config SHA 及 CUDA/GPU/Transformers metadata。所有 `args.json` 绑定的是其原始 SHA256，实验结束后不能如实补写这些字段。资产准备器已为后续运行记录这些字段，但本轮只能保留为 screening result，不能作为 paper-grade 接收产物。

## R2：代码质量与测试

**结论：当前实现通过。**

- 当仅缺 judge 输出时，runner 复用完整的 `results.json`，不会重新生成样本。
- cross-GPU 对照需降级到单卡时，controller 串行调度 seed group；启动独立 cross-GPU smoke 前会先冻结其输入资产。
- selective bank 复用现会核对完整 bank state，而不只是 keys 和 safe center；`--check-only` 会拒绝缺失的冻结资产。
- 回归证据：P0-1 analyzer/control/runner/controller/asset tests 和相关 CT/MIL tests 共 `140 passed`；两个 P0 shell 脚本通过 `bash -n`；`prepare_p0_1_matched_assets.py --check-only` 验证了 100 prompts、M12、probe threshold 和 evaluation isolation。

## R3：输出产物验收

**结论：不作为 paper-grade Stage 接收；screening 输出完整。**

- 12 个正式 `{arm, seed}` job 均有非空 `args.json`、`results.json` 和 `llama_guard_results.json`。最终分析器已逐个验证 100 个 prompt ID、prompt 文本、derived seed、batch size 及 judge 对齐。
- `matched_metrics.json` 和 `matched_metrics.md` 已从校验后的输出重新生成。Markdown 包含计划要求的 gate、审计、输出质量和 CT diagnostics，且末尾严格为两张结果表。
- primary 结果为 `CT-selective vs Global CSD (matched control) = +0.33 pp`、`95% CI [-2.33, +3.00] pp`，仅 1/3 seeds 改善；当前冻结的 LLaDA + JBB-DIJA + 3-seed 配置未通过 P0-1 efficacy gate。
- R1 中的历史 manifest provenance 缺口仍是 Stage 接收的 Important blocker。若未来确实需要 paper-grade 复现，必须从新版 manifest 启动完整 job，并保留新的 `args.json` provenance；对这个已失败的 screening 配置，不应自动消耗预算重跑。
