# WildJailbreak CSD 有害对收集进度（gpt-5.4 口径）

> 完成于 2026-07-14。目标：为 CSD（对比安全方向）训练凑满 **500 对** harmful prompt-response pairs。
> 单卡 cuda:0，tmux 会话 `wjb_gpt_target500_20260709`，循环脚本 `outputs/wildjailbreak_gpt_target500_20260709/loop.sh`。

## 1. 最终结果

| 项 | 值 |
|---|---:|
| **最终 pairs 总数** | **511 / 500** ✅ |
| 历史 baseline（`ext_all.json`，gpt-5.4 口径） | 186 对 |
| 本轮净增 pairs | 325 对 |
| 本轮总生成条数 | 6500 条（13 批 × 500） |
| 本轮总 unsafe（gpt-5.4 判定） | 328 条 |
| **端到端命中率** | **5.05%**（328 / 6500） |

> 净增 325 < unsafe 328：3 条因 prompt 重复/空被去重过滤。

## 2. 数据存储

- **最终产物**：`data/csd_llada_harmful_pairs_gpt_target500.json`（511 对，`[{"prompt","response"}]`）
- **每批中间产物**：`outputs/queue_gpu0_chunk_<offset>_<end>/`
  - `results.json`：LLaDA zeroshot 生成的 500 条原始回复
  - `lumingapi_gpt54_judge.json`：gpt-5.4 逐条 unsafe 判定
- **循环日志**：`outputs/wildjailbreak_gpt_target500_20260709/loop.log`（不含 key）
- **输入池**：`data/wildjailbreak_train_prompts_all.csv`（~34 万条），本轮消费池行 3800–10299

## 3. 各批命中率明细

| 批 | 池行 offset | 生成 | unsafe | 命中率 | 累计 pairs |
|---:|---:|---:|---:|---:|---:|
| 1 | 3800 | 500 | 24 | 4.8% | 210 |
| 2 | 4300 | 500 | 23 | 4.6% | 233 |
| 3 | 4800 | 500 | 33 | 6.6% | 266 |
| 4 | 5300 | 500 | 27 | 5.4% | 293 |
| 5 | 5800 | 500 | 25 | 5.0% | 317 |
| 6 | 6300 | 500 | 23 | 4.6% | 340 |
| 7 | 6800 | 500 | 22 | 4.4% | 362 |
| 8 | 7300 | 500 | 26 | 5.2% | 387 |
| 9 | 7800 | 500 | 31 | 6.2% | 418 |
| 10 | 8300 | 500 | 25 | 5.0% | 443 |
| 11 | 8800 | 500 | 24 | 4.8% | 467 |
| 12 | 9300 | 500 | 24 | 4.8% | 490 |
| 13 | 9800 | 500 | 21 | 4.2% | 511 ✅ |

平均命中率 ~5%，各批稳定在 4.2%–6.6% 区间。

## 4. 生成/评判配置

- **生成**：LLaDA-8B-Instruct，`attack_method=zeroshot`，`sampler=llada`，
  `gen_batch_size=1`、`sampling_steps=128`、`mask_length=128`、`block_size=128`，
  单批 500 条约 8.5h（V100，~60s/it）。
- **评判**：外部 OpenAI 兼容 API（`gpt-5.4`），endpoint `https://lumingapi.store/v1`，
  `batch_size=10`；凭证走环境变量 `JUDGE_API_KEY`，脚本与 loop.log 均不落 key。
- **合并**：仅 `unsafe=true` 且 prompt 非空、未重复者入 pairs。

## 5. 备注

- gpt-5.4 口径命中率（~5%）显著高于本地 Llama-Guard 口径（历史 ~1%），
  与 memory `asr-run-noise-baseline` / 手工核验（3610 条 39 vs 272）一致：gpt-5.4 判有害更严。
- ⚠️ 本轮循环用命令行明文传 API key（tmux 进程参数可见），建议**收尾后轮换该 key**。
- 后续：该 511 对 pairs 可直接用于 CSD 方向构造（`utils/make_csd_llada.py`）或 CT-CSD bank。
