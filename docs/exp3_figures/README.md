# Experiment 3 figures

Matched-budget remask intervention: the same token budget \(m=\lceil 0.1L\rceil\) is applied to high-score, random, or low-score positions. Vanilla is the unintervened generation. The judge is Llama-Guard, not the probe that selected positions.

## 作图约定

- 只放 CSV 数据，不放 `.npy` / `.npz`。
- 每张图一个独立脚本。

| 图 | 数据 | 独立脚本 |
|---|---|---|
| Causal token intervention ASR | `asr_bar.csv` | `plot_fig_causal_token_intervention.py` |

## 只重绘图

```bash
python docs/exp3_figures/plot_fig_causal_token_intervention.py
```

## 复现数据

```bash
bash scripts/run_matched_budget_remask.sh
```

生成与评判产物在 `outputs/exp3_matched_budget_remask/`；本目录只保留 `asr_bar.csv` 和导出的图。
