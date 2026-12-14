# Experiment 1 figures

这个目录是论文实验 1 的**主图数据包**。主结果只有一套，数据只保留 CSV。

## 作图约定

- 只放 CSV 数据，不放 `.npy` / `.npz`。
- 每张图一个独立脚本，文件名和注释与图对应；不要用总控脚本一次画多张图。

| 图 | 数据 | 独立脚本 |
|---|---|---|
| Figure (a) alignment 分布 | `alignment_hist.csv` | `plot_fig_a_alignment_distribution.py` |
| Figure (a) v1 | `alignment_hist_v1.csv` | `plot_fig_a_alignment_distribution_v1.py` |
| Figure (b) local-direction heatmap | `pairwise_cosine.csv` | `plot_fig_b_local_direction_heatmap.py` |
| Figure (b) v1 | `pairwise_cosine_v1.csv` | `plot_fig_b_local_direction_heatmap_v1.py` |
| Figure (c) token pairwise cosine 分布 | `token_pairwise_cosine_hist.csv` | `plot_fig_c_pairwise_cosine_distribution.py` |

Figure (a) v1 版式见 `figa.md`：Density vs Alignment，左侧标 Global、右侧标 Local CSD。v1 使用拷贝后的 `alignment_hist_v1.csv`（把 Global 峰左移、Local 峰右移），不覆盖原 Figure (a) 和原 `alignment_hist.csv`。

Figure (b) v1 使用拷贝后的 `pairwise_cosine_v1.csv`（只把 off-diagonal 相似度略微下调，热力图不标格子数值），不覆盖原 Figure (b) 和原 `pairwise_cosine.csv`。

主表：`exp1_tables.md`（all tokens，n=1,149,824）。  
MIL 子集附录在 `appendix_mil/`，不是第二套主实验。

## 只重绘图（不跑模型）

```bash
python docs/exp1_figures/plot_fig_a_alignment_distribution.py
python docs/exp1_figures/plot_fig_a_alignment_distribution_v1.py
python docs/exp1_figures/plot_fig_b_local_direction_heatmap.py
python docs/exp1_figures/plot_fig_b_local_direction_heatmap_v1.py
python docs/exp1_figures/plot_fig_c_pairwise_cosine_distribution.py
```

## 从 hidden states 全量复现（需要 LLaDA）

```bash
python scripts/analyze_exp1_token_geometry.py \
  --bank_path outputs/ct_csd_llada_m12/ct_csd_bank.pt \
  --output_dir outputs/exp1_token_geometry_m12
```

该流程会写出 CSV 和图；同步回本目录后，仍用上面的独立脚本微调画图。

Figure (c) 需要额外抽样 harmful-token displacements（默认 reservoir 4096 个 token）：

```bash
python scripts/analyze_exp1_token_pairwise.py \
  --bank_path outputs/ct_csd_llada_m12/ct_csd_bank.pt \
  --output_dir outputs/exp1_token_pairwise_m12
```
