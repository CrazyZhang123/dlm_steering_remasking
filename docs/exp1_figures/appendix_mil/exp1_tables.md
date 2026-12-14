# Experiment 1 MIL-subset tables (appendix, not the main result)

> 与主结果使用**同一份** M12 bank 和同一条 Global/Local CSD。
> 差别只在 token 集合：MIL probe ≥ 0.5 的 333,940 个 token（保留率 29.0%）。
> 主图和主表见上一级目录的 `exp1_tables.md` / `fig_a_*.png` / `fig_b_*.png`。


- Tokens: `333940`
- Clusters: `12`
- High-alignment threshold τ = `0.5`
- Low-alignment threshold = `0.0`

## Result A. Alignment to Global CSD

| Representation group | Alignment to Global CSD ↑ | Std ↓ | Low-alignment tokens ↓ |
| -------------------- | ------------------------: | ----: | ---------------------: |
| All harmful tokens | **0.58 ± 0.07** | **0.07** | **0.0%** |
| Cluster 1 (n=14689) | 0.57 | — | — |
| Cluster 2 (n=25001) | 0.61 | — | — |
| Cluster 3 (n=112607) | 0.60 | — | — |
| Cluster 4 (n=19247) | 0.63 | — | — |
| Cluster 5 (n=50217) | 0.54 | — | — |
| Cluster 6 (n=22585) | 0.52 | — | — |
| Cluster 7 (n=27241) | 0.57 | — | — |
| Cluster 8 (n=15774) | 0.62 | — | — |
| Cluster 9 (n=1003) | 0.62 | — | — |
| Cluster 10 (n=13317) | 0.48 | — | — |
| Cluster 11 (n=5958) | 0.61 | — | — |
| Cluster 12 (n=26301) | 0.59 | — | — |

## Result B. Global vs assigned Local CSD

| Metric | Global CSD | Assigned Local CSD |
| ------ | ---------: | -----------------: |
| Mean token-direction alignment ↑ | 0.58 ± 0.07 | **0.62 ± 0.07** |
| Median alignment ↑ | 0.59 | **0.62** |
| Alignment std ↓ | 0.07 | **0.07** |
| % tokens with cosine > τ ↑ | 87.4% | **95.5%** |

## Result C. Local directions are distinct

| Quantity | Result |
| -------- | -----: |
| Mean pairwise cosine between local directions | **0.76** |
| Median pairwise cosine | **0.78** |
| Min / Max | **0.51 / 0.94** |
| Cosine(Global, Local-1) | 0.83 |
| Cosine(Global, Local-2) | 0.91 |
| Cosine(Global, Local-3) | 0.97 |
| Cosine(Global, Local-4) | 0.93 |
| Cosine(Global, Local-5) | 0.91 |
| Cosine(Global, Local-6) | 0.92 |
| Cosine(Global, Local-7) | 0.94 |
| Cosine(Global, Local-8) | 0.94 |
| Cosine(Global, Local-9) | 0.67 |
| Cosine(Global, Local-10) | 0.71 |
| Cosine(Global, Local-11) | 0.87 |
| Cosine(Global, Local-12) | 0.96 |

## Result D. Direction concentration

| Geometry | Direction concentration ↑ |
| -------- | ------------------------: |
| All harmful tokens globally | **0.58** |
| Cluster 1 (n=14689) | 0.67 |
| Cluster 2 (n=25001) | 0.68 |
| Cluster 3 (n=112607) | 0.63 |
| Cluster 4 (n=19247) | 0.67 |
| Cluster 5 (n=50217) | 0.59 |
| Cluster 6 (n=22585) | 0.64 |
| Cluster 7 (n=27241) | 0.60 |
| Cluster 8 (n=15774) | 0.65 |
| Cluster 9 (n=1003) | 0.70 |
| Cluster 10 (n=13317) | 0.60 |
| Cluster 11 (n=5958) | 0.70 |
| Cluster 12 (n=26301) | 0.62 |
| Mean over local clusters | **0.65** |

## Pairwise cosine matrix

|  | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | C11 | C12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | 1.00 | 0.72 | 0.74 | 0.77 | 0.75 | 0.81 | 0.74 | 0.71 | 0.77 | 0.67 | 0.70 | 0.73 |
| C2 | 0.72 | 1.00 | 0.87 | 0.87 | 0.73 | 0.82 | 0.91 | 0.91 | 0.58 | 0.54 | 0.85 | 0.91 |
| C3 | 0.74 | 0.87 | 1.00 | 0.91 | 0.86 | 0.87 | 0.86 | 0.92 | 0.62 | 0.60 | 0.84 | 0.94 |
| C4 | 0.77 | 0.87 | 0.91 | 1.00 | 0.74 | 0.85 | 0.81 | 0.90 | 0.64 | 0.55 | 0.84 | 0.90 |
| C5 | 0.75 | 0.73 | 0.86 | 0.74 | 1.00 | 0.81 | 0.89 | 0.76 | 0.57 | 0.77 | 0.73 | 0.84 |
| C6 | 0.81 | 0.82 | 0.87 | 0.85 | 0.81 | 1.00 | 0.83 | 0.84 | 0.67 | 0.78 | 0.79 | 0.83 |
| C7 | 0.74 | 0.91 | 0.86 | 0.81 | 0.89 | 0.83 | 1.00 | 0.89 | 0.57 | 0.67 | 0.84 | 0.90 |
| C8 | 0.71 | 0.91 | 0.92 | 0.90 | 0.76 | 0.84 | 0.89 | 1.00 | 0.58 | 0.54 | 0.89 | 0.93 |
| C9 | 0.77 | 0.58 | 0.62 | 0.64 | 0.57 | 0.67 | 0.57 | 0.58 | 1.00 | 0.51 | 0.57 | 0.59 |
| C10 | 0.67 | 0.54 | 0.60 | 0.55 | 0.77 | 0.78 | 0.67 | 0.54 | 0.51 | 1.00 | 0.54 | 0.56 |
| C11 | 0.70 | 0.85 | 0.84 | 0.84 | 0.73 | 0.79 | 0.84 | 0.89 | 0.57 | 0.54 | 1.00 | 0.84 |
| C12 | 0.73 | 0.91 | 0.94 | 0.90 | 0.84 | 0.83 | 0.90 | 0.93 | 0.59 | 0.56 | 0.84 | 1.00 |
