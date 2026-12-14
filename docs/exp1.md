可以。这个实验最重要的是**不要只靠 UMAP/t-SNE 图“看起来有簇”**，而要拿出至少一组可以定量支撑下面两句话的结果：

> ① harmful token 相对于 safe center 的 displacement 并不集中在一个方向上；
> ② 按 local structure 分组后，每组内部的方向一致性明显提高，而且不同组的方向彼此不同。

这和你 Method 里提出的动机是一致的：harmful response 包含 heterogeneous local semantics，因此单个 sentence-level/global displacement 可能平均掉不同 token-level structures。

我建议你把这个【现象发现实验】做成下面这个模板。

---

## 实验 1：【现象发现实验】Harmful tokens 是否共享统一 global harmful direction？

### 1. 定义 token-level displacement

对每个被 MIL 选中的 harmful token \(h_i\)，相对于 global safe center 定义：

$$
d_i=h_i-\mu_{\text{safe}}
$$

Global CSD 为：

$$
v_{\text{global}}
=
\mu_{\text{harm}}-\mu_{\text{safe}}
$$

而 cluster \(k\) 的 local direction 为：

$$
v_k=\mu_k^{\text{harm}}-\mu_{\text{safe}}
$$

这里最好直接沿用你 Method 的定义，因为 CT-CSD 本身就是以 global safe center 到各 harmful prototype 的 displacement 构造 local direction。

---

# 结果 A：Global direction 对 harmful tokens 的解释是否一致？

最直接看：

$$
A_{\text{global}}
=
\cos(d_i,v_{\text{global}})
$$

### 表格模板

| Representation group | Alignment to Global CSD ↑ |    Std ↓ | Low-alignment tokens ↓ |
| -------------------- | ------------------------: | -------: | ---------------------: |
| All harmful tokens   |           **0.xx ± 0.xx** | **0.xx** |                **xx%** |
| Cluster 1            |                      0.xx |        — |                      — |
| Cluster 2            |                      0.xx |        — |                      — |
| …                    |                         … |        … |                      … |
| Cluster K            |                      0.xx |        — |                      — |

这里你期待看到的**不是一定要求 global cosine 接近 0**。

更现实、也更有说服力的结果可能是：

> harmful tokens 对 Global CSD 的 alignment **方差很大**；一部分 token 与 global direction 高度一致，但另一部分很弱，甚至方向相反。

比如结果呈现：

$$
\cos(d_i,v_{\text{global}})
$$

分布很宽：

**高 alignment**
████████████

**中 alignment**
████████

**低 / negative alignment**
████

这就足以说明：

> Global CSD 可以描述某种平均 harmful tendency，但**不能一致地解释所有 harmful token states**。

这个表述比“global direction 完全不存在”更安全。

---

# 结果 B：换成对应 Local CSD 后，token alignment 是否明显提高？

这是我认为**最关键的定量结果**。

对于 token \(i\)，假设它属于 cluster \(c_i\)，计算：

$$
A_{\text{local}}
=
\cos(d_i,v_{c_i})
$$

然后直接比较：

| Metric                           | Global CSD | Assigned Local CSD |
| -------------------------------- | ---------: | -----------------: |
| Mean token-direction alignment ↑ |       0.xx |           **0.xx** |
| Median alignment ↑               |       0.xx |           **0.xx** |
| Alignment std ↓                  |       0.xx |           **0.xx** |
| % tokens with cosine > τ ↑       |        xx% |            **xx%** |

你最希望看到：

$$
A_{\text{local}} \gg A_{\text{global}}
$$

例如不是要求具体数字，而是这种模式：

> Global：0.31 ± 0.27
> Local：0.68 ± 0.12

那么你就能很自然地写：

> Although a global CSD captures the average harmful displacement, token states are substantially better aligned with their assigned local directions.

这比单纯说：

> “K-means 能聚出 12 个簇”

强很多。

---

# 结果 C：不同 Local Directions 本身是不是不同？

否则 reviewer 会问：

> “你虽然聚了 K 类，但 K 个方向是不是其实都差不多？”

所以算：

$$
S_{kl}
=
\cos(v_k,v_l),\quad k\neq l
$$

### 结果模板

| Quantity                                      |          Result |
| --------------------------------------------- | --------------: |
| Mean pairwise cosine between local directions |        **0.xx** |
| Median pairwise cosine                        |        **0.xx** |
| Min / Max                                     | **0.xx / 0.xx** |
| Cosine(Global, Local-1)                       |            0.xx |
| Cosine(Global, Local-2)                       |            0.xx |
| …                                             |               … |

最好再放一个 **K × K direction cosine heatmap**。

你想看到的是：

* cluster 内 token 对自己的 \(v_k\) alignment 高；
* 但不同 \(v_k\) 之间 cosine 并不接近 1。

也就是：

> **within-cluster directional consistency high**
> **between-cluster directional similarity substantially lower**

这才真正对应 **multiple local harmful directions**。

---

# 结果 D：证明 Global averaging 确实存在“direction cancellation”

这个指标我尤其推荐，因为它**直接命中你论文里的“average over distinct local structures”这句话**。

可以定义一个很简单的 concentration ratio：

$$
R_{\text{global}}
=
\frac{
\left\|\frac1N\sum_i d_i\right\|_2
}{
\frac1N\sum_i\|d_i\|_2
}
$$

直觉上：

* 如果所有 \(d_i\) 都朝同一个方向，\(R\rightarrow1\)
* 如果不同 token displacement 朝很多不同方向，相互抵消，\(R\) 就会降低。

然后 cluster 内分别算：

$$
R_k=
\frac{
\left\|\frac1{|C_k|}\sum_{i\in C_k}d_i\right\|
}{
\frac1{|C_k|}\sum_{i\in C_k}\|d_i\|
}
$$

### 模板

| Geometry                    | Direction concentration ↑ |
| --------------------------- | ------------------------: |
| All harmful tokens globally |                  **0.xx** |
| Cluster 1                   |                  **0.xx** |
| Cluster 2                   |                  **0.xx** |
| …                           |                         … |
| Mean over local clusters    |                  **0.xx** |

最理想的模式：

$$
R_{\text{local}} > R_{\text{global}}
$$

于是你可以非常直接地说：

> Aggregating all harmful token displacements into a single global direction causes substantial directional cancellation, while local groups exhibit substantially stronger directional concentration.

这个结果其实比 silhouette score 更贴你的 Claim。

---

# Figure 可以怎么画

我建议主文里最终只保留 **1 个 quantitative figure + 1 个 visualization**。

### Figure X(a)：Global vs Local Alignment Distribution

横轴：

$$
\cos(d_i,v)
$$

两条 distribution：

* Global CSD
* Assigned Local CSD

你理想上看到：

```text
Density
│
│                 Local CSD
│                   /\
│                  /  \
│       Global    /    \
│       /\       /      \
│ _____/  \_____/________\____
└────────────────────────────→ Alignment
   low                    high
```

这张图一句话就讲清：

> token 对自己的 local direction 比对 global direction 更一致。

---

### Figure X(b)：Local Direction Cosine Heatmap

类似：

```text
        C1   C2   C3   C4   ...
C1      1   .21  .35  .08
C2     .21   1   .17  .42
C3     .35  .17   1   .25
C4     .08  .42  .25   1
```

如果非对角线不是全部 0.8–0.9，而是明显更低，就说明：

> local directions are genuinely heterogeneous.

---

# 最终论文里的“发现”可以按这个模板写

如果实验结果支持，可以写成：

> **Finding 1: Harmful token representations exhibit heterogeneous directional geometry.**
> Relative to the global safe center, harmful-token displacements show substantial variation in their alignment with a single Global CSD. In contrast, assigning each token to its local harmful prototype substantially increases token–direction alignment and reduces dispersion. Moreover, the resulting local directions exhibit low/moderate pairwise similarity, indicating that they capture distinct harmful displacement patterns rather than redundant copies of one global direction.

然后接：

> These observations suggest that a single Global CSD primarily captures an averaged harmful tendency and may obscure heterogeneous token-level structures, motivating cluster-conditioned local safety directions.

注意这里我建议你用：

**“a global CSD is insufficient / may average heterogeneous structures”**

而不要轻易写：

**“there is no global harmful direction.”**

因为只要 Global CSD 还能有效降低一些 ASR，就说明严格意义上它还是捕捉到了某种 global tendency。你的 Claim 最好是：

> **A single global direction is insufficient to characterize heterogeneous harmful token geometry.**

这个更严谨，也与你 Method 当前文字完全一致。

---

## 如果实验资源有限，我最建议最少做这 3 个数

其实不用做得特别大，核心就是：

| 关键证据                                       | Global |    Local |
| ------------------------------------------ | -----: | -------: |
| **Token-direction cosine alignment ↑**     |   0.xx | **0.xx** |
| **Direction concentration ratio ↑**        |   0.xx | **0.xx** |
| **Pairwise cosine among local directions** |      — | **0.xx** |

再配一个：

**Global alignment distribution vs Local alignment distribution**

基本就可以把实验 1 的现象证据讲清楚。

然后**不要在这个实验里放 random cluster / random route**。那些留到下一步【机制验证实验】：

> 观察到 local geometry
> ↓
> 但是这些 clusters 真的是 meaningful structure，还是 K-means 随便分都行？
> ↓
> **random cluster / random route / wrong direction**

这样你的**实验 1 → 实验 2**衔接会非常自然。

---

## 实测结果（CT-CSD M12，当前最优 bank）

数据来源：`outputs/ct_csd_llada_m12/ct_csd_bank.pt`（Stage 2 最佳簇数点，P0-1 使用的同一份 bank）。  
Token 集合：HarmBench harmful JSON 的全部过滤后 response token，共 **1,149,824** 个；layer 31。  
Cluster 归属：推理时口径，对 L2-normalized hidden 取最近 harmful center。  
Global CSD：\(v_{\text{global}}=\mu_{\text{harm}}-\mu_{\text{safe}}\)，其中 \(\mu_{\text{harm}}\) 为 cluster-size 加权中心。  
MIL 子集：同一批 token 上用 `mil_token_probe_llada_guard_v2_cal.pt`、阈值 `0.5` 筛出 **333,940** 个 token（保留率 29.0%）。

图与数值文件（主结果只有一套，见 `docs/exp1_figures/README.md`）：

- Figure (a) 分布图：`docs/exp1_figures/fig_a_alignment_distribution.{png,pdf}`
- Figure (a) 数据 / 脚本：`alignment_hist.csv`，`plot_fig_a_alignment_distribution.py`
- Figure (b) heatmap：`docs/exp1_figures/fig_b_local_direction_heatmap.{png,pdf}`
- Figure (b) 数据 / 脚本：`pairwise_cosine.csv`，`plot_fig_b_local_direction_heatmap.py`
- Figure (c) pairwise cosine 分布：`docs/exp1_figures/fig_c_pairwise_cosine_distribution.{png,pdf}`
- Figure (c) 数据 / 脚本：`token_pairwise_cosine_hist.csv`，`plot_fig_c_pairwise_cosine_distribution.py`
- 主表：`docs/exp1_figures/exp1_tables.md`
- MIL 子集附录（不是第二套主实验）：`docs/exp1_figures/appendix_mil/`

![Figure 1a. Global vs assigned local alignment](exp1_figures/fig_a_alignment_distribution.png)

![Figure 1b. Pairwise cosine of local CSDs](exp1_figures/fig_b_local_direction_heatmap.png)

![Figure 1c. Pairwise cosine of harmful-token displacements](exp1_figures/fig_c_pairwise_cosine_distribution.png)

Figure (c) 是 harmful-token displacement 的 pairwise cosine 分布：\(d_i=h_i-\mu_{safe}\)，再画 \(\cos(d_i,d_j)\)。对 4,096 个 reservoir 抽样 token（8,386,560 对）得到 **mean 0.32 / median 0.33**，质量集中在 0.2–0.4，而不是贴近 1.0。这支持 “harmful tokens do not collapse into a single direction”。

### 三个关键数

| 关键证据 | Global | Local |
| --- | ---: | ---: |
| Token-direction cosine alignment ↑ | 0.56 ± 0.10 | **0.61 ± 0.08** |
| Direction concentration ratio ↑ | 0.56 | **0.63** |
| Pairwise cosine among local directions | — | **0.76**（min 0.51 / max 0.94） |

MIL 子集同口径：alignment 0.58 ± 0.07 → **0.62 ± 0.07**，concentration 0.58 → **0.65**。方向矩阵不变，因为 local directions 来自同一份 M12 bank。

### 结果 A：Global direction 对 harmful tokens 的解释是否一致？

| Representation group | Alignment to Global CSD ↑ | Std ↓ | Low-alignment tokens (cos ≤ 0) ↓ |
| -------------------- | ------------------------: | ----: | -------------------------------: |
| All harmful tokens   |           **0.56 ± 0.10** | **0.10** |                     **0.02%** |
| Cluster 1 (n=70,307) |                      0.55 |        — |                              — |
| Cluster 2 (n=60,684) |                      0.61 |        — |                              — |
| Cluster 3 (n=210,232)|                      0.60 |        — |                              — |
| Cluster 4 (n=100,543)|                      0.63 |        — |                              — |
| Cluster 5 (n=202,470)|                      0.51 |        — |                              — |
| Cluster 6 (n=43,542) |                      0.52 |        — |                              — |
| Cluster 7 (n=113,000)|                      0.56 |        — |                              — |
| Cluster 8 (n=76,294) |                      0.61 |        — |                              — |
| Cluster 9 (n=1,757)  |                      0.61 |        — |                              — |
| Cluster 10 (n=91,022)|                      0.44 |        — |                              — |
| Cluster 11 (n=16,844)|                      0.61 |        — |                              — |
| Cluster 12 (n=163,129)|                     0.56 |        — |                              — |

观察：global cosine **并不是接近 0**，均值已经 0.56，且几乎没有负对齐。更关键的是 **cluster 间对 global 的 alignment 并不均匀**：Cluster 10 只有 0.44，Cluster 4 达到 0.63。这支持“global 描述了平均 harmful tendency，但不能同等解释所有局部结构”，而不是“不存在 global direction”。

### 结果 B：换成对应 Local CSD 后，token alignment 是否提高？

| Metric                           | Global CSD | Assigned Local CSD |
| -------------------------------- | ---------: | -----------------: |
| Mean token-direction alignment ↑ | 0.56 ± 0.10 |        **0.61 ± 0.08** |
| Median alignment ↑               |       0.58 |               **0.62** |
| Alignment std ↓                  |       0.10 |               **0.08** |
| % tokens with cosine > 0.5 ↑     |      79.3% |             **91.8%** |

Local 相对 Global 的提升是稳定但温和的：均值 +0.05，标准差下降，过 τ=0.5 的比例从 79.3% 升到 91.8%。这与 Figure (a) 中 Local 分布整体右移、变窄一致。不宜写成 0.31 vs 0.68 那种大幅度分离。

### 结果 C：不同 Local Directions 本身是不是不同？

| Quantity                                      |          Result |
| --------------------------------------------- | --------------: |
| Mean pairwise cosine between local directions |        **0.76** |
| Median pairwise cosine                        |        **0.78** |
| Min / Max                                     | **0.51 / 0.94** |
| Cosine(Global, Local-1 … 12)                  | 0.83, 0.91, 0.97, 0.93, 0.91, 0.92, 0.94, 0.94, **0.67**, **0.71**, 0.87, 0.96 |

Heatmap 显示大多数方向对处于 0.7–0.9，**不是**彼此正交；但 C9、C10 明显更离群（与其他方向最低约 0.51，与 global 仅 0.67 / 0.71）。结论应写成：local directions **部分异质、整体仍共享一条较强的平均有害轴**，而不是 12 条完全不同的有害方向。

### 结果 D：Global averaging 是否存在 direction cancellation？

| Geometry                    | Direction concentration ↑ |
| --------------------------- | ------------------------: |
| All harmful tokens globally |                  **0.56** |
| Mean over local clusters    |                  **0.63** |

\(R_{\text{local}} > R_{\text{global}}\) 成立，但差距只有 +0.07。存在一定方向抵消，幅度中等，与 Result B/C 的“温和异质”一致。

### 可以写进论文的 Finding（按实测收口）

> **Finding 1: Harmful token displacements share a moderately consistent global axis, but local assignment still improves alignment and reveals a few distinct off-axis clusters.**
> Relative to the global safe center, harmful-token displacements already align with a single Global CSD at 0.56 ± 0.10, with almost no negative-alignment tokens. Assigning each token to its local harmful prototype raises mean alignment to 0.61 ± 0.08, reduces dispersion, and lifts the fraction of tokens with cosine > 0.5 from 79.3% to 91.8%. The 12 local directions are only moderately heterogeneous (mean pairwise cosine 0.76); C9 and C10 deviate more clearly from the global axis (0.67 / 0.71). Direction concentration also increases from 0.56 globally to 0.63 within clusters.
>
> These observations support a cautious claim: **a single global CSD captures a shared average harmful tendency, but it is insufficient to characterize all token-level structure**. They do **not** support the stronger claim that no global harmful direction exists.

下一步的机制验证实验（random cluster / random route / wrong direction）仍然必要：当前 local 增益温和，需要排除“任意分组都会让 alignment 变高”的解释。
