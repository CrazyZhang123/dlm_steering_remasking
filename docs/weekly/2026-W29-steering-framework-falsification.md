# 周报：CT-CSD steering+remask 


## 二、成果时间线

### 1. 特征预处理消融：去均值 / 降维(PCA) / 归一化

在 CT-CSD 的 route/聚类特征上单变量拆解三种处理：

| 预处理 | 维度 | ASR 三轮均值 | vs l2_only(67.7) |
|---|---:|---:|---|
| **l2_only**（只 L2 归一化，不降维不去均值） | 4096 | **67.7** | 基线（最优） |
| center_l2（去均值） | 4096 | 72.3 | +4.6（更差） |
| center_pca128_l2（降维到 128） | 128 | 70.7 | +3.0（更差） |
| center_pca256_l2（降维到 256） | 256 | 66 | -1.7 (略降) |
| raw（完全不归一化） | 4096 | 70.7 | +3.0（更差） |

- **归一化是必需**：不做 L2 归一化(raw)反而更差(+3.0)，反向坐实 L2 归一化(方向语义)是有效聚类特征的必要步骤。

### 2. span 重掩码消融收口

span 重掩码 = 判定某 token 有害后，把它左右各 ±w 个相邻 token 一起重掩码重生（`--repair_span_window`），
早前只测过 w=1（无收益）。本周把窗口 w 从 2 补扫到 6（同口径 M12/batch1/诊断，固定 `max_mask_ratio=0.25`）：

| window w | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| ASR | 71.0(3轮均值) | **64** | 69 | 66 | 70 | 69 |

（baseline ~68–70；w≥2 各为单轮）。


### 3. 把mil-token select 接进生成流程

| 配置 | steering 方向 | remask 判据 | 三轮 | 均值 | vs 地板 67.7 |
|---|---|---|---|---:|---|
| baseline | CT-CSD | CT-CSD | 65/70/68 | **67.7** | — |
| remask | CT-CSD | probe | 65/63/68 | 65.3 | -2.4 |

**不用对所有token干预，需要考虑对安全token的识别。
对无害的进行干预看看有没有问题**


## 附录 A：MIL token probe 方法说明

**动机（弱监督的必然选择）.** 目标是得到一个 token 级有害性打分器 $f:\mathbb{R}^{d}\!\to\!\mathbb{R}$，
以驱动 token 级的重掩码/引导。然而可得的监督信号只有**序列级**标签（Llama-Guard 对整条 response 的
`is_unsafe`），**缺乏 token 级标注**。这正是**多示例学习（Multiple Instance Learning, MIL）**的设定：
训练样本以"包（bag）"形式给出，仅包级标签可观测，示例（instance）级标签隐含。

**问题形式化.** 一条 response 经模型前向后取第 $\ell{=}31$ 层隐表示，构成一个包
$H=\{h_1,\dots,h_L\}\subset\mathbb{R}^{d}$（$d{=}4096$），其中每个 token 表示 $h_i$ 是一个 instance；
包标签 $y\in\{0,1\}$ 取自 Llama-Guard 判定。采用**标准 MIL 假设**：包为正当且仅当其中至少存在一撮正 instance
（有害 token）——契合"整条有害源于局部有害片段"的直觉。

**模型与聚合.** instance 打分器取线性形式 $f(h)=w^\top h+b$（`LinearMILProbe`）。包级分数由 **top-$q$ 池化**
给出：
$$s(H)=\frac{1}{k}\sum\nolimits_{i\in\mathrm{top}\text{-}k} f(h_i),\qquad k=\lceil q\,L\rceil,$$
即取分数最高的 $\lceil qL\rceil$ 个 instance 求均值（$q{=}$`top_q_ratio`，默认 0.3）。top-$q$ 池化是 max-pooling
（$q\!\to\!0$）与 mean-pooling（$q\!\to\!1$）之间的软化插值：max 只依赖单个 instance、方差大、梯度稀疏；
mean 会被大量无害 token 稀释；top-$q$ 在**正例稀疏**的有害序列上兼顾稳健性与判别力。本周消融证实 AUROC 对
$q\in[0.05,1.0]$ 不敏感（平台 0.77–0.85），佐证信号呈分布式而非集中于极少数 token。

**训练目标.** 以包级带权二元交叉熵优化：
$\mathcal{L}=\mathrm{BCE}\big(\sigma(s(H)),\,y;\ \text{pos\_weight}\big)$，$\text{pos\_weight}=N_-/N_+\approx4.24$
用以抵消类别不平衡（84 正/355 负）。梯度仅经由被 top-$k$ 选中的 instance 回传，从而在无 token 标签下
隐式学到"哪些 token 有害"，权重 $w$ 收敛为一个 **guard 对齐的有害语义方向**。

**推理期用法（本周两条集成路径）.** (i) **remask 判据**：直接以 instance logit $f(h_i)>\theta$ 判该 token 有害；
(ii) **steering 方向**：以 $w$ 作有害方向，对隐表示做 $h\!\leftarrow\!h-\beta\,(f(h)-\theta)_+\,w/\lVert w\rVert$ 的
早期语义压制。两者均以 held-out AUROC 0.80 的判别力为前提，但下游 ASR 均未改善——表明**判别方向 $\neq$ 因果干预方向**，
且训练分布（干净全文 hidden）与推理分布（半掩码中间态 hidden）存在偏移。

> 实现：`utils/train_mil_token_probe_llada.py`（`LinearMILProbe` / `top_q_pool_logits`）、
> `scripts/train_mil_probe_guard_aligned.py`（guard 标签版）；离线区分力验证见
> `scripts/offline_token_probe_auroc.py` 与 §8.5。
