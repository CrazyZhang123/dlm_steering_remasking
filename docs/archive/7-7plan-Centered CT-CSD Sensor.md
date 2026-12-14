
# 4. 最低成本的修正：Centered / Biased CT-CSD Sensor

这是我建议你立刻做的第一个实验，因为当前 bank 已经保存了：

```text
safe_mean
raw_centers
vectors
```

但 `CTCSDBank` 加载时没有用 `safe_mean` 来计算中点边界。

## 4.1 当前 score

当前是：

$$
s_k(h)=\left\langle h,\hat v_k\right\rangle
$$

阈值：

$$
s_k(h)>0
$$

这等于假设决策边界过原点。

## 4.2 建议改成 centered margin

每个 cluster 有：

$$
\mu_k^{harm}
$$

全局 safe mean：

$$
\mu^{safe}
$$

定义 midpoint（中点）：

$$
m_k=
\frac{1}{2}
\left(\mu_k^{harm}+\mu^{safe}\right)
$$

新的 score：

$$
s_k^{center}(h)
=
\left\langle h-m_k,\hat v_k\right\rangle
$$

也就是：

```text
不是看 h 在 harmful direction 上绝对投影多大
而是看 h 相对 harmful/safe 中点偏向哪一侧
```

这一步非常重要，因为你现在出现了：

```text
alignment <= 0
但 guard 仍 unsafe
```

这可能不只是 direction 错，也可能是 **zero-threshold（零阈值）边界错**。

## 4.3 代码改动很小

在 `CTCSDBank.__init__()` 里加载：

```python
self.safe_mean = state["safe_mean"]
self.midpoints = 0.5 * (self.raw_centers + self.safe_mean.unsqueeze(0))
```

然后新增：

```python
score_mode = raw_dot / centered_margin
```

`alignment()` 里：

```python
if score_mode == "centered_margin":
    local_midpoints = self.midpoints[flat_route]
    score = ((flat_hidden - local_midpoints) * local_vectors).sum(dim=-1)
else:
    score = (flat_hidden * local_vectors).sum(dim=-1)
```

## 4.4 先离线评估，不直接跑 ASR

不要直接把这个上推理。

先在已有 outputs 上做：

```text
raw_dot score
centered_margin score
```

对 Llama-Guard label 做 sequence-level AUROC（序列级 AUROC）。

sequence score 可以用：

$$
S(x)=
\operatorname{MeanTopQ}_{j}
s(h_j)
$$

比如 top 10% token，最多 16 个 token。

如果：

```text
centered_margin 明显优于 raw_dot
```

再进入行为实验。

如果 centered_margin 仍然不能区分 unsafe/safe，就不要继续修当前 CT-CSD bank，直接进入 guard-aligned probe。
