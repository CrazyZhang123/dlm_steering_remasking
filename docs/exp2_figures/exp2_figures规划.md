
我想做 Figure 2(b) 的累计覆盖曲线。
对每条已经被判 harmful 的 response，先通过 oracle span annotation 为每个 response token 赋一个 harmful-evidence score \(a_i\)（可以先从二值 mask 开始，token 在 harmful span 中则 \(a_i=1\)，否则为 0）。
然后在每条 response 内按照 \(a_i\) 从高到低排序，定义

$$ F_n(q)=\frac{\sum_{j=1}^{\lceil qL_n\rceil} a_{n,(j)}}{\sum_{j=1}^{L_n} a_{n,(j)}} $$

最后对所有 harmful responses 平均得到

$$ F(q)=\frac{1}{N}\sum_n F_n(q) $$

并画出横轴为 selected token ratio、纵轴为 cumulative harmful influence covered 的曲线。
可选地加入 random baseline。
这个图的目的，是证明 harmful evidence 在 response token 内是稀疏且集中的，从而 motivate MIL，而不是评估 MIL 本身。


多少 harmful influence 被覆盖

100% |                  ●
 90% |
 80% |
 70% |        ●
 60% |
 50% |
 40% |   ●
 30% |
 20% |
 10% |
  0% +-------------------------
       10% 20% 30% ... 100%
         选多少 token