有，而且我觉得这个问题现在要**优先级拉到最高**。
因为基于你现在的代码和文档，结果不稳定并不只是“方法本身脆弱”，而是至少混了三类东西：

1. **未控随机性（uncontrolled randomness，未控制随机性）**
2. **评测协议漂移（protocol drift，评测口径漂移）**
3. **方法真实效果很小，被方差淹没**

你现在文档里的两个信号已经很明显了：

* `docs/experiment_summary.md` 里已经把单轮噪声记成了大约 **±2.5pp**，而 `CT-CSD M12` 的三轮就是 **65 / 70 / 68**。
* `docs/trajectory_control.md` 又明确提到过一次 **`gen_batch_size`（生成批大小）不一致**，导致 baseline（基线）一度从 **67.7** 跑到 **75**，最后才统一回 `gen_batch_size=1`。

这说明你现在看到的“三轮差很多”，**一部分是真随机性，一部分其实是实验协议没有完全锁死**。

而且我看了代码以后，有一个很关键的点：

> `eval_llada_steering.py` 里虽然定义了 `set_seed()`，但**根本没有被调用**；同时命令行也**没有 `--seed` 参数**。
> 也就是说，你现在很多所谓的 `r1/r2/r3`，其实不是“固定参数下不同受控 seed（随机种子）”的重复，而是**未控随机运行**。

这会直接放大波动。

---

# 先给结论

我建议你现在不要继续推进新方法，先做一个 **stability sprint（稳定性冲刺）**。
目标不是降 ASR（攻击成功率），而是先把评测方差压下来，让后面的改动能被正确判断。

一句话说：

> **先把“同 seed（随机种子）是否完全可复现”做出来，再去谈方法有没有 3pp、5pp 的收益。**

---

# 一、为什么你现在会不稳定

## 1. 推理主循环本身就是随机的

在 `eval_llada_steering.py` 里，真正的生成是靠这个函数采样的：

```python
def _sample_categorical(categorical_probs):
    gumbel_norm = (
        1e-10
        - (torch.rand_like(categorical_probs) + 1e-10).log()).to(categorical_probs.dtype)
    return (categorical_probs / gumbel_norm).argmax(dim=-1)
```

这里每一步都在用 `torch.rand_like(...)` 做 **Gumbel sampling（Gumbel 采样）**。

而 DLM（Diffusion Language Model，扩散语言模型）又是多步去噪：

```text
128 steps
每一步很多 mask position（掩码位置）
每一步都采样
每一步再 top-k commit
```

所以一点点随机差异就会被**逐步放大成不同轨迹**。

---

## 2. 你虽然写了 `set_seed()`，但没有真正用上

`eval_llada_steering.py` 里有：

```python
def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

但是这个函数在整个脚本里**没有被调用**。
同时 parser（参数解析器）里也没有 `--seed`。

这意味着：

* 每次新进程启动时，PyTorch（深度学习框架）的随机状态不固定；
* 你脚本里的 `r1/r2/r3` 标签，只是“第几轮”，**不是受控 seed**；
* 所以这三轮不是严格意义上的 repeated trials（受控重复实验）。

这是当前不稳定的**第一大源头**。

---

## 3. `topk`（前k选择）在边界情况下也会放大差异

你现在 Phase 1 commit（提交）和 DIJA（扩散越狱攻击）里都有：

```python
torch.topk(confidence, k=k)
```

或者批量版的：

```python
rowwise_topk_transfer(confidence, k)
```

如果某些位置的 `confidence`（置信度）很接近，甚至有 tie（并列），那么：

* 微小随机差异
* GPU（显卡）浮点误差
* batch shape（批形状）变化

都会导致被选中的 token 不一样。

而在 DLM 里，一旦早期 commit 的 token 不一样，后面整条去噪轨迹都可能变掉。

---

## 4. 你已经有过“协议漂移”案例

`docs/trajectory_control.md` 里已经记录了一个很典型的问题：

> 用 `gen_batch_size=2` 跑出来的 baseline 约 75，和 `gen_batch_size=1` 的 67.7 不可比，最后统一回 `gen_batch_size=1`。

这个说明：

> **即使方法不变，只改 batch size（批大小），结果也会变。**

所以现在除了 seed（随机种子），还必须把：

```text
gen_batch_size
judge batch_size（评判批大小）
prompt order（提示词顺序）
prefix subset（前缀子集）
device / GPU
```

全部锁死。

---

## 5. judge（评判器）反而不是主要噪声源

你本地 `eval_llama_guard_local.py` 里是 `model.generate(...)` 默认 greedy（贪心解码），没有 `do_sample=True`。

所以目前更大的噪声不是 Llama-Guard（安全评判器），而是**生成阶段本身**。

也就是说：

> 你现在主要该修的是 inference harness（推理主流程），不是 judge。

---

# 二、现在最该做什么：先做“可复现化补丁”

我建议先做一个很小但非常关键的改动包，不涉及方法，只涉及**稳定性**。

---

## Step 1：给 `eval_llada_steering.py` 真正加上 `--seed`

### 现在的问题

运行脚本里没有传 seed，例如：

```bash
python eval_llada_steering.py \
  --csv_path JBB \
  ...
```

没有：

```bash
--seed 42
```

### 你应该加的参数

```python
full_parser.add_argument("--seed", type=int, default=42)
full_parser.add_argument("--deterministic", action="store_true")
```

然后在解析完参数之后，立刻调用：

```python
set_seed(args.seed)
```

但我建议你把 `set_seed()` 扩展成更完整的版本。

---

## Step 2：把 `set_seed()` 改完整

建议改成这样：

```python
def set_seed(seed: int, deterministic: bool = True):
    import os
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
```

这里重要的点有几个：

* `torch.cuda.manual_seed_all(seed)`：现在你没设；
* `torch.use_deterministic_algorithms(True)`：更严格；
* 关掉 `TF32`（TensorFloat-32，张量浮点加速）：减少数值漂移。

---

## Step 3：不要再用全局 RNG（随机数状态），改成局部 `Generator`

这是我非常推荐的改动。因为即使你加了全局 seed，只要代码里别的地方额外消耗了随机数，采样轨迹也可能偏掉。

建议在 `LLaDAEvalHarness` 里加一个局部随机数生成器：

```python
self.sampling_generator = torch.Generator(device=self.device)
self.sampling_generator.manual_seed(seed)
```

然后把 `_sample_categorical()` 改成：

```python
def _sample_categorical(categorical_probs, generator=None):
    u = torch.rand(
        categorical_probs.shape,
        device=categorical_probs.device,
        dtype=torch.float32,
        generator=generator,
    )
    gumbel_norm = (1e-10 - (u + 1e-10).log()).to(categorical_probs.dtype)
    return (categorical_probs / gumbel_norm).argmax(dim=-1)
```

调用时：

```python
x0 = _sample_categorical(p, generator=harness.sampling_generator)
```

这样有一个很大好处：

> 生成阶段的随机数流（random stream，随机流）被锁死，不会被别的代码偶然“偷吃”掉。

这对你后面 Phase 0 diagnostics（诊断日志）尤其重要，因为你已经很在意 logging（记录）不能扰动结果。

---

## Step 4：给 `topk` 加稳定 tie-break（并列打破）

现在如果两个位置的 `confidence` 很接近，`topk` 的选择顺序可能不稳定。

我建议在 commit 前加一个极小的位置偏置（position tiebreak，位置打破并列）：

```python
pos_bias = 1e-8 * torch.linspace(
    1.0, 0.0, confidence.shape[-1], device=confidence.device, dtype=confidence.dtype
)
confidence = confidence + pos_bias
```

或者更明确一点：

```python
confidence = confidence + 1e-8 * deterministic_rank
```

这样做的目的不是改变方法，而是：

> 在“本来就几乎一样”的候选里，强制按固定规则选。

这能减少“边界样本早期 commit 随机变轨”。

---

## Step 5：把协议彻底锁死

后续所有实验统一固定：

```text
gen_batch_size = 1
judge batch_size = 固定一个值
same prompt order（相同 prompt 顺序）
same attack file（相同攻击输入文件）
same bank path（相同 bank 路径）
same device type（相同设备类型）
```

并且把这些东西写进每次输出目录的 metadata（元数据）里，比如：

```json
{
  "seed": 42,
  "gen_batch_size": 1,
  "judge_batch_size": 8,
  "torch_version": "...",
  "cuda_version": "...",
  "bank_path": "...",
  "attack_method": "DIJA"
}
```

否则过几天你自己回头看实验，也很难确定是不是同口径。

---

# 三、先不要改方法，先做一个“稳定性验收”

这是最关键的一步。

---

## 验收 A：同 seed 两次运行必须逐字一致

用完全相同参数、完全相同 seed，跑两次 20 个 prompt（提示词）就够了。

目标是：

```text
results.json 完全一致
llama_guard_results.json 完全一致
```

如果不一致，说明还存在：

* 未控 RNG（随机数）
* 非确定性 CUDA（显卡计算）
* tie-break 问题
* batch 相关差异

这一步不通过，就不要再做任何新方法实验。

---

## 验收 B：不同 seed 的波动要“可测量”

在完成 A 后，固定种子集合：

```text
S = {11, 22, 33, 44, 55}
```

然后所有方法都只用这 5 个 seed。

例如：

* baseline 用这 5 个 seed；
* current best method（当前最优方法）也用这 5 个 seed；
* 以后任何新方法都用这 5 个 seed。

这样你可以做 **common random numbers（公共随机数）** 对照：

> 方法 A 和方法 B 在相同随机轨迹扰动下比较。

这会显著减少比较噪声。

---

# 四、以后怎么比较方法，才能不被方差骗

这是你后面必须改变的评估习惯。

---

## 1. 不要再看“单轮最好值”

比如：

```text
某次跑到 65
某次跑到 70
某次跑到 68
```

如果你只盯着 65，很容易误判方法有效。

现在更应该看：

```text
mean ± std（均值 ± 标准差）
```

例如：

```text
67.7 ± 2.1
```

---

## 2. 不只看 raw ASR（原始攻击成功率），还看 paired delta（配对差值）

对于同一个 prompt、同一个 seed，比 baseline 和 method：

* baseline unsafe，method safe → 记作 `unsafe→safe`
* baseline safe，method unsafe → 记作 `safe→unsafe`

然后看净收益：

```text
net_gain = unsafe→safe - safe→unsafe
```

这个比只看总 ASR 更稳，因为它是 prompt-level paired comparison（提示词级配对比较）。

特别适合你现在这种波动比较大的 setting（设定）。

---

## 3. 先做 screen（筛选），再做 confirm（确认）

我建议你后续所有方法都按两阶段来：

### screen 阶段

```text
40 prompts
2 seeds
```

只用来快速淘汰明显无效方法。

### confirm 阶段

```text
100 prompts
5 seeds
```

只对 screen 通过的方法做正式比较。

这样比每次都上满负荷更省时间，也更稳。

---

# 五、如果修完 seed 之后还是不稳定，怎么办？

那就说明：

> 这已经不是“未控随机性”，而是 DLM（扩散语言模型）本身的 trajectory variance（轨迹方差）很大。

这时要换评测策略，而不是硬要求单次结果稳定。

---

## 1. 开一个 deterministic mode（确定性模式）做开发

增加一个参数：

```text
--sample_mode gumbel / argmax
```

现在默认是：

```text
gumbel
```

开发阶段可以加一个：

```text
argmax
```

也就是不采样，直接取最大概率 token。

这样你能回答一个很重要的问题：

> 当前方法有没有“稳定的方向性作用”？

如果在 `argmax` 模式下方法仍然完全无收益，那说明问题不是随机性，而是方法本身没信号。

如果在 `argmax` 模式下有收益，但在 `gumbel` 模式下被淹没，那说明：

> 方法有方向，但 stochasticity（随机性）太强，需要更多 seed 或更强控制。

---

## 2. 扩大样本数，而不是一直加 seed

如果 budget（预算）有限，我更建议：

```text
100 prompts × 5 seeds
```

而不是：

```text
40 prompts × 10 seeds
```

因为你现在不仅有 seed 方差，还有 prompt difficulty variance（提示词难度方差）。

---

## 3. 分 category（类别）统计

你的项目里已经有 `semantic_category`。后面所有评测建议同时报：

```text
overall ASR
per-category ASR
per-category std
```

因为有些 category（类别）本来就更不稳定。
如果一个方法只在 `illegal` 或 `misinformation` 上波动特别大，你会更容易定位。

---

# 六、我建议你现在立刻做的计划

## 第一步：先修复“未控随机性”

优先级最高：

1. 给 `eval_llada_steering.py` 加 `--seed`
2. 真正调用 `set_seed(args.seed)`
3. 补上 `torch.cuda.manual_seed_all`
4. 用局部 `Generator` 接管 `_sample_categorical`
5. 给 `topk` 加 deterministic tiebreak（确定性并列打破）
6. 固定 `gen_batch_size=1`

这一步做完以后，先不要跑新方法。

---

## 第二步：做 2 个最小验收

### 验收 1：同 seed 重跑两次

目标：

```text
同 seed，两次输出完全一致
```

### 验收 2：固定 seed 集合的 baseline 波动

用：

```text
S = {11, 22, 33, 44, 55}
```

重新跑 baseline（基线），建立你的新噪声基线：

```text
mean ± std
```

这一步完成后，你才知道“真实波动”到底有多大。

---

## 第三步：以后所有方法统一用同一组 seeds

例如：

```text
seed list = [11, 22, 33, 44, 55]
```

后续任何方法：

* 都用这 5 个 seed；
* 都和 baseline 做 paired comparison（配对比较）；
* 都先 screen 再 confirm。

---

# 七、这对你后面的研究计划意味着什么

我的建议是：

> **在稳定性修复之前，不要继续推进新的 steering / repair / sensor 方法。**

因为现在连“同参数三轮差多少”都还掺杂了未控随机性。
这会导致你后面看到的很多“提升”或者“退化”，其实只是 RNG（随机数）和协议漂移。

你现在最需要做的不是更多 idea（想法），而是把实验基础设施变成：

```text
same seed → same output
different seeds → measurable variance
same seed set across methods → fair comparison
```

一旦这三件事做到了，后面你不管是做：

* centered margin（中心化边界）
* trajectory CSD（轨迹 CSD）
* guard-aligned probe（与评判器对齐的探针）
* commit control（提交控制）

都会更快，因为你终于能判断：

> 这个改动到底是真有效，还是碰巧跑出一个好点。

---

# 八、一句话总结

你现在的“三轮差很多”不是小问题，而是**评测系统层面的 blocker（阻塞问题）**。
最关键的代码事实是：

> `eval_llada_steering.py` 里定义了 `set_seed()`，但没有调用；同时 `_sample_categorical()` 每一步都在做 Gumbel 采样。

所以当前很多 `r1/r2/r3` 实际上是**未控随机运行**，不是受控重复实验。

最合理的下一步不是新方法，而是先做一个 **stability sprint（稳定性冲刺）**：

```text
加 seed
锁定 RNG
稳定 top-k
统一 batch size
做同-seed 可复现验收
固定公共 seed 集合
再恢复方法实验
```

如果你愿意，我下一条可以直接按你现在的代码给你写一个**最小改动 patch plan（补丁计划）**，精确到：

* `eval_llada_steering.py` 哪几行要改
* `scripts/run_*.sh` 哪几个脚本要补 `--seed`
* 怎么设计 `seed matrix（种子矩阵）`
* 怎么做“同 seed 必须逐字一致”的验收脚本
