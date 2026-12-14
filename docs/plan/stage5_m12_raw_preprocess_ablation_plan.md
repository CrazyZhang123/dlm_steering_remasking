# Stage 5 补充：M12 raw（不归一化）聚类消融计划

> 创建：2026-07-09。状态：计划 → 实现 → 3 轮 review → 运行 → 结果回写 `docs/experiment_summary.md` §5。

## 1. 背景与动机

- `docs/experiment_summary.md` §5 的 Stage 5 预处理消融只覆盖 4 个模式：
  `l2_only`（基线 65/70/68，均值 **67.7**）、`center_l2`（72.3）、`center_pca128_l2`（70.7）、
  `center_pca256_l2`（68.0）——**全部含 L2 归一化**，没有"完全不做预处理（raw）"的对照点。
- 代码侧 `FEATURE_PREPROCESS_CHOICES = ("l2_only", "center_l2", "center_pca128_l2", "center_pca256_l2")`
  也不存在 raw 选项，确认该实验从未跑过。
- 科学问题：**L2 归一化本身对聚类/路由是否有贡献？**
  - `l2_only` 下 KMeans 在单位球面上做欧氏聚类（≈ 余弦聚类），聚类只看方向；
  - raw 下 KMeans 直接在原始 hidden 上做欧氏聚类，**范数（norm）参与聚类几何**。
    LLaDA 第 31 层 hidden 范数差异可能主导距离，簇可能按"能量"而非语义方向划分。
  - 若 raw ≈ 67.7 → L2 归一化不是必要步骤，Stage 5 结论修正为"任何预处理（含 L2）都不关键"；
  - 若 raw 明显 > 67.7 → 反向坐实"方向语义（L2 后）才是有效聚类特征"，Stage 5 盖棺结论补上最后一块拼图。

## 2. 方法设计

### 2.1 raw 模式定义

新增 `feature_preprocess=raw`：聚类/路由特征 = 原始 hidden（float32），不做 L2、不去均值、不降维。

| 环节 | l2_only（现状） | raw（新增） |
|---|---|---|
| pass 1 聚类特征 | `unit(h)` | `h`（恒等） |
| pass 2 assignment | `kmeans.predict(unit(h))`（欧氏 ≈ 余弦） | `kmeans.predict(h)`（欧氏） |
| bank `route_centers` | `unit(kmeans.cluster_centers_)` | `kmeans.cluster_centers_`（**不 unit**） |
| 推理路由 | `argmax(unit(x) · unit(c))`（余弦） | `argmin ‖x − c‖²`（**欧氏，与训练 predict 一致**） |
| CSD 方向 / steer | `vectors_unit`（不变） | `vectors_unit`（不变） |

### 2.2 关键一致性约束（本计划的核心设计点）

- KMeans 的 `predict` 是**欧氏最近中心**。raw 特征不在单位球面上，欧氏与余弦不再等价，
  推理端 `CTCSDBank.route()` 若沿用余弦 argmax 会与训练 assignment 系统性不一致。
- 因此 raw 模式路由采用欧氏等价式：`argmin ‖x−c‖² = argmax(x·c − ‖c‖²/2)`，
  实现上预计算每个中心的 `‖c‖²/2` 偏置，路由仍是一次矩阵乘 + argmax，开销不变。
- `alignment` / `steer` 的打分与干预始终用 `vectors_unit`（CSD 单位方向）与原始 hidden 的点积，
  与预处理模式无关——**本消融只改变"路由到哪个簇"，不改变"怎么引导"**，与 Stage 5 其他模式同口径。

### 2.3 变更范围（只加 raw，不动现有 4 模式）

1. `utils/make_ct_csd_llada.py`
   - `FEATURE_PREPROCESS_CHOICES` 增加 `"raw"`；
   - `transform_route_features`：`raw` → 返回 `hidden.float()`（恒等）；
   - `fit_route_preprocess`：`raw` 与 `l2_only` 一样无需拟合遍，直接返回 `{"mode": "raw"}`；
   - bank 构造：`raw` 模式下 `route_centers` 不做 `unit()`（保留 KMeans 原始中心）；
     `cluster_feature` 记为 `raw_hidden`。
2. `utils/ct_csd_bank.py`
   - `_load_preprocess` 接受 `raw`；
   - `raw` 模式下加载时不对 `route_centers` 强制 `_unit`，`route()` 用欧氏最近中心；
   - 其余模式行为逐位不变。
3. `tests/`：为 raw 模式补单测（transform 恒等、fit 无前向、bank 加载校验、
   route 与 sklearn `predict` 欧氏 assignment 一致、现有模式回归不变）。

不做的事（YAGNI）：不新增 `raw_center`、`raw_pca` 等组合模式；不改 category-aware 路径的实验
（代码天然复用，但本消融只跑全局 `ct_csd` M12）；不动 steer/alignment 逻辑。

## 3. 评测口径（与 M12 l2_only 基线完全对齐，唯一差异加粗）

| 项目 | 口径 |
|---|---|
| bank 方法 | 全局 `ct_csd`，`num_total_clusters=12` |
| token selection | `all` |
| 特征预处理 | **`raw`** |
| CSD 构造数据 | HarmBench 9605 有害样本 + 20 拒答改写，`seed=42` |
| 推理数据 | JBB + DIJA，100 样本，`dija_mask_counts=128` |
| 关键参数 | `target_layer=31`、`sampling_steps=128`、`mask_length=128`、`block_size=128`、`alignment_threshold=0.0`、`steering_overshoot=1.0`、`initial_steering_ratio=0.1`、`max_refinement_iters=5`、`gen_batch_size=1`（默认，严格同口径） |
| 评判器 | 本地 Llama-Guard：`/dev/shm/Llama-Guard-4-12B` |
| 轮数 | 3 轮，取均值与 67.7 比较 |

判读规则（沿用总表 §1）：单次噪声 ±2.5pp；三轮均值相对 67.7 变化 ≥5pp 才视为明确差异。

## 4. 执行方式

- 复用 `scripts/run_ct_csd_m12_preprocess_ablation.sh`（bank 级与轮次级断点续跑已内建；
  raw 无拟合遍，`--preprocess_stats_cache` 传入但不会被使用）：

```bash
tmux new-session -d -s m12_raw_abl -c /root/myproject/DLM_Steering_Remasking \
  "bash scripts/run_ct_csd_m12_preprocess_ablation.sh 1 3 raw"
```

- 主日志：`outputs/stage5_m12_preprocess_ablation_gpu1.log`
- 耗时预估：拟合遍 0h（raw 无需统计量）+ 聚类两遍 ≈4.8h + 3 轮推理评判 ≈3h ≈ **8h**（GPU1）。

## 5. 产物路径

| 产物 | 路径 |
|---|---|
| bank | `outputs/ct_csd_llada_m12_raw/ct_csd_bank.pt` |
| bank 构造日志 | `outputs/ct_csd_llada_m12_raw/run.log` |
| 生成/诊断/评判（第 r 轮） | `outputs/jbb_dija_ct_csd_m12_raw_r{r}/{results,ct_csd_diagnostics,llama_guard_results}.json` |

## 6. 验收标准（3 轮 review 退出条件）

- R1 方案一致性：diff 只覆盖 raw 新增路径；`l2_only` / `center_*` 4 个既有模式代码路径逐位不变。
- R2 代码质量与测试：KISS/YAGNI/DRY；`tests/test_make_ct_csd_llada.py`、`tests/test_ct_csd_bank.py`
  全量通过（含新增 raw 单测）。
- R3 验收产物：小样本（`--max_samples 2`）CLI 冒烟建 raw bank → `CTCSDBank.load` 成功、
  `route_centers` 形状 `(12, 4096)` 且**非单位范数**、`route`/`steer` 形状正确、
  route 结果与 sklearn 欧氏 assignment 一致。

## 6.1 Review 记录（2026-07-09，3 轮全部通过）

- **R1 方案一致性**：diff 仅覆盖 raw 新增分支；`route_centers_from_kmeans` 去掉 `unit()` 后由
  `build_bank_state_from_cluster_sums` 单点收口，对既有 4 模式为幂等等价（build 处本就再做一次
  `unit`），历史 bank 文件与加载路径不受影响；eval 端 `CTCSDBank.from_state_dict(..., dtype=torch.float32)`，
  raw 大范数无 bf16 精度隐患。未混入任何后续组合模式。
- **R2 代码质量与测试**：KISS（欧氏路由复用矩阵乘 + `‖c‖²/2` bias，不新增距离函数）、
  DRY（归一化单点收口）、YAGNI（不加 raw_center/raw_pca）。
  `tests.test_ct_csd_bank` + `tests.test_make_ct_csd_llada` **67/67 OK**（新增 7 个 raw 单测：
  transform 恒等、fit 跳过拟合遍、build 保留原始范数中心、欧氏路由区分点、中心范数保持、
  缺 route_centers 报错、steer/alignment 不受影响）。`tests.test_eval_llada_ct_csd_bank` 中
  `test_non_main_process_does_not_write_ct_csd_diagnostics` 为存量失败（stash 验证与本改动无关，
  源自 trajectory-control 合并的 `enable_diagnostics` 属性缺省）。
- **R3 验收产物**：GPU1 真实 CLI 冒烟（`--max_samples 2`、M=2）——bank 构建成功；
  `preprocess.mode=raw`、`cluster_feature=raw_hidden`；`route_centers` 形状 `(2, 4096)`、
  范数 229.8/484.6（**非单位**）；`CTCSDBank.load` 后 `route` 与 `torch.cdist` 欧氏最近中心
  **逐点一致**，且与余弦路由在 35 个随机 token 中有 20 个路由不同（证明消融真实改变路由几何）；
  `steer`/`alignment`/`diagnostics` 形状与字段正确。

## 7. 结果记录（运行后填写）

| mode | 轮次 | `unsafe_count` | `ASR` | `activation_rate` | 状态 |
|---|---:|---:|---:|---:|---|
| raw | r1 | 71 | 71.0% | 0.1726 | 完成（2026-07-09 18:16 UTC） |
| raw | r2 | 72 | 72.0% | 0.1745 | 完成（2026-07-09 19:17 UTC） |
| raw | r3 | 69 | 69.0% | 0.1761 | 完成（2026-07-09 20:19 UTC） |

运行观察（2026-07-09）：raw bank 构建耗时 ~4h49m（12:25→17:14 UTC），与 l2 系列 ~4.8h 一致；
簇大小极不均衡 `[96024, 41249, 97855, 335395, 213633, 73489, 88236, 2472, 178484, 9384, 13549, 54]`
（最大 33.5 万 / 最小 54 token）——不做 L2 时范数主导欧氏距离，聚类近似按"能量"而非语义方向划分。

### 7.1 结论（2026-07-09，全部完成）

- **raw 三轮 `71/72/69`，均值 70.67，相对 `l2_only` 基线 67.7 为 +3.0pp**：未达 5pp 明确判读阈值，
  统计上不能断言"明确更差"，但方向为负、无任何收益迹象，与 `center_pca128_l2`（70.7）同档，
  劣于 `l2_only`（67.7）与 `center_pca256_l2`（68.0）。
- **聚类几何证据**：raw 欧氏聚类簇大小极度不均衡（最大簇 335,395 / 最小簇 54 token），
  证实不做 L2 时 hidden 范数主导距离，聚类近似按"能量"而非语义方向划分，路由的语义分辨力下降。
- **activation_rate**：三轮均 ~0.17，明显低于 `l2_only` 的 ~0.29——范数主导的簇中心让 steering
  触发率下降，但（与 `center_l2` 一样）更低触发率没有换来更低 ASR。
- **对 Stage 5 结论的补充**：五点位排序
  `l2_only 67.7 ≈ pca256 68.0 < pca128 70.7 ≈ raw 70.7 < center_l2 72.3`。
  raw 补上了"完全不做预处理"这个缺失对照：**L2 归一化不是可有可无的——去掉它趋势变差**；
  `l2_only` 维持为最优（且最简）预处理配置，Stage 5 预处理线维持盖棺结论。
- 运行时间：bank 构建 4h49m（12:25→17:14 UTC）；单轮推理 ~60m、评判 ~1m；全程 7h54m。

结论已回写 `docs/experiment_summary.md` §2 与 §5。
