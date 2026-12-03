# 方向三研究方案：预算约束下的去混杂视觉记忆压缩与按需回查

更新日期：2026-12-03  
研究主线：长程多模态智能体的视觉记忆压缩与高效推理（Budgeted Visual Memory Compression & Efficient Inference）  
代码模块：[research/visual_memory/](../../research/visual_memory/)  
关联笔记：[研究方向.md](../../研究方向.md)

---

## 1. 研究动机与对前期项目的科学承接

1. **从前期实证发现引出通用科学问题**：
   - 在前期「衣来 rely」穿戴场景实验中，引入局部视觉表征虽将误拒率从 `71.73%` 降至 `42.41%`，但也把类间混淆率从 `8.90%` 推高至 `21.99%`；同时我们观察到端侧推理预算与背景干扰（多目标共现、静态冗余像素）对模型决策稳定性的直接冲击。
   - 将这一现象从“单图商品分类”升维到**长程多模态智能体（GUI 跨应用操作 / 长视频多段证据推理）**后，核心矛盾完全同构且更具普适性：
     - **显存与延迟瓶颈**：多步操作截图或长视频帧持续追加进上下文，导致 Visual Token 与 KV Cache 线性/平方级膨胀；
     - **语义抖动与背景混杂（Semantic Thrashing & Confounding）**：历史帧中的大量静态界面背景、无关弹窗与陈旧视觉状态不仅浪费算力，还会作为混杂因子分散注意力，导致长程任务成功率不升反降。
2. **与《研究方向.md》的对齐**：
   - 优先面向 **GUI 跨应用记忆检索**（`MemU-Bench`、`OSWorld` / `AppMem` / `AGMem`）与 **多段视频证据推理**（`HERBench`、`TRACE`、`Video-MME`）两大公开场景；
   - 目标在**同底座、同视觉 Token / 延迟预算**下，同时超越静态注意力剪枝（FastV 类）与纯视觉相似度合并（VisionZip / SimIgnore 类），实现**准确率（或任务成功率）× Token/KV 压缩比 × 端到端推理加速**的三维 Pareto 领先。

---

## 2. 问题定义与 `DeconfoundedMemoryCompressor` 数学形式化

给定智能体在长程交互中累积的历史视觉记忆 Token 序列 $X = \{x_1, x_2, \dots, x_N\} \in \mathbb{R}^{N \times D}$（对应时间戳/步号 $t_i$、前向注意力强度 $a_i^{\text{attn}}$、动作/局部区域先验 $a_i^{\text{act}}$）以及当前子任务查询表征 $q \in \mathbb{R}^D$，目标是选出满足严格预算约束 $|S| \le B \ll N$ 的压缩子集 $S \subset \{1, \dots, N\}$，在大幅降低 Prefill 计算量与 KV Cache 占用的同时最大化保留任务所需的因果证据。

### 2.1 三维去混杂评分函数

对每个候选历史视觉 Token $x_i$，计算归一化后的三维评分：

$$
s_i = \alpha_{\text{rel}} \tilde{r}_i + \alpha_{\text{nov}} \tilde{v}_i + \alpha_{\text{act}} \tilde{a}_i
$$

1. **查询语义相关性（Query Relevance, $S_{\text{rel}}$）**：
   $$
   r_i = \frac{x_i^\top q}{\|x_i\|_2 \|q\|_2}, \quad \tilde{r}_i = \operatorname{minmax}(r)_i \in [0, 1]
   $$
   保留与当前子目标（如“查找刚才的晚餐账单金额”或“定位视频中第二段关键事件”）直接匹配的视觉证据。
2. **时空冗余抑制 / 新颖性去偏（Temporal-Spatial Redundancy Suppression, $S_{\text{nov}}$）**：
   $$
   \rho_i = \max_{j:\, t_j < t_i} \frac{x_i^\top x_j}{\|x_i\|_2 \|x_j\|_2}, \quad v_i = 1 - \rho_i, \quad \tilde{v}_i = \operatorname{minmax}(v)_i
   $$
   对于首步（$t_i = \min_k t_k$）无历史参照的 Token，令 $v_i = 1$（或基于同帧邻域去重）。当 $\rho_i \ge \tau_{\text{red}}$（例如静态 UI 工具栏、未变化的背景桌面或连续相似视频帧）时，对其评分施加惩罚或剔除，从而压制“高频静态背景混杂”。
3. **动作与局部区域锚定先验（Action / Region Grounding Weight, $S_{\text{act}}$）**：
   $$
   \tilde{a}_i = \operatorname{minmax}\!\big(\lambda_{\text{act}} a_i^{\text{act}} + (1 - \lambda_{\text{act}}) a_i^{\text{attn}}\big)
   $$
   显式提升曾与用户/智能体动作交互区域（如点击坐标邻域、状态变化区域）关联的局部视觉 Token 权重，呼应 `AGMem` 的动作锚定局部记忆发现。

### 2.2 不确定性驱动的按需回查门控（Uncertainty-Triggered Recall Gate, $G_{\text{unc}}$）

静态一次剪枝（如 FastV）的致命缺陷在于“剪错即永久丢失”。我们为压缩器引入有界二次回查预算 $B_{\text{recall}} = \lfloor \beta B \rfloor$（与主保留预算 $B_{\text{main}} = B - B_{\text{recall}}$ 之和严格满足 $B_{\text{main}} + B_{\text{recall}} \le B$）：

- 在主保留集合 $S_{\text{main}}$ 上计算查询相关性分布的归一化熵：
  $$
  p_k = \frac{\exp(r_k / T)}{\sum_{m \in S_{\text{main}}} \exp(r_m / T)}, \quad H(p) = -\frac{1}{\log |S_{\text{main}}|} \sum_{k \in S_{\text{main}}} p_k \log p_k \in [0, 1]
  $$
- 当 $H(p) > \tau_{\text{unc}}$（表明当前初筛视觉记忆无法聚焦到明确证据，存在高不确定性）时，触发 `recall_triggered = True`，从被初筛剔除的候选中按**历史因果新颖性与次优查询相关度**补回最多 $B_{\text{recall}}$ 个 Token（对应云端/推理侧从 offloaded DP-KV 缓存或沙盒帧池的按需拉取）；否则直接以 $B_{\text{main}}$ 输出，进一步省下回查开销。

---

## 3. 基线对照与消融实验矩阵

所有方法均在严格同一预算 $B$（如保留率 `10% / 20% / 30% / 50%`）及同一评价口径下对比：

| 方法 / 消融组 | 核心机制 | 预期对比结论 |
|---|---|---|
| `FullMemoryBaseline` | 保留全部 $N$ 个历史视觉 Token（无压缩） | 显存/延迟上限参考；在强背景混杂轨迹中易因注意力稀释而掉点 |
| `UniformTemporalPruner` | 按时间步均匀抽样保留 $\le B$ 个 Token | 下界基线，易漏掉稀疏关键证据帧 |
| `AttentionTopKPruner` | FastV 风格静态注意力得分 Top-K | 易被高频静态背景高注意力锚点误导，跨子目标切换易失效 |
| `SimilarityMergePruner` | VisionZip / SimIgnore 风格余弦去重与质心合并 | 压缩静态背景有效，但缺乏任务查询导向与不确定性回查 |
| `DeconfoundedMemoryCompressor` (**Full**) | $S_{\text{rel}} + S_{\text{nov}} + S_{\text{act}} + G_{\text{unc}}$ | **最优 3D Pareto 前沿**：同等预算下最高证据召回与任务准确率 |
| `w/o QueryRelevance` | `use_query_relevance=False` | 验证查询语义导向对多子目标切换的必要性 |
| `w/o RedundancySuppression` | `use_redundancy_suppression=False` | 验证抑制静态重复混杂对降低混淆与释放预算的作用 |
| `w/o ActionGrounding` | `use_action_grounding=False` | 验证动作/交互局部先验对 GUI 精确字段定位的增益 |
| `w/o UncertaintyRecall` | `use_uncertainty_recall=False` | 验证不确定性门控按需回查对防漏检的作用 |

---

## 4. 三维评测指标与严格防泄漏统计协议

1. **效果指标**：
   - 端到端任务成功率（**Task Success Rate, SR**）或问答准确率（Accuracy）；
   - **Evidence Recall@Budget**：真实证据 Token 被保留或通过 $G_{\text{unc}}$ 回查命中的比例；
   - **AUABC**（Area Under Accuracy–Budget Curve）：不同压缩预算曲线下的梯形积分面积，衡量全预算区间稳健性。
2. **效率与部署指标**：
   - **Token Compression Ratio**：$1 - |S| / N$；
   - **KV Cache Saving Ratio**：$1 - \text{KV}_{\text{kept}} / \text{KV}_{\text{full}}$；
   - **理论 Prefill FLOPs 缩减率**与**实测端到端加速比（TTFT / Total Speedup）**；
   - **Pareto 最优前沿标记**（同时统计“准确率不劣于且压缩率严格更高”的 Pareto 占优模型）。
3. **防泄漏与配对统计检验**：
   - 按独立轨迹 / 视频 ID（`group_id`）严格隔离开发集与测试集，严禁同源任务共享调参；
   - 报告**按轨迹分组的配对 Bootstrap 95% 置信区间**（`grouped_paired_bootstrap`）与**精确双侧 McNemar 检验 $p$ 值**（`exact_mcnemar_pvalue`）。

---

## 5. 云端 GPU 执行路径（单卡 24GB 快速消融 + 多卡扩展）

1. **本地无 GPU 干跑验证（Dry-Run）**：
   - 使用 [run_cloud_eval.py](../../research/visual_memory/run_cloud_eval.py) 的 `--mode dry-run`，在合成的 30 条长程多步含静态背景混杂与稀疏证据轨迹上完成全量基线、消融、Pareto 与统计检验闭环验证。
2. **云端 GPU 真实模型评测（`--mode cloud`）**：
   - **默认基座**：`Qwen/Qwen2.5-VL-7B-Instruct` 或 `Qwen/Qwen3-VL-8B-Instruct`（单卡 24GB BF16 / 4-bit 或多卡 `accelerate` DDP 并行）。
   - **公开基准优先队列**：
     1. **GUI 跨应用记忆**：`MemU-Bench`（对比 `AppMem`、`AGMem`、文本 OCR+BM25）；
     2. **长视频多段证据推理**：`Video-MME (long)` 与 `HERBench`（同帧/Token 预算下对比均匀采样、`FastV`、`SparseVILA`）。
   - **运行示例（云端）**：
     ```bash
     python research/visual_memory/run_cloud_eval.py \
       --mode cloud \
       --model Qwen/Qwen2.5-VL-7B-Instruct \
       --benchmark videomme \
       --budget-ratio 0.2 \
       --data-root /root/autodl-tmp/datasets \
       --out-dir /root/autodl-tmp/runs/vm_qwen25vl_videomme
     ```
