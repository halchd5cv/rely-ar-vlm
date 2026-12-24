# C70｜单遍飞行中因果对数注意力剪枝（Single-Pass In-Flight Causal-Log-Lift Pruning，`L ∈ {2, 7, 14}`，`B = 512`）

## 1. 动机（基于 C64–C69 全局收束）

C64–C69 已经锁死了一条极其干净的规律：
- 所有 prefill 之前的轻量定位捷径（`STC 43.32%`、`Uniform 44.79%`、`SigLIP 44.10%`、`pooled256 45.79%`、稀疏 `fg512/1024 43.06%/45.44%`）全部被锁在 `43–45.8%`；
- 唯一突破该平台的方法是 **Qwen2.5-VL 自身在完整未模糊 token 上的中高层 cross-attention + 纯对数比 `α = 1.00` + `fg_priority`**（`49.87%`，`s0 = 53.12%`）。

因此，本轮 **C70** 彻底放弃两遍 prefill 前探测，转向 **单遍飞行中（in-flight）剪枝**：正常跑完前 `0..L_prune` 层（完整未模糊空间分辨率，零额外问题探针遍），在 `L_prune` 层直接将视觉 token 剪至 `B = 512`（保留精确 3D mRoPE `position_embeddings`），剩余层 `L_prune+1..27` 仅在 `512` 个精炼 token 上计算。

## 2. 实验臂（11 个，均 `B = 512`）

在每个剪枝深度 `L ∈ {2, 7, 14}` 上做严格三向同层对决：

| 实验臂 | 剪枝深度 | 保留策略（`B = 512`） | 角色 |
| --- | --- | --- | --- |
| `full` | — | 全量 15,200 token | 参考上限（对齐锚） |
| `stc_512` | prefill 前 | STC 高斯剪枝 | 静态主对照（对齐锚） |
| `fastv_raw_L{2,7,14}` | `L` | **FastV 标准基线**：原始末 token 注意力 top-512 | 同层强基线 |
| **`causal_tok_L{2,7,14}`** | `L` | **Token 级因果对数抬升**：`log(a_q + ε) − log(a_blind + ε)` top-512 | **主方法 1** |
| **`causal_fg_L{2,7,14}`** | `L` | **结构化因果对数抬升**：格级 `NMS(4)` top-8 + `core=256 + 8×32 fg_priority` | **主方法 2** |

- 盲提示注意力在视频级仅跑一次（`0..14` 层共享），不计入单题探测遍。
- 6 个 `causal_*` 臂分别相对同层 `fastv_raw_L*` 与 `stc_512` 做 Holm-Bonferroni 校正，同时报告精确 `lm_ms = prefix_ms + suffix_ms` 绘制 **Accuracy–Latency Pareto 曲线**。

## 3. 云端运行与本地复核

```bash
# AutoDL 云端运行（复用 dev32 512f 缓存）
bash scripts/run_c70_autodl.sh

# 本地离线校验
python -B -m research.visual_memory.c70 <解包目录> --audit
```
