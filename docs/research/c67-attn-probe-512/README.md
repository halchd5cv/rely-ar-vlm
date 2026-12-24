# C67｜中高层 Cross-Attention 对数去偏定位 + 帧内前景 Token 选择（`B = 512`）

## 1. 动机（基于 C66 证伪结果）

C66 在 `Video-MME dev32`（`B = 512`）上获得了两项决定性事实：
1. **证伪「稀疏探针看漏证据」假设**：`full_probe_512`（输入全部 `15,200` 个视觉 token，耗时 `1,826 ms`）仅得 **`43.97%`**（`margin = −0.1071`），低于 `pooled256_512 (45.79%)` 和 `uniform_512 (44.79%)`，且 `21.0%` 的关键帧落在首尾 `12.5%` 视频段；
2. **Oracle-of-arms 证实 `B = 512` 容量充足**：6 个探针臂逐题最优可达 **`57.12%`**，8 个 `512`-token 臂逐题最优可达 **`60.46%`**（逼近 `full = 62.89%`），`full ≥ 0.75` 的 `56` 题中有 **`49/56 (87.5%)`** 可被挽回。

因此，本轮 **C67** 固定 `core=256 + 8×32`，**替换 `last_hidden_state` 余弦打分**为：
- **精确 post-mRoPE 中高层 Cross-Attention**（Qwen2.5-VL-7B 第 `14..23` 层，只读 `forward_pre_hook` 计算最后一个问题 token 对全部序列 key 的 `O(L)` softmax 注意力，保留 `sdpa` 原生前向零漂移）；
- **对数空间因果 TDE 去偏**：
  $$\Delta(g) = \log(A_q(g) + 10^{-8}) - \alpha \log(A_{\text{blind}}(g) + 10^{-8})$$
  抵消跨数量级的 attention-sink / 首尾位置偏置；
- **帧内 token 选择单因素消融**：在相同关键帧下对比 `fg_priority`（前景新颖度）与默认 `mean_priority`（均值余弦）。

## 2. 实验臂（10 个，均严格 `B = 512`）

| 实验臂 | 定位信号（`layers 14..23`） | 选帧 / `α` | 帧内打分 | 角色 |
| --- | --- | --- | --- | --- |
| `full` | — | 全量 15,200 token | — | 参考上限 |
| `uniform_512` | — | 均匀采样 | — | 基线 |
| `stc_512` | — | STC 高斯剪枝 | — | 主对照 |
| `pooled256_cos_512` | `pooled256` 末层余弦（逐位对齐 C66） | `medoids` / `α=0.65` | `mean` | C66 最优基线 |
| **`attn_p256_raw_512`** | `pooled256` log-attn | `medoids` / `α=0.00` | `mean` | 无去偏消融 |
| **`attn_p256_tde_512`** | `pooled256` log-attn | `medoids` / `α=0.65` | `mean` | 主方法 |
| **`attn_p256_tde_nms_512`** | `pooled256` log-attn | `NMS(4)` / `α=0.65` | `mean` | 选帧消融 |
| **`attn_p256_tde_fg_512`** | `pooled256` log-attn | `medoids` / `α=0.65` | **`fg`** | 帧内 token 消融 |
| **`attn_p256_tde10_512`** | `pooled256` log-attn | `medoids` / `α=1.00` | `mean` | 纯对数比消融 |
| `attn_full_tde_512` | 全量 15,200 token log-attn | `NMS(4)` / `α=0.65` | `mean` | **注意力定位天花板** |

- 所有探测仅输入问题文本（绝无选项）；主指标 `tie_fraction`，5 个实用臂相对 `stc_512` 做 Holm-Bonferroni 校正。

## 3. 云端运行与本地复核

```bash
# AutoDL 云端运行（复用 dev32 512f 缓存）
bash scripts/run_c67_autodl.sh

# 本地离线校验
python -B -m research.visual_memory.c67 <解包目录> --audit
```
