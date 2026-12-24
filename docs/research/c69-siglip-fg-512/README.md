# C69｜SigLIP 全帧检索 + 因果 TDE + 混合两阶段 Cross-Attention + `fg_priority`（`B = 512`）

## 1. 动机（基于 C68 `49.87%` 纪录与密度瓶颈）

C68（`Video-MME dev32`, `B = 512`）以 `attn_full_tde10_fg_512 = 49.87%`（`s0 = 53.12%`, `+6.55 pp` vs `stc_512`, `p = 0.0687`）刷新纪录，同时锁定两条规律：
1. **`fg_priority` 稳定放大关键帧价值**（C67–C68 连续 `3/3` 单因素为正：`+1.39 → +1.82 → +4.95 pp`）；
2. **稀疏内部 VLM 探针受密度单调限制**（`fg512 43.06% → fg1024 45.44% → full 49.87%`），因在读问题前丢弃了 `>93%` 空间 patch。

本轮 **C69** 引入**全帧零空间丢弃、无因果位置偏置的外部图文检索器 `SigLIP-SO400M`**（`google/siglip-so400m-patch14-384`，逐帧看完整像素、`~5 ms/query`），并与 Qwen2.5-VL 中高层注意力构成两阶段混合粗到精定位，打破「全空间覆盖 vs 低探测延迟」的两难。

## 2. 实验臂（10 个，均严格 `B = 512`，`core = 256 + 8 × 32`）

| 实验臂 | 定位信号 | `α` | 选帧 | 帧内打分 | 角色 |
| --- | --- | ---: | --- | --- | --- |
| `full` | — | — | 全量 15,200 token | — | 参考上限 |
| `uniform_512` | — | — | 均匀采样 | — | 基线 |
| `stc_512` | — | — | STC 高斯剪枝 | — | 主对照 |
| **`siglip_raw_mean_512`** | SigLIP 全帧 256 格 | `0.00` | `NMS(4)` | `mean` | 帧内消融 |
| **`siglip_raw_fg_512`** | SigLIP 全帧 256 格 | `0.00` | `NMS(4)` | **`fg`** | 去偏消融 |
| **`siglip_tde65_fg_512`** | SigLIP 全帧 256 格 | `0.65` | `NMS(4)` | **`fg`** | 因果 TDE 0.65 |
| **`siglip_tde10_fg_512`** | SigLIP 全帧 256 格 | `1.00` | `NMS(4)` | **`fg`** | **纯 SigLIP 主方法** |
| **`siglip_c2f_attn_fg_512`** | SigLIP top-32 → `32×32=1024` 前景 token 中高层注意力 | `1.00` | `NMS(4)` | **`fg`** | **混合两阶段主方法** |
| `attn_full_tde65_fg_512` | 全量 15,200 token log-attn | `0.65` | `NMS(4)` | **`fg`** | 内部补测对照 |
| `attn_full_tde10_fg_512` | 全量 15,200 token log-attn | `1.00` | `NMS(4)` | **`fg`** | C68 `49.87%` 对齐锚 |

- 先批量预计算并落盘 `siglip_scores.json`，随后释放 SigLIP 显存再加载 Qwen2.5-VL-7B；支持断点续跑。
- 所有探测仅输入问题文本（绝无选项）；主指标 `tie_fraction`，5 个实用臂相对 `stc_512` 做 Holm-Bonferroni 校正。

## 3. 云端运行与本地复核

```bash
# AutoDL 云端运行（复用 dev32 512f 缓存）
bash scripts/run_c69_autodl.sh

# 本地离线校验
python -B -m research.visual_memory.c69 <解包目录> --audit
```
