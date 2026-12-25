# C73｜无题写入 KV 记忆压缩与相变感知层间预算分配（等效 `B = 512`）

## 1. 动机与要堵住的证据缺口

C64–C72 已在 `Video-MME dev32` 上定位两个巨大落差：
- **写入时不知题目**的 `L0` 预压缩（`STC_512 = 43.32%`、`Uniform_512 = 44.79%`、外部 `SigLIP = 43.45%–44.10%`）相对 `Full = 62.89%` 暴跌 **`18–19.6 pp`**；
- **已知题目与选项**的深层剪枝（[C72](../c72-upper-phase-scan/README.md)）在 `L16` 即使删光 100% 视觉 token（`drop_all, B = 0`）仍达 **`61.72%`**（`−1.17 pp` vs `Full`）。

C70–C72 均在 `use_cache=False` 且已知题目下完成，无法回答导师更关心的核心问题：**在严格无题写入（Query-Agnostic Write）、真实 `use_cache=True` 且事后多轮读出的设定下，同等总 KV 预算（`28 × 512 = 14,336` 视觉层-token）的层间压缩与相变感知非对称分配到底能挽回多少分，以及实测 KV 显存与延迟如何？**

## 2. 预注册实验臂（14 个）

所有 KV 写入严格截断在 `<|vision_end|>`（不含任何题目或选项）；受控预算臂严格满足 28 层视觉 KV token 总和等于 **`14,336`**（等效平均 `512` token/层）。所有问答共享同一套 `T33` 位置编码（由于 `T33` 仅平移 `<|vision_end|>` 之后的文本后缀，前缀 `input_ids` 与 `position_ids` 对所有题与所有选项轮换完全不变）。

| 实验臂 | 写入与模式 | 层间预算分配（28 层合计视觉 KV） | 选 token 规则 | 角色 |
| --- | --- | --- | --- | --- |
| `full` | 单遍全量 | `28 × N`（参照） | 全量 | C64–C72 对齐锚 |
| `stc_512` | 单遍 `L0` STC | `28 × 512 = 14,336` | STC Gaussian | C64–C70 对齐锚 |
| `full_kv` | 2-stage `use_cache=True` | `28 × N`（无损） | 全量 | KV 路径零漂移对照 |
| **`stc_512_kv`** | 2-stage `L0` 预压缩 | `28 × 512 = 14,336` | STC Gaussian | **主对照 1** |
| `uniform_512_kv` | 2-stage `L0` 预压缩 | `28 × 512 = 14,336` | Uniform | `L0` 基线 |
| `kv_blind_B0` | 无题全量写入后驱逐 | **`0`**（仅留 wrapper） | 清空视觉 KV | 盲态 `B=0` 关键对照 |
| `kv_uni_rand_512` | 无题全量写入后驱逐 | `28 × 512 = 14,336` | 逐层确定性随机 | 选 token 必要性对照 |
| `kv_uni_stc_512` | 无题全量写入后驱逐 | `28 × 512 = 14,336` | 复用 `stc_idx` | `L0` vs 写后驱逐对照 |
| `kv_uni_attn_512` | 无题全量写入后驱逐 | `28 × 512 = 14,336` | 全局 top-512（`<|vision_end|>` attn × `‖V‖₂`） | 均匀层无平衡 |
| **`kv_uni_grid_512`** | 无题全量写入后驱逐 | `28 × 512 = 14,336` | 256 格平衡 `2`/格（attn × `‖V‖₂`） | **主对照 2（均匀层最强）** |
| `kv_pyramid_grid_512` | 无题全量写入后驱逐 | `STATIC_RATIOS_7B` 浅重深轻，总 `14,336` | 格平衡 | 静态金字塔分配 |
| `kv_trunc16_grid_512` | 无题全量写入后驱逐 | `L0..16: 843/844`, `L17..27: 0`，总 `14,336` | 格平衡 | 相变截断分配 |
| `kv_inflight16_grid_512` | `L16` 后丢视觉隐状态 | 同上，`L17..27` 仅跑 wrapper | 格平衡 | 写阶段早退截断 |
| **`kv_band_grid_512`** | 无题全量写入后驱逐 | `L0..9: 256`, `L10..17: 1472`, `L18..27: 0`，总 `14,336` | 格平衡 | **相变中段加厚分配** |

## 3. 统计口径与计时边界

- **数据集**：`Video-MME dev32`（32 视频 / 96 题 × 4 循环排列 = 384 次评分/臂；`dev32` 仅作机制摸底与汇报诊断，不作为最终独立确认集；约 75 段未见预留视频继续封存）。
- **主指标**：`tie_fraction`（并列均分），同步报告 `strict_accuracy`、`argmax_accuracy`、`shift0`、`all4_strict` 与 `mean_margin`。
- **Holm-Bonferroni 检验族**（视频簇 bootstrap 10,000 次、双侧符号翻转 100,000 次，种子 73）：
  1. 相对 `stc_512_kv` 的 9 个受控预算臂（`holm_p_vs_stc_kv`）；
  2. 相对 `kv_uni_grid_512` 的 4 个非对称层预算臂（`holm_p_vs_uni_grid`）。
- **显存与计时**：逐臂从真实缓存张量计算 `visual_layer_tokens`、`visual_kv_bytes` 与 `total_kv_bytes`（MiB）。分开记录 `write_ms`、`score_ms`、`read_ms`、`lm_1q_ms = write + score + read` 与三题共享写入均摊 `lm_3q_ms = (write + score)/3 + read`（均不含共享视觉编码 `encode_s` 与 `plan_s`）。
- **快速一致性护栏**：每段视频第 1 题 `shift=0` 检查 `max|full - full_kv| <= 1.0` 且 `max|stc_512 - stc_512_kv| <= 1.0`，同时校验读取前后所有层 KV 张量长度未被就地修改。

## 4. 云端运行与本地复核

```bash
# AutoDL 云端运行（复用 dev32 512f 缓存）
bash scripts/run_c73_autodl.sh

# 本地离线校验
python -B -m research.visual_memory.c73 <解包目录> --audit
```
