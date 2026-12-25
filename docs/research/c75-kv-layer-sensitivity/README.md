# C75｜7 组 × 4 层双轨等预算视觉 KV 层间敏感性扫描（预注册方案）

> 状态：**代码与离线审计就绪，待 AutoDL GPU 实测**  
> 分支：`research/c75-kv-layer-sensitivity` ｜ 范围：**仅限 `Video-MME dev32` 探索性层间敏感性测绘**（剩余约 75 段未见长视频继续封存）

## 1. 动机与要回答的三个问题

C74 独立复核表明：`bandpass_position_specificity_supported = false`，主检验族 `m = 4` 仅 `H3a` 通过 Holm；同时 `post18` 相对 `late18` 混杂了位置、截止层与连续性（8 层零 KV 断层），因此暂不将 Band-Pass 确立为论文核心创新，先暂缓原计划的跨模型验证。

C75 不预设 `L10–17` 边界，将 28 层均匀划分为 7 组（`G0: L0–3` … `G6: L24–27`），在严格固定总预算 **`14,336` 层-token（`28.00 MiB`）** 下逐组削减视觉 KV 并将释放预算重新分配给其余 24 层，直接回答：
1. 哪些层组对无题写入视觉 KV 压缩最敏感？
2. 中间层（如 `L8–15` 或 `L12–19`）是否形成跨轨道一致的连续敏感谷？
3. 无题 KV 敏感性剖面与 C71–C72 有题读出曲线是否吻合？

## 2. 双轨 16 臂设计（彻底隔离“零 KV 断层”混杂）

严格复用 C73/C74 的模型（`Qwen2.5-VL-7B-Instruct` BF16 SDPA）、`Video-MME dev32` 512 帧缓存（SHA-256 校验）、`T33` 位置编码、四次选项循环轮换、严格无题写入、`use_cache=True`、`grid-balanced` 选择器及评分协议。

| 轨道 / 角色 | 实验臂 | 数量 | 目标 4 层 | 其余 24 层 | 总预算 / 连续性 |
| --- | --- | ---: | ---: | ---: | --- |
| 参照锚 | `full_kv` | `1` | `N` | `N` | 全量（对齐 C73/C74） |
| 基准锚 | `kv_uni28_grid_512` | `1` | `512` | `512` | `14,336`，全层连续 |
| **轨道 A（主轨，平滑无断层）** | `kv_att128_g{0..6}_512` | `7` | **`128`** | **`576`**（精确整数，零余数） | `14,336`，28 层全部非零连续 |
| **轨道 B（清零对照，强扰动）** | `kv_drop0_g{0..6}_512` | `7` | **`0`** | `16×597 + 8×598`（对称 `+1`） | `14,336`，`G1..G5` 含 4 层零 KV 断层 |

## 3. 预注册统计检验与过关门槛

- **主指标**：`tie_fraction`（并列均分）；核心连续高信噪比辅助指标：`mean_margin`；同步报告 `strict`、`argmax`、`shift0`、`all4`。
- **检验族（均以视频为独立单位，配对 bootstrap 10,000 次 + 精确/MC 双侧符号翻转 + Holm 校正）**：
  1. 逐组对比 `uni28`：`att128_vs_uni28`（`m = 7`）与 `drop0_vs_uni28`（`m = 7`），附逐视频 LOO 敏感性与逐题翻转明细；
  2. **主区域对比族（`m = 4`，负差表示中间区更敏感）**：
     - `Z1_att128_L8_15_vs_L0_7`：`mean(G2,G3) − mean(G0,G1)`
     - `Z2_att128_L8_15_vs_L20_27`：`mean(G2,G3) − mean(G5,G6)`
     - `Z3_drop0_L8_15_vs_L0_7`：`mean(G2,G3) − mean(G0,G1)`
     - `Z4_drop0_L8_15_vs_L20_27`：`mean(G2,G3) − mean(G5,G6)`
  3. **次级区域对比族（`m = 4`，`L12–19` 窗口）**：`S1..S4`（独立 Holm 校正）；
  4. **跨轨道一致性**：计算 7 组有符号掉分向量在 `att128` 与 `drop0` 之间的平均秩 Spearman $\rho$（分别针对 `tie_fraction` 与 `mean_margin`）。
- **客观推进门槛（`ready_for_cross_model_c76`）**：
  - `tracks_consistent`：`spearman_tie >= 0.70` 且 `spearman_margin >= 0.70`；
  - `att128_has_contiguous_loo_neg_pair`：无断层轨道存在相邻两组 `leave_one_video_out_max_delta < 0`；
  - `att128_zone_holm_sig` 或 `drop0_zone_holm_sig`：对应区域对比为负、`ci95[1] < 0` 且 `holm_p_zone < 0.05`；
  - 若仅 `drop0` 显著掉分而 `att128` 不出现连续敏感谷，触发 `gap_artifact_warning = true`（提示断层效应为主，而非层间重要性差异）。

## 4. 研究边界与运行命令

- 严禁依据 C75 结果在 `dev32` 上手调新配额刷分；剩余约 75 段未见 `Video-MME` 长视频保持封存。
- 实测耗时/显存与估算值物理分离，所有峰值显存均为共享驻留 harness 口径。

```bash
# AutoDL 云端一键运行
bash scripts/run_c75_autodl.sh

# 本地离线审计与双锚零漂移校验（支持 C74 或 C73 目录/.tar.gz）
python -B -m research.visual_memory.c75 <c75_out_dir> --audit \
  --compare-ref research/results/baselines_2026/c74_kv_layer_allocation_fd648d2b807f.tar.gz \
  --strict-ref-logits
```
