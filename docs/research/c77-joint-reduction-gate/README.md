# C77｜算法收益与联合削减门禁（预注册方案）

> 状态：**已实现并通过本地离线测试，待 AutoDL 云端 GPU 运行**  
> 分支：`research/c77-joint-reduction-gate` ｜ 数据集：**复用 C76 冻结的 `LongVideoBench` 180 段纯视觉无字幕长视频缓存**（`0` 额外下载；`Video-MME` 剩余约 75 段未见长视频继续严格封存）

## 1. 动机与要回答的问题

C76 在 `LongVideoBench` 180 视频（440 题 / 2,116 轮换）上揭示了两个关键信号：
1. `att256`（单组 `512 → 256` 全时间覆盖）主确认未过（`P1 = −0.65 pp`, `P2 = −0.34 pp`，紧致 CI 排除 `≥ 2–3 pp` 效应），提示 `512`/层附近存在容量饱和；
2. `drop0`（单组 4 层清零）中唯独 `G3 (L12–15)` 显著暴跌 `−3.10 pp (holm = 0.00511)`，而其余 6 组（`G0, G1, G2, G4, G5, G6`）单独清零均不掉分（`−0.66` 至 `+0.79 pp`, `holm >= 0.893`）。

在推进跨模型验证或可学习模块前，新 C77 通过 **12 臂双轨门禁** 直接回答：
- **门禁一（联合削减与写期真早退非劣效）**：将单组冗余的 `G4+G5+G6 (L16–27)` 12 层联合清零（配合 `L15` 后仅跑 wrapper 的真实写期早退 `inflight16`，视觉 KV `28 → 16 MiB`），乃至进一步把浅层 `G0+G1 (L0–7)` 减半至 `256`（`slim12`，视觉 KV `28 → 12 MiB`），是否出现超加性坍塌，还是对 `28 MiB` `kv_uni28_grid_512` 保持严格非劣效？
- **门禁二（算法正向收益）**：
  - `F1`（等预算 `28 MiB`）：样本外冻结带通 `late18`、深层早退均匀重分配 `inflight16_uni`（`L0–15 = 896`）和 `L8–15` 带通集中 `inflight16_band`（`L0–7 = 256, L8–15 = 1536`）能否显著涨过 `kv_uni28_grid_512`？
  - `F2`（相对 `L0` 预压缩优势）：无题 KV 压缩（`28 / 16 / 12 MiB`）在 `LongVideoBench 180` 上能否显著击败 GPU 原生 `L0` 预压缩基线 `stc_512_kv`（`28 MiB`）与低预算匹配基线 `stc_256_kv`（`14 MiB`）？

## 2. 冻结 12 臂设计（所有活跃层均强制 `256/256` 时间格全覆盖）

统一模型：`Qwen2.5-VL-7B-Instruct`（BF16, SDPA, `T33` 位置编码, 512 帧 `280×168` pad → `grid=[256,12,20]`, `n_vis=15,360`），严格无题写入。所有受控臂每个非零层预算均 `>= 256`，代码与 `--audit` 均强校验活跃层 `256/256` 网格覆盖。GPU 原生 `L0` 选帧直接调用已提交模块 `eval_stc.STCEngine.prune_visual_tokens_torch`。

| # | 实验臂 | 写入路径 | 28 层视觉 KV 分布 | 总层-tok (BF16 KV) | 科学角色 |
| :-: | --- | --- | --- | ---: | --- |
| 1 | `full_kv` | `full28` | `28 × N` | `430,080` (`840.00 MiB`) | 全量上限 + C76 零漂移锚 1 |
| 2 | `kv_uni28_grid_512` | `full28_slice` | `28 × 512` | `14,336` (`28.00 MiB`) | 均匀基准 + C76 零漂移锚 2 |
| 3 | `stc_512_kv` | `l0_prefix` | `28 × 512` (STC Gaussian) | `14,336` (`28.00 MiB`) | `28 MiB` `L0` 主对照 |
| 4 | `uniform_512_kv` | `l0_prefix` | `28 × 512` (Uniform) | `14,336` (`28.00 MiB`) | `28 MiB` `L0` 均匀对照 |
| 5 | `stc_256_kv` | `l0_prefix` | `28 × 256` (STC Gaussian) | `7,168` (`14.00 MiB`) | `14 MiB` `L0` 低预算对照 |
| 6 | `kv_cut16_grid_512` | `full28_slice` | `L0–15: 512, L16–27: 0` | `8,192` (`16.00 MiB`) | 纯 KV 联合清零（对齐 C76 可加性） |
| 7 | `kv_inflight16_grid_512` | `inflight16` | `L0–15: 512, L16–27: 0` (wrapper tail) | `8,192` (`16.00 MiB`) | 深层真早退（省 `42.9%` KV） |
| 8 | `kv_inflight16_slim_grid_512` | `inflight16` | `L0–7: 256, L8–15: 512, L16–27: 0` | `6,144` (`12.00 MiB`) | 浅层减半 + 深层清零（省 `57.1%` KV） |
| 9 | `kv_inflight16_flip_grid_512` | `inflight16` | `L0–7: 512, L8–15: 256, L16–27: 0` | `6,144` (`12.00 MiB`) | 同预算/同多重集翻转证伪对照 |
| 10 | `kv_inflight16_uni_grid_512` | `inflight16` | `L0–15: 896, L16–27: 0` | `14,336` (`28.00 MiB`) | 等预算深层早退 + 活跃层均匀重分配 |
| 11 | `kv_inflight16_band_grid_512` | `inflight16` | `L0–7: 256, L8–15: 1536, L16–27: 0` | `14,336` (`28.00 MiB`) | 等预算深层早退 + `L8–15` 带通集中 |
| 12 | `kv_late18_grid_512` | `full28_slice` | `L0–9: 256, L10–17: 1472, L18–27: 0` | `14,336` (`28.00 MiB`) | C73/C74 冻结带通样本外检验 |

## 3. 预注册统计门禁与三分支路由

主指标：`video_equal_tie_fraction`（视频簇 bootstrap `10,000` 次、双侧符号翻转检验、种子 `77`）。

- **门禁一（非劣效，`margin = 1.50 pp`）**：`G1a_inflight16_vs_uni28`、`G1b_slim12_vs_uni28`（及辅助 `G1_cut16_vs_uni28`），要求 `ci95[0] > −1.50 pp` 且 `leave_one_video_out_min_delta > −1.50 pp`。
- **C76 联合可加性检查（保守下界）**：配对计算 `I_deep = Δ(cut16) − Σ_{g=4..6} Δ(C76_drop0_g)` 与 `I_slim = Δ(slim12) − (Σ_{g=0..1} Δ(C76_att256_g) + Σ_{g=4..6} Δ(C76_drop0_g))`（单组含重分配而联合 arm 无重分配，属保守下界检验）。
- **门禁二（各族独立 Holm 校正；通过条件为 `Δ > 0`, `ci95[0] > 0`, `holm_p < 0.05`, `LOO_min > 0`）**：
  - `F1 (m = 3)`：`late18` / `inflight16_uni` / `inflight16_band` vs `kv_uni28_grid_512`
  - `F2 (m = 4)`：`uni28` / `late18` / `inflight16(16M)` vs `stc_512_kv(28M)`，`slim12(12M)` vs `stc_256_kv(14M)`
  - `F2 次级 (m = 4)`：vs `uniform_512_kv` 及更高预算 `stc_512_kv`
  - `F3 机制诊断 (m = 5)`：`inflight16 vs cut16`、`band16 vs uni16`、`slim12 vs flip12`、`uni16(28M) vs inflight16(16M)`、`slim12 vs inflight16(16M)`

| 路由结果 (`decision_diagnostics.route`) | 触发条件 | 后续科研决策 |
| --- | --- | --- |
| `accuracy_and_efficiency_win` | `F1` 至少 1 项通过 **且** `F2` 至少 1 项通过 | 携带胜出等预算配置与早退策略推进跨模型验证 |
| `pareto_savings_saturation_win` | `F1` 未过，但 `G1a` 或 `G1b` 非劣效通过 **且** `F2c` 或 `F2d` 通过 | 转向 Pareto KV/写加速叙事（+ 跨模型/更低预算验证） |
| `pareto_savings_only_unbeaten_l0` | `G1a` 或 `G1b` 非劣效通过，但 `F2c/F2d` 均未击败 `L0` STC | 先剖析写后驱逐 vs `L0` 选帧取舍 |
| `stop_static_layer_pruning` | `G1a`、`G1b` 均未通过非劣效且无 `F1+F2` 双赢 | 停止静态层剪枝主线，诚实报告阴性结论 |

## 4. 计时与显存边界声明

- 报告物理分离 **`lm_write_speedup_vs_full`**（仅 LM 写入阶段）与 **`total_encode_plus_write_speedup_vs_full`**（含共享 ViT 编码与打分/切片开销），避免夸大端到端加速比。
- 所有 `peak_gpu_*_mib` 均标注为 `streaming_single_arm_harness` 驻留口径，不等价于独立部署显存。

## 5. AutoDL 云端运行与本地审计命令

```bash
# AutoDL：拉取分支（复用已缓存的 /root/autodl-tmp/datasets/c76_longvideobench_180/manifest.jsonl）
cd /root/autodl-tmp/rely-ar-vlm
git fetch origin
git checkout -B research/c77-joint-reduction-gate origin/research/c77-joint-reduction-gate

# 工程冒烟测试（2 视频，禁用确认门禁）
SMOKE_VIDEOS=2 bash scripts/run_c77_autodl.sh

# 正式 180 视频全量运行 + 自动审计 + 报告生成 + 打包
bash scripts/run_c77_autodl.sh
```

```bash
# 本地离线审计与报告重建
python -B -m research.visual_memory.c77 <c77_out_dir> --audit \
  --c76-ref research/results/baselines_2026/c76_cross_dataset_sensitivity_a9be113ffb11.tar.gz \
  --strict-c76-logits

python -B -m research.visual_memory.c77_analyze <c77_out_or_tar> \
  --c76-ref research/results/baselines_2026/c76_cross_dataset_sensitivity_a9be113ffb11.tar.gz
```
