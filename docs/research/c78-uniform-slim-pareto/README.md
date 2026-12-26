# C78｜`Uniform-512 + Slim12` 极简低 KV 与独立端到端 Pareto 验证（预注册方案）

> 状态：**已实现并通过本地离线测试，待 AutoDL 云端 GPU 运行**  
> 分支：`research/c78-uniform-slim-pareto` ｜ 数据集：**复用 C76 冻结的 `LongVideoBench` 180 段纯视觉无字幕长视频缓存**（`0` 额外下载；`Video-MME` 剩余约 75 段未见长视频继续严格封存）

## 1. 动机与设计改进

C77（`LongVideoBench 180`）同时给出了两个关键信号：
- `Slim12`（`L0–7=256, L8–15=512, L16–27=0`, `12.00 MiB`, 省 `57.1%` KV）严格非劣效于 `28 MiB uni28`（`+0.37 pp`），且 `D3(Slim12 vs Flip12) = +1.30 pp (holm=0.041)` 证实敏感层保护有效；
- 但极简 `L0` 基线 `uniform_512_kv`（`28.00 MiB`, `0.2 ms` 选帧, `58.7 ms` LM 写）已达 **`51.00%`**，与耗费 `1,057.7 ms` 全前缀注意力的原始 `Slim12 (50.95%)` 持平。

C78 在 GPT 建议的 6 臂对照基础上补齐三项严谨设计：
1. **显式拆分 `L0–7` 减半方式**：`u512_slim12_uni`（零注意力 `stride-2`，`uniform_indices(512, 256)` 精确每格保留 1 token，`256/256` 全覆盖）vs `u512_slim12_attn`（仅在 `512` token 上做轻量 `<|vision_end|>` 显著性 2 选 1），严格隔离是否需要任何注意力评分；
2. **补齐两种 `12 MiB` 均匀分配对照**（因 `6,144 / 28 = 219.43 < 256`）：`uniform_220_kv`（`28×220 = 6,160` 层-tok = `12.03 MiB`，`L0` 均匀直通，保守多给 `+16` tok）和 `u512_uni28_12m`（精确 `16×219 + 12×220 = 6,144` 层-tok = `12.00 MiB`，与 `Slim12` 共享同一 `512`-tok `L0` 输入）；
3. **真正独立的延迟与峰值显存测量**：
   - `180` 视频主评测中，**每一臂独立执行自身前缀写入**（零共享 `840 MiB` `full_kv` 池；原始 `Slim12` 使用逐层即时切片的 `O(1)` 瞬态缓存真早退，与 C77 数学等价但峰值显存完全独立）；
   - 内置 **4 视频（`2×dg=600 + 2×dg=3600`）× 3 轮循环平衡交错的独立端到端（含 ViT 编码）测速与峰值显存基准**（`e2e_benchmark.json`），每臂每次执行完整 `gc.collect() + empty_cache() + reset_peak_memory_stats()`。

## 2. 冻结 9 臂矩阵

| # | 实验臂 | LLM 输入 | 28 层视觉 KV 分布 | 总层-tok (BF16 MiB) | 时间格覆盖 | 角色 |
| :-: | --- | --- | --- | ---: | --- | --- |
| 1 | `uniform_512_kv` | `L0` Uni `512` | `28 × 512` | `14,336` (`28.00`) | `256/256` | 最强简单基线 + C77 零漂移锚 1 |
| 2 | `uniform_256_kv` | `L0` Uni `256` | `28 × 256` | `7,168` (`14.00`) | `256/256` | 低预算 `14 MiB` 简单基线 |
| 3 | `uniform_220_kv` | `L0` Uni `220` | `28 × 220` | `6,160` (`12.03`) | `220/256` | 同 `12 MiB` `L0` 均匀对照（`+16` tok） |
| 4 | `u512_uni28_12m` | `L0` Uni `512` | `16×219 + 12×220` | `6,144` (`12.00`) | `219–220/256` | 精确 `12.00 MiB` 28 层均匀驱逐 |
| 5 | `u512_inflight16` | `L0` Uni `512` | `L0–15: 512, L16–27: 0` | `8,192` (`16.00`) | `256/256` | `Uniform-512 + L15 早退` |
| 6 | `u512_slim12_uni` | `L0` Uni `512` | `L0–7: 256 (stride-2), L8–15: 512, L16–27: 0` | `6,144` (`12.00`) | `256/256` | 零注意力组合主候选 |
| 7 | `u512_slim12_attn` | `L0` Uni `512` | `L0–7: 256 (512-tok attn), L8–15: 512, L16–27: 0` | `6,144` (`12.00`) | `256/256` | 轻量 512-tok 显著性对照 |
| 8 | `u512_flip12_uni` | `L0` Uni `512` | `L0–7: 512, L8–15: 256 (stride-2), L16–27: 0` | `6,144` (`12.00`) | `256/256` | 同多重集翻转证伪对照 |
| 9 | `kv_inflight16_slim_grid_512` | Full `15,360` | `L0–7: 256, L8–15: 512, L16–27: 0` | `6,144` (`12.00`) | `256/256` | 原始 `Slim12` + C77 零漂移锚 2 |

（`e2e_benchmark` 额外纳入独立 `full_kv` 作为 `10` 臂参照。）

## 3. 预注册统计门禁与四路由判定

主指标：`video_equal_tie_fraction`（视频簇 bootstrap `10,000` 次、双侧符号翻转检验、种子 `78`）。

- **门禁一（非劣效，`margin = 1.50 pp` vs `uniform_512_kv`）**：`G1a_u512_inflight16_vs_u512`、`G1b_u512_slim12_uni_vs_u512`、`G1c_u512_slim12_attn_vs_u512`，要求 `ci95[0] > −1.50 pp` 且 `LOO_min > −1.50 pp`。
- **F1（`m = 4` Holm，同 `12 MiB` / 低预算 `14 MiB` 优势）**：`slim12_uni vs u220`、`slim12_uni vs uni28_12m`、`slim12_uni vs u256`、`slim12_attn vs uni28_12m`。
- **F2（`m = 4` Holm，机制消融与注意力必要性）**：`M1(slim12_uni − flip12_uni)`、`M2(slim12_uni − orig_slim12)`、`M3(slim12_attn − slim12_uni)`、`M4(slim12_uni − u512_inflight16)`。
- **四路由判定**：`u512_slim12_pareto_dominant` / `u512_slim12_non_inferior_no_budget_win` / `u512_early_exit_savings_only` / `orig_slim12_saliency_needed` / `stop_l0_slim12`。

## 4. AutoDL 云端运行与本地离线审计命令

```bash
cd /root/autodl-tmp/rely-ar-vlm
git fetch origin
git checkout -B research/c78-uniform-slim-pareto origin/research/c78-uniform-slim-pareto

# 1) 工程冒烟测试（2 视频 + 1×1 E2E，禁用门禁）
SMOKE_VIDEOS=2 bash scripts/run_c78_autodl.sh

# 2) 正式 180 视频全量运行 + 4 视频×3 轮交错独立 E2E 测速/显存 + 自动审计打包
bash scripts/run_c78_autodl.sh
```

```bash
# 本地离线严格审计与报告重建
python -B -m research.visual_memory.c78 <c78_out_dir> --audit \
  --c77-ref research/results/baselines_2026/c77_joint_reduction_gate_474328399399.tar.gz \
  --strict-c77-logits

python -B -m research.visual_memory.c78_analyze <c78_out_or_tar>
```
