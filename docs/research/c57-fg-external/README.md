# C57｜前景实体关联与双侧保护门控在 64 段全新未见 Video-MME 长视频上的预注册外部确认

## 1. 背景与立项动机（基于 C55 与 C56 实测结论）

1. **C56（LoVR 37 视频 / 128 题，人工盲审定案）**：
   - 在连续 8 轮（C46–C53）未能击败 `tde65_single (45/126 = 35.71%)` 之后，**组合「去静态背景前景关联 `fg_sim` + 双侧保护门控」首次在人工盲审上创下 LoVR 128 题历史新高**：
     - `c56_matched`（锚点显著性优先）：**`49/127 = 38.58%`**（`+8/-5` vs `tde65_single`）
     - `c56_ours`（专属性差值 `d_nom` 排序）：**`47/127 = 37.01%`**（`+8/-7` vs `tde65_single`、`+10/-5` vs `tde65_ours`、`+21/-8` vs `stc`）
   - 正交消融确认：单改格内填充（`fg_single=44/126`）或单改门控但保留背景均值 `sim`（`c56_bg_ours=43/125`）均未击败 `tde65_single`；只有 `fg_sim` + 双侧保护门控同时起效。
   - **关键反直觉发现**：共享相同删除位置与替换数 `k` 时，按高显著性锚点原顺序接纳 `fg_sim` 伙伴的 `c56_matched` 反而领先按 `d_nom` 排序的 `c56_ours` `+2` 题。
2. **C55（32 段未见 Video-MME 长视频）**：
   - `tde65_single`（`α=0.65`）在零重调条件下精准复现倒 U 型峰值（`53.65%` vs `query_single=51.56%`, `stc=52.60%`），但 `N=32` 视频簇样本量不足，95% CI 跨零（`external_pass=False`）。

因此，**C57** 将 C56 胜出方案 `fg_anchor_assoc`（即 C56 `c56_matched`）零超参重调地带到 **64 段全新未见 Video-MME 长视频**（`192` 题 × `4` 循环选项排列 = `768` 次评分），并同步保留完整单变量正交消融臂，一次性检验其跨基准泛化性与统计显著性。

## 2. 零泄漏数据集切分

- 起点：`c31_data.reserve_ids()`（校验 `long_registry.csv` SHA-256，剔除 `dev32`、Run 39、Run 44 与已有 `*.jsonl`）。
- 额外剔除：
  - `docs/research/c32-reserve/audit.csv` 中的全部 **32 段 C32 已看视频**；
  - `c57.C55_TARGETS` 中冻结的全部 **32 段 C55 已看视频**。
- 剩余未见视频池（≥ 135 段）按 `sha256("C57/" + video_id)` 确定性排序，默认取前 **64 段**（可通过 `C57_VIDEOS` 环境变量调整，如快速摸底时设 `C57_VIDEOS=32`）。
- 每段视频抽取 512 帧，每题执行 4 次循环选项排列；**问题相关性 `s_q` 仅使用题干文本（绝不输入选项）**。
- 逐视频顺序下载 → 抽 512 帧 → 立即删除 `c57_sources/{vid}.mp4`，控制云端磁盘占用。

## 3. 实验臂（8 个 = 4 个参照基线 + 4 个正交消融/主臂）

固定总预算 `3500`（核心 `2220` STC + `32` 个背景均值 `medoid` 关键帧 × 每帧 `40` token）、`α = 0.65`、`T33` 位置编码、`Qwen2.5-VL-7B-Instruct`（BF16 / SDPA）、0 次额外 LLM 前向：

| 实验臂 | 对应 C56 臂 | 角色 | 变化项 |
| --- | --- | --- | --- |
| `full` | `full` | 参考上限 | 全量 512 帧（15,360 token） |
| `stc` | `stc` | 预注册主对照 1 | 纯视觉剪枝（STC） |
| `query_single` | `query_single` | 预注册主对照 2 | 朴素题干相关性（`α=0.00`）+ 背景填充 |
| `tde65_single` | `tde65_single` | 预注册主对照 3 | TDE 部分去混杂（`α=0.65`）+ 背景填充 |
| `fg_single` | `fg_single` | 正交消融 1 | 仅将 32 帧格内填充改为前景新颖度 $\nu(t,u)$ |
| `fg_bg_assoc` | `c56_bg_ours` | 正交消融 2 | 前景填充 + 背景相似度 `sim` + 双侧保护门控 |
| `fg_excl_assoc` | `c56_ours` | 正交消融 3 | 前景填充 + 前景相似度 `fg_sim` + `d_nom` 专属排序 |
| **`fg_anchor_assoc`** | **`c56_matched`** | **预注册主臂** | **前景填充 + 前景相似度 `fg_sim` + 锚点显著性优先** |

**通过判据（`external_pass`）**：按视频簇配对 bootstrap（10,000 次，种子 57）与双侧视频级符号翻转检验（100,000 次，种子 57），`fg_anchor_assoc` 相对全部三个预注册主对照（`stc`、`query_single`、`tde65_single`）均满足 `Δ > 0`、`95% CI` 下界 `> 0` 且 `p < 0.05`；同时报告三比较 Holm-Bonferroni 校正 `holm_p`、`shift=0` 原序、`4/4` 一致全对、平均替换数 `mean_k` 及 `fg_excl_assoc vs tde65_single` 探索性对照。

## 4. 运行与复核命令

```bash
# AutoDL 云端运行（默认 64 段全新未见视频）
bash scripts/run_c57_autodl.sh

# 可选：先跑 32 段快速验证
C57_VIDEOS=32 bash scripts/run_c57_autodl.sh

# 本地离线校验
python -B -m research.visual_memory.c57 <解包目录> --audit
```
