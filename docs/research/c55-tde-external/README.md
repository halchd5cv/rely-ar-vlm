# C55｜`tde65_single` 外部未见视频预注册确认实验

## 背景与动机

C46–C53 连续 8 轮在旧 37 视频上叠加学习组件（局部匹配、门控、query、Ridge、Jackknife、MLP），但**人工盲审均未稳定击败免训练零额外前向的 `tde65_single`**；同时 C51–C54 反复复用同一 21 视频（68 题）且出现了教师 `logp`/自动判分与人工盲审的系统性反转。

**C54 已叫停。** C55 将 C45 中最干净、最契合因果去偏主线的 **`tde65_single`** 直接带到**真正未见过的 Video-MME 预留长视频**上进行一次性预注册外部确认。

## 零泄漏数据集切分

- 起点：`c31_data.reserve_ids()`（校验 `long_registry.csv` SHA-256，剔除 `dev32`、Run 39、Run 44 及已有 `*.jsonl`）。
- 额外剔除：`docs/research/c32-reserve/audit.csv` 中的全部 **32 段 C32 已看视频**。
- 剩余未见视频池（≥ 170 段）按 `sha256("C55/" + video_id)` 确定性排序，默认取前 **32 段**（可用 `C55_VIDEOS` 调整为更大规模）。
- 每段视频抽取 512 帧，每题执行 4 次循环选项排列；**问题相关性 `s_q` 仅使用题干文本（绝不输入选项）**。

## 实验臂与预注册比较

固定总预算 `3500`（核心 `2220` STC + `32` 个 medoid 关键帧 × 每帧 `40` token）、`T33` 位置编码、`Qwen2.5-VL-7B-Instruct`（BF16 / SDPA）：

- **主臂**：`tde65_single`（`α = 0.65`）
- **预注册主对照**：`query_single`（`α = 0.00`）、`stc`（纯视觉剪枝）
- **参考上限**：`full`（全量 512 帧）
- **探索性 `α` 曲线**：`0.35 / 0.50 / 0.80 / 1.00`（`tde35_single`, `tde50_single`, `tde80_single`, `tde100_single`）

**通过判据（`external_pass`）**：按视频簇配对 bootstrap（10,000 次，种子 55）与双侧视频级符号翻转检验（100,000 次，种子 55），`tde65_single` 相对 `query_single` 和 `stc` 均满足 `Δ > 0`、`95% CI` 下界 `> 0` 且 `p < 0.05`。

## 运行与复核命令

```bash
# AutoDL 云端运行（默认 32 段全新未见视频）
bash scripts/run_c55_autodl.sh

# 扩展至 64 段（可选）
C55_VIDEOS=64 bash scripts/run_c55_autodl.sh

# 本地离线校验
python -B -m research.visual_memory.c55 <解包目录> --audit
```
