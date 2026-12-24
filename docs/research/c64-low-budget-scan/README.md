# C64｜Video-MME `dev32` 高压缩比工作点扫描（512 / 1024 / 1500 / 3500 Token）

## 1. 动机

在 `3500` Token（约 `22.8%` 保留率）下，纯视觉 `STC` 在 Video-MME（C55+C57 合并 96 段未见视频：`Full 51.04%` vs `STC 49.57%`，差 `1.47 pp`）与 HERBench（C59/C62：`Full 29.18%` vs `STC 27.02%`，差 `2.16 pp`）上已近饱和，压缩掉分空间极窄。

本轮 **C64** 采用**零新算法**的极简探针设计，直接复用已缓存的 `Video-MME dev32`（32 视频 / 96 题 × 4 循环选项排列 = 384 次评分，零新下载，约 75 段未见预留视频继续封存），将视觉预算下压到 **`512 / 1024 / 1500 / 3500` Token**，定位 `Full → STC` 掉分真正达到 `≥ 8–10 pp` 的高压缩工作点。

## 2. 实验配置与公平性纪律

- **四个预算档（严格满足 `core_budget + keyframes * per_keyframe == B`）**：
  - `512`：`core=256 + 8 × 32`
  - `1024`：`core=544 + 12 × 40`
  - `1500`：`core=860 + 16 × 40`
  - `3500`：`core=2220 + 32 × 40`（与 C55 逐位一致）
- **5 个现成基线（共 17 个臂 = `full` + 4 档 × 4 方法）**：`full`、`uniform`、`stc`、`query_single`（`α=0.00`）、`tde65_single`（`α=0.65`）。
- **同预算探测防泄漏**：每个预算档 `B` 的盲先验 `s_b` 与题干相关性 `s_q` 均在该档自己的 `stc_B` 上探测（绝不使用更高预算探测低预算），且题干相关性仅输入题干文本、绝不输入选项。
- **评分与统计口径**：主指标采用**并列均分（`tie_fraction`）**，同步报告 `strict`（唯一最高）与 `argmax`、`shift=0` 与 `all4_strict`；按视频簇配对 bootstrap（10,000 次）与双侧符号翻转检验（100,000 次，种子 64），并对 4 档 `tde65_single_B - stc_B` 做 Holm-Bonferroni 校正。
- **分段计时口径**：独立记录 `encode_s`、`sim_s`、逐档 `plan_s`、`blind_s`、`query_s` 及逐臂最终 LM `mean_lm_ms`。

## 3. 云端运行与本地复核

```bash
# AutoDL 云端运行（使用已有 dev32 512f 缓存）
bash scripts/run_c64_autodl.sh

# 本地离线校验
python -B -m research.visual_memory.c64 <解包目录> --audit
```
