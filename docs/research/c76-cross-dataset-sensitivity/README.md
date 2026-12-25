# C76｜跨数据集独立验证视觉 KV 层间敏感性规律（预注册方案）

> 状态：**代码与预注册已完成，等待云端 CPU 备数与 GPU 正式验证（2026-12-26）**  
> 分支：`research/c76-cross-dataset-sensitivity` ｜ 数据集：**`LongVideoBench` 官方验证集（纯视觉、无字幕子集）**  
> 禁区：**继续严格封存 `Video-MME` 剩余约 75 段未见长视频；停止在 `Video-MME dev32` 上继续调参。**

## 1. 研究动机与独立审核修正

C71–C75 在同一批 `Video-MME dev32`（32 段视频）上观察到相互呼应的探索性现象：有题读出在 L13–16 跃升（C71–C72）、无题 L10–17 加厚点估计最高（C73–C74，vs `uni18` `+2.47 pp, Holm p=0.181`）、固定总预算下 `G3 (L12–15)` 削减至 `128` 和 `0` 分别掉分 `3.21 pp` 和 `5.64 pp`（C75，双轨 `Spearman ρ = 0.857`，但所有单组及区域对比均未通过 Holm 校正）。

独立审核与本次立项复核确认 **7 项关键问题并全部在本轮代码/方案中修正**：

1. **样本不稳定性**：C75 剔除 `5LU_XY0z2ZY` 与 `7tLtu3QT2OI` 两段高影响视频后，`G3` 掉分从 `−3.21 / −5.64 pp` 缩至 `−1.76 / −2.41 pp`，且 `att128` 最敏感组漂移为 `G1 (L4–7)`；C75 自身 bootstrap 中 `att128` 选 `G3` 为最敏感组的频率仅 `65.5%`（`G1` 为 `27.2%`）。本轮通过 `N = 180` 独立视频与 bootstrap 最敏感组频率检验稳定性。
2. **时间覆盖混杂**：`c73_design.py` 中 `select_grid_balanced` 在 `budget < 256` 时切换为合并时间格抽样，因此 `512 → 128` 同时改变 KV 数量与时间覆盖。本轮核心新增 **`att256` 轨道（`4×256 + 16×555 + 8×554 = 14,336`）**，并在代码与 `--audit` 中强制断言目标组及全 28 层均为 **`256/256` 时间格全覆盖**。
3. **官方仓库权限与体积**：官方 `longvideobench/LongVideoBench`（`60d1c89c1919a198b73be39c2babb213b29d6a5c`）为 `gated=auto`（无 token 返回 401）且打包为 `31` 个分片共 `150.47 GiB`。本次核实两个免门控固定版本镜像：`lccshunli/LongVideoBench@a8be12cb0a7caa0ce998c996783ec2fdbe38be4d`（含字节级一致官方 `lvb_val.json`，`1,306,284` bytes，SHA-256 `d32bf2e0cbbdb4fa2e99666a5a49b5a19bca2ceec69222c9a7d3aad567d1fa23`）和 `Jialuo21/LongVideoBench@0c30edb990835a4ffd48059cd84d0680c62887a3`（含解包 `videos/*.mp4`，`246/246` 合格长视频完整匹配，总计 `15.64 GiB`，均值 `65.1 MiB`）。按需仅下载抽中的 `180` 段视频（约 `11.5 GiB`）。
4. **跨数据集视频去重**：交叉比对 `docs/research/cycle2-stage1/videomme_ids.csv`（LF SHA-256 `f9824d08cc8bff89637bff3d87b9f8b4a1053f94bfd980ad278d90c3a5edec40`）发现 `LongVideoBench val` 与 `Video-MME` 存在 **2 段重叠视频**：`_qepWb_NVj4`（medium）和 `mOiEOs3ZlT8`（long）。代码硬性排除全部 900 个 Video-MME ID。
5. **长视频纵横比保护与 24GB 显存兼容**：采用 `ImageOps.pad(frame, (280, 168), color=(0, 0, 0))`（复用 `c38_inputs.py` / `c41_data.py`），保证所有视频固定 `grid = [256, 12, 20]`、`n_vis = 15,360`、`width = 60`（压缩比恒定 `29.9×`）；同时在 `c76.py` 中改为**单臂流式构建与释放 KV**，避免 23 臂同时驻留显存。
6. **变长选项数（$K \in \{3, 4, 5\}$）与等权统计层级**：LongVideoBench 合格长视频子集含 3/4/5 选一题目，不可硬编码四选一。实现泛化提示词、$K$ 次循环轮换、`A..E` 单 token 校验、`credit_k` / `margin_k` 与**视频级等权主指标 `video_equal_tie_fraction`**（消除每视频题数 1–3 与选项数 3–5 不均带来的加权扭曲），并同步报告 `question_level_*`。
7. **确认性检验族收敛**：主确认检验族收敛至新增无断层全覆盖 `att256` 轨道上的 **`m = 2`** 预设对比（`G3 vs L0–7`、`G3 vs L20–27`），避免多重比较过度分散功效；C75 原始区域对比与 `L12–19` 窗口列为次级复现族。

## 2. LongVideoBench 官方验证集审核与筛选规则

- **与官方评测口径的区别**：官方 `LongVideoBench`（NeurIPS 2024）主打交错视频+字幕（interleaved video + subtitles）且默认 `max_num_frames=64` 报告 overall accuracy；本实验为**纯视觉、无字幕、512 帧均匀采样、28 MiB 等预算 KV、循环选项轮换 `tie_fraction`**，结果**不可与官方带字幕排行榜直接对比**。
- **纯模型盲纳排标准**（零模型输出参与筛选）：
  1. 纳入 `duration_group in {600, 3600}`（181–600s 与 903–3574s；排除 8–60s 短片）；
  2. 排除 `video_id in videomme_ids.csv`（全部 900 个 Video-MME 视频）；
  3. 排除全部 7 个字幕依赖 `T*` 题型（`T2A, T2E, T2O, T3E, T3O, TAA, TOS`，实测长视频中 72%–100% 显式依赖 `subtitle`）；保留 10 个视觉题型（`E2O, E3E, O2E, O3O, S2A, S2E, S2O, SAA, SOS, SSS`，字幕词出现率仅 0%–3.4%）；
  4. 排除题干匹配正则 `\b(subtitle|subtitles|caption|captions|transcript)\b`（忽略大小写）的 4 道残余题；
  5. 校验 `2 <= len(candidates) <= 5`、选项非空、`correct_choice` 合法且 `question_id` 唯一。
- **合格池实测盘点**：共 **`246` 段独立长视频**（`dg=600: 132`、`dg=3600: 114`）、**`602` 道题**（3 选 1：`1` 题；4 选 1：`112` 题；5 选 1：`489` 题；均值 `2.45` 题/视频）。同视频全部合格题及其全部选项轮换绑定为同一统计簇。

## 3. 基于 C75 的统计功效分析与冻结样本量（`N = 180`）

由归档 `research/results/baselines_2026/c75_kv_layer_sensitivity_bb5f7dc3a03e.tar.gz`（`n = 32`，每视频 3 题）计算逐视频差值标准差，并按 LongVideoBench 均值 `2.447` 题/视频引入保守方差膨胀因子 $q_{\text{adj}} = \sqrt{3.0 / 2.447} = 1.1072$。双侧配对检验在 `m = 2` Holm（保守等价 $\alpha_{\text{eff}} = 0.025$）下的正态近似功效如下（可由 `c76_design.compute_c75_power_analysis()` 复现）：

| 对比（`att128` 代理方差） | `SD(32)` / `SD_adj` | `SD(去2异常=30)` | MDE | `N=100` (raw/adj) | `N=160` (raw/adj) | **`N=180` (raw/adj)** | `N=200` (raw/adj) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `G3 vs mean(G0, G1)` | `11.70 / 12.95 pp` | `8.13 pp` | `3.0 pp` | `0.63 / 0.53` | `0.84 / 0.75` | **`0.88 / 0.81`** | `0.92 / 0.85` |
| `G3 vs mean(G5, G6)` | `11.61 / 12.86 pp` | `8.93 pp` | `3.0 pp` | `0.63 / 0.54` | `0.85 / 0.76` | **`0.89 / 0.81`** | `0.92 / 0.85` |
| `L8–15 vs L0–7` | `6.65 / 7.37 pp` | `5.26 pp` | `2.0 pp` | `0.78 / 0.68` | `0.94 / 0.88` | **`0.96 / 0.92`** | `0.98 / 0.95` |
| `L8–15 vs L20–27` | `6.65 / 7.36 pp` | `5.91 pp` | `2.0 pp` | `0.78 / 0.68` | `0.94 / 0.88` | **`0.96 / 0.92`** | `0.98 / 0.95` |

- **冻结抽样方案（`SEED = 76`）**：按 `duration_group` 比例分层抽取 **`N = 180` 段视频**（**`dg=600`: `97` 段、`dg=3600`: `83` 段**），在保守膨胀假设下对 `3.0 pp` 目标效应达到 **`81%` 功效**。其余 `66` 段（`35 + 31`）作为确定性替补队列，仅在 CPU 备数阶段发生下载/解码失败时按顺序替补。
- **重要声明**：`att256` 轨道尚无先验实测方差与效应量；若其真实效应小于 `att128`，功效可能低于 80%。若出现阴性结果，必须结合 bootstrap 95% CI 区分“排除 $\ge 3\text{ pp}$ 效应”与“功效不足”。

## 4. 冻结模型、协议与 23 臂设计

- **冻结参数**：`Qwen2.5-VL-7B-Instruct`、BF16、SDPA、512 帧（`280×168` pad）、256 时间格、`T33` 位置编码、严格无题写入（截断至 `<|vision_end|>`）、`use_cache=True`、`grid-balanced` 选择器、`<|vision_end|>` post-mRoPE 注意力 × `‖V‖₂` 显著性、总视觉 KV 预算 **`14,336` 层-token（`28.00 MiB`）**。
- **7 组划分**：`G0: L0–3`、`G1: L4–7`、`G2: L8–11`、`G3: L12–15`、`G4: L16–19`、`G5: L20–23`、`G6: L24–27`。

| 轨道 | 臂数 | 目标 4 层 | 其余 24 层预算与固定余数规则 | 时间格覆盖 |
| --- | ---: | ---: | --- | --- |
| `full_kv` | `1` | `N` | `N`（`15,360`） | `256/256` |
| `kv_uni28_grid_512` | `1` | `512` | `512`（总计 `14,336`） | `256/256`（强校验） |
| **`att256`（主轨，新增）** | `7` | **`256`** | `16×555 + 8×554`（`554` 置于剩余 24 层的 `(0,3,6,9,12,15,18,21)`） | **`256/256`（强校验）** |
| `att128`（复现 C75） | `7` | `128` | `24×576`（精确零余数） | 合并时间格（`<256`） |
| `drop0`（复现 C75） | `7` | `0` | `16×597 + 8×598`（`598` 置于剩余 24 层的 `(0,3,6,9,12,15,18,21)`） | `0/256`（4 层断层） |

## 5. 预注册统计方案与判定标准（运行前冻结）

- **主指标**：视频级等权 `tie_fraction`（`video_equal_tie_fraction`）；辅助同步报告 `video_equal_{strict,argmax,shift0_tie,all_shifts_strict,margin}` 及题目级 `question_level_*`。
- **统计方法**：视频簇配对 bootstrap `95% CI`（`10,000` 次，种子 `76`）、双侧配对符号翻转检验（`nnz <= 20` 精确枚举，否则 `100,000` 次 MC + `+1` 校正）、Holm-Bonferroni 校正。
- **三层检验层级**：
  - **Tier 1 主确认检验族（`m = 2`, Holm）**：
    - `P1_att256_G3_vs_L0_7`：`kv_att256_g3_512 − mean(G0, G1)`
    - `P2_att256_G3_vs_L20_27`：`kv_att256_g3_512 − mean(G5, G6)`
    - 确认条件（`primary_att256_g3_confirmed = True`）：`P1` 与 `P2` **均**满足 `delta < 0`、`ci95[1] < 0`、`holm_p_primary < 0.05` 且 `leave_one_video_out_max_delta < 0`。
  - **Tier 2 次级跨数据集复现族（独立 Holm）**：`att256 L8–15`（`m=2`）、C75 原始 `L8–15`（`m=4`）、C75 `G3 vs L0–7/L20–27`（`m=4`）、`L12–19`（`m=6`）、各轨道逐组 vs `uni28`（`m=7 × 3`）。
  - **Tier 3 诊断与探索性分析**：bootstrap 最敏感组频率（评估敏感中心稳定性）、三轨道之间及 C76 vs C75 相同轨道之间的 Spearman $\rho$ + 95% bootstrap CI、LOO / 去前 2 高影响视频敏感性、以及按 `duration_group` / `topic_category` / `question_category` / `num_options` 的异质性分析（明确标为探索性）。
- **纪律**：正式实验期间禁止根据中间结果修改样本量、分组、指标、检验族或停止规则；**不得**以单个未校正 p 值、单一排名或 Spearman 相关作为确认性证据。

## 6. 后续科研决策矩阵

| C76 结果模式 | 下一步决策 |
| --- | --- |
| `primary_att256_g3_confirmed = True`（`att256` 上 `G3` 双侧确认） | 推进 **C77 跨模型验证**（如另一家族/规模 VLM） |
| 仅 `drop0`（或仅 `att128`）显著，而 `att256` 不支持 | 触发 `drop0_only_warning`，优先调查零 KV 断层、时间覆盖与干预强度混杂 |
| 敏感中心明显迁移至其他层组且 CI 清晰排除 `G3` 优势 | 调查数据集/题型分布依赖性，放弃固定 `L12–15` 叙事 |
| 整体不支持原假设 | 诚实报告阴性结果，结合 95% CI 区分“无实质效应”与“功效不足”，评估止损 |

现阶段**禁止**提前开展 KL 蒸馏、潜记忆槽训练或自适应预算网络训练。

## 7. 资源、耗时与成本估算

| 阶段 | 磁盘 / 下载 | 峰值显存（24GB 兼容） | 预计耗时 | 备注 |
| --- | --- | --- | --- | --- |
| CPU 备数（`180` 段视频） | 下载 `~11.5 GiB`；删除原 MP4 后 JPEG 缓存 `~1.3–1.8 GiB` | 无 GPU（`0` VRAM） | `15–35 min`（取决于带宽） | 建议无卡机器运行，省 GPU 费 |
| GPU Smoke Test（`2` 段） | — | `~18.9 GiB` alloc / `~21.5 GiB` reserved | `< 1 min` | 仅作工程正确性检查 |
| GPU 正式运行（`180` 段 × `23` 臂） | 产物 JSON `~50–80 MiB`（压包 `~8–15 MiB`） | `~18.9 GiB` alloc / `~21.5 GiB` reserved（单臂流式） | `~45–60 min`（RTX 6000D） | 按每视频 `~15–18 s` 估算（`3.1s` ViT + `1.8s` write + `23×11.8×0.03s` read + select/slice）；约 ¥5–¥8 |

## 8. AutoDL 云端分阶段运行命令（复用 `/root/autodl-tmp/rely-ar-vlm`）

### 阶段 1：拉取分支（无卡/有卡均可）

```bash
cd /root/autodl-tmp/rely-ar-vlm
git fetch origin
git checkout -B research/c76-cross-dataset-sensitivity origin/research/c76-cross-dataset-sensitivity
```

### 阶段 2：无 GPU 数据准备（推荐在 AutoDL 无卡模式开机执行）

```bash
# 先验证计划与纳排分布（秒级，不下载视频）
PLAN_ONLY=1 bash scripts/prepare_c76_data_autodl.sh

# 正式下载并缓存 180 段长视频（完成后自动删除原始 MP4 省盘，支持断点续跑）
HF_ENDPOINT=https://hf-mirror.com TARGET_VIDEOS=180 CLEANUP_VIDEOS=1 WORKERS=3 \
  bash scripts/prepare_c76_data_autodl.sh
```

### 阶段 3：切回 GPU 做 2 视频 Smoke Test（仅工程正确性检查，禁止看分调参）

```bash
SMOKE_VIDEOS=2 bash scripts/run_c76_autodl.sh
```

### 阶段 4：正式 180 视频全量 GPU 验证 + 离线审计 + 分析报告

```bash
# 支持断点续跑（每视频原子保存 case_<vid>.json）
bash scripts/run_c76_autodl.sh
# 若遇到极少数损坏样本需记录后继续：CONTINUE_ON_ERROR=1 bash scripts/run_c76_autodl.sh
```

完成后脚本自动执行 `--audit`、`c76_analyze` 生成 `C76_REPORT.md`、`SHA256SUMS` 校验及打包，并打印 `DOWNLOAD=/root/autodl-tmp/outputs/c76_cross_dataset_sensitivity_<commit>.tar.gz`。

### 本地离线复核与报告重建

```bash
python -B -m research.visual_memory.c76 <c76_out_dir> --audit \
  --c75-ref research/results/baselines_2026/c75_kv_layer_sensitivity_bb5f7dc3a03e.tar.gz

python -B -m research.visual_memory.c76_analyze <c76_out_or_tar> \
  --c75-ref research/results/baselines_2026/c75_kv_layer_sensitivity_bb5f7dc3a03e.tar.gz
```
