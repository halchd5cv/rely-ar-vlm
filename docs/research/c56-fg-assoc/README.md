# C56｜去静态背景前景关联 + 双侧受保护门控 + 初筛正交消融

严格遵循 [研究方向.md](../../../研究方向.md) 顶部「导师最新建议与当前实验主线」（五步法），在 **C45 相同 37 视频 / 128 题、3500 总预算、0 次额外 LLM 前向、RTX 6000D** 条件下，一次性修复从 C45 退化题中定位的三个根因：

1. **格内填充方向修正（对应导师第 3 条：局部细节丢失）**：
   原 `priority = cos(x, mu_t)` 保留最像均值的背景块。C56 改为时空前景新颖度：
   $$\nu(t, u) = 1 - \tfrac{1}{2}\langle \mathbf{x}_{t,u}, \boldsymbol{\mu}_t\rangle - \tfrac{1}{2}\langle \mathbf{x}_{t,u}, \boldsymbol{\mu}_{\text{vid}}\rangle$$
2. **去静态背景的前景实体关联（对应导师第 4 条：关联保持模块）**：
   取每格新颖度最高的前 `M=16` 个前景 patch，去除全片静态均值分量 $\boldsymbol{\mu}_{\text{vid}}$ 后归一化得前景向量 $\tilde{\mathbf{f}}_t$，以 $S_{\text{fg}}(a,b)=\langle \tilde{\mathbf{f}}_a, \tilde{\mathbf{f}}_b\rangle$ 替代被背景主导的全帧均值余弦。
3. **双侧受保护专属关联门控**：
   保护 `single[16:32]` 中已拥有专属远距关联的在位帧（防止再现 `lvs1602/lvs1260/lvs0416` 误删真证据），仅驱逐无专属关联的最低显著性在位帧，并保持 `c56_ours` 与 `c56_matched` 删除集合严格一致。
4. **初筛覆盖率对照（对应导师第 5 条：成熟关键帧初筛检验）**：
   同步比较背景均值 `64-medoid`（`c56_ours`）与前景变化 `64-medoid`（`c56_fgmed_ours`），并输出 `step5_prescreen`（进关联模块前的双段覆盖上限）和 `step3_flip_matrices`（相对 `full` 的四格翻转与丢证拆分）。

## 实验臂（12 个 = 7 个 C45 强校验参照 + 5 个正交消融）

| 实验臂 | 角色 | 变化项 |
| --- | --- | --- |
| `full`, `stc`, `query_single`, `c43_ours`, `tde65_single`, `tde65_ours`, `tde65_matched` | C45 参照 | 逐视频 SHA-256 严格核对 `c46_reference.json` |
| `fg_single` | 消融 1 | 仅将 `tde65_single` 32 帧格内填充改为前景新颖度 $\nu(t,u)$ |
| `c56_bg_ours` | 消融 2 | 前景填充 + 背景相似度 `sim` + 双侧保护门控 |
| **`c56_ours`（主臂）** | **核心** | 前景填充 + 前景相似度 `fg_sim` + 双侧保护门控 |
| `c56_matched` | 等量对照 | 与 `c56_ours` 相同删除位置与替换数 `k`，按原始贪心顺序取伙伴 |
| `c56_fgmed_ours` | 消融 3（第 5 条） | 将 64 候选初筛替换为前景变化 `medoids(fg_sim)` |

## 云端运行与本地复核

```bash
# AutoDL 云端运行
bash scripts/run_c56_autodl.sh

# 本地离线校验
python -B -m research.visual_memory.c56 <解包目录> --audit

# 自动继承历史盲审标签（只新审新增回答）
python -B -m research.visual_memory.c56 <解包目录> --prefill \
  .rely-data/c43-analysis/c43_blind_review_done.json \
  .rely-data/c44-analysis/c44_blind_review_done.json \
  .rely-data/c45-analysis/c45_blind_review_done.json

# 生成终审报告
python -B -m research.visual_memory.c56 <解包目录> --review <终审JSON路径>
```

## C56 云端实测离线核验与阶段发现（待人工盲审终审）

- **归档与核验**：`research/results/baselines_2026/c56_fg_assoc_e5f280a5241b.tar.gz`（`56,648,393` bytes，SHA-256：`75f1107c306797b7f78d7710b589c0739a9d2b808a57302d6863099702e40ac4`），`SHA256SUMS` **`79/79` 通过**，`python -B -m research.visual_memory.c56 <解包目录> --audit` 通过（37 视频全部通过 `c46_reference.json` 逐视频校验，零漂移）。
- **盲审继承进度**：从 10 份历史 `blind_review_done.json`（C43–C53）自动继承 **`513/622`** 条人工终审判定（保留 `3` 条历史未决），仅剩 **`106`** 条新增回答待人工盲审（工作台已生成至 `.rely-data/c56-analysis/c56_review.html`）。

### 1. 确定性覆盖率与导师第 5 条初筛检验（不依赖自动判分）

- **导师第 5 条初筛覆盖上限（`step5_prescreen`）**：
  - 背景均值 `64-medoid`（`bg_medoids_64`）：**`68/128 (53.1%)`**
  - 正交去均值前景 `64-medoid`（`fg_medoids_64`）：**`58/128 (45.3%)`**（下降 `-10` 题，说明直接正交去掉全片均值 $\boldsymbol{\mu}_{\text{vid}}$ 破坏了跨片段共享场景连续性）
- **双段增强覆盖（`evidence`）**：
  - `c56_bg_ours`（`sim` + 双侧保护门控）：**`both = 36/128 (+9/-2)`**，平均替换数从 C45 `tde65_ours` 的 `4.32` 砍半至 **`2.38`** 仍保住 36 题（相对 `matched=30/128` 领先 `+6`）；
  - `c56_ours`（`fg_sim` + 双侧保护门控）：`both = 30/128 (+3/-2)`（与 `c56_matched=30/128` 持平）；
  - `c56_fgmed_ours`：`both = 30/128 (+0/-3)`；`fg_single`：`both = 29/128`。

### 2. 自动判分与导师第 3 条四格翻转（仅作探索性参考，以人工盲审终审为准）

| 实验臂 | 自动判分 (`correct/resolved`) | 准确率 | `common` (111) | 相对 `full` (`1→1 / 1→0 / 0→1 / 0→0 / 未决`) | `1→0` 中 `both=True / False` |
| --- | ---: | ---: | ---: | --- | --- |
| `full` | 46/124 | `37.10%` | `37.84%` | — | — |
| `stc` | 41/124 | `33.06%` | `34.23%` | `28 / 17 / 12 / 63 / 8` | — |
| `query_single` | 48/123 | `39.02%` | `38.74%` | `31 / 13 / 15 / 61 / 8` | `2 / 11` |
| `tde65_single` | 50/124 | `40.32%` | `40.54%` | `30 / 14 / 18 / 59 / 7` | `1 / 13` |
| `tde65_ours` | 46/123 | `37.40%` | `38.74%` | `32 / 13 / 12 / 63 / 8` | `1 / 12` |
| `tde65_matched` | 47/122 | `38.52%` | `38.74%` | — | — |
| **`fg_single`** | **52/122** | **`42.62%`** | `40.54%` | **`32 / 13 / 18 / 56 / 9`** | **`0 / 13`** |
| `c56_bg_ours` | 47/122 | `38.52%` | `38.74%` | — | — |
| `c56_ours` | 50/122 | `40.98%` | `40.54%` | `29 / 15 / 19 / 56 / 9` | `1 / 14` |
| `c56_matched` | **53/122** | **`43.44%`** | `41.44%` | — | — |
| `c56_fgmed_ours` | 49/121 | `40.50%` | **`42.34%`** | `31 / 13 / 17 / 57 / 10` | `1 / 12` |

> **关键待人工盲审确认点**：自动判分中 **`fg_single`**（仅修复格内 `+cos(x, mean)` 反向背景填充为时空前景新颖度 $\nu(t,u)$，不改 32 帧选点）升至 `52/122 (42.62%)` 且 `both=True` 时 `1→0` 降至 `0/13`；但同时 `c56_matched` 也达到 `53/122`。因历史多次出现自动判分与人工盲审反转，必须完成 106 条新增回答盲审后再定案。
