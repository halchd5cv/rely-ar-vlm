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
