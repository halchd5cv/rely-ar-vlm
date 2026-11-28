# Causal-GLA v2 设计方案：修复同口径 FP32 退化、真实 Context 域监督与外部 SOTA 对照

**日期**：2026-11-28  
**目标分支**：`research/causal-gla-v2`  
**对应全量问题清单**：问题 1（FP32 同口径打赢 `0.6311` 零样本）、问题 2（白底单域缺少真实 context 监督）、问题 3（Context 域断崖与 `earrings` 小目标短板）、问题 4（固定服务点 3.5% 折损）、问题 5（独立验证集与超参零泄漏）、问题 6（3 随机种子 + 多骨干 `ViT-B/16` + 外部 SOTA 基线对照）。

---

## 1. 代码级根因诊断（为什么 v1 在同口径 FP32 上输给 Zero-shot）

在逐类核对 `rely-diag-v1-fp32-onnx-zeroshot`（`Macro-F1 = 0.6311`）与 `rely-diag-v1-fp32-onnx-oof5`（`Macro-F1 = 0.6053`）报表以及训练/推理源码后，定位出两个此前未被暴露的底层算法缺陷：

1. **Double-GLA 双重先验去偏 Bug（直接导致 `earrings` 单类崩盘）**：
   - 训练期 `losses.py::gla_cross_entropy` 已对已知类 logit 加上 $+\gamma_{\text{src}} \log \pi_{\text{src}}$，训练收敛后的 `z_ft` 本身即为先验平衡后的 logit；
   - 但推理期 `eval_adapter.py` 与 `product_vision.py` 对 `z_ft` **再次减去** $-\gamma_{\text{src}} \log \pi_{\text{src}}$，造成双重去偏。
   - 在 `rely-train-hf-v1`（`earrings=200`, `necklace=170`, `ring=63`）上，这导致 `earrings` 被过度惩罚，F1 从 Zero-shot 的 `0.5507` 暴跌至 `0.3667`（`-0.1840`，44.7% 误判为 `necklace`），单类即拉低 7 类 Macro-F1 `0.0263`（几乎解释了 `0.6311 → 0.6053` 的全部差距）。
2. **`ood_energy_margin_loss` 绝对能量阈值与 `logit_scale ≈ 95.3` 量级错配（压塌视觉-文本余弦）**：
   - `losses.py::ood_energy_margin_loss` 使用绝对阈值 `m_in = -6.0, m_out = -2.0`；而 CLIP 乘以 `logit_scale ≈ 95.3` 后正常已知类自由能约为 `-25`。
   - 为强行把 OOD 样本压至 `E_out > -2.0`（第 1 轮 OOD 损失高达 `114.89`），Adapter 学出了整体压低视觉-文本余弦的捷径（`maxcos` 从 Zero-shot 的 `~0.26` 掉到 Adapter 的 `~0.05–0.16`），损害了跨域与细粒度泛化。

---

## 2. Causal-GLA v2 核心改进（4 个可消融模块）

### 模块 A：算法修复（无需新数据即可先在 `rely-train-hf-v1` 上验证）
1. **解耦训练/推理先验系数（`gamma_src` vs `gamma_src_infer`）**：
   - 训练期保留 `gamma_src = 0.8` 平衡分类边界；
   - 推理期引入独立导出字段 `gamma_src_infer`（v2 默认 `0.0`，避免对已去偏的 `z_ft` 重复减先验；仅对未微调的 `z_zs` 保留 $-\gamma_{\text{zs}} \log \pi_{\text{zs}}$）。
   - 向后兼容：旧 `.npz` 无 `gamma_src_infer` 字段时自动回退至 `gamma_src`。
2. **尺度不变相对能量边界损失（`ood_mode="relative"`）**：
   $$\Delta E(x) = \frac{1}{\tau_{\text{ref}}}\left(\log \sum_{k=1}^{K} \exp\big(z_k(x)\big) - z_{\text{other}}(x)\right), \quad \tau_{\text{ref}} = 100.0$$
   $$\mathcal{L}_{\text{ood-rel}} = \mathbb{E}_{x \in \mathcal{D}_{\text{id}}}\Big[\max\big(0,\, m_{\text{id}} - \Delta E(x)\big)^2\Big] + \mathbb{E}_{x \in \mathcal{D}_{\text{ood}}}\Big[\max\big(0,\, \Delta E(x) - m_{\text{ood}}\big)^2\Big]$$
   默认 $m_{\text{id}} = 0.04,\; m_{\text{ood}} = -0.01$。只拉大已知类自由能与 `other` 参照组的相对间隔，绝不压塌整体余弦尺度。
3. **零样本语义锚点正则（`--lambda-anchor`）**：
   $$\mathcal{L}_{\text{anchor}} = \mathbb{E}_{x \in \mathcal{D}_{\text{id}}}\Big[1 - \cos\big(f_\theta(e_{\text{full}}),\, e_{\text{full}}\big)\Big]$$
   约束残差 Adapter 在白底源域微调时不偏离 CLIP 原始开放世界语义流形，保护细粒度与小目标（`earrings`）泛化。

### 模块 B：独立验证集、真实 Context 域监督与多骨干对照
1. **独立分层验证集（`--val-ratio 0.2`）**：
   - 将训练集按 `label|domain` 分层切分为 `train`（80%）与 `val`（20%），超参选择（`lambda_zs`）与源域 RCPS 校准在独立 `val` 上完成，`rely-diag-v1` 彻底冻结只做最终测试。
2. **多骨干验证**：
   - 在云端已缓存的 `openai/clip-vit-base-patch32` 与 `openai/clip-vit-base-patch16` 上执行完全同口径对比（`ViT-B/16` 将 Patch 面积缩小 4 倍，直接缓解 `earrings` 等小目标空间信息损失）。
3. **真实 Context 域数据补充（Step 3）**：
   - 在验证模块 A + `ViT-B/16` 后，通过公开真实穿戴图补充 `context` 域训练监督（严格 `SHA-256 + dHash <= 4` 防泄漏），彻底解决白底单域偏移与固定服务点 RCPS 保守折损。

### 模块 C：外部 SOTA 同口径基线对照（`research/eval/eval_external_baselines.py`）
在同一 FP32 骨干、同一训练集、同一 `rely-diag-v1` 与 `report.py` 口径下，对比：
1. `FP32 Zero-shot (MCM)`：纯零样本 + 温度缩放 MSP 拒识（Ming et al., NeurIPS 2022）；
2. `FP32 Zero-shot (Energy)`：纯零样本 + Free Energy 拒识（Liu et al., NeurIPS 2020）；
3. `Linear Probe + GLA`：冻结视觉特征 + 逻辑回归/线性分类头 + GLA 先验消偏；
4. `Tip-Adapter` & `Tip-Adapter-F`（Zhang et al., ECCV 2022）：轻量视觉缓存检索与微调标杆；
5. `Causal-GLA v2`（3 随机种子 `42, 123, 2026`，报 `mean ± std` + 成对 McNemar / Bootstrap 95% CI）。

---

## 3. 验收标准（Goal-Driven）

1. **Step 1（本地代码与单测）**：`pytest -q tests -ra` 全量通过（含 v2 相对能量损失、Anchor 正则、`gamma_src_infer` 向后兼容单测）。
2. **Step 2（云端 GPU 第一轮：模块 A + 多种子 + 外部 SOTA + `ViT-B/16`）**：
   - 同口径 FP32 `ViT-B/32` 下，`earrings` F1 显著恢复，整体 Macro-F1 超越 `0.6311`（同时保持 `Near FPR@95 < 0.37`、`Known ECE < 0.06`）；
   - `ViT-B/16` 同口径对照完整落盘；
   - 外部 SOTA（MCM / Energy / Linear-GLA / Tip-Adapter）完整同口径表落盘。
3. **Step 3（云端 GPU 第二轮：真实 Context 域监督 + 局部多尺度）**：
   - `Context F1` 相对 `0.3133` 显著拉升，固定服务点与 5-Fold OOF 落差收窄至 `< 1.5%`。
