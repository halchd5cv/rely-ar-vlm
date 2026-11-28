# 路径 2 设计方案：Patch-Level 空间因果去偏（PatchCausal-GLA）

**日期**：2026-11-28  
**分支**：`research/causal-gla-v2`  
**核心目标**：突破冻结全局单向量 CLIP（CLS Token）在真实多物穿戴（`context` 域）与小目标配饰（`earrings`, `ring`, `glasses`）上的空间耦合天花板，在**零额外分割模型、单次 CLIP 前向**的约束下，实现同口径 FP32 下显著超越纯零样本基线（`0.6311`）的开放集商品识别与校准。

---

## 1. 动机与问题本质

前序实验（`research/README.md` 与 `检验记录.md`）已系统排除了量化误差、合成增强（CCC / LG-CCI）、Loss 权重以及直接混入多物共现街拍图的表层因素，锁定了本质瓶颈：
1. **空间淹没（Spatial Dilution）**：在 `rely-diag-v1` 的 `context` 穿戴图中，目标商品（尤其是 `earrings`）往往只占画面的 `< 2%`～`15%`，全局 `[CLS]` Token 被人脸、手部、墙面、街景与伴生衣物主导；
2. **多物共现混杂（Co-occurring Confounder）**：全局单向量无法在空间上区分“目标商品 Patch”与“人像/背景混杂 Patch”，导致 `other` 参照组（`a person without a particular product`）和伴生类别（如 `earrings → necklace`、`top ↔ pants`）持续产生虚假高激活。

---

## 2. 数学设计：空间结构因果模型（Spatial SCM）与 ClearCLIP Patch 提取

### 2.1 无参空间对齐 Patch 提取（MaskCLIP / ClearCLIP 机制）
直接取标准 CLIP ViT 最后一层 `last_hidden_state[:, 1:, :]` 会因 Q-K 全局注意力混叠导致空间错位。在最后一层 Transformer Block（`encoder.layers[-1]`）中，将进入最后一层的空间 Token 经 `layer_norm1` → `self_attn.v_proj` → `self_attn.out_proj` → `post_layernorm` → `visual_projection` 投影到 CLIP 共享图文空间并 L2 归一化，无需修改任何权重即可在**单次前向**中同时获得：
- 全局表征 $g \in \mathbb{R}^D$（与原生 `get_image_features` 严格一致）；
- 空间对齐局部 Patch 表征 $P = \{p_1, \dots, p_M\} \in \mathbb{R}^{M \times D}$（`ViT-B/32`: $M=49$；`ViT-B/16`: $M=196$）。

### 2.2 空间反事实去混杂与 Top-K 局部因果聚合
设 $T_k$ 为类别 $k \in \{1,\dots,K\}$ 的文本提示词嵌入集合，$T_{\text{conf}}$ 为与商品品类严格不相交的纯人像/环境混杂原型集合（如人脸、皮肤、手部、头发、室内墙面、街道、草地等）。对每个空间 Patch $m \in \{1,\dots,M\}$：

1. **混杂激活得分（Confounder Activation）**：
   $$c_m = \max_{t \in T_{\text{conf}}} \langle p_m, t \rangle$$
2. **类别空间响应与去混杂直接效应（De-confounded Patch Response）**：
   $$s_{m, k} = \max_{t \in T_k} \langle p_m, t \rangle, \qquad r_{m, k} = s_{m, k} - \beta_{\text{conf}} \cdot c_m$$
3. **Top-K 局部因果注意力池化（聚焦小目标与前景商品）**：
   对每个类别 $k$，仅保留 $r_{m,k}$ 最大的前 $K_p$ 个局部 Patch（记为 $\mathcal{N}_k$），做温度为 $\tau_p$ 的软加权聚合：
   $$w_{m, k} = \frac{\exp(r_{m, k} / \tau_p)}{\sum_{j \in \mathcal{N}_k} \exp(r_{j, k} / \tau_p)}, \qquad \text{PatchScore}_k(x) = \sum_{m \in \mathcal{N}_k} w_{m, k} \cdot s_{m, k}$$
4. **反事实背景 Patch 偏置估计（零分割模型 TDE）**：
   选取混杂得分 $c_m$ 最高的顶部比例（如前 25%）Patch 集合 $\mathcal{B}(x)$，计算其平均类别响应并去均值：
   $$z_{\text{bg}, k}(x) = \tau_0 \cdot \frac{1}{|\mathcal{B}|}\sum_{m \in \mathcal{B}} s_{m, k}, \qquad \tilde{z}_{\text{bg}, k}(x) = z_{\text{bg}, k}(x) - \frac{1}{K}\sum_{j=1}^{K} z_{\text{bg}, j}(x)$$
5. **全局-局部空间因果 TDE 融合**：
   $$z_{\text{PatchCausal}, k}(x) = (1 - \alpha_{\text{loc}}) \cdot z_{\text{global}, k}(x) + \alpha_{\text{loc}} \cdot \tau_0 \cdot \text{PatchScore}_k(x) - \beta_{\text{bg}} \cdot \tilde{z}_{\text{bg}, k}(x)$$
   随后送入已验证的 Open-Set GLA 校准与 Knownness 拒识框架（`gla_calibrator.py`）。

---

## 3. 消融实验矩阵（`research/eval/eval_patch_causal.py`）

在 `rely-diag-v1`（481 张）上，于 `CLIP ViT-B/32` 和 `CLIP ViT-B/16` 双骨干下执行同口径 FP32 阶梯消融：
1. `fp32-zeroshot-native`：原生 `product_vision` 规则零样本（确立 `B/32` 与 `B/16` 公平参照线）；
2. `fp32-global-gla-oof5`：仅全局 CLS + Open-Set GLA（剥离 GLA 校准本身收益）；
3. `fp32-patch-local-oof5`：全局 + 局部 Top-K Patch（`beta_conf=0, beta_bg=0`，检验单纯局部池化收益）；
4. `fp32-patch-causal-oof5`：完整 **PatchCausal-GLA**（全局 + 去混杂 Top-K Patch + 反事实背景 Patch 减除 + Open-Set GLA）。
