# 第 2 步设计稿：因果去偏与 GLA 校准的开放集商品识别（Causal-GLA）

**日期**：2026-11-27  
**分支**：`research/causal-gla-calibration`  
**路线**：路线 A（Training-Free 因果 TDE + GLA 校准基线，配合云端 GPU 可学习 Causal-GLA Adapter 双阶梯实验）

---

## 1. 背景与第 1 步诊断结论

在第 1 步基线评测（[rely-diag-v1-clip-b32-zeroshot/report.md](file:///d:/OneDrive/文档/ChatGPT/衣来rely/research/results/rely-diag-v1-clip-b32-zeroshot/report.md)，`n=481`，331 已知 / 150 未知）中，固定提示词零样本 `CLIP ViT-B/32` 暴露出三个结构性缺陷：

1. **上下文混杂偏置严重**：`clean` → `context` 域的 Known Macro-F1 从 `0.7618` 暴跌至 `0.2376`（`-0.5243`），闭集 Top-1 从 `0.8057` 跌至 `0.5000`。归因显示 `context` 域中 `other` 提示组胜出率达 `40.4%`、类别间隔 `<0.012` 达 `59.0%`，且人物/手部背景导致 `top` 被高置信误判为 `ring`。
2. **基础模型固有先验偏置与过/欠自信**：在 150 张 OOD 样本上，零样本 CLIP 对 7 个已知类的平均预测概率严重偏斜（`shoe: 0.202` vs `glasses: 0.103`），固定 `LOGIT_SCALE=100` 导致 Known ECE 为 `0.1002`。
3. **Near-OOD 拒识薄弱**：Near-OOD（帽子、裙装、手表、包袋、腰带/丝巾等近似穿戴品）的 `FPR@95` 高达 `0.6533`（AUROC `0.7980`）。

与此同时，线上引擎 [product_vision.py](file:///d:/OneDrive/文档/ChatGPT/衣来rely/product_vision.py#L130-L183) 已内置 `u2netp.onnx` 显著性分割模型，但仅在分类完成后用于提取材质，分类阶段完全未利用前景/背景结构信息。

---

## 2. 目标、非目标与防线约束

### 目标与双阶段交付边界
1. **阶段 2.1（本机 CPU 零 GPU 成本闭环）**：
   - 从 Google Drive（`1zSKooVjBo4FCBuAhSrE2RKn6eJvmlYGx`）拉取 `rely-diag-v1` 至仓库外数据目录，实现并评测 Training-Free `Causal-TDE` 与 `Post-hoc Open-Set GLA`，在本地给出与 `CLIP ViT-B/32` 基线的定量对比、Bootstrap 95% CI 与 McNemar 统计检验。
   - 同步交付完整的 PyTorch 训练、跨源数据采集（`collect_train.py`）、轻量导出代码与 AutoDL 运行手册，并通过本地单测验证。
2. **阶段 2.2（AutoDL 24GB GPU 1~2 小时窗口训练）**：
   - 仅在代码与脚本全部就绪后租用 AutoDL 24GB GPU（如 RTX 4090 / 3090），运行跨源训练集采集与 `Causal-GLA Adapter` 多组消融训练，导出几十 KB 轻量 `.npz` 权重回传本地，补齐最终消融表与端侧验证。
3. **完整论文消融证据链**：在同一 `predictions.jsonl` + `report.py` 口径下，形成 `Zero-shot` → `+Causal TDE` → `+Post-hoc GLA` → `+Trained Causal-GLA (1-view 蒸馏 / 3-view TDE)` 阶梯消融表。

### 非目标与红线
- **严禁测试泄漏**：`rely-diag-v1`（481 张）冻结为跨域测试基准，绝不用于训练权重或直接全量拟合校准超参（若做阈值/温度自适应，必须采用严格分折交叉验证或独立校准集）。
- **不破坏线上默认行为**：[server.py](file:///d:/OneDrive/文档/ChatGPT/衣来rely/server.py) 与 [product_vision.py](file:///d:/OneDrive/文档/ChatGPT/衣来rely/product_vision.py) 默认保持零改动输出，新方法通过显式开关或 `research/` 评测入口调用，待消融验证稳定后再通过环境变量/配置切换启用。
- **不引入本地不可运行依赖到线上服务**：本地 `.venv` 仅含 `onnxruntime`、`numpy`、`scipy`、`skimage`、`scikit-learn`（无 `torch`）。推理校准代码必须纯 NumPy/ONNXRuntime 实现；PyTorch 训练代码独立放在 `research/train/` 下。

---

## 3. 备选方案对比与选型理由

- **方案 A（采用）：Training-Free 因果/GLA + 云端可学习 Adapter 双阶梯**  
  先在本地验证反事实推理与 GLA 数学机制本身的有效性，再通过云端跨源微调突破冻结 CLIP 表征上限；兼顾顶会消融严谨性与端侧轻量部署。
- **方案 B（弃用）：纯免训练后处理**  
  缺少训练损失设计与表征解耦过程，论文方法深度不足以支撑 CVPR/ICCV/MM/TMM 主创新。
- **方案 C（弃用）：直接全量微调云端大模型**  
  缺少免训练对照，难以剥离“因果/GLA 结构收益”与“额外数据拟合收益”，且本地 CPU 无法快速迭代。

---

## 4. 核心算法与数学设计

### 4.1 结构因果模型（SCM）与反事实 TDE 去偏

建立商品图像识别的因果图：
- $Y \to X_{\text{fg}} \to Z$：商品真实类别 $Y$ 决定前景主体外观 $X_{\text{fg}}$（直接因果效应）。
- $C \to X_{\text{ctx}} \to Z$ 且 $C \leftrightarrow Y$：拍摄环境/人体部位混杂因子 $C$（如人脸、手腕、街景）同时影响背景区域 $X_{\text{ctx}}$ 并与类别产生伪相关（后门混杂路径）。

利用 `u2netp.onnx` 生成显著性掩码 $M \in [0, 1]^{H \times W}$，构造三个视图（当显著性面积占比 $a(M) \notin [0.015, 0.92]$ 时自动降级回退至原图 $x$，防止空掩码/全掩码放大噪声）：
1. **原图视图 $x$**：完整图像；
2. **前景干预视图 $x_{\text{fg}}$**：按紧致外接框裁剪前景并填充中性背景均值 $\mu_{\text{bg}}$，即 $x_{\text{fg}} = \text{crop}(M \odot x + (1-M) \odot \mu_{\text{bg}})$，切断 $C \to X_{\text{ctx}}$；
3. **反事实纯背景视图 $x_{\text{ctx}}$**：擦除前景主体并用背景均值填充，即 $x_{\text{ctx}} = (1-M) \odot x + M \odot \mu_{\text{fill}}$，单独估计混杂分支的虚假激活。

设 CLIP 余弦缩放对数几率为 $z(v) = \tau_0 \cdot \text{cos}(E_v(v), E_t)$（$\tau_0 = 100$，包含 7 个已知类及 `other` 参照组），反事实 **Total Direct Effect (TDE)** 定义为：
$$z_{\text{TDE}}(x) = \alpha \cdot z(x_{\text{fg}}) + (1 - \alpha) \cdot z(x) - \beta \cdot \tilde{z}(x_{\text{ctx}})$$
其中 $\tilde{z}(x_{\text{ctx}}) = z(x_{\text{ctx}}) - \bar{z}(x_{\text{ctx}})$ 为去均值后的纯背景类别偏置向量（防止整体常数偏移误伤所有类），$\alpha \in [0, 1]$ 控制前景融合权重，$\beta \ge 0$ 控制混杂剥离强度。

### 4.2 开放集广义对数几率调整（Open-Set GLA）与拒识决策

基础视觉语言模型自带非均匀的预训练语义先验 $\pi_{\text{zs}} \in \Delta^{K-1}$（反映词频与提示词亲和度偏置）。对已知类 $k \in \{1, \dots, K\}$（$K=7$），应用温度缩放与 GLA 校准：
$$z_{\text{GLA}, k}(x) = \frac{z_{\text{TDE}, k}(x)}{T} - \gamma \log \pi_{\text{zs}, k} + b_k$$
其中 $\pi_{\text{zs}}$ 可通过无监督方式从参考集/无标签批次的预测边缘分布估计（或由云端训练集的类别先验与零样本边缘联合估计），$T > 0$ 为校准温度，$\gamma \in [0, 1]$ 为 GLA 去偏系数。

- **闭集校准后验**：$p(y = k \mid x) = \text{softmax}(z_{\text{GLA}}(x))_k$，置信度 $c(x) = \max_k p(y = k \mid x)$。
- **开放集已知度打分（Knownness Score）**：联合校准后最大概率（MSP）、能量分数（Energy）与 `other` 组对比间隔：
  $$E_{\text{known}}(x) = \log \sum_{k=1}^{K} \exp\left(z_{\text{GLA}, k}(x)\right), \quad s(x) = w_1 \cdot c(x) + w_2 \cdot \sigma\left(\frac{E_{\text{known}}(x) - z_{\text{TDE}, \text{other}}(x)/T}{\tau_e}\right)$$
  当 $s(x) < \tau_{\text{ood}}$ 或 Top-1 与 Top-2 概率间隔小于 $\delta$ 时判为未知类 `other`。
- **零泄漏先验与超参估计协议（工程约定）**：在外部训练集 $\mathcal{D}_{\text{train}}$ 就绪前，Training-Free 实验严格按以下两套无泄漏口径评测：
  1. **Fixed-Default（Zero-Fit）**：固定默认 $(\alpha, \beta, T, \gamma)$，$\hat{\pi}_{\text{zs}}$ 由文本嵌入几何先验或留一域（Leave-One-Domain-Out）无标签边缘分布估计；
  2. **5-Fold 分层 Out-of-Fold 交叉验证**：$\hat{\pi}_{\text{zs}}$（仅用 4/5 折无标签预测边缘）、$T$、$\gamma$ 与拒识阈值 $\tau_{\text{ood}}$ 均严格在 4/5 折内拟合，只在留出的 1/5 折上评测并汇总全量 OOF 预测。

### 4.3 云端 GPU Causal-GLA Adapter 训练框架

- **骨干溯源与量化对齐（工程约定）**：线上 `.rely-models/vision_model_quantized.onnx` 与 `text_model_quantized.onnx` 源自 `Xenova/clip-vit-base-patch32`（即 `openai/clip-vit-base-patch32`）。云端训练默认锁定 `openai/clip-vit-base-patch32` 保证同骨干公平对比（预留 `OpenCLIP ViT-B/16`、`SigLIP` 配置切换接口）。为消除 FP32 PyTorch 训练与 INT8 ONNX 推理之间的表征漂移，导出的 `.npz` 权重支持在本地 INT8 ONNX 特征上执行轻量后校准（Temperature + Prior Bias Re-calibration）。
- **单视图因果蒸馏默认架构（用户确认）**：
  - 冻结 CLIP 主干，训练轻量残差瓶颈层 $f_\theta(e_v) = \text{unit}\big(e_v + W_2 \phi(W_1 e_v)\big)$，使其输出**保持在冻结的 CLIP `PROMPTS` 文本嵌入空间内**（不引入封闭线性头，保留零样本新增品类扩展能力）。
  - 训练期利用 $\mathcal{L}_{\text{inv}}$ 将前景主体视图的因果不变表征 $\text{sg}(f_\theta(e_{\text{fg}}))$ 蒸馏至全图分支 $f_\theta(e_{\text{full}})$。**产品默认仅执行单视图前向 $f_\theta(e_{\text{full}})$**，分类阶段无需先跑 `u2netp.onnx`，维持 `< 2 ms` 额外 CPU 开销（约 35 ms 级端到端延迟）；同时保留 `use_tde: bool = False` 消融开关以对比 3 视图 TDE + Adapter 上限，并为后续“高置信单视图直通 + 边界样本 3 视图复核”快慢双通道预留接口。
- **全量广义对数几率调整（GLA-Ens, CVPR 2024）**：融合微调源域先验 $\pi_{\text{src}}$ 与基础模型零样本先验 $\pi_{\text{zs}}$：
  $$z_{\text{GLA-Ens}}(x) = \left(z_{\text{ft}}(x) - \gamma_{\text{src}} \log \pi_{\text{src}}\right) + \lambda_{\text{zs}} \left(z_{\text{zs}}(x) - \gamma_{\text{zs}} \log \pi_{\text{zs}}\right)$$
- **复合训练目标**：

$$\mathcal{L} = \underbrace{\mathcal{L}_{\text{GLA}}\big(z_{\text{fg}}, y; \pi_{\text{src}}\big)}_{\text{先验消偏交叉熵}} + \lambda_{\text{inv}} \underbrace{\|\text{sg}(f_\theta(e_{\text{fg}})) - f_\theta(e_{\text{full}})\|_2^2}_{\text{前景-全图因果不变对齐}} + \lambda_{\text{cf}} \underbrace{\text{KL}\big(U \,\|\, \text{softmax}(z_{\text{ctx}})\big)}_{\text{反事实背景熵最大化}} + \lambda_{\text{ood}} \underbrace{\mathcal{L}_{\text{energy}}(x_{\text{id}}, x_{\text{ood}})}_{\text{Near-OOD 能量边界正则}}$$

- **硬件兼容与导出**：单卡 24GB 显存默认启用 `bf16/fp16` 混合精度与视觉特征预提取缓存；同时原生通过 HuggingFace `accelerate` 支持多卡 DDP 扩展。训练完成后导出轻量 `.npz` 权重，直接挂载到 `ProductClassifier` 推理链路。

---

## 5. 模块边界与目录规划

| 模块路径 | 职责 | 运行环境 |
|---|---|---|
| `research/methods/causal_tde.py` | 前景/反事实掩码构造、视觉特征提取与 TDE 推理算子 | 本地 CPU (ONNXRuntime + NumPy) |
| `research/methods/gla_calibrator.py` | 无泄漏先验估计、Open-Set GLA 校准、Energy 融合拒识与 5-Fold OOF 调参 | 本地 CPU (NumPy + SciPy) |
| `research/eval/report.py` | 向后兼容扩展：存在可选 `probs` / `knownness` 字段时优先用于校准与 OOD 评测，缺省回退 `100 * cos` | 本地 CPU |
| `research/eval/compare.py` | 跨运行成对统计检验：精确 McNemar 检验与 Bootstrap 95% CI（对比 $\Delta$ Macro-F1 / Context-F1 / FPR@95） | 本地 CPU |
| `research/eval/run_causal_gla.py` | 运行 Fixed-Default 与 5-Fold OOF 消融并输出标准 `predictions.jsonl` + `run.json` | 本地 CPU |
| `research/data/collect_train.py` | 独立跨源训练集采集与与 `rely-diag-v1` 的 SHA-256 / dHash 交叉去重（含 Near-OOD） | 云端 / 本地 |
| `research/train/dataset.py` | 训练清单读取与三视图构造（强制校验与 `rely-diag-v1` 零重叠） | 云端 GPU / 本地 PyTorch |
| `research/train/model.py` | 可切换骨干（默认 `openai/clip-vit-base-patch32`）与单视图蒸馏 `CausalGLAAdapter` | 云端 GPU (PyTorch) |
| `research/train/losses.py` | $\mathcal{L}_{\text{GLA}}$、因果不变损失、反事实 KL 与 Energy 损失实现 | 云端 GPU (PyTorch) |
| `research/train/train_causal_gla.py` | 单卡 24GB / `accelerate` 多卡 DDP 训练、INT8 后校准与 `.npz` 权重导出 | 云端 GPU |
| `tests/test_causal_gla.py` | TDE、GLA、OOF 无泄漏、Schema 兼容与 PyTorch 损失单测（缺 PyTorch 时自动跳过训练测） | 本地 CPU |

---

## 6. 留给实施计划（Implementation Plan）的细节

- Training-Free 超参（$\alpha, \beta, T, \gamma$）在 Fixed-Default 与 5 折分层交叉验证（Out-of-Fold）两套口径下的具体网格范围与防过拟合约束；
- `collect_train.py` 跨源训练集采集来源、品类配额与对 `rely-diag-v1` 的严格去重（SHA-256 + dHash $\le 4$）规则；
- AutoDL 24GB GPU 1~2 小时窗口的标准化运行手册（环境安装、数据准备、消融命令与 `.npz` 权重回传）；
- 端侧 `product_vision.py` 预留可选 `RELY_CLASSIFIER_MODE` 特性开关（保持默认线上零行为漂移）。
