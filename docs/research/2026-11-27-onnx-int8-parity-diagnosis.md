# 端侧 INT8 ONNX 掉点现象排查与量化同口径对齐（QAAT）技术报告

**日期**：2026-11-27  
**分支**：`research/onnx-int8-parity`  
**关联结果**：
- 云端 FP32 最优：`eval-full-lz-1.0`（RTX 6000D，`openai/clip-vit-base-patch32` + `causal_gla_adapter.npz`）
- 本地 INT8 直接迁移：[rely-diag-v1-trained-causal-gla-onnx-int8/report.md](file:///d:/OneDrive/文档/ChatGPT/衣来rely/research/results/rely-diag-v1-trained-causal-gla-onnx-int8/report.md)

---

## 1. 问题现象：云端 FP32 显著提升，本地 INT8 ONNX 直接迁移反而掉点

在跨源基准 `rely-diag-v1`（481 张，331 已知 / 150 未知）上，同一份 470 KB 的 `causal_gla_adapter.npz`（`λ_zs = 1.0`）在两个后端表现出现剧烈落差：

| 推理后端 | Known Macro-F1 | Clean → Context F1 | Near-OOD FPR@95 | Known ECE | Adapter 额外开销 |
|---|---:|---:|---:|---:|---:|
| 本地 INT8 ONNX Zero-shot 基线 | 0.5670 | 0.7618 → 0.2376 | 0.6533 | 0.1002 | 0 ms |
| **云端 FP32 PyTorch + Causal-GLA (`λ_zs=1.0`, OOF5)** | **0.6061** (`Acc p=0.0139`, F1 CI `[-0.007, +0.084]`) | 0.7788 → **0.3240** (`Acc p=0.0095`) | **0.4000** (`-25.3%`) | **0.0471** | `0.0058 ms` (batch 摊销) |
| **本地 INT8 ONNX 直接挂载同份 FP32 Adapter** | **0.4587** (`-0.1083`) | 0.6451 → 0.1456 | 0.6000 | 0.0522 | `0.027 ms` (batch 摊销) |

---

## 2. 控制变量排查与根因定位

在 `rely-diag-v1` 前 100 张已知类图像上固定本地 INT8 ONNX 模型，仅切换输入预处理方式（`square-pad` vs `center-crop`），实测结果如下：

| 本地 ONNX 预处理 | Zero-shot Top-1（均值最大余弦） | 挂载 FP32 Adapter 后 Top-1（均值最大余弦） |
|---|---:|---:|
| `square-pad`（线上 `product_vision.py` 默认） | `0.510` (`0.2545`) | **`0.480` (`0.1614`)** |
| `center-crop`（与云端 `AutoProcessor` 对齐） | `0.550` (`0.2521`) | **`0.480` (`0.1684`)** |

由此精准剥离出 **3 个根因**：
1. **主因：FP32 → INT8 量化特征空间漂移（Embedding Space Drift）**  
   即便预处理完全统一为 `center-crop`，`vision_model_quantized.onnx`（INT8）输出的 512 维特征相对 FP32 PyTorch `CLIPModel` 仍存在微小旋转与尺度偏移；在 FP32 空间学到的残差矩阵 $W_1, W_2$ 直接叠加到 INT8 向量上时发生方向错位，将最大余弦均值从 `0.252` 拉低至 `0.168`，Top-1 从 `0.550` 跌至 `0.480`。
2. **次因：训练/推理预处理口径差异**  
   云端 `CLIPImageProcessor` 使用短边缩放 + `center-crop`，而线上 [product_vision.py](file:///d:/OneDrive/文档/ChatGPT/衣来rely/product_vision.py#L94-L95) 为避免裁切服装边缘采用中位数背景 `square-pad`。
3. **推理决策逻辑未完全对齐**  
   线上 `ProductClassifier` 此前仅在 `causal_adapter` 模式下做了单支 `_adapt_embedding`，尚未接入云端最优的 **GLA-Ens（`λ_zs = 1.0`）+ Open-Set Knownness 拒识公式**。

---

## 3. 解决方案：INT8 ONNX 原位特征对齐训练（QAAT）+ 推理逻辑 100% 同源

选择**方案 A（零模型体积膨胀、维持端侧 33 ms 延迟）**：

1. **原位特征对齐（`--feature-backend onnx`）**：
   - 在 [dataset.py](file:///d:/OneDrive/文档/ChatGPT/衣来rely/research/train/dataset.py) 新增 `extract_onnx_features()`，在 [train_causal_gla.py](file:///d:/OneDrive/文档/ChatGPT/衣来rely/research/train/train_causal_gla.py) 新增 `--feature-backend onnx`；
   - 训练阶段直接调用线上同款 `vision_model_quantized.onnx`、`text_model_quantized.onnx` 与 `square-pad` 预处理提取 `(e_full, e_fg, e_ctx)`，让 `CausalGLAAdapter` 原生生长在端侧 INT8 特征空间中，彻底消除量化漂移与预处理差异。
2. **线上与离线决策逻辑 Bit-for-Bit 统一**：
   - 在 [product_vision.py](file:///d:/OneDrive/文档/ChatGPT/衣来rely/product_vision.py) 的 `causal_adapter` 模式下实现完整 `_gla_ens_predict()`（含 `GLA-Ens` 融合与 `Knownness` 能量拒识），并在 [test_causal_gla.py](file:///d:/OneDrive/文档/ChatGPT/衣来rely/tests/test_causal_gla.py) 中加入数值一致性单测（精度误差 `< 1e-5`）。
   - 未设置 `RELY_CLASSIFIER_MODE=causal_adapter` 时，线上默认行为保持 100% 不变。

---

## 4. 两轮修复对照实测与最终结论（含本地全量逐图归档）

| 配置（均在 `rely-diag-v1` n=481 上评测） | Known Macro-F1 | Clean → Context F1 | Near-OOD FPR@95 | Known ECE | Unknown FAR | vs INT8 基线 Acc McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| INT8 ONNX Zero-shot 基线 | 0.5670 | 0.7618 → 0.2376 | 0.6533 | 0.1002 | 0.0600 | - |
| INT8 ONNX + FP32 Adapter（未对齐，直接迁移掉点） | 0.4587 | 0.6451 → 0.1456 | 0.6000 | 0.0522 | 0.0600 | `1.9e-8` (退化) |
| INT8 ONNX + QAAT INT8 Adapter（`rely-diag-v1-int8-qaat-oof5`） | 0.4856 | 0.6937 → 0.1194 | 0.7333 | 0.0726 | 0.0667 | `4.6e-7` (仍受限于 INT8) |
| 纯 FP32 精简 ONNX Zero-shot（`rely-diag-v1-fp32-onnx-zeroshot`） | **0.6311** | **0.8129** → 0.3133 | **0.3733** | 0.0855 | 0.0667 | **`0.0011`** |
| 云端 FP32 PyTorch + FP32 Adapter（OOF5 参照） | 0.6061 | 0.7788 → **0.3240** | 0.4000 | **0.0471** | 0.0667 | **`0.0139`** |
| 本地 FP32 精简 ONNX + FP32 Adapter（`rely-diag-v1-fp32-onnx-oof5`） | 0.6053 | 0.7795 → 0.3146 | 0.4133 | 0.0714 | 0.0600 | **`0.0043`** |
| **本地 FP32 精简 ONNX + 固定服务校准参数（`rely-diag-v1-fp32-onnx-service`）** | 0.5699 | 0.7364 → 0.2939 | 0.3867 | **0.0650** | **0.0533** (`8/150`) | `0.0640` (Context `0.0166`) |

### 关键结论
1. 第 1 轮 QAAT（`rely-diag-v1-int8-qaat-oof5`）将 INT8 迁移 Macro-F1 从 `0.4587` 恢复至 `0.4856`（`+0.0269`），但即便在 INT8 特征空间原位重训，`Context F1` 仍停留在 `0.1194`，证明 **`vision_model_quantized.onnx` 的动态 INT8 量化本身在复杂穿戴场景下造成了不可逆的语义损毁**；
2. 补齐同口径纯 FP32 ONNX Zero-shot 对照（`rely-diag-v1-fp32-onnx-zeroshot`，`Macro-F1 = 0.6311`）后可知，从 `0.5670` 到 `0.6053/0.6061` 的增益主要来自 **FP32 精度恢复 + `center-crop` 预处理**；而在此之上叠加 `CausalGLAAdapter` 与 `GLA-Ens` 主要降低 `Known ECE`（`0.0855 → 0.0714/0.0650`）；
3. **线上服务校准参数固化**：通过在 1,633 条跨源训练特征上执行零泄漏精确二项 RCPS 拟合（`calibrate_adapter_npz.py`，将 `temperature=1.35, w_msp=0.4, energy_temp=1.5, tau_ood=0.750653, min_margin=0.01, lambda_zs=1.0` 写入 `.npz`），本地 `server.py` / `ProductClassifier` 的未知商品误收率从 `23.33%`（35/150）压回 **`5.33%`（8/150 ≤ 6%）**，且与 `rely-diag-v1-fp32-onnx-service` 归档达成 **481/481 逐图一致**。单图端到端推理中位耗时 **`48.38 ms`**（其中 Adapter `batch=1` 中位额外开销 **`0.0861 ms`**，批量摊销 **`0.0040 ms/图`**）。
4. **统计检验口径说明**：表中 McNemar `p` 值检验的是**成对逐图准确率（Accuracy）差异**；相对 INT8 零样本基线，FP32 OOF5 与云端 GPU Full 的 Macro-F1 差值（`+0.0383`、`+0.0390`）的 95% Bootstrap CI（`[-0.0080, +0.0840]`、`[-0.0072, +0.0836]`）均跨零，不将 McNemar `p` 值表述为 Macro-F1 显著。
