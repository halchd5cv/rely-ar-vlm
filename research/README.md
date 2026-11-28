# research/

面向论文发表的开放集商品识别、因果去偏与置信度校准实验模块。与线上服务共用 `product_vision.py`，默认不改变线上推理行为。

当前诊断清单为 [rely-diag-v2.csv](data/manifests/rely-diag-v2.csv)，341 张。B/32 的 [v2 分组结果](results/rely-diag-v2-audit/RESULTS.md) 已复算。下文 481 张表格保留为 v1 历史记录；其 B/16 区间、旧版基线和 ECE 口径仅供追溯。目标域五折结果使用了其他四折的标签。当前证据和云端复验入口见[查询记录](../查询记录.md)。

## 1. 数据与云端存储约定（零污染 OneDrive / Git）

- **Git 仓库只存轻量元数据**：冻结清单 `data/manifests/*.csv`（含每张图的相对路径、标签、细粒度子标签、域、CC/PD 许可、作者、原始链接与 `SHA-256`）及评测结果 `results/<run>/`。
- **原始图片存在仓库外**：默认通过 `--data-root <目录>` 或环境变量 `RELY_DATA_ROOT` 指定，原始散图已加入 `.gitignore`。
- **Google Drive 云端备份（`rely-datasets` 文件夹 ID：`1P_N14emWkZZs6z2qnDQ0mqF3NFKsqMxd`）**：
  - `rely-diag-v1.tar.gz`（481 张图 + 清单，32.19 MB，File ID：`1zSKooVjBo4FCBuAhSrE2RKn6eJvmlYGx`）
  - 任意新环境一键拉回并解压校验：
    ```powershell
    gdrive readonly download 1zSKooVjBo4FCBuAhSrE2RKn6eJvmlYGx --out D:\datasets\rely-diag-v1.tar.gz
    tar -xzf D:\datasets\rely-diag-v1.tar.gz -C D:\datasets
    ```

## 2. 严谨评测三步法

1. **采集与人工目视抽检**（模型零介入筛选，避免测试泄漏）：
   ```powershell
   .venv\Scripts\python.exe research\data\collect_wikimedia.py --data-root D:\datasets
   .venv\Scripts\python.exe research\data\audit_gallery.py research\data\manifests\rely-diag-v1.csv D:\datasets
   ```
2. **原始预测逐条落盘**（自动记录清单与模型权重 SHA-256、Git 提交号，绝不覆盖已有结果目录）：
   ```powershell
   .venv\Scripts\python.exe research\eval\run_baseline.py research\data\manifests\rely-diag-v1.csv --data-root D:\datasets
   ```
3. **纯离线独立复算全部指标**（整体、按域分层偏置差值、按品类明细、10 桶可靠性校准表，无需加载模型）：
   ```powershell
   .venv\Scripts\python.exe research\eval\report.py research\results\rely-diag-v1-clip-b32-zeroshot
   .venv\Scripts\python.exe -m pytest tests/test_metrics.py tests/test_server.py
   ```

## 3. 实验记录总表

| run | n（已知/未知） | Known Macro-F1 | Clean F1 → Context F1（$\Delta$） | Unknown FAR | Near-OOD FPR@95 | Known ECE | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| `online-smoke-v0-clip-b32-zeroshot` | 10 (7/3) | 0.7143 | - | 0.0000 | 0.0000 | 0.1446 | 管线冒烟验证集（样本过小，不作结论） |
| `rely-diag-v1-clip-b32-zeroshot` | 481 (331/150) | 0.5670 `[0.509, 0.616]` | 0.7618 → 0.2376 (`-0.5243`) | 0.0600 | 0.6533 | 0.1002 | 第 1 步固定提示词零样本基线 |
| `rely-diag-v1-causal-tde-zerofit` | 481 (331/150) | 0.5196 `[0.464, 0.573]` | 0.6959 → 0.2265 (`-0.4694`) | 0.0600 | 0.6000 | 0.0785 | 仅 3 视图反事实 TDE（无 GLA；原硬阈值不适配新尺度） |
| `rely-diag-v1-gla-only-oof5` | 481 (331/150) | 0.5793 `[0.525, 0.630]` | **0.8058** → 0.1631 (`-0.6427`) | 0.0733 | 0.6933 | 0.0692 | 仅 1 视图 Open-Set GLA（5-Fold 零泄漏；无 TDE 时 Context 退化） |
| `rely-diag-v1-causal-gla-oof5` | 481 (331/150) | 0.5894 `[0.534, 0.639]` | 0.7831 → 0.2662 (`-0.5170`) | 0.0667 | 0.5733 | 0.0800 | 免训练 TDE + Open-Set GLA 联合（3 视图中位 312 ms） |
| `rtx6000d-causal-gla-b32 (w/o OOD, λ_zs=1.0)` | 481 (331/150) | 0.5442 | 0.7469 → 0.2164 (`-0.5305`) | 0.0733 | 0.5467 | 0.0462 | 跨源训练消融：去掉 $\mathcal{L}_{\text{ood}}$（Full vs 该消融 `ΔF1=+0.0619`，`p=4.9e-6`） |
| `rtx6000d-causal-gla-b32 (w/o Causal, λ_zs=1.0)` | 481 (331/150) | 0.6066 | 0.7939 → 0.2950 (`-0.4990`) | 0.0667 | 0.4800 | 0.0554 | 跨源训练消融：去掉 $\mathcal{L}_{\text{inv}}+\mathcal{L}_{\text{cf}}$（Context 降 `2.9%`、NearFPR95 升 `8.0%`） |
| `rtx6000d-causal-gla-b32 (w/o GLA, λ_zs=1.0)` | 481 (331/150) | 0.6015 | 0.7765 → 0.3112 (`-0.4654`) | 0.0600 | 0.4267 | 0.0472 | 跨源训练消融：去掉 $\gamma_{\text{src}}$ 先验消偏（统一 `λ_zs=1.0` 同口径） |
| `rtx6000d-causal-gla-b32 (Pixel CCC)` | 481 (331/150) | 0.5301 | 0.7015 → 0.2482 (`-0.4533`) | 0.0667 | 0.6133 | 0.0794 | 负结果消融：像素 Copy-Paste 存在 Near-OOD 供体冲突与伪影 |
| `rtx6000d-causal-gla-b32 (LG-CCI)` | 481 (331/150) | 0.5685 | 0.7367 → 0.2798 (`-0.4569`) | 0.0667 | 0.6667 | 0.0699 | 负结果消融：跨模态文本混合受 CLIP Modality Gap 影响 |
| **`rtx6000d-causal-gla-b32 (Full, λ_zs=1.0)`** | 481 (331/150) | **0.6061** `[-0.007, +0.084]` | 0.7788 → **0.3240** (`Acc p=0.0095`) | 0.0667 | **0.4000** (`-25.3%`) | 0.0471 (`<0.05`) | **云端 PyTorch 5-Fold OOF（Acc McNemar `p=0.0139`，batch 摊销 `0.0058 ms`，F1 CI 跨零）** |
| `rely-diag-v1-trained-causal-gla-onnx-int8` | 481 (331/150) | 0.4587 | 0.6451 → 0.1456 (`-0.4995`) | 0.0600 | 0.6000 | 0.0522 | INT8 ONNX 直接迁移（暴露 FP32→INT8 量化漂移） |
| `rely-diag-v1-int8-qaat-oof5` | 481 (331/150) | 0.4856 `[0.423, 0.539]` | 0.6937 → 0.1194 (`-0.5743`) | 0.0667 | 0.7333 | 0.0726 | INT8 原位重训 QAAT（5-Fold OOF，证实 INT8 视觉塔在 Context 下信息损毁） |
| `rely-diag-v1-fp32-onnx-zeroshot` | 481 (331/150) | **0.6311** `[0.575, 0.681]` | **0.8129** → 0.3133 (`-0.4996`) | 0.0667 | **0.3733** | 0.0855 | **纯 FP32 精简 ONNX + `center-crop` 零样本对照（无 Adapter，CPU 中位 `47.86 ms`）** |
| `rely-diag-v1-fp32-onnx-oof5` | 481 (331/150) | 0.6053 `[0.548, 0.655]` | 0.7795 → **0.3146** (`-0.4650`) | 0.0600 | 0.4133 | 0.0714 | 本地 FP32 ONNX + Adapter（`λ_zs=1.0`，5-Fold OOF，单图 Adapter `0.17 ms` / 摊销 `0.004 ms`） |
| **`rely-diag-v1-fp32-onnx-service`** | 481 (331/150) | 0.5699 `[0.515, 0.619]` | 0.7364 → 0.2939 (`-0.4425`) | **0.0533** (`8/150`) | 0.3867 | **0.0650** | **线上服务固定校准工作点（1,633 源特征 RCPS 拟合，与 `server.py` 481/481 一致）** |
| `rtx6000d-b32-external-sota (5 baselines)` | 481 (331/150) | 0.3828–0.5133 | 最高 `0.7216 → 0.1752` | 0.0533–0.0733 | 0.8000–0.9600 | 0.0631–0.2450 | 同口径 FP32 `ViT-B/32` 外部基线（MCM `0.5133` / Energy `0.4471` / Tip-Adapter `0.4183` / Tip-F `0.3979` / Linear-GLA `0.3828`） |
| `rtx6000d-b32-v2-3seeds (OOF5 mean±std)` | 481 (331/150) | `0.5849 ± 0.0086` | 0.7648 → 0.2725 (`-0.4923`) | 0.0556 | 0.4889 | 0.0750 | Causal-GLA v2（`val_ratio=0.2` + Rel-OOD + Anchor + `gamma_src_infer=0`，seeds `42/123/2026`） |
| `rtx6000d-b32-dual-fp (2,473 train, OOF5)` | 481 (331/150) | 0.5707 | 0.7518 → 0.2807 (`-0.4711`) | 0.0533 | 0.5867 | 0.0595 | 负结果：混入 Fashionpedia 840 张扩边裁剪（含街拍多物共现 OOD 污染，Fixed `0.5342`） |
| `rtx6000d-b16-external-sota (5 baselines)` | 481 (331/150) | 0.4017–0.5395 | 最高 `0.7561 → 0.1267` | 0.0533–0.0600 | 0.8933–0.9467 | 0.0548–0.2949 | 同口径 FP32 `ViT-B/16` 外部基线（MCM `0.5395` / Energy `0.4878` / Tip-F `0.4578` / Linear-GLA `0.4247` / Tip `0.4017`） |
| **`rtx6000d-b16-causal-gla (OOF5)`** | 481 (331/150) | **0.6439** | **0.8416** → 0.2751 (`-0.5665`) | 0.0667 | **0.5067** | **0.0452** | **双骨干验证：`ViT-B/16` 上领先全部 5 个外部 SOTA `+10.4%~+24.2%`，ECE `<0.05`** |
| `rtx6000d-b16-dual-fp (2,473 train, OOF5)` | 481 (331/150) | 0.6337 | 0.8380 → 0.2436 (`-0.5944`) | 0.0600 | 0.5467 | 0.0608 | 负结果：`ViT-B/16` 混入 Fashionpedia 多物共现裁剪同样略降（Fixed `0.6181`） |
| `rtx6000d-b16-fp32-zeroshot-native` | 481 (331/150) | 0.6539 | 0.8487 → 0.3337 (`-0.5149`) | 0.0600 | **0.3600** | 0.1103 | `ViT-B/16` 原生 FP32 零样本对照（含 17 条显式 `other` 提示词） |
| **`rtx6000d-b16-patch-local-gla (Training-Free)`** | 481 (331/150) | **0.6632** (`+0.0093`) | 0.8323 → **0.3812** (`+0.0474`) | **0.0600** | 0.4267 | **0.0451** (`-0.0652`) | **单次前向 ClearCLIP Top-K 局部 Patch + Open-Set GLA（零分割/免训练，同口径首次超越 FP32 原生零样本，Context 较 Global-GLA `+11.05%`）** |
| **`rtx6000d-b16-patch-adapter-both (Joint)`** | 481 (331/150) | **0.6704** (`+0.0165`) | 0.8329 → **0.4030** (**`+0.0693` 显著**) | **0.0600** | 0.4533 | 0.0683 (`-0.0420`) | **最高纪录：Causal-GLA Adapter 作用于全局 CLS + ClearCLIP 196 空间 Patch（Context F1 突破 40%，95% CI `[+0.0062, +0.1318]` 严格不跨零，较外部 SOTA 领先 `+13.1%~+26.9%`）** |

> **关键发现**：
> 1. **免训练阶段**：单用 GLA 会拉大 Clean→Context 鸿沟（Context F1 降至 `0.1631`），单用 TDE 缺少校准与尺度适配；两者联合后实现正协同。
> 2. **跨源训练阶段（`ashraq/fashion-product-images-small` 1,633 张 → `rely-diag-v1` 481 张）**：相对 INT8 零样本基线，云端 `Full Causal-GLA (λ_zs=1.0)` 在成对逐图准确率上达到显著改善（整体 McNemar `23 vs 44`，`p=0.0139`；Context 域 `11 vs 28`，`p=0.0095`），Near-OOD FPR@95 降低 `25.33` 个百分点（95% CI `[-0.375, -0.135]`），Known ECE 降至 `0.0471`；但整体 Macro-F1 差值 `+0.0390` 的配对 Bootstrap 95% CI 为 `[-0.0072, +0.0836]`（跨零），不可将成对准确率 McNemar `p` 值表述为 Macro-F1 显著。Adapter 运算本身批量摊销为 `0.0058 ms/图`，单图 `batch=1` 实测约 `0.09~0.17 ms/图`。
> 3. **纯 FP32 零样本公平对照与线上工作点**：补齐 `rely-diag-v1-fp32-onnx-zeroshot` 后可见，仅将骨干从 INT8 + `square-pad` 恢复为 FP32 + `center-crop` 即可将零样本 Macro-F1 提至 `0.6311`（相对 INT8 零样本 `+0.0641`，95% CI `[+0.0204, +0.1055]`，McNemar `p=0.0011`）。在此同口径 FP32 对照上，当前 Adapter 在 OOF5 下主要改善 Known ECE（`0.0855 → 0.0714`）并略收窄 Clean→Context 落差，而固定服务参数模式（`rely-diag-v1-fp32-onnx-service`）通过源域精确二项 RCPS 上界拟合将未知误收率压至 `0.0533`（`8/150 ≤ 6%`，修复了此前未固化校准参数导致的 `23.33%` 误收）。
> 4. **端侧 INT8 ONNX 量化/预处理漂移发现**：将 FP32 PyTorch（`center-crop`）训练的残差 Adapter 直接挂载到本地 INT8 ONNX（`square-pad`）时，Macro-F1 掉至 `0.4587`；即便在 INT8 特征空间原位重训 QAAT（`rely-diag-v1-int8-qaat-oof5`），Macro-F1 仅恢复至 `0.4856`（Context F1 `0.1194`），证实 `vision_model_quantized.onnx` 的动态 INT8 量化在复杂穿戴场景下存在不可逆语义损毁。
> 5. **双骨干外部 SOTA 对照与多物共现混杂发现（`research/causal-gla-v2`）**：在同口径 FP32 `ViT-B/32` 与 `ViT-B/16` 上，传统微调/缓存基线（`Linear-GLA`、`Tip-Adapter`、`Tip-Adapter-F`）均严重过拟合白底源域（Context F1 跌至 `0.011–0.082`），而 `MCM`/`Energy` 的 Near-OOD FPR@95 高达 `0.80–0.96`；`Causal-GLA` 在双骨干上全面领先所有 5 个外部 SOTA **`+9.3% ~ +24.2%`**（`ViT-B/16` 达 `0.6439`、ECE `0.0452`）。同时，将带扩边背景的 Fashionpedia 街拍裁剪（含 `belt/bag/dress` 等 Near-OOD）直接并入训练后，因街拍 OOD 裁剪图内共现模特所穿的已知上衣/裤子，反而污染了 OOD 边界（`NearFPR95` 恶化、`Macro-F1` 略降），揭示了全局单向量 CLIP 在多物共现场景下的空间耦合上限。

## 4. 阶段 2.2：AutoDL RTX 6000D / 24GB GPU 训练手册

1. **同步最新代码与 4.36 MB `u2netp.onnx`**：
   - 将本地最新 `rely-ar-vlm.bundle` 拖至 `/root/autodl-tmp/` 后执行 `git pull /root/autodl-tmp/rely-ar-vlm.bundle research/causal-gla-calibration`；
   - 将本地 `.rely-models/u2netp.onnx`（4.36 MB）放到 `/root/autodl-tmp/rely-ar-vlm/.rely-models/`。
2. **准备与 `rely-diag-v1` 严格零重叠的跨源训练集（自动 SHA-256 + dHash 去重）**：
   - Wikimedia 采集：`research/data/collect_train.py`
   - HuggingFace `ashraq/fashion-product-images-small` Parquet 训练集构建（1,633 张）：`research/data/prepare_hf_train.py`
   ```bash
   export RELY_DATA_ROOT=/root/autodl-tmp/datasets
   export HF_HOME=/root/autodl-tmp/hf_cache
   export HF_ENDPOINT=https://hf-mirror.com
   python research/data/prepare_hf_train.py \
     --parquet /root/autodl-tmp/datasets/fashion_part0.parquet \
     --data-root /root/autodl-tmp/datasets \
     --manifest research/data/manifests/rely-train-hf-v1.csv
   ```
3. **运行单视图因果蒸馏 Causal-GLA 训练与 `.npz` 导出（支持单卡 24GB 与 `accelerate` 多卡 DDP）**：
   ```bash
   # 单卡训练（默认锁定 openai/clip-vit-base-patch32，可加 --backbone 切换更大模型）
   python research/train/train_causal_gla.py \
     --train-manifest research/data/manifests/rely-train-v1.csv \
     --data-root /root/autodl-tmp/datasets \
     --out-dir /root/autodl-tmp/runs/causal-gla-b32

   # 多卡 DDP 训练
   accelerate launch research/train/train_causal_gla.py \
     --train-manifest research/data/manifests/rely-train-v1.csv \
     --data-root /root/autodl-tmp/datasets \
     --out-dir /root/autodl-tmp/runs/causal-gla-b32-ddp
   ```
4. **端侧挂载开关（默认零漂移）**：将导出的 `<50 KB` `causal_gla_adapter.npz` 下载回本地后，通过环境变量启用单视图蒸馏推理（不设时默认走原零样本基线）：
   ```powershell
   $env:RELY_CLASSIFIER_MODE = "causal_adapter"
   $env:RELY_ADAPTER_PATH = "research\results\trained-causal-gla\causal_gla_adapter.npz"
   ```
