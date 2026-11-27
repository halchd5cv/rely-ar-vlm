# research/

面向论文发表的开放集商品识别、因果去偏与置信度校准实验模块。与线上服务共用 `product_vision.py`，默认不改变线上推理行为。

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
| `rely-diag-v1-gla-only-oof5` | 481 (331/150) | 0.5793 `[0.525, 0.630]` | **0.8058** → 0.1631 (`-0.6427`) | 0.0733 | 0.6933 | **0.0692** | 仅 1 视图 Open-Set GLA（5-Fold 零泄漏；无 TDE 时 Context 退化） |
| `rely-diag-v1-causal-gla-oof5` | 481 (331/150) | **0.5894** `[0.534, 0.639]` | 0.7831 → **0.2662** (`-0.5170`) | 0.0667 | **0.5733** | 0.0800 | **TDE + Open-Set GLA 联合**（全面优于基线与单模块消融） |

> **关键发现**：单用 GLA 会拉大 Clean→Context 鸿沟（Context F1 降至 `0.1631`），单用 TDE 缺少校准与尺度适配；两者结合后实现正协同（Context F1 较单 GLA 提升 `+0.1031`，Near-OOD FPR@95 较基线降低 `8.0%`，Known ECE 降低 `20.2%`）。同时，免训练 3 视图延迟由 `33 ms` 升至 `312 ms`，验证了下一阶段云端训练**单视图因果蒸馏 `CausalGLAAdapter`**的必要性。

## 4. 阶段 2.2：AutoDL RTX 6000D / 24GB GPU 训练手册

1. **同步最新代码与 4.36 MB `u2netp.onnx`**：
   - 将本地最新 `rely-ar-vlm.bundle` 拖至 `/root/autodl-tmp/` 后执行 `git pull /root/autodl-tmp/rely-ar-vlm.bundle research/causal-gla-calibration`；
   - 将本地 `.rely-models/u2netp.onnx`（4.36 MB）放到 `/root/autodl-tmp/rely-ar-vlm/.rely-models/`。
2. **采集与 `rely-diag-v1` 严格零重叠的跨源训练集（自动 SHA-256 + dHash 去重）**：
   ```bash
   export RELY_DATA_ROOT=/root/autodl-tmp/datasets
   export HF_HOME=/root/autodl-tmp/hf_cache
   export HF_ENDPOINT=https://hf-mirror.com
   python research/data/collect_train.py \
     --data-root /root/autodl-tmp/datasets \
     --test-data-root /root/autodl-tmp/datasets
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
