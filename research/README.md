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

| run | n（已知/未知） | Known Macro-F1 | Clean F1 → Context F1 | Near-OOD FPR@95 | Known ECE | 说明 |
|---|---:|---:|---:|---:|---:|---|
| `online-smoke-v0-clip-b32-zeroshot` | 10 (7/3) | 0.7143 | - | 0.0000 | 0.1446 | 管线冒烟验证集（样本过小，不作结论） |
| `rely-diag-v1-clip-b32-zeroshot` | 481 (331/150) | 0.5670 `[0.509, 0.616]` | **0.7618 → 0.2376** (`-0.5243`) | **0.6533** (`AUROC 0.7980`) | **0.1002** | 首版自动采集开放集诊断基线（待人工过一遍 `audit.html` 冻结 v1.1 精标版） |
