# C5 运行交接与复核记录

2026-12-15。遵循[冻结方案](protocol.md)。本地实现 c1662a3，云端 codex/c5-gpu 以 C3 的 fca0fe1 为父提交，远端读回 c98fb0f195d9aacdec67063c808ef511a346d9e7。仅发布采集器、共享视频编码入口、启动脚本及采集器测试。

已通过 29 项 CPU 测试，包括真实 C3 的 64 份网格与候选匹配、临时合成信号的端到端评估、两种位置标答辅助参照准确率复现、错配方向、预测偏移和无效记录拦截。另用 Transformers 5.24.1 随机小型 Qwen2.5-VL 核对双样本与逐样本评分一致。脚本语法与 01 至 32 文件名展开已检查。尚未验证真实 7B 显存、耗时和效果。

在原 AutoDL 仓库和 C3 环境执行，首视频通过后再运行全量。续跑保持 GPU 型号、软件版本、模型路径和提交一致。若环境变化，另设 OUTPUT_ROOT 重新采集，保留旧记录。

```bash
cd /root/autodl-tmp/rely-ar-vlm
git fetch origin codex/c5-gpu
git switch codex/c5-gpu
git rev-parse --short HEAD
SMOKE=1 bash scripts/run_c5_autodl.sh
bash scripts/run_c5_autodl.sh
```

下载 /root/autodl-tmp/outputs/c5_residual.tar.gz，保留终端 SHA256。核对摘要，解压至 research/results/baselines_2026/c5_residual，检查 run.json 和 32 个 NPZ，核验后删除压缩包。本地运行 `python -B -m research.visual_memory.c5_residual_eval`，按冻结规则检查 summary.json。若骨干或候选不一致，先定位差异，禁止放宽校验直接拼接。
