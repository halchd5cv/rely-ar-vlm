# C9 纠错、复验与研究决策

2026-12-15。基于 7a891a7，首版云端修订 20c2b69。原始归档保持不变。C3–C9 回归测试共 29 项通过，含 CPU 合成特征和模拟语言模型。首版真实 GPU 预检在全量 Teacher 的 eager softmax 处显存不足。本次改用 SDPA，尚待云端验证。

## 可引用范围

[A1 同轮统计](ANATOMY_ANALYSIS.md)在留出选项排列 1–3 的破坏样本上，标答辅助分配 3800 位置救回 orig 17/27、T33 24/26。A1 和 C3 的普通候选结果有 38/288、23/288 次正误不一致。旧 15/27、16/26 仅表示跨轮重合，其中 5、7 次 C3 普通候选已经答对。限制到共同失败后为 10/22、9/19，只用作敏感性检查。A1 的标答分配与 C3 固定 3300 后选 500 是不同干预。

[旧版结果修订](C9_GPU_RESULTS.md)和[基线口径](BASELINES_MATRIX.md)保留数值。T33 是后缀时间坐标加 33 的对照，不代表正确位置。旧 SigLIP 题序依赖原清单，模型版本缺失，无法把未来差异全部归因于 padding。[模型卡](https://huggingface.co/google/siglip-so400m-patch14-384)使用固定长度。新版记录题序、文本长度、模型修订号（可获取时）、GPU 与软件版本。

[输入哈希清单](SHA256SUMS)记录复核时本机 265 个文件，不能倒推当初云端下载前的哈希。仓库未包含所有原始 NPZ。用本地历史归档运行以下命令。第一条重建解剖报告，第二条核验输入、C7 分组下的 SigLIP 扩展指标和 3300 对照。

```bash
python -B -m research.visual_memory.c9_compression_anatomy
python -B -m research.visual_memory.c9_recheck
```

## 云端复验

仅使用原 dev32。独立输出，禁止覆盖历史目录。固定填充 SigLIP 已成功则跳过，仅做配对两位置各一视频预检，再决定是否运行同轮全量。保持提交、硬件、模型、库及注意力实现不变。旧版 eager 申请约 25.04 GiB 时仅余 15.02 GiB。配对五组统一使用 SDPA，实际内核由运行环境选择。预检输出 PyTorch 峰值已分配显存，记录在各 NPZ 的 peak_bytes。旧 eager 目录保留，无需删除。没有测试 24 GB 卡能否容纳。

```bash
cd /root/autodl-tmp/rely-ar-vlm
git fetch origin refs/heads/codex/c9-gpu:refs/remotes/origin/codex/c9-gpu
git switch codex/c9-gpu
git merge --ff-only origin/codex/c9-gpu
git rev-parse --short HEAD
# 仅在尚未成功采集固定长度 SigLIP 时单独执行 bash scripts/run_c9_external_retriever_autodl.sh
SMOKE=1 bash scripts/run_c9_paired_autodl.sh
bash scripts/run_c9_paired_autodl.sh
```

同一编码、同一 GPU、同一 SDPA 配置下计算全量、cand、公共记忆、均匀回填。原序扫描 16 段，按正确项相对最强错误项分差选段，后三排列只复验并列优胜段。保存原序评分和留出期望正确性。按同轮全量对且普通候选错定义破坏。标答辅助在破坏集的救回与所有 cand 正确样本上的新增破坏分别报告，二者分母不同。主要比较标答辅助与公共记忆、均匀回填及 cand。核查两位置是否同向，按视频配对重采样。仅作归因诊断，不作为部署收益。此方案不包含其他未选段的留出输出，不能替代完整 C3。

下载 outputs 下 c9_siglip_fixed、c9_paired_sdpa_orig、c9_paired_sdpa_T33 三个同名 tar.gz 并保留终端 SHA256。解压到 research/results/baselines_2026 后运行

```bash
python -B -m research.visual_memory.c9_recheck --siglip research/results/baselines_2026/c9_siglip_fixed --paired-root research/results/baselines_2026
```

## 初步查新与边界

|工作|已覆盖的方向|本项目应检验的差异|
|---|---|---|
|[StreamMem](https://arxiv.org/abs/2508.15717)|用通用查询注意力维持问题未知的固定 KV 记忆|优先核对写入预算、能否重访以及可复用实现|
|[MuKV，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Xiao_MuKV_Multi-Grained_KV_Cache_Compression_for_Long_Streaming_Video_Question-Answering_CVPR_2026_paper.pdf)|多粒度流式 KV 压缩并报告缓存和问答时间|若允许问后检索，必须包括档案字节与读取成本|
|[KeyRec](https://arxiv.org/abs/2609.32182)|有限视觉历史与事件证据保留|检查动作、时间题是否来自事件连续性丢失|
|[CausalPrune](https://arxiv.org/abs/2611.00058)|反事实干预用于视觉 token 重要度|干预打分概念已有工作。需区分扰动幅度与能否减少有害翻转|

这是针对性初筛，未复现这些论文，未完成系统综述。不能仅以“反事实”或“问题未知”主张创新。建议优先与导师确认能否保存与重读额外档案。若不允许，先对齐 StreamMem 与现有写入基线；若允许，把检索列为独立任务。冻结总字节、读取次数、时延和评价划分，先验证原本正确的回答被破坏这一现象能否跨位置和新视频复现。若只在 T33 或少数视频有优势，暂停训练。预留集保持隔离。
