# 视频记忆压缩的 2026 CCF-A 顶会基线、复现协议与超越路线（汇总版）

更新日期：2026-12-06 · 导师汇报后统一整合（合并两份调研与复现路径，作为唯一基准文档）  
所在分支：`research/ccf-a-2026-baselines`

**核心研究问题。** 智能体先持续观察长视频，随后才收到一个或多个问题。在显存与响应时间严格受限时，如何保存足够且高保真的历史视觉证据，使回答准确率在同等资源上限下**明确超越 2026 年最新 CCF-A 顶会开源方法**？现阶段先在公开长视频/流式视频基准（Video-MME、OVO-Bench、LongVideoBench）上确立模块级比较优势，再向多步交互式智能体任务迁移。

---

## 一、2026 年 CCF-A 开源基线总表（双轨 7 篇，全部锁定 commit）

以下论文均发表于 CCF 人工智能/多媒体 A 类顶会（CVPR 2026、ACM MM 2026、NeurIPS 2026），所有仓库均已核验真实源码与评测入口并锁定到具体 commit SHA；表中指标均为**作者报告值**（尚无本项目 GPU 复跑分数）。[CCF 会议目录](https://www.ccf.org.cn/Academic_Evaluation/AI/) · [Video-MME 官方评测](https://video-mme.github.io/home_page.html)

### 轨道 A：`Qwen2.5-VL-7B` 原生优先轨（FluxMem、Video-MemComp 优先；STC 同底座适配待验证）

| 优先级 | 方法与会议 | 固定源码提交与入口 | 压缩位置与核心机制 | 作者报告参考指标 | 与我方路线的关系 |
|---:|---|---|---|---|---|
| **A1** | **FluxMem** · CVPR 2026 | [`ShareLab-SII/FluxMem`](https://github.com/ShareLab-SII/FluxMem/tree/6fdbf65b6f2af1a94ca41d542be5be86a565d338)（`models/qwen2-5-vl/`、`evaluation/lmms-eval/qwen25vl_fluxmem_*.sh`） | **入 LLM 前分层流式记忆（免训练）**：时间邻接选择（TAS）+ 空间域合并（SDC），自适应删减 60%–70% 视觉 Token | `Qwen2.5-VL-7B`：StreamingBench **76.4**、OVO-Bench **67.2**、MLVU **73.1**（支持 `lmms-eval` Video-MME） | 与我方 `StreamingZeroProbe` 最同构，是入 LLM 前流式压缩的直接正面对手 |
| **A2** | **Video-MemComp** · ACM MM 2026 | [`hhnk666/VideoMemComp`](https://github.com/hhnk666/VideoMemComp/tree/754fcc407bfe1a641970e687719af4d067f272ed)（`Video-MemComp/qwen2_5vl/`、`scripts/eval_videomme.sh`、`eval_ovobench.sh`） | **LLM 内部 KV 管理（免训练）**：一阶泰勒误差分解（局部近似误差 + 逐层结构敏感度）+ **Pre-RoPE 安全区合并（含 Logit Bias）** + 动态逐层预算，$O(1)$ KV 增长 | `Qwen2.5-VL-3B/7B`：KV 省 **>90%**（3B 综合准确率 62.3% → 64.1%），覆盖 Video-MME / MLVU / EgoSchema / OVO-Bench | 补齐“LLM 内部 KV 压缩”路线；其 Pre-RoPE 守恒偏置直接启发我方解决 512 帧掉点 |
| **A3** | **STC** · CVPR 2026 | [`lern-to-write/STC`](https://github.com/lern-to-write/STC/tree/cf53f781d8740df5c07d7924756acc429641ffd0)（`stc/cacher/`、`stc/pruner/`、`scripts/`） | **ViT + Prefill 两级联合加速（免训练）**：`STC-Cacher` 在 ViT 内复用静态帧块；`STC-Pruner` 在 Prefill 前按时空显著性剪枝 | 在 ReKV / StreamForest / Dispider 上保留至多 **99%** 精度，ViT 延迟 **-24.5%**，Prefill 延迟 **-45.3%** | 补齐“ViT 编码侧加速”路线，直击我方 Run 14 首问 4.374s 中冷编码占 3.99s 的瓶颈 |

### 轨道 B：跨基座 / 跨路线原配对照轨（按作者原生底座复现，检验泛化与上限）

| 优先级 | 方法与会议 | 固定源码提交与入口 | 压缩位置与核心机制 | 作者报告参考指标（已核对细表口径） | 与我方路线的关系 |
|---:|---|---|---|---|---|
| **B1** | **StreamingTOM** · CVPR 2026 | [`YIGE24/StreamingTOM`](https://github.com/YIGE24/StreamingTOM/tree/6c66b05065692bc3fa4c6ec7fa9cad84d3b0cd75)（`streamingtom/modules/{ctr.py,oqm.py}`、`videomme_long.yaml`） | **Pre-LLM + Post-LLM 两阶段（免训练）**：因果时序约简（CTR）+ 4-bit 组量化在线 KV 记忆（OQM）配合提问时 Top-$K$ 检索 | **补充材料表 6**（`Qwen2.5-VL-7B`, Video-MME Long）：原模型 32 帧 **50.3%**；加方法 32 帧 **50.1%**；改 0.5 fps **54.0%** | 证明必须拆开“看到更多帧的收益”与“压缩策略本身的收益”；同时作为量化外存按需召回的对照 |
| **B2** | **FlexMem** · CVPR 2026 *(区别于轨道 A 的 `FluxMem`)* | [`city1517/FlexMem`](https://github.com/city1517/FlexMem/blob/1ebc4ef66e162752bbaa3b56e9593300764423e3/FlexMem/scripts/video/lvbench/lvbench_eval_stream.sh)（`LLaVA-Video-7B-Qwen2`） | **分块读写 + 上下文/长期 KV 分离压缩（免训练）**：另含适合后到问题的 `MemIndex` 变体 | 单卡 RTX 3090（`LLaVA-Video-7B`，均匀 1,024 帧 / 解码 ~13k token）：**表 2** Video-MME Long **55.0%**、LongVideoBench **63.0%** | 在接近 24 GB 显存条件下提供高帧覆盖率对照 |
| **B3** | **QViC-MF** · CVPR 2026 | [`FujitsuResearch/QViC-MF`](https://github.com/FujitsuResearch/QViC-MF/blob/3624d1e8df8e13128dc2d331d280bf3aebb42428/scripts/eval/lmms_eval_qvic.sh) + HF [`Fujitsu/QViC-MF-7B`](https://huggingface.co/Fujitsu/QViC-MF-7B) | **问题引导压缩 + 记忆反馈（含训练适配器）**：用问题引导片段压缩并将历史记忆反馈给当前片段 | `LLaVA-Video-7B`（16 token/帧）：Video-MME 无字幕 Long 1 fps **52.6%** / 2 fps **54.0%**（全长短总分 **62.4% / 63.4%**） | 检验“提前知晓问题 + 记忆反馈”的收益上限；跨题复用仅计可共享步骤，单题压缩结果不可算作下题缓存命中 |
| **B4** | **FramePack-U** · NeurIPS 2026 | [`ZelD0n/framepack-U`](https://github.com/ZelD0n/framepack-U/tree/aed28d7d61f0a8fa1d601442816ea8c5be48be8b)（`scripts/setup_local_paths.py`、`eval_vllm.sh`） | **变分辨率预算打包（含无问题采样）**：按相关性与多样性选帧，以不同空间分辨率装入固定视觉预算 | `Qwen3.5-35B-A3B`（128 全分辨率帧等效预算）：**附录表 10** Video-MME **总分 66.7% → 76.4%**（+9.7 pp），其中 Long **54.1% → 66.9%**（+12.8 pp） | 检验当强对手可动态调空间分辨率时，我方时间压缩是否仍有净增益 |

*(补充参考：同属 CVPR 2026 的 [`IMBALDY/MuKV`](https://github.com/IMBALDY/MuKV) 与 [`TimeMarker-LLM/UniComp`](https://github.com/TimeMarker-LLM/UniComp) 可作论文 Related Work 及可选扩展对照。)*

---

## 二、纠错记录第 26 项复现坑点闭环处置

针对 [纠错记录.md](../../纠错记录.md#L210) 第 26 项复查识别出的脚本与表格口径差异，现全部给出明确处置规则，复跑前强制执行：

1. **`StreamingTOM` 默认底座与补充表不一致**：默认脚本跑 `LLaVA-OneVision-7B`（`videomme_short`、8 进程），而论文 `Qwen2.5-VL-7B` 的 `54.0%` 位于补充材料表 6。**处置**：单卡改 1 进程先跑原生 OneVision 验通；迁移至我方 `Qwen2.5-VL-7B` 管线时，须先验证视觉位置编码、KV 与全保留预测完全一致，且单列为“本地适配结果”。
2. **`FlexMem` 脚本目录名与默认帧数陷阱**：`FlexMem/scripts/video/lvbench/lvbench_eval_stream.sh` 实际读取的是 **LongVideoBench**（`lvb_val.json`）而非 LVBench，且脚本默认 `FRAMES=99`（论文表 2 为 `1,024` 帧）；表 1 星号行与表 2 配置亦不同。**处置**：单卡显式改 `CHUNKS=1`、`GPULIST=(0)`，强制记录解码器实际读取帧数并注明对齐表 2；严禁把 `lvbench` 目录名误报为 LVBench。
3. **`FramePack-U` 正文与附录细表口径差异**：论文正文概述对 `+9.7` 的分组表述与附录表 10 存在出入（表 10 明确 `66.7% → 76.4%` 为 Video-MME **总分**，Long 为 `54.1% → 66.9%` / `+12.8 pp`）。**处置**：一律按表 10 细表口径引用；首跑先用 `Qwen3.5-4B`（对齐论文表 9）验通流程，35B-A3B 行仅同规模比较，且预计算分数与特征的时间/显存/磁盘全部计入端到端成本。
4. **`QViC-MF` 无训练代码与显存门槛**：官方仅发布推理适配器权重 `Fujitsu/QViC-MF-7B`，示例推理约占 `35 GB` 显存。**处置**：在 48/80/96 GB 云卡（如现有 RTX PRO 6000 Blackwell）上独立复现推理，明确标注其“含额外训练适配器”的条件。
5. **`FluxMem` 与 `FlexMem` 命名区分**：两篇均为 CVPR 2026，前者为 `ShareLab-SII/FluxMem`（原生 `Qwen2.5-VL-7B`），后者为 `city1517/FlexMem`（原生 `LLaVA-Video-7B`），所有实验表与脚本必须写明仓库与 commit SHA，防止混称。

---

## 三、统一复现与公平配对评测协议（两步验收 + 胜负判定）

### 第 1 步：原生复现验收（排查触发线 = 1.0 pp）
- 各方法使用独立虚拟环境与作者指定依赖，在同一台 GPU 上以**独立子进程**依次运行（彻底消除纠错记录 #57/#70 的共享显存污染）。
- 先取 1 条公开视频跑通烟雾测试，保存题号、原始输出、解析选项、实际解码帧数与配置；再在作者声明的划分、权重、采样与答案解析下复算论文中的一行，**相对论文绝对差超过 1.0 个百分点即触发排查**，验收通过后再进入公平对比。

### 第 2 步：同底座、同输入、同资源上限的公平配对
1. **分底座严格内比（只在同基座内判胜负）**：
   - **主战场（`Qwen2.5-VL-7B-Instruct`）**：我方方法 vs `Full` / `Uniform` / `FluxMem` / `Video-MemComp` / `STC`（+ 可选本地适配 `StreamingTOM`）；
   - **跨基座验证（二期）**：在 `LLaVA-Video-7B` 上对比 `FlexMem` / `QViC-MF`，在 `LLaVA-OneVision-7B` 上对比原生 `StreamingTOM`，在 `Qwen3.5-4B` 上对比 `FramePack-U`。
2. **数据冻结与零泄漏**：
   - 既有 `pilot 20v` 与 `unseen_long32`（Run 11–14 反复使用）严格标记为**开发诊断集**；
   - 主任务锁定 **完整 Video-MME Long（无字幕、无音频）**，完整公开分数用于对照论文，**扣除全部开发视频后的独立剩余视频**单报作为最终确认集；同时补充 **OVO-Bench**（流式在线）与 **LongVideoBench 验证集**（跨数据集泛化）；
   - 固定保存视频版本、题序、标答、实际时间戳与有序帧哈希，128 / 256 / 512 帧共用同一像素输入（作者 1,024 帧或固定 fps 原配结果另列）。
3. **双工作负载与资源配平**：
   - **单题负载**：所有方法从同一时刻看到问题，记录读取视频前是否使用问题；
   - **智能体多问负载**：先无问题观察视频，再依次收到 3 问；`Full` 同样开启公平的视觉特征复用缓存，分别报告首问、后两问与三问总耗时；
   - **全维度计量**：统一报告实际输入帧、ViT 编码次数、最终解码视觉 Token 数、常驻视觉特征与 KV 字节（MiB）、独立进程峰值显存（GiB）、CPU/磁盘外存、TTFT、三问总耗时与 OOM 次数；区分“1,900 个特征”“1,900 个 KV 位置”“128 帧等效预算”的不同内存开销，绘制 **准确率–显存** 与 **准确率–时延** Pareto 曲线。
4. **“超越”的预先统计定义**：
   - 目标：在独立确认集与冻结资源上限内，主任务准确率分别高于 3 个核心 2026 基线，且同一工作负载端到端耗时不增加；
   - 统计口径：按 `video_id` 聚类做配对 Bootstrap（报告正确数、ΔAcc 百分点、95% CI）、簇级双侧置换 p 值、逐题精确 McNemar（`n10/n01, p`），并对 3 个主要对照施加 **Holm 多重比较校正**；若区间跨零、仅赢部分对手或精度升而成本升，均按实逐项报告。

---

## 四、统一工作路径：先盲法诊断失败，再落地三条超越创新

将“先诊断、再改动”的严谨实证步骤与“三条超越技术路线”合并为统一的 **四阶段执行工作流**：

### 阶段 1：云端拉取与原生复现（当前立即可执行）
在 AutoDL `/root/autodl-tmp/baselines_2026/` 拉取并锁定轨道 A 的三个候选基线（STC 先验作者原配，再验证 Qwen 适配）（及轨道 B 仓库）：
```bash
mkdir -p /root/autodl-tmp/baselines_2026 && cd /root/autodl-tmp/baselines_2026

# 轨道 A（STC 原配单独验证；其余优先复用 /root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct）
git clone https://github.com/ShareLab-SII/FluxMem.git && git -C FluxMem checkout 6fdbf65b6f2af1a94ca41d542be5be86a565d338
git clone https://github.com/hhnk666/VideoMemComp.git && git -C VideoMemComp checkout 754fcc407bfe1a641970e687719af4d067f272ed
git clone https://github.com/lern-to-write/STC.git && git -C STC checkout cf53f781d8740df5c07d7924756acc429641ffd0

# 轨道 B（跨基座原配，二期拉取）
git clone https://github.com/YIGE24/StreamingTOM.git && git -C StreamingTOM checkout 6c66b05065692bc3fa4c6ec7fa9cad84d3b0cd75
git clone https://github.com/city1517/FlexMem.git && git -C FlexMem checkout 1ebc4ef66e162752bbaa3b56e9593300764423e3
git clone https://github.com/FujitsuResearch/QViC-MF.git && git -C QViC-MF checkout 3624d1e8df8e13128dc2d331d280bf3aebb42428
git clone https://github.com/ZelD0n/framepack-U.git && git -C framepack-U checkout aed28d7d61f0a8fa1d601442816ea8c5be48be8b
```
完成 1 条视频烟雾测试与原配论文行复现（误差 ≤ 1.0 pp 验收）。

### 阶段 2：针对 Run 14（512 帧 `47/96 vs 55/96`）的盲法失败归因
在开发集 32 长视频 / 96 题上，固定 512 帧输入（[Run 14 归档](../../research/results/visual_memory_pilot_archive/SCALING_ONLINE-32v_512f.md)）：
1. 加入同容量 `Uniform` 对照，扫描 **`950 / 1,900 / 3,800`** 三档保留特征数，与 `FluxMem` / `Video-MemComp` / `STC` 做逐题配对；
2. 对“Full 对、压缩错”及反向翻转样本，在**隐藏方法名与预测选项**的前提下人工标注答题所需证据时间段，检查失败究竟属于：
   - **类型 ①（证据被硬淘汰丢失）**：关键帧/局部 Token 根本没留进 1,900 缓冲；
   - **类型 ②（留住了但位置/注意力失真）**：证据在缓冲内，但合并或裁剪后解码答错；
   - **类型 ③（仅在提问时才显出用途的短暂远距证据）**：流式阶段无问题先验，单遍压缩无法预判。

### 阶段 3：按诊断结果落地三条正交超越模块（契合课题组因果去偏与校准优势）
1. **质量守恒合并替代纯丢弃（攻克类型 ①②，超越 `FluxMem`）**：对被淘汰的冗余背景做时空等价类可逆合并，保留锚点原始 `mRoPE` 坐标并将合并质量权重 $\log w_k$ 注入注意力偏置（吸收 `Video-MemComp` Pre-RoPE 守恒思想），避免高压缩比下的细粒度退化；
2. **ViT 浅层帧间变化门控复用为记忆先验（攻克首问 3.99s 瓶颈，超越 `STC`）**：一次浅层差分检测同时驱动静态 Patch 跳过 ViT 重算与后端记忆新颖性评分，消除 `STC` 与记忆压缩重复算相似度的开销；
3. **因果去偏排序 + 校准不确定性驱动的轻量外存回查（攻克类型 ③，超越 `Video-MemComp` 单遍局限）**：若阶段 2 盲法诊断证实退化集中在短暂远距证据，则在固定总字节预算内把逐出 Token 的低比特摘要留在 CPU/外存池，仅在首轮经过温度校准与选项位置去偏后仍呈高不确定性时，按“查询相关性 − 静态背景混杂度”拉回少量高清 Token 做严格前缀重算，并分别消融索引、检索与回读（同内存均匀留存作对照）。

### 阶段 4：冻结盲测确认与论文主表定稿
在扣除全部开发视频后的 **独立 Video-MME Long 确认集** + **OVO-Bench** + **LongVideoBench** 上一次性跑完冻结配置，输出完整准确率–显存 / 准确率–时延 Pareto 曲线及 Holm 校正配对统计表，向导师汇报定稿。
