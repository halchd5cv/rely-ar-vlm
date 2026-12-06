# 2026 年 CCF-A 视频记忆压缩顶会基线调研与超越方案

调研日期：2026-12-06  
所在分支：`research/ccf-a-2026-baselines`  
对应导师要求：调研至少 3 篇 **2026 年 CCF-A 顶会**、**有开源可复现代码**的视频记忆压缩论文，在统一底座（`Qwen2.5-VL-7B-Instruct`）与统一预算下建立基准对比，并制定明确超越这些方法的后续研究路线。

---

## 一、精选 2026 年 CCF-A 开源基线总览（4 篇主基线 + 2 篇补充参考）

经 GitHub 仓库代码结构与官方论文信息核验，筛选出以下 **4 篇最契合我们当前流式/固定容量视频记忆主线的 2026 CCF-A 顶会开源工作**（其中 **前 3 篇原生支持或即插即用适配 `Qwen2.5-VL-7B` 与 `Video-MME` / `OVO-Bench`**，优先作为必跑基准）：

| 优先级 | 方法名 | 会议 (CCF-A) | 官方开源仓库（已验证目录） | 主干模型支持 | 核心压缩位置与机制 | 评测基准覆盖 |
|---:|---|---|---|---|---|---|
| **P0** | **FluxMem** | **CVPR 2026** | [`ShareLab-SII/FluxMem`](https://github.com/ShareLab-SII/FluxMem)（`models/qwen2-5-vl/`） | **原生 `Qwen2.5-VL-7B`**（即插即用 Patch） | **入 LLM 前分层流式记忆**：时间邻接选择（TAS）+ 空间域合并（SDC），自适应删减约 60%–70% 视觉 Token | `Video-MME`、`MLVU`、`LongVideoBench`、`StreamingBench`、`OVO-Bench` |
| **P0** | **Video-MemComp** | **ACM MM 2026** | [`hhnk666/VideoMemComp`](https://github.com/hhnk666/VideoMemComp)（`Video-MemComp/qwen2_5vl/`） | **原生 `Qwen2.5-VL-3B/7B`**、`Qwen2-VL-7B` | **LLM 内部 KV Cache 管理**：一阶泰勒敏感度误差分解 + **Pre-RoPE 安全区合并（含 Logit Bias）** + 动态逐层预算（$O(1)$ 显存增长，KV 省 >90%） | `Video-MME`、`OVO-Bench`、`MLVU`、`EgoSchema` |
| **P0** | **STC** | **CVPR 2026** | [`lern-to-write/STC`](https://github.com/lern-to-write/STC)（`stc/cacher/` + `stc/pruner/`） | 独立库（已集成 ReKV / StreamForest / Dispider，可挂接 HF ViT + Qwen 序列） | **ViT + Prefill 两级联合加速**：`STC-Cacher` 在 ViT 内复用静态帧块（ViT 延迟 -24.5%）；`STC-Pruner` 在 Prefill 前按时空显著性剪枝（Prefill 延迟 -45.3%） | `Video-MME`、`OVO-Bench`、`StreamingBench`、`MLVU`、`EgoSchema` |
| **P1** | **StreamingTOM** | **CVPR 2026** | [`YIGE24/StreamingTOM`](https://github.com/YIGE24/StreamingTOM)（`streamingtom/modules/`） | 原仓主测 `LLaVA-OV-Qwen2-7B`（模块可迁移至 Qwen2.5-VL） | **Pre-LLM + Post-LLM 两阶段**：因果时序约简（CTR）限制每帧预算 + 4-bit 组量化在线 KV 记忆（OQM）配合按需 Top-$K$ 检索 | `Video-MME`、`LongVideoBench`、`RVS` |
| *参考* | *MuKV* | *CVPR 2026* | [`IMBALDY/MuKV`](https://github.com/IMBALDY/MuKV) | `LLaVA-OV` / `LongVA` | Patch/帧/片段多粒度 KV 压缩（自注意力 + 傅里叶频域双信号）+ 半分层检索重排 | Streaming VideoQA |
| *参考* | *UniComp* | *CVPR 2026* | [`TimeMarker-LLM/UniComp`](https://github.com/TimeMarker-LLM/UniComp) | `LLaVA-OV` / `LLaVA-Video` | 基于信息唯一性与条件熵最小化的帧组融合、预算分配与空间动态压缩 | `Video-MME`、`EgoSchema`、`MLVU` |

> **选型说明**：  
> - **FluxMem** 代表 **“入 LLM 前的自适应时空合并与淘汰（Pre-LLM Memory）”**（与我们当前的 `StreamingZeroProbe` 最同构，是直接正面竞争对手）；  
> - **Video-MemComp** 代表 **“LLM 内部泰勒敏感度感知 + Pre-RoPE KV 压缩（In-LLM KV Memory）”**（与我们在 `纠错记录` 中发现的“512 帧掉点 / 纯剪枝丢细节 / 解码 KV 仍增长”痛点高度互补）；  
> - **STC** 代表 **“ViT 编码阶段复用 + Prefill 剪枝（ViT+LLM 全链路加速）”**（直击我们 Run 14 中“首问 4.374s 里冷编码占 3.99s”的瓶颈）。  
> 这 3 篇分别卡住 **ViT 编码、Pre-LLM Token 记忆、In-LLM KV 压缩** 三个关键环节，构成最完整的 2026 CCF-A 基准矩阵。

---

## 二、核心基线技术拆解与可攻克的短板

### 1. FluxMem（CVPR 2026, `ShareLab-SII/FluxMem`）
- **核心做法**：
  1. **Temporal Adjacency Selection (TAS)**：在流式输入过程中按相邻帧统计特征变化动态剔除时序冗余 Token，保留新鲜短期记忆；
  2. **Spatial Domain Consolidation (SDC)**：在空间维锚定显著 Token 并合并重复背景区域，形成分层自适应记忆；
  3. 官方代码直接提供 `qwen2_5_vl_fluxmem` 封装，在 `Qwen2.5-VL-7B-Instruct` 上免训练即插即用（也提供 SFT 微调脚本）。
- **已暴露局限（我们的超越切入点）**：
  - 仅在 **入 LLM 前** 删并视觉 Token，未解决解码阶段文本/边界元数据 KV 增长；
  - 对视觉特征做直接合并（Consolidation）时缺少对 **mRoPE 原始时空坐标与注意力质量守恒** 的精确补偿，高帧率或高压缩比下容易产生细粒度定位退化；
  - 缺少问题到达时的**不确定性门控与低开销补充机制**，在“512 帧固定小容量”场景下一旦前期把稀疏证据并掉，无法自检与补救。

### 2. Video-MemComp（ACM MM 2026, `hhnk666/VideoMemComp`）
- **核心做法**：
  1. **泰勒一阶误差分解**：将 KV 压缩误差分解为局部近似误差与逐层结构敏感度，结合离线梯度先验与在线上下文熵做**跨层非均匀 KV 预算分配**；
  2. **Pre-RoPE 安全区合并 + 注意力守恒 Logit Bias**：在施加 RoPE 旋转之前对相似 Key 做合并，并通过加权 Logit Bias（$\log w$ 项）保持合并后的软注意力权重守恒，避免直接均值合并破坏几何相位；
  3. 实现了严格 $O(1)$ 的 KV 增长（在 3B/7B Qwen2.5-VL 上省下 >90% KV 显存）。
- **已暴露局限（我们的超越切入点）**：
  - **ViT 编码侧仍是全量计算**：`Video-MemComp` 主要压在 LLM 层 KV，对于 512 帧逐帧送入 `Processor + ViT` 的冷启动耗时没有压缩；
  - 在线预算分配仍属于**纯视觉/局部注意力先验驱动**，在跨多轮/多问题复用场景下缺少对“查询不确定性较高时如何区分真证据不足与背景干扰”的置信度校准。

### 3. STC（CVPR 2026, `lern-to-write/STC`）
- **核心做法**：
  1. **STC-Cacher（ViT 内）**：利用相邻帧间大部分背景 Patch 变化极小的特点，在 ViT 内部缓存静态视觉 Token 并仅重算动态变化 Token（官报 ViT 编码耗时降 **24.5%**）；
  2. **STC-Pruner（Prefill 前）**：结合时空显著性对出 ViT 后的视觉序列剪枝（官报 LLM Prefill 延迟降 **45.3%**，在 ReKV 上保留约 **99%** 原精度）。
- **已暴露局限（我们的超越切入点）**：
  - `STC` 侧重 **单次请求/前向加速**，未针对长时多问（Multi-Turn QA）设计严格有界的跨层 KV 容量控制；
  - 原仓库默认示例脚本挂载在 ReKV / StreamForest / Dispider 管线，需将其 `STC-Cacher` / `STC-Pruner` 桥接到我们统一的 `Qwen2.5-VL-7B` 评测入口中做同底座对照。

### 4. StreamingTOM（CVPR 2026, `YIGE24/StreamingTOM`）
- **核心做法**：
  - 前置 **Causal Temporal Reduction (CTR)** 做每帧固定预算因果剪枝 + 后置 **4-bit 组量化在线 KV 记忆（OQM）** 支持按需 Top-$K$ 召回。
- **定位**：如果单靠 Token 淘汰在 512 帧下精度仍落后 `Full`（如 Run 14 中 `47/96 vs 55/96`），`StreamingTOM` 的“**紧凑在线主缓冲 + 低比特量化离线记忆池按需召回**”恰好是验证“究竟是容量不够，还是选择策略丢证据”的最佳对照参照。

---

## 三、统一公平评测协议（避免此前口径偏差）

结合我们 [纠错记录.md](file:///d:/OneDrive/文档/ChatGPT/衣来rely/纠错记录.md) 中已识别的全部计量坑点，所有 2026 基线与我方方法必须在 AutoDL 云端同一套严格协议下评测：

1. **统一模型与数据分片**：
   - 主底座统一锁定 `Qwen/Qwen2.5-VL-7B-Instruct`（BF16）；
   - **开发调参集**：沿用现有已公开的 `32 长视频 / 96 题`（探索诊断，不作最终盲测结论）；
   - **全新盲测集**：从 Video-MME 剩余未使用的视频中按时长（Short / Medium / Long）和领域分层抽取 **独立盲测集（建议 ≥ 150 视频 / 450 题，或全量剩余 Video-MME）**，与此前 `pilot 20v` 和 `unseen 96v` 交集严格为空；**另外补充流式在线基准 `OVO-Bench` 或 `StreamingBench`**（2026 顶会审稿标配）。
2. **统一资源与延迟口径（独立进程、同缓冲边界）**：
   - 每种方法在**独立 Python 子进程**中运行，彻底消除历史 `Full` 与 `Online` 共享显存张量导致的峰值偏差（纠错记录 #57/#70）；
   - 同时报告：
     - **冷启动端到端首问延迟**（含读帧/预处理/ViT/压缩/Prefill+Decode）；
     - **多问复用平均延迟**（同一视频 Q2/Q3，且 `Full` 也开启等公平的视觉特征复用缓存，禁止不对称缓存对比）；
     - **实际保留视觉 Token 数**、**各层实存 KV Cache 字节数（MiB）** 与 **进程级峰值显存（GiB）**。
3. **统一统计检验**：
   - 以 `video_id` 为聚类单元，主表统一报告 **Acc / ΔAcc（百分点）、95% 簇级 Bootstrap CI、簇级双侧置换 p 值、逐题精确 McNemar (`n10/n01, p`)**。

---

## 四、基于 Run 1–14 诊断的“超越 2026 基线”技术路线

我们 Run 14 已经暴露了现有 `StreamingZeroProbe`（固定 1,900 Token 纯淘汰）的关键短板：
- 在 512 帧（30,720 tokens）时，准确率从 `Full 55/96` 掉到 `47/96`（`-8.33 pp`），而首问 4.374s 延迟中高达 **3.99s 消耗在分块编码与选择上**。

要**明确超越 FluxMem、Video-MemComp 和 STC**，建议从以下 **3 个正交创新点** 切入（同时紧扣课题组因果去偏与可靠性校准优势）：

1. **创新点 A（突破单纯“硬淘汰”掉点）：合并替代丢弃 + RoPE 几何与注意力守恒**
   - **问题**：目前 `StreamingZeroProbe` 仅做硬淘汰（Eviction），被淘汰的冗余帧特征直接丢失；而普通余弦合并会损坏 Qwen2.5-VL 的 `mRoPE` 三维位置编码与注意力分布。
   - **超越策略**：参考 `Video-MemComp` 的 Pre-RoPE Logit Bias 思想，在 **视觉特征进入解码器前/浅层** 引入 **时空等价类可逆合并（Similarity-Preserving Merging with Mass Bias $\log w_k$）**——保留锚点原始 `mRoPE` 坐标，把被合并背景/重复块的质量权重编码进注意力偏置，在相同 1,900 Token 容量下把信息保真度拉回接近 Full，直接压过 `FluxMem` 的无质量守恒合并。
2. **创新点 B（突破冷编码 3.99s 瓶颈）：ViT 浅层动态门控跳过 + 流式记忆联动**
   - **问题**：Run 14 中 `Online` 首问 4.374s 里 `Processor + ViT` 仍占绝大部分。
   - **超越策略**：结合像素/浅层 Patch 差分门控（吸收 `STC-Cacher` 思想，但更进一步将 ViT 帧间变化率直接复用为后级记忆缓冲的“时序新颖性先验”，实现 **一次变化检测同时省 ViT 算力 + 指导记忆淘汰**），消除 `STC` 与记忆压缩各自重复计算相似度的开销，在总首问延迟上同时优于 `STC` 与 `FluxMem`。
3. **创新点 C（结合课题组优势）：因果去偏排序 + 不确定性校准的量化/外存按需回查**
   - **问题**：`FluxMem` 和 `Video-MemComp` 都是单遍前向压缩，一旦关键证据在流式早期因显著性不突出被压缩掉，推理时无法挽回；而 Run 7 我们发现盲目回查又会浪费算力甚至改错。
   - **超越策略**：保留主线“高压缩主缓冲（如 1,900 Tokens）”，同时将被逐出 Token 以 **4-bit 压缩向量 / 低维摘要索引** 留在 CPU/低开销池中（优于 `StreamingTOM` 全量保留 4-bit KV 的显存占用）；仅当语言模型首轮输出存在**校准后的高选项熵（经过温度校准 + 选项位置去偏）** 时，按“因果去偏得分（查询相关性 − 静态背景混杂度）”从外存拉回少量原始高清 Token 做**严格因果前缀复用重算**。
   - **科学 Story**：既有明确的工程收益（超越 STC/FluxMem 的延迟与显存），又有深厚的科研机制（静态混杂抑制 + 置信度校准驱动的稀疏回查），完美契合 CVPR / ICCV / ACM MM 审稿口味及课题组研究主线。

---

## 五、AutoDL 云端基线复现落地脚本指引

在云端 `/root/autodl-tmp/baselines_2026/` 下拉取 3 个 P0 基线并核验环境（仅使用公开 GitHub 仓库与本地已有模型 `/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct`）：

```bash
mkdir -p /root/autodl-tmp/baselines_2026
cd /root/autodl-tmp/baselines_2026

# 1. FluxMem (CVPR 2026) - 原生 Qwen2.5-VL-7B 补丁
git clone https://github.com/ShareLab-SII/FluxMem.git
# 关键目录: FluxMem/models/qwen2-5-vl/, FluxMem/evaluation/lmms-eval/

# 2. Video-MemComp (ACM MM 2026) - 原生 Qwen2.5-VL-7B KV 压缩
git clone https://github.com/hhnk666/VideoMemComp.git
# 关键目录: VideoMemComp/Video-MemComp/qwen2_5vl/

# 3. STC (CVPR 2026) - ViT + Prefill 联合加速
git clone https://github.com/lern-to-write/STC.git
# 关键目录: STC/stc/cacher/, STC/stc/pruner/
```

**下一步工程落地建议（供确认）**：
1. 在 `research/visual_memory/baselines_2026/` 下编写统一评测适配器，将 `FluxMem`、`Video-MemComp` 和 `STC` 接入我们现有的 `run_cloud_eval.py` 逐题记录格式（输出同构 `predictions.jsonl`），在当前 32 长视频集上先跑通 3 篇基线的 **128 帧 / 256 帧 / 512 帧** 基准线；
2. 同步在 `Video-MME` 剩余未见视频与 `OVO-Bench` 上构建全新盲测清单；
3. 基于基准线测试出来的具体短板（准确率差距 vs 首问延迟差距），落地上述**创新点 A/B/C** 形成最终超越版本。
