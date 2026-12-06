# 视频记忆压缩的 2026 顶会基线与复现实验

2026-12-06 · 导师汇报后更新

**研究问题。** 智能体先观察长视频，以后才收到一个或多个问题。在显存与响应时间受限时，怎样保存足够的历史证据，使回答比已有压缩方法更准确？现有成果是长视频选择题上的记忆模块实验。后续先证明模块在公开任务上的比较优势，再讨论智能体任务中的收益。

## 一、四个可以从作者代码起步的对手

以下数字是作者报告值。CVPR 和 NeurIPS 均列入 CCF 人工智能 A 类。按正式会议年份筛选，StreamingTOM 的第一版预印本发表于 2025 年，正式论文发表于 CVPR 2026。已核对仓库提交、实现文件、评测入口与所需权重说明，尚无本项目对这四种方法的 GPU 复现分数。[CCF 会议目录](https://www.ccf.org.cn/Academic_Evaluation/AI/) · [Video-MME 官方评测](https://video-mme.github.io/home_page.html)

| 方法与会议 | 它如何处理历史信息 | 可以核对的论文结果 | 为什么值得比 |
| --- | --- | --- | --- |
| **StreamingTOM** · CVPR 2026 | 无需训练。根据相邻帧的变化压缩每帧 token，把历史 KV 量化为 4 bit，提问时检索相关组。 | 作者补充材料表 6，Qwen2.5-VL-7B 在 Video-MME Long 上，原模型 32 帧 **50.3%**，加方法仍取 32 帧 **50.1%**，改为 0.5 fps **54.0%**。 | 与我们的流式选择器最接近。两种采样的结果已经说明，有必要把看到更多帧的收益与压缩策略的收益拆开。[正式论文](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_StreamingTOM_Streaming_Token_Compression_for_Efficient_Video_Understanding_CVPR_2026_paper.html) · [补充材料表 6](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_StreamingTOM_Streaming_Token_CVPR_2026_supplemental.pdf) |
| **FlexMem** · CVPR 2026 | 无需训练。分块读取视频，分别压缩用于维持上下文和长期保存的 KV，回答时选取相关记忆。论文还给出适合后到问题的 MemIndex 变体。 | 单张 RTX 3090 设置，LLaVA-Video-7B、视频均匀采 1,024 帧、最终解码约 13k token，表 2 的 Video-MME Long **55.0%**、LongVideoBench 总分 **63.0%**。 | 在接近我们常用的 24 GB 条件下提供了一个高覆盖率对照。论文表 1 的星号行与表 2 是不同配置，复跑须注明对应哪一行。[正式论文](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Scaling_the_Long_Video_Understanding_of_Multimodal_Large_Language_Models_CVPR_2026_paper.html) · [正文 §4.2、表 1–2](https://arxiv.org/html/2603.29252v1) |
| **QViC-MF** · CVPR 2026 | 用问题引导视频片段压缩，并将历史记忆反馈给当前片段；作者发布了训练后的适配器。 | LLaVA-Video-7B，16 个视觉 token/帧，Video-MME 无字幕 Long 在 1 fps 下 **52.6%**，2 fps 下 **54.0%**；对应全长短混合总分为 **62.4% / 63.4%**。 | 检验提早知道问题及回看历史带来的收益。跨题复用只计实际可以共享的步骤；针对某一题产生的压缩结果不能自动记作下一题的缓存命中。[正式论文](https://openaccess.thecvf.com/content/CVPR2026/html/Yamao_Question-guided_Visual_Compression_with_Memory_Feedback_for_Long-Term_Video_Understanding_CVPR_2026_paper.html) · [原表](https://arxiv.org/html/2603.15167v1) |
| **FramePack-U** · NeurIPS 2026 | 以相关性和多样性选择视频帧，把各帧按不同空间分辨率装入固定视觉预算。作者还提供不看问题的采样策略。 | Qwen3.5-35B-A3B，128 个全分辨率帧等效预算。附录细表给出 Video-MME **总分 66.7% → 76.4%**，其中 Long **54.1%**，比原模型高 **12.8 个百分点**。 | 提供当年较新的另一条路线。在强对手可以调整空间分辨率时，检验我们的时间选择是否还有增益。此处按细表区分整体与 Long；正文概述对 +9.7 的分组表述与细表有出入。[NeurIPS 会议记录](https://neurips.cc/virtual/2026/poster/153957) · [论文表 10](https://arxiv.org/html/2610.16118v1) |

## 二、从哪份代码跑，跑到什么算复现

以下链接固定到本次核对的提交。各方法使用独立环境和作者指定的依赖；同一台 GPU 上以独立进程依次运行。首次运行先取一条公开视频，保存题号、原始输出、解析选项、实际帧数和配置，再扩展到对应公开评测集。

| 方法 | 公开实现与可运行入口 | 首次复跑需处理的差异 |
| --- | --- | --- |
| StreamingTOM | 固定版含 `streamingtom/modules/ctr.py`、`oqm.py` 及随仓分发的 lmms-eval。按 README 导出环境变量后，用 `accelerate launch -m lmms_eval`；默认示例为 LLaVA-OneVision-7B、`videomme_short`、8 个进程。仓库也含 `videomme_long.yaml`。[固定版本](https://github.com/YIGE24/StreamingTOM/tree/6c66b05065692bc3fa4c6ec7fa9cad84d3b0cd75) | 优先原生 OneVision；单卡按一个进程启动。论文在 Qwen2.5-VL 上的 54.0% 单列为论文结果。迁移到现有 Qwen 管线时须验证视觉位置编码、KV 和全保留预测，才可列为本地适配结果。 |
| FlexMem | 完整版的 LongVideoBench 验证集脚本读取 `lvb_val.json`。填入 `CKPT` 与 `DATA_ROOT`，运行 `bash FlexMem/scripts/video/lvbench/lvbench_eval_stream.sh`。权重为 `lmms-lab/LLaVA-Video-7B-Qwen2`。[固定脚本](https://github.com/city1517/FlexMem/blob/1ebc4ef66e162752bbaa3b56e9593300764423e3/FlexMem/scripts/video/lvbench/lvbench_eval_stream.sh) | 单卡同步改 `CHUNKS=1` 和 `GPULIST=(0)`。脚本默认向评测器传 `FRAMES=99`，论文在该数据集报告 1,024 帧。记录解码器实际读取帧数并对齐表 2；目录名 lvbench 不能作为使用 LVBench 的依据。Video-MME 接入另作适配验证。 |
| QViC-MF | 作者的 `scripts/eval/lmms_eval_qvic.sh` 已注册模型 `qvic_mf`。用 LLaVA-Video-7B 和公开适配器，将任务从默认 `mlvu_test` 切到 `videomme`，分别取 1、2 fps，并从逐题结果按时长重算。[固定脚本](https://github.com/FujitsuResearch/QViC-MF/blob/3624d1e8df8e13128dc2d331d280bf3aebb42428/scripts/eval/lmms_eval_qvic.sh) · [发布的权重](https://huggingface.co/Fujitsu/QViC-MF-7B) | 官方发布支持以现成权重复现推理；作者未发布完整训练代码。README 给出的示例推理约占 35 GB，优先安排 48/80 GB 卡。权重或精度变化单独标注。 |
| FramePack-U | 作者提供 `scripts/setup_local_paths.py`、评测入口 `eval_vllm.sh`、模型配置与预计算特征说明。支持 Qwen3.5-4B 和 35B-A3B 等。[固定版本与评测说明](https://github.com/ZelD0n/framepack-U/tree/aed28d7d61f0a8fa1d601442816ea8c5be48be8b) | 首跑用 4B 验通流程；论文表 9 有对应规模的增益。35B-A3B 行只同该模型比较。预计算分数和特征占用的时间、显存、磁盘计入端到端成本，并记录是否依赖问题。 |

复现验收分两步。第一步用作者入口在其声明的划分、权重、模态、采样和答案处理下复算论文的一行，公布正确数、总题数与相对论文的百分点差；建议把绝对差超过 1 个百分点作为**排查触发线**。第二步冻结统一输入和资源条件，再比较各方法。修改过数据适配器或抽帧策略的运行保留独立标识和配置差异。

## 三、第一组能判定输赢的实验

1. **先做原实现可以直接对接的两组。** 在 LLaVA-Video-7B 上比较自己的方法、Full、Uniform、FlexMem 和 QViC-MF。在 LLaVA-OneVision-7B 上比较自己的方法、Full、Uniform 和 StreamingTOM。把自己的选择器接到两种基座的视觉特征输出处，先用全保留配置验证预测与对应原生推理一致。扩展组在 Qwen3.5-4B 上与 FramePack-U 比。每组仅在相同基座内算胜负；保留 QViC-MF 的作者适配器，并公布其额外训练条件。
2. **先冻结任务，再调方法。** 主任务选完整 Video-MME Long 无字幕、无音频，以逐题正确率为主指标。将既有 32 个视频及所有调参视频的 ID 标记为开发集；完整公开分数用于对照论文，扣除开发视频的未用部分单报作确认。LongVideoBench 验证集用于检查方法换数据集后是否仍有效；所有方法使用同一字幕开关。存储视频版本、题序、标答、实际时间戳和有序帧哈希。128/256/512 帧覆盖同一视频时间范围，共用像素输入；作者 1,024 帧或固定 fps 的原配结果另列。
3. **让双方看到相同的信息。** 在论文常用的单题任务中，允许所有方法从同一时刻看到问题，记录读取视频前是否使用问题。另测智能体工作负载，先无问题观察视频，再依次收到三问。允许重新编码与回查，计入各自端到端成本。分别报告首问、后两问及三问总耗时；任何跨题复用须绑定视频、输入帧及依赖的问题。
4. **按资源配平。** 各方法都报告实际输入帧、ViT 编码次数、最终解码视觉 token、常驻视觉特征与 KV 字节、GPU 峰值、CPU/磁盘外存、首 token 时间、每视频三问总耗时和 OOM。1,900 个特征、1,900 个 KV 位置和 128 帧等效预算占用不同。优先在同卡、同精度和相近峰值显存下比较；以多档实测画准确率–显存与准确率–时延曲线。外部检索、预计算及回看在冷启动与复用两栏分别计费。
5. **预先写下“超越”的含义。** 目标是在独立视频上，在事先冻结的资源上限内，主任务准确率分别高于三个核心方法，且同一工作负载的端到端耗时不增加。开发集选预算与运行档，确认集只运行冻结配置。按视频做配对 bootstrap，给出正确数、百分点差及 95% 区间，针对三个主要对照用 Holm 校正配对检验；区间跨零或校正后证据不足时，只报告观察差。若准确率提高但成本也上升，则报告具体取舍；若只赢其中两种，结论逐项写明。

## 四、从已有失败样例出发改什么

Run 14 在同一批 32 个视频、96 道题、512 帧上，Online cap1900 答对 **47** 题，Full 答对 **55** 题。这个差距指出应先调查的对象。第一轮在固定 512 帧和相同保留数下加入 Uniform，扫描 950 / 1,900 / 3,800 个特征；对“Full 对、压缩错”和反向翻转逐题配对。人工标注答题所需时间段，再检查不同方法是否保留该段、回答时是否实际读到。标注时隐藏方法名与预测选项。[Run 14 归档](../../research/results/visual_memory_pilot_archive/SCALING_ONLINE-32v_512f.md)

若与强基线相比，退化主要集中在**短暂出现、相隔很远、提问时才显出用途的证据**，再检验一个明确改动：在固定总字节数中保留跨时段索引，问题到达后按预算回查。分别消融索引、检索和回读，用同内存的均匀留存作对照。若强基线已经保存并读到了证据，错误仍出在解码，则优先分析回答阶段。索引、量化或回查这些组件已有先例；创新主张取决于哪类失败得到可重复改善，以及改善付出的成本。
