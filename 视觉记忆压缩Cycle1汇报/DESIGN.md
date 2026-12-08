# DESIGN — 视觉记忆压缩 Cycle 1 汇报（10 页）

## 意图
受众：导师（汤凯华教授）/ 核心目标：如实汇报 Cycle 1 独立确认负结果与成本分析，争取 Cycle 2 方向定位 / 页数：10 / 内容边界：仅使用 research/results、实验日志（Run 1–40）、研究方向.md 中已记录数字，不编造。

## 全局视觉约定（对齐四个风格参考文件）
- 画布 1280×720；padding 上 30 / 下 30 / 左右 40；内容区 1200 宽。
- 视觉母题：每页左上「黑底白字编号方块（圆角）+ 粗黑主标题」，标题下 1px 浅橄榄贯通细线；白底、圆角卡片、彩色细边框、箭头连接（对齐参考图 1 的编号模块与圆角卡）。
- 配色（采样自参考图）：
  - 主色橄榄 #7C8A3F，浅黄卡底 #FBF7E9
  - 蓝 #4A86C8，浅蓝底 #EDF3FB
  - 橙 #D9A03F，浅橙底 #FDF3E3
  - 红 #C0504D，浅粉底 #FBEDF0
  - 浅绿 #D7E4C0；文字 #1A1A1A / #55584A / #8A8D7A；细线 #E3E7D8
- 字体：粗黑标题（无衬线 Bold），正文 Regular；封面主标 40 / 页主标 27 / 卡标 19–20 / 正文 16–19 / 注释 12–14。
- 图表样式：横向条形图 + 数值标注（对齐参考图 1「Performance improvement」面板）；表格橄榄/深色表头 + 浅斑马纹。
- 底部结论条：浅黄底 + 橄榄边框圆角条，「结论：…」粗体；页脚左基准/模型注、右页码。

## 逐页字段表
### P01 封面 cover / hero / peak
- layout：居中大标题 + 四个 pastel 小卡（目标三维 Pareto / 基准 / 基座 / 阶段）；visual： pastel 卡片组；density：约 120 字；anti_pattern：禁止深蓝商务底、禁止营销口号。
- description：题目「长视频视觉记忆压缩与高效推理」、副题「Cycle 1 独立确认结果与 Cycle 2 研究计划」、英文副题、单位/导师/日期。
### P02 研究目标与问题定义 content / supporting / valley
- layout：左右双卡 + 底部可检验问题条；description：痛点（Token/KV 膨胀，512f 全量 KV 1742MiB、峰值 23.2GB；静态剪枝一次剪错永久丢失；背景混杂）→ 目标三维 Pareto 与主档 512f cap1900。
### P03 方法与对照 content / supporting / valley
- layout：顶部横向流程（有序帧→ViT→StreamingZeroProbe→merge_only→cap1900→LM），下方三基线卡 + 资源协议注；description：候选机制（无条件帧间差分 + 2×2 空间配额 + 合并 block=2/thr=0.5）与 STC / Video-MemComp / FluxMem 对照定位。
### P04 评测协议与防泄漏 content / supporting / valley
- layout：三集合卡（dev32 / blind60 / profile4）+ 统计协议条；description：排除 116 历史视频、overlap=0、manifest sha、预注册三比较 Holm 检验族、盲测不调参。
### P05 关键结果①准确率 content / peak
- layout：分组条形图（开发 vs 盲测，统一准确率%）+ 右侧判读卡；description：开发 54.2/50.0/41.7/46.9 → 盲测 53.3/54.4/56.7/53.9，领先反转；Δ 对 VMC −3.3pp CI[−10.6,+3.3]，三项 Holm p=1.0。
### P06 关键结果②效率与资源 content / supporting / valley
- layout：左表格（KV/资源级/Forward/Wall/Peak）+ 右 Forward 横条图 + Profile 分解条；description：候选比 STC 慢 853.9ms（ViT 656.7/选择 112.3/合并 84.9，合并仅 4%）；VMC 过程 KV ~310MiB≈2.84×主缓存。
### P07 关键结果③机制检验与负结果 content / supporting / valley
- layout：2×2 四卡（熵门控回查≈随机 / 分辨率门控≈随机 / 视觉时序依赖弱 / Run40 Layer0 评分止损）；description：每卡给数字与判读。
### P08 数据分析 content / supporting / valley
- layout：左失败分解横条（44 题：已归类 12 含 selection_loss 9 / 未明 32）+ 右统计判读卡；description：不显著≠等效、功效不足、开发偏差不可校正消除、FluxMem unmatched 单列。
### P09 结论 content / supporting / valley
- layout：三栏（已证实 / 未证实 / 不能宣称）+ 底部 Cycle 1 结项条；description：严格协议下未超越三基线、开发领先不可外推、成本结构已定位；不宣称等效/天花板/根因。
### P10 后续计划 content / peak
- layout：优先级纵向流程 P0→P0.5→P1→P2→P3（目的/指标/风险三列）+ 底部请教问题条；description：导师汇报、失败分解+功效分析、方向 A 预注册 dev7→dev32、方向 B 备选、冻结+新独立确认（排除≥176 视频，必要时 HERBench/OVO-Bench）。
