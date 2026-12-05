# 多模态智能体研究进展汇报

## I. Project Overview

| Property | Value |
| --- | --- |
| Project Name | multimodal-agent-report |
| Page Count | 10 |
| Primary Language | zh-CN |
| Target Audience | 导师与课题组，按科研进展汇报组织 |
| Communication Intent | 总结转向多模态智能体后的已完成工作、证据和研究边界 |
| Desired Audience Outcome | 理解视觉记忆压缩路线的演进，并判断下一阶段验证重点 |
| Core Message / Ask / Action | 已实现离线到在线固定容量视觉记忆；系统收益已有实测，精度与泛化仍需验证 |
| Delivery Context | 现场研究进展汇报 |
| Artifact Afterlife | 可编辑 PPTX 与本地预览、来源核对记录 |
| Reading Mode | balanced |
| Content Strategy | 仅使用本地项目代码和归档，不引入未经核实的外部文献或性能声明 |
| Design Style | 用户三幅参考图的科研流程图语言：白底、彩色边框、虚线分区、关系箭头、精确图表 |
| AI Image Acquisition Path | not applicable |
| Generation Mode | continuous |
| Spec Refinement | disabled |
| Speaker Notes | enabled — 含来源与口径说明 |
| Custom Animations | disabled |
| Narration Audio | disabled |
| Created Date | 2026-12-05 |

用户授权直接完成汇报与视觉设计，按开发者要求不新增审批步骤。版式、10 页总数、中文和 16:9 为制作选择。采用原生矢量流程图与图表，避免将生成画面当作实验证据。照片拼贴不能补充本任务的实验信息；整页位图不利于修改精确数字，因此不采用。

## II. Canvas Specification
| Property | Value |
| --- | --- |
| Format | PPT 16:9 |
| Dimensions | 1280 × 720 |
| viewBox | `0 0 1280 720` |
| Margins | 48 px |
| Content Area | 48,140–1232,644 |

## III. Visual Theme
### Theme Style
- **Mode**: custom
- **Mode Behavior**: 问题、演进、实验、边界、下一步；结果与限制同页陈述
- **Visual style**: custom
- **Visual Style Behavior**: 科研图解，深色大标题，白色纸面，浅蓝/浅绿/浅橙区域，细边框与虚线定义模块；真实数据优先于装饰
- **Theme**: 视觉历史流入有界记忆，压缩后服务多轮问题
- **Tone**: 严谨清晰
### Color Scheme
| Role | HEX | Purpose |
| --- | --- | --- |
| Background | #FFFFFF | 页面背景 |
| Secondary background | #F5F8FA | 注释与对照区 |
| Primary | #2379AB | 输入与 Full 基线 |
| Accent | #D68A21 | 问题、容量与待验证项 |
| Secondary accent | #20836B | 在线方法与保留记忆 |
| Body text | #18272F | 正文 |
| Secondary text | #42545F | 说明 |
| Divider | #CED9DF | 细分隔 |

## IV. Typography System
### Font Plan
| Role | Character (Reference) | Primary | English if non-English | Fallback tail |
| --- | --- | --- | --- | --- |
| Title | sans bold | Microsoft YaHei | Microsoft YaHei | sans-serif |
| Body | sans | Microsoft YaHei | Microsoft YaHei | sans-serif |
- **Title stack**: Microsoft YaHei
- **Body stack**: Microsoft YaHei
### Font Size Hierarchy
| Purpose | Anchor Size (px) |
| --- | ---: |
| Title | 34 |
| Subtitle | 21 |
| Body | 22 |
| Label | 19 |
| Annotation | 16 |
| Footnote | 13 |
| Display | 48 |
| Small display | 30 |
| Panel heading | 26 |
| Cover | 52 |

## V. Layout Principles
- **Hierarchy direction**: 一页一个主要信息，先图形关系再解释，限定条件贴近结果
- **Composition tendency**: 大流程图、分栏对照、双图与数值注释交替
- **Cross-page continuity**: 蓝色为输入或 Full，绿色为 Streaming，橙色为容量与验证条件
- **Spacing posture**: 开放但保留必要实验条件
- **Spacing anchors**: 48,24,32,12,32

## VI. Icon Usage Specification
- **Primary bundled library**: none
| Icon Path | Suitable Scenarios |
| --- | --- |

## VII. Visualization Reference List
使用手工原生 SVG 图形，无目录模板依赖。

## VIII. Image Resource List
三幅图片仅为用户提供的视觉参考，不作为内容或实验图。汇报中的 Token 图形为原理示意，不代表真实视频。
| Filename | Dimensions | Ratio | Purpose | Type | Image pattern | Crop Policy | Acquire Via | Status | Reference | text_policy | page_role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## IX. Content Outline

#### Slide 01 - 多模态智能体研究进展
- **Audience move**: 从宽泛方向到视觉记忆压缩这一具体切口
- **Relationships**: 历史视觉输入连接固定容量记忆，再连接多次问题推理
- **Composition**: 左标题右科学示意；底部概括离线、在线、标度验证
- **Title**: 多模态智能体研究进展
- **Core message**: 长程视觉记忆压缩与高效推理的阶段汇报
- **Content**: 截至2026-12-05；Video-MME和Qwen2.5-VL-7B；已实现离线压缩到在线分块

#### Slide 02 - 从商品识别转向长程视觉记忆
- **Audience move**: 理解新方向与当前可验证任务的关系
- **Relationships**: 旧项目到新问题的顺序；智能体目标包含当前视频问答代理任务
- **Title**: 从商品识别转向长程视觉记忆
- **Core message**: 在多模态智能体方向下先验证历史视觉信息的预算约束
- **Content**: 商品/AR退出当前科研主线；长期历史增长与证据保留；当前长视频问答；GUI和具身轨迹尚未验证

#### Slide 03 - 评测管线与数据边界已建立
- **Audience move**: 分清三批实验样本的关系与计量口径
- **Relationships**: 数据到模型到预算方法到结果；32长视频为96视频的子集
- **Title**: 评测管线与数据边界已建立
- **Core message**: 全部结果有样本与阶段口径；后续反复使用的样本是开发诊断数据
- **Content**: 20视频60题，96视频288题，后者长视频子集32视频96题；BF16，RTX PRO6000约96GB；不宣称24GB已验收；按视频分组统计

#### Slide 04 - 从浅层探测与回查走向 Zero-Probe
- **Audience move**: 理解实验如何改变方法选择
- **Relationships**: Run1–6、7、8–10的顺序；三种同批结果对比
- **Title**: 从浅层探测与回查走向 Zero-Probe
- **Core message**: 初始复杂机制未超过Uniform，后续转向省去问题相关探测
- **Content**: Run7 Full176/288，Uniform155，L2+回查153；Run8 ZeroProbe159/288；均为名义20%档；L2实际保留16.7%；Run8是同批反馈后的探索；未证实因果去偏

#### Slide 05 - 当前方法：逐块编码与固定容量视觉记忆
- **Audience move**: 理解已实现系统的输入、选择、缓存与问答链条
- **Relationships**: 输入到编码到帧内/跨帧评分到有界缓冲到推理；后续问题复用保留特征
- **Title**: 当前方法：逐块编码与固定容量视觉记忆
- **Core message**: 8帧逐块处理、1900视觉Token容量与问题无关选择
- **Content**: 新颖性/变化评分、帧内重复抑制、锚点策略、GPU淘汰；保留索引mRoPE；每问题仍进行语言模型推理；特征缓存不是跨问题复用全部LLM KV；总内存非严格常数

#### Slide 06 - 同入口对照：压缩有效，精度优势尚未确立
- **Audience move**: 分辨压缩收益、选择开销和不确定的精度增益
- **Relationships**: 同128帧输入四方法比较；消融相对完整版本的差异
- **Title**: 同入口对照：压缩有效，精度优势尚未确立
- **Core message**: 25%档Streaming50/96，Post-ViT325.87ms；对Full2.66倍，对Uniform更慢
- **Content**: Uniform46/96、237.79ms；FastV50/96、309.16ms；Full49/96、867.90ms；Streaming对Uniform+4.17pp，CI[-2.08,+10.42]；去帧内去重45/96，去锚点49，去首帧中性48，未证实组件显著贡献
- **Visualization**: latency-comparison: 横向棒棒糖对比Post-ViT时间，旁注答对数
- **Native-ready**: latency-comparison=no

#### Slide 07 - 帧数增加 8 倍，在线显存曲线趋于平缓
- **Audience move**: 理解固定视觉容量的资源收益与系统内存边界
- **Relationships**: Full与Online在相同帧数网格下比较
- **Title**: 帧数增加 8 倍，在线显存曲线趋于平缓
- **Core message**: 64到512帧Online最大allocated峰值增加172.9MiB，但总KV仍增长
- **Content**: Run14最大allocated峰值Full16865.9/17780.0/19615.6/23280.5，Online16339.2/16359.6/16411.7/16512.1MiB；KV116.9到165.9；同进程残留张量限制绝对差解释
- **Visualization**: memory-scaling: 双折线显存标度，非零纵轴标注；kv-scaling: 双折线总KV标度
- **Native-ready**: memory-scaling=no; kv-scaling=no

#### Slide 08 - 请求延迟下降，收益取决于缓存口径
- **Audience move**: 分辨冷启动、后续问题与纯压缩加速
- **Relationships**: 同视频首问和后续两问分别比较Full与Online
- **Title**: 请求延迟下降，收益取决于缓存口径
- **Core message**: 512帧首问1.95倍，后续22.2倍包含缓存复用，不能全归因于压缩
- **Content**: 首问8535.8vs4373.9ms、后续8534.5vs384.3ms；Full每题重编码，Online特征复用；三问均值4.98倍；独立缓存Full对照待GPU复测
- **Visualization**: request-latency: 同一0–9秒刻度下的两组柱形
- **Native-ready**: request-latency=no

#### Slide 09 - 固定容量出现精度代价，仍需验证泛化
- **Audience move**: 看见长输入下精度下降的证据与待验证解释
- **Relationships**: Full与Online准确率标度；资源与准确率之间权衡
- **Title**: 固定容量出现精度代价，仍需验证泛化
- **Core message**: 512帧Online47/96对Full55/96，不能宣称无损
- **Content**: 64/128/256/512帧Full52/49/54/55，Online46/48/52/47；512差-8.33pp，视频簇CI[-14.58,-2.08]；原始视觉Token多数30720、6题25600；容量因果需扫描；多次开发使用不是新测试
- **Visualization**: accuracy-scaling: 准确率折线图，纵轴40%–60%标注
- **Native-ready**: accuracy-scaling=no

#### Slide 10 - 已完成系统闭环，下一步验证研究贡献
- **Audience move**: 形成对已做工作、待验证命题和导师讨论点的明确判断
- **Relationships**: 当前成果连接公平对照、独立泛化与智能体任务三个验证步骤
- **Title**: 已完成系统闭环，下一步验证研究贡献
- **Core message**: 完成管线与在线原型；优先公平对照和独立视频验证，再迁移多步任务
- **Content**: 14轮云端实验记录、逐题归档、70项审计问题及整改记录；当前代码本地100通过1CUDA跳过为记录结果非本次重跑；历史缺件和GPU复测仍待完成；不声称具身或GUI成功率已验证

## X. Speaker Notes Requirements
- **Generation**: enabled
- **Filename**: match each SVG filename under notes/
- **Content**: 补充解释、来源、实验阶段限制，不扩张页面结论
- **Total duration**: 约10–12分钟
- **Notes style**: 中文研究汇报
- **Presentation purpose**: 总结工作并讨论后续研究验证
