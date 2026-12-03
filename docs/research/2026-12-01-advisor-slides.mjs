// Editable deck source with CVPR-style modular architecture diagrams, real dataset visuals, and embedded analytical plots.
// Each call receives input.pages and input.notes; no model/data experiments are run here.
import fs from 'node:fs';
import {defineLayoutSlot,fillLayoutSlot,addSlideNumber} from 'file:///C:/Users/Redmi/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.11929/skills/presentations/container_tools/native_layout_slots.mjs';

const C = {
  ink: '#16243E',
  navy: '#0F1E36',
  blue: '#2563EB',
  blueBg: '#EFF6FF',
  teal: '#0D9488',
  tealBg: '#F0FDFA',
  green: '#16A34A',
  greenBg: '#F0FDF4',
  gold: '#D97706',
  goldBg: '#FFFBEB',
  coral: '#E11D48',
  coralBg: '#FFF1F2',
  violet: '#7C3AED',
  gray: '#536576',
  line: '#CBD5E1',
  white: '#FFFFFF',
  pale: '#F8FAFC',
};

const ASSET = 'D:/OneDrive/文档/ChatGPT/衣来rely/docs/research/assets/slides-20261201';
const font = 'Microsoft YaHei';
const pts = n => `${Math.round(n*1.5)/2}pt`;
let bodyLayout, bodySlots;

function createLayout(presentation) {
  const master = presentation.masters.add('Body master');
  bodyLayout = presentation.layouts.add('Research discussion');
  bodyLayout.setParentLayoutId(master.id);
  const specs = [
    ['Title', 'title', 56, 56, 1168, 54, 38, C.ink, true],
    ['Subtitle', 'subtitle', 56, 115, 1168, 38, 21, C.gray, false]
  ];
  bodySlots = specs.map((r, index) => defineLayoutSlot(bodyLayout, {
    name: r[0], type: r[1], index,
    position: {left: r[2], top: r[3], width: r[4], height: r[5]},
    style: {fontSize: pts(r[6]), typeface: font, color: r[7], bold: r[8], insets: 0, verticalAlignment: 'middle'}
  }));
  // Subtle top accent line + academic header tag on master
  master.shapes.add({
    name: 'Top accent', geometry: 'rect',
    position: {left: 0, top: 0, width: 1280, height: 6},
    fill: C.teal, line: {style: 'solid', fill: 'none', width: 0}
  });
  text(master, 'Deck label', '衣来 rely  ·  跨域商品识别与开放集可靠性  |  课题组技术方案讨论', 56, 20, 1110, 24, 15, C.gray);
  addSlideNumber(master, {
    position: {left: 1158, top: 666, width: 66, height: 28},
    style: {fontSize: pts(15), typeface: font, color: C.gray, alignment: 'right', insets: 0}
  });
}

function text(s, name, value, x, y, w, h, size=22, color=C.ink, bold=false, align='left', vAlign='middle') {
  const o = s.shapes.add({
    name, geometry: 'textbox',
    position: {left: x, top: y, width: w, height: h},
    fill: 'none', line: {style: 'solid', fill: 'none', width: 0}
  });
  o.text = value;
  o.text.style = {fontSize: pts(size), typeface: font, color, bold, alignment: align, verticalAlignment: vAlign, insets: 0};
  return o;
}

function panel(s, name, x, y, w, h, fill=C.white, border=C.blue, style='dash', width=2) {
  return s.shapes.add({
    name, geometry: 'roundRect',
    position: {left: x, top: y, width: w, height: h},
    fill, line: {style, fill: border, width}
  });
}

function pill(s, name, value, x, y, w, h, fill=C.blue, color=C.white, size=18, bold=true, align='center') {
  const o = s.shapes.add({
    name, geometry: 'roundRect',
    position: {left: x, top: y, width: w, height: h},
    fill, line: {style: 'solid', fill, width: 0}
  });
  o.text = value;
  o.text.style = {fontSize: pts(size), typeface: font, color, bold, alignment: align, verticalAlignment: 'middle', insets: 6};
  return o;
}

function box(s, name, value, x, y, w, h, fill=C.white, border=C.blue, size=21, color=C.ink, bold=false, lineWidth=1.5) {
  const o = s.shapes.add({
    name, geometry: 'roundRect',
    position: {left: x, top: y, width: w, height: h},
    fill, line: {style: 'solid', fill: border, width: lineWidth}
  });
  o.text = value;
  o.text.style = {fontSize: pts(size), typeface: font, color, bold, alignment: 'center', verticalAlignment: 'middle', insets: 10};
  return o;
}

function arrow(s, a, b, from='right', to='left', color=C.teal) {
  s.shapes.connect(a, b, {
    kind: 'straight', fromSide: from, toSide: to,
    line: {style: 'solid', fill: color, width: 2.2},
    tail: {type: 'triangle', width: 'med', length: 'med'}
  });
}

function img(s, filePath, x, y, w, h) {
  const mimeType = filePath.toLowerCase().endsWith('.jpg') || filePath.toLowerCase().endsWith('.jpeg') ? 'image/jpeg' : 'image/png';
  return s.images.add({data: fs.readFileSync(filePath), mimeType, position: {left: x, top: y, width: w, height: h}});
}

function base(s, title, sub, source) {
  s.size = {width: 1280, height: 720};
  s.background.fill = C.white;
  s.setLayout(bodyLayout);
  fillLayoutSlot(s, bodySlots[0], title);
  fillLayoutSlot(s, bodySlots[1], sub);
  text(s, 'Source', source, 56, 666, 1085, 28, 14, C.gray);
}

function table(s, name, values, x, y, widths, h, size=20, highlight=[], headerColor=C.ink) {
  const t = s.tables.add({
    rows: values.length, columns: widths.length,
    left: x, top: y, width: widths.reduce((a, b) => a + b, 0), height: h,
    columnWidths: widths, values
  });
  t.borders.assign({fill: '#CBD5E1', width: 1, style: 'solid'});
  for (let r = 0; r < values.length; r++) {
    for (let c = 0; c < widths.length; c++) {
      const cell = t.getCell(r, c);
      cell.fill = r === 0 ? headerColor : highlight.includes(r) ? '#E6FFFA' : r % 2 ? '#F8FAFC' : C.white;
      cell.text.style = {
        fontSize: pts(size), typeface: font,
        color: r === 0 ? C.white : C.ink,
        bold: r === 0 || highlight.includes(r),
        alignment: c === 0 ? 'left' : 'right',
        verticalAlignment: 'middle'
      };
    }
  }
  return t;
}

export const noteContent = [
 {cues:[
  '开场：项目的产品目标是识别、未知拒识与实时 AR 试穿；本次围绕已经实现的识别模型与评测，说明现有技术路线及需要验证的研究问题。',
  '学习与就业能力是个人目标，高水平论文需要导师指导。此处展示的是阶段性方案与证据，尚未证明方法创新、因果机制或跨域风险控制。',
  '右侧总览图展示了四个关键现场：源域白底单品、真实穿戴多目标共现、未列名近域未知类误收、以及小目标耳环边界。建议汇报约 8–10 分钟。'],sources:['AGENTS.md：项目长期偏好与开发规范','docs/research/2026-11-28-advisor-1page-proposal.md（用户于 2026-12-01 更新）']},
 {cues:[
  '当前评测任务是整张图的单一目标标签，不提供目标框。类别为上衣、裤子、鞋、耳环、项链、戒指、眼镜，其他类别应拒识。真实穿戴图常含多件共现商品，多人或多商品图的目标定义仍需与导师确认。',
  '训练分支使用 1,633 张源域白底图像的整图、前景与擦除前景后的背景（左侧三视图条带示意）；CLIP 图像和文本编码器冻结，训练轻量残差 Adapter 与 logit scale。推理使用全局特征或局部 patch 融合。',
  '研究分支包含早期 B/32 全链路探索与近期 B/16 局部诊断，不能把它们当成同一组对照；191 张穿戴集已通过 SHA-256、来源与 dHash 三层防泄漏核验零重叠。服务端已有全局 B/32 ONNX 识别链路，浏览器侧 MediaPipe/Three.js 负责 AR；B/16 patch-local 尚未完整集成部署。',
  'AR 是应用连接，不将模拟 smoke 测试表述为真机实时性能或穿戴效果验证。'],sources:['research/train/model.py','research/train/losses.py','research/methods/patch_causal.py','docs/research/2026-11-28-advisor-1page-proposal.md']},
 {cues:[
  '残差 Adapter：fθ(e)=normalize(e+s·W2·Dropout(ReLU(W1e+b1))+s·b2)。默认瓶颈 128、dropout 0.1；主干冻结。',
  'GLA（CVPR 2024）分类项对前景与整图分别计算加源域类别先验（+γ log πsrc）的交叉熵；注意训练端加先验与推理端减先验不能盲目叠加，v2 推理已显式置 --gamma-src-infer 0.0。一致性项将前景分支停止梯度，约束整图特征；背景均匀项用 KL(U||softmax(zctx))；OOD 项用能量间隔约束。可选 anchor 项此页省略。',
  '早期 Full 训练使用 1,633 张源域图像（1,233 已知、400 未知），B/32 训练 40 epochs。此处消融是历史 v1 481 张评测、OOF、λzs=1 的口径，不是 191 张已知类集的对照。',
  '去掉 inv/cf 后 Macro-F1 为 0.6066，Full 为 0.6061，因此不能说已证明因果项有效。去 OOD 为 0.5442 仅反映该配置差异，仍需多 seed 和统一协议复验。'],sources:['research/train/model.py','research/train/losses.py','检验记录.md：历史 B/32 v1 消融记录']},
 {cues:[
  '本页为 B/16 局部推理诊断，局部特征基于 ClearCLIP（ECCV 2024）末层 Value 投影路径，先验校准基于 GLA（CVPR 2024）。左侧网格图直观示意了 7×7 局部特征在真实多商品穿戴图上的匹配：眼镜和耳环的局部特征能被 Top-8 召回，但无目标掩码时也会拾取共现上衣等局部信号。',
  'patch 特征与类别文本求余弦相似度，每类选择 Top-8，已知类按 softmax 权重聚合，other 类采用其对应实现；α=0.45 在相似度层面融合后再乘 logit_scale 缩放为 logits。',
  '最佳诊断配置 βconf=βbg=0，没有启用显式背景惩罚；不能据此声称背景去偏机制已得到验证。',
  '源域先验修正：u=z−γlogπsrc。实现中仅修正 7 个已知类 logits 再除温度 T，不对 other 应用同样先验。p=softmax(u/T)。',
  '已知性分数 s=w·max(p)+(1−w)·sigmoid((logsumexp(u/T)−zother/T)/TE)。若 s<τ 或 top1-top2 概率间隔<m，则拒识。s 不是经过证明的正确率概率。',
  'global 指训练 Adapter 作用于全局，global+raw patch 用原始局部，joint 指同一个已训练 Adapter 同时作用于全局和局部，并非重新联合训练；patch-local 无 Adapter，但仍使用先验和校准器。'],sources:['research/methods/patch_causal.py','research/methods/gla_calibrator.py；research/eval/eval_indep_context.py','docs/research/2026-11-28-advisor-1page-proposal.md：局部方案与拒识说明']},
 {cues:[
  '191 张上下文图均属于已知类，来自 172 个来源组。这里是已经反复分析的诊断集；未来新增方法不能继续称其为未见测试集。',
  '正确接收 C、错误接收 W、拒识 R：native=37/17/137，global=38/16/137，global+raw patch=56/27/108，joint=57/20/114，patch-local=68/42/81。各行和为 191。',
  '误拒率=R/191，混淆率=W/191。接收率=(C+W)/191，接收后错误率=W/(C+W)。native 31.48%、global 29.63%、global+raw patch 32.53%、joint 25.97%（全场最低，Known ECE 0.1316 亦优于 patch-local 的 0.1614）、patch-local 38.18%，工作点不同。真实穿戴图常含多件共现商品，单标签整图协议下识别出图中另一件真实商品也会被计为混淆。',
  '右侧散点图清晰呈现了两种不同的轨迹：patch-local 接收率大幅提升但错误率也上升；而 joint 在提升接收率的同时将选择性错误率压到最低。由于工作点尚未对齐，必须进行等接收率比较。',
  '172 来源组 bootstrap：patch-local−native 的 Macro-F1 差为 +0.1445，95% CI [0.0834,0.2061]；joint−patch-local 为 −0.0420，区间 [−0.0868,0.0017]，不足以声称后者显著胜出。'],sources:['检验记录.md：191 张上下文集与五配置逐图复核','docs/research/2026-11-28-advisor-1page-proposal.md：主结果表']},
 {cues:[
  '左侧来自 B/32 v2 固定服务配置：134 张未知中错误接收 7 张，经验 FAR=5.22%。95% 单侧上界 9.59% 依赖独立同分布等假设；它没有证明 FAR≤6%。跨类别族评测显示，未列名的近域未知类（手套/袜子 8/56）误收率明显高于已列名类（帽/包 2/64）。同时小样本校准存在数学方差瓶颈：v1 留出校准集 n_unk=80 时，UCB(k, 80, δ=0.05)≤0.06 最多只允许 k≤1 个误收，导致阈值极易被单个极端 OOD 样本拉偏。',
  'v2 已参与分析并与历史集合有关系，不作为未来新方法的独立终测集。OOF 使用目标集标签，只能作为诊断。',
  '右侧 25 张耳环为单类开发诊断，人工近似定位，模型与校准保持冻结。整组 native 原图3/25→裁剪13/25；patch-local 2/25→15/25。清晰组15张为3→10与2→12，小目标组10张两者均0→3。',
  '裁剪同时改变尺度与背景，不能分离因果来源；没有未知类，也不能证明部署收益。小目标在约500px来源缩略图、224×224输入及当前表征下仍仅3/10，暂不投入超分辨率/检测/高分辨率骨干优化；记录为未解决适用边界。'],sources:['research/results/earring-dev-20261130/verified-v1/README.md','research/results/earring-dev-20261130/README.md','检验记录.md：B/32 v2 服务配置未知误接收']},
 {cues:[
  '以下均是拟执行计划，具体任务、基准与资源范围请导师裁定；不是已获得的方法认可或已完成实验。',
  '第一步在现有诊断集上做机制拆解：固定骨干、输入、提示词与拒识定义，分别切换局部融合、Adapter、先验修正；比较固定校准器和等预算重拟合校准器，避免把校准失配误写成表征效果。',
  '展示接收率—错误率曲线与共同接收率区间的比较；阈值选择限定在开发集。终测若在不同接收率上，报告完整曲线或预注册点，不能在测试标签上反复选最优。',
  '第二步冻结新的已知＋近域未知协议，隔离来源/重复项，划分训练、校准开发、终测，确定多商品目标标注规则；随后做组件消融、多 seed 和来源组置信区间。',
  '已完成的数据审计、分组切分修复、重训和逐图归档是可复核工作基础。希望导师帮助判断研究问题是否聚焦可靠性权衡，以及主基准与必要对照。'],sources:['查询记录.md：剩余问题总表','docs/research/2026-11-28-advisor-1page-proposal.md：下一阶段建议','2026-12-01 用户反馈：导师要求根据现有技术方案制作几页 PPT']}
];

export async function author({presentation, input}) {
  createLayout(presentation);
  for (const i of input.pages) {
    const s = i === 0 ? presentation.slides.getItem(0) : presentation.slides.add({width: 1280, height: 720});
    s.speakerNotes.text = input.notes[i];

    // SLIDE 1: CVPR Teaser Split Cover
    if (i === 0) {
      s.size = {width: 1280, height: 720};
      s.background.fill = C.white;
      s.shapes.add({
        name: 'Cover top bar', geometry: 'rect',
        position: {left: 0, top: 0, width: 1280, height: 8},
        fill: C.teal, line: {style: 'solid', fill: 'none', width: 0}
      });
      pill(s, 'Cover tag', 'TONGJI AI  ·  课题组技术方案汇报', 56, 84, 340, 36, C.ink, C.white, 17);
      text(s, 'Title', '跨域商品识别\n与开放集可靠性', 56, 150, 560, 165, 52, C.ink, true);
      text(s, 'Subtitle', '「衣来 rely」现有技术方案与阶段实验', 56, 330, 560, 44, 24, C.blue, true);

      panel(s, 'Question panel', 56, 402, 550, 120, C.tealBg, C.teal, 'dash', 2);
      pill(s, 'Question tag', '核心研究切入', 74, 416, 152, 28, C.teal, C.white, 16);
      text(s, 'Scope', '降低已知类误拒时，如何控制类间混淆？', 74, 456, 514, 52, 22, C.ink, true);

      text(s, 'Date', '技术方案讨论  ·  2026.12.01', 56, 584, 540, 32, 18, C.gray);

      // Right visual teaser panel
      img(s, `${ASSET}/fig_cover_teaser.png`, 642, 56, 584, 589);
    }

    // SLIDE 2: Color-coded Modular Architecture (Training + Inference + Boundary)
    if (i === 1) {
      base(s, '围绕整图分类，建立训练—校准—拒识链路',
        '输入不含目标框；输出 7 个已知商品类或拒识；涵盖 B/32 服务与 B/16 局部诊断',
        '来源：衣来 rely 训练、局部融合与服务实现');

      // Module 1: Training (Gold dashed frame)
      panel(s, 'Train module', 56, 194, 1168, 166, C.goldBg, C.gold, 'dash', 2);
      pill(s, 'Train badge', '1  训练通路（源域白底 1,633 张）', 74, 179, 316, 30, C.gold, C.white, 16);
      img(s, `${ASSET}/fig_three_views.png`, 74, 218, 300, 126);
      const b1 = box(s, 'Frozen CLIP', 'CLIP 双编码器\n[冻结] 图像与文本', 404, 232, 232, 98, C.blueBg, C.blue, 20, C.ink, true);
      const b2 = box(s, 'Train adapter', '轻量残差 Adapter\n[可训] 瓶颈 128', 668, 232, 236, 98, C.greenBg, C.green, 20, C.ink, true);
      const b3 = box(s, 'Loss block', 'GLA + 三重约束损失\n一致性 / 背景 / OOD', 936, 232, 268, 98, C.white, C.gold, 19, C.ink, false);
      arrow(s, b1, b2, 'right', 'left', C.gold);
      arrow(s, b2, b3, 'right', 'left', C.gold);

      // Module 2: Inference & Calibration (Blue dashed frame)
      panel(s, 'Infer module', 56, 382, 1168, 166, C.blueBg, C.blue, 'dash', 2);
      pill(s, 'Infer badge', '2  推理与拒识校准通路', 74, 367, 230, 30, C.blue, C.white, 16);
      img(s, `${ASSET}/crops/ctx_multi_wear.png`, 80, 408, 100, 100);
      text(s, 'Infer input lbl', '单图 224×224', 66, 512, 128, 24, 15, C.ink, true, 'center');
      const d1 = box(s, 'Features', '全局 CLS / ClearCLIP\n局部 Top-8 特征匹配', 216, 418, 272, 98, C.white, C.blue, 20, C.ink, false);
      const d2 = pill(s, 'Calibration', 'GLA 先验修正\n温度缩放 & 已知性校准', 524, 418, 282, 98, C.teal, C.white, 20, true, 'center');
      arrow(s, d1, d2, 'right', 'left', C.blue);
      const d3a = box(s, 'Known out', '✓ 已知7类：上衣/裤子/鞋/耳环/项链/戒指/眼镜', 838, 412, 366, 50, C.greenBg, C.green, 15, C.ink, true);
      const d3b = box(s, 'Reject out', '✕ 低于阈值或间隔不足 → 拒识 (other)', 838, 472, 366, 50, C.coralBg, C.coral, 15, C.coral, true);
      arrow(s, d2, d3a, 'right', 'left', C.green);
      arrow(s, d2, d3b, 'right', 'left', C.coral);

      // Bottom Boundary Bar (Green solid/soft)
      panel(s, 'Boundary bar', 56, 568, 1168, 76, C.greenBg, C.green, 'solid', 1.5);
      pill(s, 'Boundary tag', '应用与数据边界', 74, 587, 166, 38, C.green, C.white, 17);
      text(s, 'Integration', 'B/32 全局 ONNX 已接入服务 + 浏览器 MediaPipe/Three.js AR；B/16 局部研究待端到端集成。\n191 张穿戴测试集经 SHA-256 / 归一化来源 / dHash 三层防泄漏校验，与训练清单零重叠。', 256, 574, 950, 64, 18, C.ink);
    }

    // SLIDE 3: Training Objectives (Color Badges) + B/32 v1 Ablation (Native Table + Delta Plot)
    if (i === 2) {
      base(s, '冻结 CLIP，检验轻量 Adapter 与训练约束',
        '源域三视图训练已跑通，但“因果去偏有效”仍是待验证假设',
        '来源：衣来 rely 训练实现与历史 v1 消融记录');

      // Left Panel: Composite Loss Breakdown
      panel(s, 'Loss module', 56, 198, 622, 444, C.blueBg, C.blue, 'dash', 2);
      pill(s, 'Loss badge', '1  复合训练目标（冻结 CLIP 主干）', 74, 183, 316, 30, C.blue, C.white, 16);
      box(s, 'Loss formula', 'L = L分类 + λinv L一致性 + λcf L背景 + λood L未知', 74, 228, 586, 54, C.white, C.blue, 20, C.ink, true);

      const lossRows = [
        ['L分类',   C.blue,  '前景与整图交叉熵 ＋ GLA 源域先验 (+γ log πsrc)'],
        ['L一致性', C.teal,  '整图特征靠近停止梯度的前景特征 (sg 蒸馏)'],
        ['L背景',   C.gold,  '擦除前景后的背景预测 KL 趋近均匀分布'],
        ['L未知',   C.coral, '已知类与未知类的自由能量间隔约束']
      ];
      lossRows.forEach((r, j) => {
        const ry = 298 + j * 64;
        pill(s, `Ltag ${j}`, r[0], 74, ry, 114, 46, r[1], C.white, 19);
        box(s, `Ldesc ${j}`, r[2], 198, ry, 462, 46, C.white, r[1], 18, C.ink, false, 1.2);
      });

      panel(s, 'Takeaway box', 74, 566, 586, 58, C.goldBg, C.gold, 'dash', 1.6);
      text(s, 'Takeaway', '⚠ 当前证据：去掉一致性与背景项后 Macro-F1 未下降，不能提前归因。', 90, 574, 554, 42, 18, C.gold, true);

      // Right Panel: Historical B/32 Ablation (Native Table + Embedded Delta Chart)
      panel(s, 'Abl module', 700, 198, 524, 444, C.greenBg, C.green, 'dash', 2);
      pill(s, 'Abl badge', '2  早期 B/32 消融 · 481 张 v1 OOF', 718, 183, 336, 30, C.green, C.white, 16);

      table(s, 'Historical ablation', [
        ['配置（v1 · 481 张）', 'Macro-F1 ↑'],
        ['Full（完整目标）', '0.6061'],
        ['去 OOD 能量项', '0.5442'],
        ['去一致性 / 背景项', '0.6066'],
        ['去源域先验', '0.6015']
      ], 718, 226, [336, 152], 190, 19, [3], C.ink);

      img(s, `${ASSET}/fig_ablation_v1.png`, 718, 428, 488, 189);
    }

    // SLIDE 4: B/16 Local Fusion + Calibration (Visual Grid + Teal Pipeline)
    if (i === 3) {
      base(s, '将局部证据融入分类，再决定是否接收',
        '基于 ClearCLIP 末层局部特征（每类 Top-8，α = 0.45）与 GLA 校准',
        '来源：衣来 rely 局部推理、先验修正与拒识校准实现');

      // Left Visual Mechanism Schematic
      img(s, `${ASSET}/fig_patch_mechanism.png`, 56, 192, 474, 407);

      // Right Processing Pipeline (Teal dashed frame)
      panel(s, 'Pipe module', 548, 192, 676, 407, C.tealBg, C.teal, 'dash', 2);
      pill(s, 'Pipe badge', '2  分数融合 → GLA 校准 → 双重拒识', 566, 177, 344, 30, C.teal, C.white, 16);

      // Step 1
      panel(s, 'Step1 card', 568, 224, 636, 98, C.white, C.blue, 'solid', 1.5);
      pill(s, 'Step1 pill', '相似度融合', 584, 248, 138, 50, C.blue, C.white, 17);
      text(s, 'Step1 txt', 'z = (1 − α) zg + α zl  (α = 0.45，全局 + 每类 Top-8 局部)\n在余弦相似度层面加权融合后，乘 logit_scale 缩放为 logits', 736, 234, 456, 78, 16, C.ink);

      // Step 2
      panel(s, 'Step2 card', 568, 342, 636, 102, C.white, C.teal, 'solid', 1.5);
      pill(s, 'Step2 pill', 'GLA 校准', 584, 368, 138, 50, C.teal, C.white, 17);
      text(s, 'Step2 txt', 'u = z − γ log πsrc  (仅修正 7 个已知类，不对 other 施加)\np = softmax(u / T)，加权融合已知性分数 s', 736, 352, 456, 82, 16, C.ink);

      // Step 3
      panel(s, 'Step3 card', 568, 464, 636, 112, C.coralBg, C.coral, 'solid', 1.5);
      pill(s, 'Step3 pill', '双重拒识', 584, 495, 138, 50, C.coral, C.white, 17);
      text(s, 'Step3 txt', '若 已知性分数 s < τ  或  (top-1 − top-2 概率间隔) < m\n⇒  判定为不确定样本并拒识为 other', 736, 476, 456, 86, 16.5, C.ink, true);

      // Bottom Warning Pill
      panel(s, 'Warn bar', 56, 610, 1168, 42, C.goldBg, C.gold, 'dash', 1.6);
      text(s, 'Important boundary', '⚠ 机制边界：当前最佳诊断配置的显式背景惩罚 βconf = βbg = 0；此页说明已实现推理流程，不代表因果去偏已获证实。', 74, 614, 1132, 34, 17, C.gold, true);
    }

    // SLIDE 5: 191 Context Diagnosis (Side-by-side Paper Table + Risk-Coverage Frontier Plot)
    if (i === 4) {
      base(s, '局部融合减少误拒，同时增加已知类之间的混淆',
        '191 张已知类穿戴图（172 来源组，零重叠）；工作点不同，用于现象诊断',
        '来源：衣来 rely 五配置逐图预测复核（C + W + R = 191）');

      // Left Native Table
      table(s, 'Context comparison', [
        ['配置', 'F1 ↑', '误拒 ↓', '混淆 ↓', '接收错率 ↓'],
        ['native', '0.2810', '71.73%', '8.90%', '31.48%'],
        ['global Adapter', '0.2926', '71.73%', '8.38%', '29.63%'],
        ['global + raw patch', '0.3738', '56.54%', '14.14%', '32.53%'],
        ['joint*', '0.3835', '59.69%', '10.47%', '25.97%'],
        ['patch-local', '0.4255', '42.41%', '21.99%', '38.18%']
      ], 56, 198, [202, 92, 102, 102, 122], 276, 18, [4, 5], C.ink);

      // Two Insight Cards below table (y=490..642, safely below table bottom 474)
      panel(s, 'Joint card', 56, 492, 302, 148, C.tealBg, C.teal, 'dash', 1.8);
      pill(s, 'Joint tag', 'joint* 风险最低', 72, 504, 162, 28, C.teal, C.white, 15);
      text(s, 'Joint desc', '接收率 40.31%，接收后错误率 25.97%（全场最低），ECE 0.1316。\n* 为同 Adapter 复用，非重新联训。', 72, 544, 272, 88, 15, C.ink, false, 'left', 'top');

      panel(s, 'Cooccur card', 374, 492, 302, 148, C.goldBg, C.gold, 'dash', 1.8);
      pill(s, 'Cooccur tag', '共现混淆与显著性', 390, 504, 180, 28, C.gold, C.white, 15);
      text(s, 'Cooccur desc', '多商品共现下预测另一件真实商品亦计为混淆；95% CI：patch-local−native [+0.083,+0.206]，joint−patch-local 跨零。', 390, 544, 272, 88, 15, C.ink, false, 'left', 'top');

      // Right Frontier Scatter Plot inside Teal dashed module
      panel(s, 'RC module', 694, 198, 530, 442, C.white, C.teal, 'dash', 2);
      pill(s, 'RC badge', '工作点对比：接收率 vs. 选择性风险', 712, 183, 344, 30, C.teal, C.white, 16);
      img(s, `${ASSET}/fig_risk_coverage.png`, 706, 222, 506, 401);
    }

    // SLIDE 6: Open-Set FAR & Earring Crop Boundary (Dual Color-Coded Modules)
    if (i === 5) {
      base(s, '补充可靠性检查，并保留未解决的适用边界',
        '未知拒识与耳环裁剪属于不同协议；分别回答不同问题',
        '来源：衣来 rely B/32 v2 诊断与耳环开发集已核验记录');

      // Left Module: B/32 v2 OOD FAR (Coral dashed)
      panel(s, 'OOD module', 56, 198, 574, 444, C.coralBg, C.coral, 'dash', 2);
      pill(s, 'OOD badge', '1  未知类误接收 · B/32 v2 (n=134)', 74, 183, 330, 30, C.coral, C.white, 16);

      box(s, 'Stat1', '7 / 134\n经验 FAR 5.22%', 74, 226, 166, 72, C.white, C.coral, 18, C.coral, true);
      box(s, 'Stat2', '95% 上界 9.59%\n未达 ≤6% 认证', 252, 226, 180, 72, C.white, C.ink, 17, C.ink, true);
      box(s, 'Stat3', 'n_unk = 80 时\n≤6% 仅容 k ≤ 1', 444, 226, 168, 72, C.white, C.gold, 17, C.gold, true);

      img(s, `${ASSET}/fig_ood_far.png`, 74, 308, 538, 238);

      panel(s, 'OOD note', 74, 556, 538, 70, C.white, C.coral, 'solid', 1.4);
      text(s, 'OOD note txt', '未列名近域未知（手套/袜子 8/56）误收远高于已列名类（帽/包 2/64）；小样本校准阈值极易被单个极端 OOD 拉偏（v2 已参与分析）。', 88, 562, 510, 58, 15.5, C.ink);

      // Right Module: Earring Manual Crop (Gold dashed)
      panel(s, 'Crop module', 652, 198, 572, 444, C.goldBg, C.gold, 'dash', 2);
      pill(s, 'Crop badge', '2  人工裁剪诊断 · 25 张耳环', 670, 183, 290, 30, C.gold, C.white, 16);

      table(s, 'Earring crop', [
        ['正确数', '原图', '裁剪'],
        ['native', '3 / 25', '13 / 25'],
        ['patch-local', '2 / 25', '15 / 25']
      ], 670, 226, [154, 96, 96], 136, 18, [], C.ink);

      // Two real example photos beside the small table
      img(s, `${ASSET}/crops/ear_clear.png`, 1030, 226, 86, 86);
      img(s, `${ASSET}/crops/ear_small_roi.png`, 1124, 226, 86, 86);
      text(s, 'Ex clear lbl', '清晰 80%', 1026, 316, 94, 22, 14, C.teal, true, 'center');
      text(s, 'Ex small lbl', '小目标 30%', 1120, 316, 94, 22, 14, C.coral, true, 'center');

      img(s, `${ASSET}/fig_earring_crop.png`, 670, 372, 536, 186);

      panel(s, 'Crop note', 670, 566, 536, 62, C.white, C.gold, 'solid', 1.4);
      text(s, 'Crop note txt', '小目标组裁剪后仍仅 3/10；裁剪混杂尺度与背景，单类诊断不代表部署收益，本阶段暂缓专项优化。', 684, 571, 508, 52, 15, C.ink);
    }

    // SLIDE 7: 3-Stage Roadmap + 3 Color-Badged Advisor Decisions
    if (i === 6) {
      base(s, '下一步：统一比较口径，再验证可靠性权衡',
        '拟执行计划，请导师裁定研究问题、正式基准与消融范围',
        '来源：衣来 rely 提案与问题总表；此页为待执行工作');

      const phases = [
        {
          x: 56, bg: C.blueBg, col: C.blue, badge: '01  统一比较口径',
          lines: '▸ 固定骨干、输入、提示词与拒识定义\n▸ 在相同已知接收率区间比较错误率\n▸ 对标 Tip-Adapter-F / MCM / SCOD',
          out: '产出：对齐口径下的 Risk–Coverage 曲线'
        },
        {
          x: 460, bg: C.tealBg, col: C.teal, badge: '02  最小组件消融',
          lines: '▸ 拆解局部融合、Adapter、先验与阈值\n▸ 区分固定校准迁移 vs 等预算重拟合\n▸ 逐图归因共现混淆与误拒来源',
          out: '产出：各组件净贡献与混淆归因表'
        },
        {
          x: 864, bg: C.greenBg, col: C.green, badge: '03  冻结新测试协议',
          lines: '▸ 新增已知＋近域未知并按来源隔离\n▸ 扩充独立风险认证集降低阈值方差\n▸ 开发集调参，终测冻结，多 seed 复验',
          out: '产出：独立终测与多种子统计置信区间'
        }
      ];

      const pCards = phases.map((p, idx) => {
        const card = panel(s, `Phase ${idx}`, p.x, 204, 360, 240, p.bg, p.col, 'dash', 2);
        pill(s, `Phase badge ${idx}`, p.badge, p.x + 18, 189, 224, 32, p.col, C.white, 17);
        text(s, `Phase body ${idx}`, p.lines, p.x + 20, 238, 324, 134, 16.5, C.ink, false, 'left', 'top');
        box(s, `Phase out ${idx}`, p.out, p.x + 18, 386, 324, 40, C.white, p.col, 14.5, p.col, true, 1.2);
        return card;
      });
      arrow(s, pCards[0], pCards[1], 'right', 'left', C.teal);
      arrow(s, pCards[1], pCards[2], 'right', 'left', C.teal);

      // Bottom Decision Module
      panel(s, 'Decision module', 56, 480, 1168, 166, C.white, C.ink, 'dash', 2);
      pill(s, 'Decision badge', '请导师裁定的 3 个关键问题', 74, 464, 290, 32, C.ink, C.white, 17);

      const decisions = [
        {x: 74,  bg: C.blueBg, col: C.blue, tag: '① 任务定义',  q: '正式任务定为“整图主商品开放集分类”还是“指定目标区域分类”？'},
        {x: 462, bg: C.tealBg, col: C.teal, tag: '② 方法切入',  q: '优先重构局部多目标/背景因果干预，还是主攻选择性风险与低方差校准？'},
        {x: 850, bg: C.goldBg, col: C.gold, tag: '③ 主基准选型', q: '论文主实验建议选哪套公开基准\n（Fashionpedia / DeepFashion 等）？'}
      ];
      decisions.forEach((d, idx) => {
        panel(s, `Dec ${idx}`, d.x, 512, 354, 118, d.bg, d.col, 'solid', 1.4);
        pill(s, `Dec tag ${idx}`, d.tag, d.x + 14, 522, 152, 26, d.col, C.white, 15);
        text(s, `Dec txt ${idx}`, d.q, d.x + 14, 554, 326, 68, 17, C.ink, true);
      });
    }
  }
  return {slideCount: presentation.slides.items.length};
}
