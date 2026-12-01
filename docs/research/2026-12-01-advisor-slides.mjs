// Editable deck source, used by the local builder after cloud upload was rejected.
// Each call receives input.pages and input.notes; no model/data experiments are run here.
import {defineLayoutSlot,fillLayoutSlot,addSlideNumber} from 'file:///C:/Users/Redmi/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.11929/skills/presentations/container_tools/native_layout_slots.mjs';
const C = { ink:'#142C45', teal:'#087E8B', pale:'#EAF5F6', gray:'#536576', line:'#D7E0E6', orange:'#B76424', white:'#FFFFFF' };
const font = 'Microsoft YaHei';
const pts = n => `${Math.round(n*1.5)/2}pt`;
let bodyLayout, bodySlots;

function createLayout(presentation) {
  const master=presentation.masters.add('Body master');
  bodyLayout=presentation.layouts.add('Research discussion');
  bodyLayout.setParentLayoutId(master.id);
  const specs=[['Title','title',56,72,1168,62,40,C.ink,true],['Subtitle','subtitle',56,139,1168,48,23,C.gray,false]];
  bodySlots=specs.map((r,index)=>defineLayoutSlot(bodyLayout,{name:r[0],type:r[1],index,position:{left:r[2],top:r[3],width:r[4],height:r[5]},style:{fontSize:pts(r[6]),typeface:font,color:r[7],bold:r[8],insets:0,verticalAlignment:'middle'}}));
  text(master,'Deck label','衣来 rely  /  技术方案与阶段实验',56,24,1110,24,16,C.gray);
  addSlideNumber(master,{position:{left:1158,top:661,width:66,height:30},style:{fontSize:pts(16),typeface:font,color:C.gray,alignment:'right',insets:0}});
}

function text(s, name, value, x, y, w, h, size=26, color=C.ink, bold=false, align='left') {
  const o=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
  o.text=value;
  o.text.style={fontSize:pts(size),typeface:font,color,bold,alignment:align,verticalAlignment:'middle',insets:0};
  return o;
}
function box(s,name,value,x,y,w,h,fill=C.pale,size=25) {
  const o=s.shapes.add({name,geometry:'roundRect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:C.line,width:1}});
  o.text=value;
  o.text.style={fontSize:pts(size),typeface:font,color:C.ink,alignment:'center',verticalAlignment:'middle',insets:12};
  return o;
}
function arrow(s,a,b,from='right',to='left') {
  s.shapes.connect(a,b,{kind:'straight',fromSide:from,toSide:to,line:{style:'solid',fill:C.teal,width:2},tail:{type:'triangle',width:'med',length:'med'}});
}
function base(s,n,title,sub,source) {
  s.size={width:1280,height:720}; s.background.fill=C.white;
  s.setLayout(bodyLayout);
  fillLayoutSlot(s,bodySlots[0],title); fillLayoutSlot(s,bodySlots[1],sub);
  text(s,'Source',source,56,661,1085,30,14,C.gray);
}
function table(s,name,values,x,y,widths,h,size=24,highlight=[]) {
  const t=s.tables.add({rows:values.length,columns:widths.length,left:x,top:y,width:widths.reduce((a,b)=>a+b,0),height:h,columnWidths:widths,values});
  t.borders.assign({fill:C.line,width:1,style:'solid'});
  for(let r=0;r<values.length;r++) for(let c=0;c<widths.length;c++) {
    const cell=t.getCell(r,c);
    cell.fill=r===0?C.ink:highlight.includes(r)?C.pale:r%2?'#F5F8FA':C.white;
    cell.text.style={fontSize:pts(size),typeface:font,color:r===0?C.white:C.ink,bold:r===0||highlight.includes(r),alignment:c===0?'left':'right',verticalAlignment:'middle'};
  }
  return t;
}

export const noteContent=[
 {cues:[
  '开场：项目的产品目标是识别、未知拒识与实时 AR 试穿；本次围绕已经实现的识别模型与评测，说明现有技术路线及需要验证的研究问题。',
  '学习与就业能力是个人目标，高水平论文需要导师指导。此处展示的是阶段性方案与证据，尚未证明方法创新、因果机制或跨域风险控制。',
  '建议汇报约 8–10 分钟，留时间讨论任务定义、基准与消融范围。'],sources:['AGENTS.md：项目长期偏好与开发规范','docs/research/2026-11-28-advisor-1page-proposal.md（用户于 2026-12-01 更新）']},
 {cues:[
  '当前评测任务是整张图的单一目标标签，不提供目标框。类别为上衣、裤子、鞋、耳环、项链、戒指、眼镜，其他类别应拒识。多人或多商品图的目标定义仍需要收紧。',
  '训练分支使用整图、前景与擦除前景后的背景；CLIP 图像和文本编码器冻结，训练轻量残差 Adapter 与 logit scale。推理使用全局特征或局部 patch 融合。',
  '研究分支包含 B/32 训练与 B/16 诊断，不能把它们当成同一组对照。服务端已有全局 ONNX 识别链路，浏览器侧 MediaPipe/Three.js 负责 AR；B/16 patch-local 尚未完整集成部署。',
  'AR 是应用连接，不将模拟 smoke 测试表述为真机实时性能或穿戴效果验证。'],sources:['research/train/model.py','research/train/losses.py','research/methods/patch_causal.py','docs/research/2026-11-28-advisor-1page-proposal.md']},
 {cues:[
  '残差 Adapter：fθ(e)=normalize(e+s·W2·Dropout(ReLU(W1e+b1))+s·b2)。默认瓶颈 128、dropout 0.1；主干冻结。',
  'GLA 分类项对前景与整图分别计算加源域类别先验的交叉熵；一致性项将前景分支停止梯度，约束整图特征；背景均匀项用 KL(U||softmax(zctx))；OOD 项用能量间隔约束。可选 anchor 项此页省略。',
  '早期 Full 训练使用 1,633 张源域图像（1,233 已知、400 未知），B/32 训练 40 epochs。此处消融是历史 v1 481 张评测、OOF、λzs=1 的口径，不是 191 张已知类集的对照。',
  '去掉 inv/cf 后 Macro-F1 为 0.6066，Full 为 0.6061，因此不能说已证明因果项有效。去 OOD 为 0.5442 仅反映该配置差异，仍需多 seed 和统一协议复验。'],sources:['research/train/model.py','research/train/losses.py','检验记录.md：历史 B/32 v1 消融记录']},
 {cues:[
  '本页为 B/16 局部推理诊断。ClearCLIP patch 特征与类别文本求相似度；每类选择 Top-8，已知类按 softmax 权重聚合，other 类采用其对应实现。α=0.45，融合分数缩放为 logits 后再校准。',
  '最佳诊断配置 βconf=βbg=0，没有启用显式背景惩罚；不能据此声称背景去偏机制已得到验证。',
  '源域先验修正：u=z−γlogπsrc。实现中先修正已知类 logits 再除温度 T，不对 other 应用同样先验。p=softmax(u/T)。',
  '已知性分数 s=w·max(p)+(1−w)·sigmoid((logsumexp(u/T)−zother/T)/TE)。若 s<τ 或 top1-top2 概率间隔<m，则拒识。s 不是经过证明的正确率概率。',
  'global 指训练 Adapter 作用于全局，global+raw patch 用原始局部，joint 指同一个已训练 Adapter 同时作用于全局和局部，并非重新联合训练；patch-local 无 Adapter，但仍使用先验和校准器。'],sources:['research/methods/patch_causal.py','research/methods/gla_calibrator.py；research/eval/eval_indep_context.py','docs/research/2026-11-28-advisor-1page-proposal.md：局部方案与拒识说明']},
 {cues:[
  '191 张上下文图均属于已知类，来自 172 个来源组。这里是已经反复分析的诊断集；未来新增方法不能继续称其为未见测试集。',
  '正确接收 C、错误接收 W、拒识 R：native=37/17/137，global=38/16/137，global+raw patch=56/27/108，joint=57/20/114，patch-local=68/42/81。各行和为 191。',
  '误拒率=R/191，混淆率=W/191。接收率=(C+W)/191，接收后错误率=W/(C+W)。native 接收后错误率 31.48%，patch-local 38.18%，joint 25.97%，工作点不同。',
  'native 使用原始 cosine/margin 拒识规则，其他配置复用源域校准参数；校准器和接收工作点未完全统一。这是现象证据，不是纯粹局部特征或 Adapter 的因果效应。',
  '172 来源组 bootstrap：patch-local−native 的 Macro-F1 差为 +0.1445，95% CI [0.0834,0.2061]；joint−patch-local 为 −0.0420，区间 [−0.0868,0.0017]，不足以声称后者显著胜出。'],sources:['检验记录.md：191 张上下文集与五配置逐图复核','docs/research/2026-11-28-advisor-1page-proposal.md：主结果表']},
 {cues:[
  '左侧来自 B/32 v2 固定服务配置：134 张未知中错误接收 7 张，经验 FAR=5.22%。95% 单侧上界 9.59% 依赖独立同分布等假设；它没有证明 FAR≤6%。不要和 B/16 的 191 张结果混为同一协议。',
  'v2 已参与分析并与历史集合有关系，不作为未来新方法的独立终测集。OOF 使用目标集标签，只能作为诊断。',
  '右侧 25 张耳环为单类开发诊断，人工近似定位，模型与校准保持冻结。整组 native 原图3/25→裁剪13/25；patch-local 2/25→15/25。清晰组15张为3→10与2→12，小目标组10张两者均0→3。',
  '裁剪同时改变尺度与背景，不能分离因果来源；没有未知类，也不能证明部署增益。小目标在约500px来源缩略图、224×224输入及当前表征下仍仅3/10，暂不投入超分辨率/检测/高分辨率骨干优化；记录为未解决适用边界。'],sources:['research/results/earring-dev-20261130/verified-v1/README.md','research/results/earring-dev-20261130/README.md','检验记录.md：B/32 v2 服务配置未知误接收']},
 {cues:[
  '以下均是拟执行计划，具体任务、基准与资源范围请导师裁定；不是已获得的方法认可或已完成实验。',
  '第一步在现有诊断集上做机制拆解：固定骨干、输入、提示词与拒识定义，分别切换局部融合、Adapter、先验修正；比较固定校准器和等预算重拟合校准器，避免把校准失配误写成表征效果。',
  '展示接收率—错误率曲线与共同接收率区间的比较；阈值选择限定在开发集。终测若在不同接收率上，报告完整曲线或预注册点，不能在测试标签上反复选最优。',
  '第二步冻结新的已知＋近域未知协议，隔离来源/重复项，划分训练、校准开发、终测，确定多商品目标标注规则；随后做组件消融、多 seed 和来源组置信区间。',
  '已完成的数据审计、分组切分修复、重训和逐图归档是可复核工作基础。希望导师帮助判断研究问题是否聚焦可靠性权衡，以及主基准与必要对照。'],sources:['查询记录.md：剩余问题总表','docs/research/2026-11-28-advisor-1page-proposal.md：下一阶段建议','2026-12-01 用户反馈：导师要求根据现有技术方案制作几页 PPT']}
];

export async function author({presentation,input}) {
  createLayout(presentation);
  for (const i of input.pages) {
    const s=i===0?presentation.slides.getItem(0):presentation.slides.add({width:1280,height:720});
    s.speakerNotes.text=input.notes[i];
    if(i===0) {
      s.size={width:1280,height:720}; s.background.fill=C.white;
      text(s,'Project','衣来 rely',72,92,1120,56,30,C.teal,true);
      text(s,'Title','跨域商品识别\n与开放集可靠性',72,196,1120,190,62,C.ink,true);
      text(s,'Subtitle','现有技术方案与阶段实验',76,421,1110,58,32,C.gray);
      text(s,'Scope','研究切入：降低已知类误拒时，如何控制类间混淆？',76,515,1110,58,27,C.ink);
      text(s,'Audience','技术方案讨论',76,608,1090,30,19,C.gray);
      const date=text(s,'Date','2026.12.01',76,650,1090,30,19,C.gray);
      date.text.style={fontSize:pts(19),typeface:font,color:C.gray,italic:true,insets:0};
    }
    if(i===1) {
      base(s,2,'围绕整图分类，建立训练—校准—拒识链路','输入不含目标框；输出 7 个已知商品类，或拒识为 other','来源：衣来 rely 训练、局部融合与服务实现');
      text(s,'Training label','训练',56,225,115,40,26,C.teal,true);
      const a=box(s,'Source views','源域图像\n整图 / 前景 / 背景',190,220,254,102);
      const b=box(s,'Frozen backbone','CLIP 编码器\n图像与文本冻结',491,220,248,102);
      const c=box(s,'Train adapter','残差 Adapter\n分类＋约束损失',788,220,278,102);
      arrow(s,a,b);arrow(s,b,c);
      text(s,'Inference label','推理',56,363,115,40,26,C.teal,true);
      const d=box(s,'Single image','单张商品图\n224 × 224',190,358,206,104);
      const e=box(s,'Features','全局 / 局部\n特征与文本匹配',434,358,240,104);
      const f=box(s,'Calibration','先验修正\n温度与已知性校准',713,358,240,104);
      const g=box(s,'Decision','已知类\n或拒识',991,358,231,104);
      arrow(s,d,e);arrow(s,e,f);arrow(s,f,g);
      text(s,'Classes','类别：上衣、裤子、鞋、耳环、项链、戒指、眼镜',190,484,1032,38,24,C.gray);
      text(s,'Boundary','应用衔接',56,557,130,40,25,C.teal,true);
      text(s,'Integration','全局 ONNX 识别已有服务链路；浏览器 AR 负责姿态与渲染。\nB/16 局部研究方案尚待端到端集成与真机验证。',190,545,1032,85,24,C.ink);
    }
    if(i===2) {
      base(s,3,'冻结 CLIP，检验轻量 Adapter 与训练约束','源域三视图训练已跑通，但“因果去偏有效”仍是待验证假设','来源：衣来 rely 训练实现与历史 v1 消融记录');
      text(s,'Loss formula','L = L分类 + λinv L一致性 + λcf L背景 + λood L未知',56,224,1168,58,29,C.ink,true);
      const rows=[['分类','前景与整图交叉熵＋源域先验'],['一致性','整图特征靠近停止梯度的前景特征'],['背景约束','背景预测接近均匀分布'],['未知约束','已知 / 未知的能量间隔损失']];
      rows.forEach((r,j)=>{text(s,`Loss ${j}`,r[0],56,313+j*65,130,42,25,C.teal,true);text(s,`Meaning ${j}`,r[1],197,313+j*65,495,42,24);});
      text(s,'Ablation heading','早期 B/32 消融 · Macro-F1',752,303,472,45,25,C.ink,true);
      table(s,'Historical ablation',[['配置','v1 · OOF'],['Full','0.6061'],['去 OOD','0.5442'],['去一致性 / 背景','0.6066'],['去源域先验','0.6015']],752,356,[325,147],250,23,[3]);
      text(s,'Takeaway','当前证据：去掉一致性与背景项后未下降，不能提前归因。',56,604,678,40,23,C.orange,true);
      text(s,'Protocol','481 张历史集合；不同于 191 张诊断集',752,610,472,30,17,C.gray);
    }
    if(i===3) {
      base(s,4,'将局部证据融入分类，再决定是否接收','B/16 patch-local：每类 Top-8 局部特征；融合系数 α = 0.45','来源：衣来 rely 局部推理、先验修正与拒识校准实现');
      const a=box(s,'Global','全局 CLIP\n整图语义',56,226,255,90);
      const b=box(s,'Local','局部 patch\n按类别选取 Top-8',56,354,255,90);
      const c=box(s,'Fusion','分数融合\nz = (1−α) zg + α zl',375,283,351,104);
      const d=box(s,'Rejector','先验与校准\n已知性＋概率间隔',800,283,424,104);
      arrow(s,a,c);arrow(s,b,c);arrow(s,c,d);
      text(s,'Prior formula','先验修正与温度： u = z − γ log πsrc，p = softmax(u / T)',56,480,1168,48,28,C.ink,true);
      text(s,'Reject formula','拒识规则：已知性分数 s < τ，或 top-1 / top-2 概率间隔 < m',56,537,1168,44,27,C.ink);
      text(s,'Important boundary','最佳诊断配置的显式背景惩罚为 0；此页说明已实现流程，不代表因果机制已获证实。',56,600,1168,42,22,C.orange);
    }
    if(i===4) {
      base(s,5,'局部融合减少误拒，同时增加已知类之间的混淆','191 张已知类上下文图；各配置当前工作点不同，结果用于现象诊断','来源：衣来 rely 五配置逐图预测复核（C + W + R = 191）');
      table(s,'Context comparison',[
        ['配置','Macro-F1 ↑','误拒率 ↓','混淆率 ↓'],
        ['native','0.2810','71.73%','8.90%'],
        ['global Adapter','0.2926','71.73%','8.38%'],
        ['global + raw patch','0.3738','56.54%','14.14%'],
        ['joint*','0.3835','59.69%','10.47%'],
        ['patch-local','0.4255','42.41%','21.99%']],56,227,[425,248,248,247],328,25,[5]);
      text(s,'Risk comparison','native → patch-local：接收率 28.27% → 57.59%；接收后错误率 31.48% → 38.18%',56,568,1168,43,23,C.orange,true);
      text(s,'Definitions','误拒率 = 拒识 / 191；混淆率 = 错误接收 / 191。 * joint：同一 Adapter 同时作用于全局和局部。',56,614,1168,32,18,C.gray);
    }
    if(i===5) {
      base(s,6,'补充可靠性检查，并保留未解决的适用边界','未知拒识与耳环裁剪属于不同协议；分别回答不同问题','来源：衣来 rely B/32 v2 诊断与耳环开发集已核验记录');
      text(s,'Unknown heading','未知类误接收 · B/32 v2',56,224,550,44,29,C.ink,true);
      text(s,'Unknown count','7 / 134',56,290,550,76,56,C.teal,true);
      text(s,'Unknown rate','经验 FAR：5.22%\n95% 单侧上界：9.59%',56,384,550,92,30,C.ink);
      text(s,'Unknown limit','尚不能证明 FAR ≤ 6%。\n上界依赖抽样假设；v2 已用于分析。',56,509,550,90,24,C.gray);
      text(s,'Crop heading','人工裁剪诊断 · 25 张耳环',669,224,555,44,29,C.ink,true);
      table(s,'Earring crop',[
        ['正确数','原图','裁剪'],['native','3 / 25','13 / 25'],['patch-local','2 / 25','15 / 25']],669,290,[255,150,150],184,24);
      text(s,'Small limit','小目标组：两方案裁剪后均仅 3 / 10。',669,493,555,50,25,C.orange,true);
      text(s,'Crop interpretation','裁剪同时改变尺度与背景；单类开发诊断\n不能证明部署收益。暂缓小目标专项优化。',669,557,555,74,23,C.gray);
    }
    if(i===6) {
      base(s,7,'下一步：统一比较口径，再验证可靠性权衡','拟执行计划，请导师裁定研究问题、正式基准与消融范围','来源：衣来 rely 提案与问题总表；此页为待执行工作');
      const stages=[
        ['01','统一比较','固定骨干、输入、提示词与拒识定义；\n在相同接收率下比较错误率。'],
        ['02','组件消融','拆分局部融合、Adapter、先验与阈值；\n同时检查固定校准与等预算重拟合。'],
        ['03','冻结新协议','新增已知＋近域未知，按来源隔离；\n开发集调参，终测冻结，多 seed 复验。']
      ];
      stages.forEach((r,j)=>{const y=225+j*115;text(s,`Step ${j}`,r[0],56,y,75,63,40,C.teal,true);text(s,`Step title ${j}`,r[1],159,y,260,63,29,C.ink,true);text(s,`Step content ${j}`,r[2],444,y,780,82,27,C.ink);});
      text(s,'Discussion','希望确认：主问题是否聚焦“误拒—混淆权衡”？选哪个公开主基准与未知类设置？',56,593,1168,54,25,C.teal,true);
    }
  }
  return {slideCount:presentation.slides.items.length};
}
