# 耳环开发补充集与冻结裁剪诊断

## 当前状态与范围决定（2026-11-30）

四格云端推理已完成：全部 25 张 native 原图→裁剪正确数 3→13，patch-local 2→15；clear 15 张分别 3→10、2→12，small 10 张均 0→3。排除 015 后正确数不变。100 条保存分数与决策复算、50 张实际输入哈希及 7 份源码核验已通过；用户回传当前云端环境重建 25/25 MATCH。详见 [结果与核验报告](../../research/results/earring-dev-20261130/verified-v1/README.md)。

用户决定暂缓小目标耳环专项：不继续补采、分辨率或阈值专项。保留全 25 张冻结数据、clear/small 分组及失败结果；这是范围取舍，未解决该瓶颈，未证明机器必然无法识别，也不删除历史难例或耳环类别。未来若调整目标可评估范围，须另设预先定义的新协议，不能按已有预测筛图改写历史主指标。

近期建议转向全类误拒—混淆分解，随后由导师确认组件消融与新已知+未知测试协议；不再将本耳环尺度/裁剪实验列为下一步必做。跨环境 23 张像素差异根因尚未隔离，worktree 提交号记录、完整权重/环境验证仍有边界；使用归档固定输入可继续开发诊断。下方采集、标注、prepare 和推理命令为已完成阶段的实施协议，按需复查，无需重复执行。

初始协议（2026-11-30）：用户同意先补开发样本、审核目标可见性，再进行原图—裁剪对照。首批采集目标 30 张是本轮工作规模，不是统计功效保证或最终合格数量。下方保留实施协议，结果以上方链接为准。

## 1. 用途与数据边界

- 服务于优先项 03（耳环瓶颈）及 04（误拒—混淆权衡）：学习逐图诊断与校准，判断下一步算法是否值得训练，为导师讨论提供可检验问题。
- 保留 `rely-diag-v2.csv` 的 341 张及其中 8 张 context 耳环；保留 191 张历史独立集及其 25 张耳环。新增数据先作为单独的开发补充集，不覆盖 v2，不宣称是新的独立测试集。
- 不按模型对错筛图。先审核、记录理由、冻结名单及框，再推理；原图可确认但小的目标保留。无法确认目标的图记作 `ungradable`，与已确认困难样本分开；明确不是穿戴耳环、非照片等记 `exclude`，保留记录，不删除证据。
- 裁剪用人工目标框，属于 oracle 定位诊断。它同时改变尺度和背景，改善只能支持“输入/定位敏感”的假设，不能单独证明分辨率是唯一原因，更不能声称已解决部署或因果去偏。

## 2. 候选、审核与冻结

入口：`research/data/earring_dev.py`。复用现有 Commons 许可、图片尺寸、背景和 dHash 筛选；六组检索结果交错取样，每作者归一化字符串最多 2 张。作者别名、同一人物/拍摄事件仍需审核，这些约束不代表独立同分布采样。

```powershell
.venv/Scripts/python.exe research/data/earring_dev.py collect --out research/data/raw/earring-dev-20261130 --reference-root .pytest_cache/indep-images --target 30
```

训练清单使用已归档的 `rely-training-manifests-20261129.tar.gz`（哈希和放置方式见 `research/data/manifests/CONTEXT_PROVENANCE.md`）。采集前核对所有参考清单 SHA 和归一化来源，dHash 仅覆盖本地可用且 SHA 匹配的图片；`collection.json` 逐清单记录覆盖数，缺图不记作通过。

产物：

- `candidates.csv`：候选身份、查询、实际下载地址、许可证、原站尺寸/下载图尺寸及哈希，采集后不修改。
- `review.csv`：只填审核字段。`decision` 为 `keep / exclude / ungradable`；保留图 `visibility` 为 `clear / small / occluded`；必须填写 `reviewer` 和 `reason`。`small` 是人工描述，后续尺度分析以连续尺寸为主，不凭这个字段宣称统一尺度阈值。
- 助手初审及用户七张定位截图均保留为历史证据。用户确认 15 张 clear、10 张 small、5 张无目标；助手随后完成 25 张的首版目标框，见 `research/results/earring-dev-20261130/annotations-v1/`。最新 `review.csv` 已填坐标并注明 `bbox_annotator / bbox_quality / bbox_note`，不是用户直接提供的精确框。015 标为边界不确定，预先约定同时报告全 25 对和去掉 015 的 24 对诊断。当前无需再补缺失坐标，下一步执行完整去重；优先使用 annotations-v1/README.md 的新版数据包和路径，不把旧采集包内 pending 表覆盖回来。
- `x0,y0,x1,y1`：**已下载图**左上角为原点的像素框，右/下边界不含。标注一只可确认的耳环；多只可见时固定选可见面积最大的一只，面积相同选图像左侧，不按模型结果选框。原图有其他商品不自动排除，需在理由中记共现。
- 审核时按原尺寸查看图；画廊缩略图仅用于索引。既有采集器优先下载 Commons 的约 500px 宽缩略图，因此本文“原图”指保存的未裁剪输入，**不是 Commons 全分辨率原件**。不得把下载前尺寸当作模型实际可见细节。

画廊复用：

```powershell
.venv/Scripts/python.exe research/data/audit_gallery.py research/data/raw/earring-dev-20261130/candidates.csv research/data/raw/earring-dev-20261130
```

审核完成后在具有训练 HF/dual、v2 和 191 张图片的机器上生成配对数据；可重复传入不同 `--reference-root`。必要集的完整 dHash（≤4）检查缺失时入口拒绝冻结。更早候选/v1 的图片若缺失，仍在覆盖表保留限制，不能声称所有历史近重复都已排除。来源/作者相关性也不由 dHash 完全消除。

```bash
python research/data/earring_dev.py prepare \
  --stage research/data/raw/earring-dev-20261130 \
  --reference-root /root/autodl-tmp/datasets \
  --out /root/autodl-tmp/earring-dev-pairs-20261130
```

输出 `variants.csv`、`pairs.json`、`preparation.json`，逐对绑定原图/裁剪图哈希、目标框、来源与审核版本。记录框面积占比和短边缩放到 224 时的目标短边尺度代理量；后者尚未考虑中心裁剪截断，不当作模型实际可见像素。裁剪规则固定为以框中心为中心、边长为目标最长边 2 倍的正方形，遇边界平移并受图像短边限制，不在保存时放大，不根据结果试多种框。原图复制原字节，裁剪保存 PNG。所有命令拒绝覆盖已有输出目录。

## 3. 最小实验与解释

模型为冻结 ViT-B/16、224 输入，两个方法 × 两种输入，共四格：native/patch-local × 原图/目标裁剪。`eval_earring_crops.py` 复用 ClearCLIP 提取和局部聚合；native 阈值 `0.195 / 0.012`，patch-local `alpha=0.45, top_k=8, beta_conf=beta_bg=0`，已知类先验与校准均来自既有 source-fixed 文件，不重新拟合。

```bash
python research/eval/eval_earring_crops.py \
  --pairs-dir /root/autodl-tmp/earring-dev-pairs-20261130 \
  --backbone /root/autodl-tmp/hf_cache/clip-vit-base-patch16 \
  --adapter /root/autodl-tmp/runs/b16-compare-20261128-161430/b16-v1-s42/causal_gla_adapter.npz \
  --out /root/autodl-tmp/runs/earring-dev-crops-20261130
```

参数路径可调整；adapter 的 SHA 必须与归档 `patch-local-source-fixed/run.json` 一致（`7ff40e5fc1f8054d75871bff03ca3b51a294c2b29ce9f7addd17d27212af199b`）。这里只读取其先验与校准配置，不应用 Adapter 网络，也不训练。新入口记录骨干文件哈希；历史骨干缺哈希，不能声称字节身份已与历史运行核对。

核心量：耳环召回 `正确耳环数 / 全部已确认耳环数`，误拒数、错分数、原图→裁剪转移表；保留每图分数、耳环排名、相对最强竞争类分差及 patch knownness，结合 `pairs.json` 中的框尺寸/可见性逐图分析。native 记录全类别余弦；patch 排名和分差是先验调整后已知类 logits，二者分差量纲不同，不能直接作绝对值比较。

- 裁剪后分数/排名及识别恢复：优先验证尺度与区域选择；仍须增加尺度单因素/背景控制后才能做机制归因。
- 穿戴图常含上衣、眼镜、项链等多个已知商品；耳环单标签是当前诊断目标，不代表其他商品不存在。裁剪还会减少目标歧义，原图预测另一可见商品也不能简单归因为“看不见耳环”。逐图记录共现后再解释错分。
- 排名正确但仍拒识：检查冻结阈值迁移，不直接放宽阈值追分。
- 裁剪后仍错：继续检查原图标签、可见细节、语义与表征；不能立刻宣布训练无效。
- 单类开发集不报告可推广的总体 Macro-F1、精确率、未知 FAR、其他类代价或风险保证；新方法改进须回到全类开发集，并留出新的已知+未知测试集。

## 4. 哪些实验需要重做

| 数据/方法变化 | 必须做 | 不必做 |
|---|---|---|
| 当前只增加独立开发补充集 | 完成审核与去重，运行四格冻结诊断 | 现有 B/32 三种子/B/16 重训；原 v2/191 历史重跑 |
| 后续决定发布新的全类开发版本 | 版本化名单；对新版本重算所有拟引用方法的指标与比较；固定模型可复用身份/预处理完全一致样本的原始预测，只推理新增/变化输入 | 未改变训练数据、损失、超参数时重新训练 |
| 新版本使用 OOF5 | 在新版本重新分组划折并重新拟合各折校准；冻结特征/原始 logits 可按身份复用 | 沿用旧 OOF 最终决策当新版本 OOF 结果 |
| 只改变已知耳环样本 | 重算已知指标及依赖已知分布的 Near-FPR95 等；不把构成变化说成方法增益 | 若未知样本、模型与固定规则全不变，固定 FAR 的逐图决策不必重推；OOF 规则改变时不适用此例外 |
| 修改训练或方法/校准规则 | 重跑受影响训练/校准与方法比较；最终在新冻结测试协议验收 | 为整理记录机械重跑无关模型 |

191 张已被查看，未来受其启发的方法不能仅“重新冻结”就恢复未见测试地位。当前补充集也不能用于证明因果机制、未知类拒识或论文级泛化。
