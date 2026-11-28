# rely-diag-v2 复核定稿与复算

已裁定全部 481 张。首轮 274 张保留、125 张剔除；82 张存疑图经用户复核，以下 15 张剔除，其余 67 张保留。定稿共 341 张保留、140 张剔除、0 张待定。

本轮剔除编号：#10、#62、#182、#183、#190、#192、#243、#244、#262、#344、#368、#372、#374、#411、#417。

[打开分组图册](gallery.html) · [逐图审查记录](audit.csv) · [分组计数](counts.csv) · [v2 清单](../../data/manifests/rely-diag-v2.csv)

## 审查与分组

初审依据为商品主题、单一目标可辨性和场景是否匹配。复核以用户裁定为准；初审疑点保留在逐图记录的理由栏。

| 分组 | 原始 | 保留 | 剔除 | 待定 |
|---|---:|---:|---:|---:|
| clean/top | 25 | 18 | 7 | 0 |
| context/top | 25 | 13 | 12 | 0 |
| clean/pants | 25 | 17 | 8 | 0 |
| context/pants | 25 | 14 | 11 | 0 |
| clean/shoe | 25 | 18 | 7 | 0 |
| context/shoe | 9 | 1 | 8 | 0 |
| clean/earrings | 25 | 25 | 0 | 0 |
| context/earrings | 22 | 8 | 14 | 0 |
| clean/necklace | 25 | 21 | 4 | 0 |
| context/necklace | 25 | 1 | 24 | 0 |
| clean/ring | 25 | 14 | 11 | 0 |
| context/ring | 25 | 10 | 15 | 0 |
| clean/glasses | 25 | 25 | 0 | 0 |
| context/glasses | 25 | 22 | 3 | 0 |
| near-ood/hat | 15 | 14 | 1 | 0 |
| near-ood/dress_skirt | 15 | 6 | 9 | 0 |
| near-ood/wrist | 15 | 12 | 3 | 0 |
| near-ood/bag | 15 | 14 | 1 | 0 |
| near-ood/belt_scarf | 15 | 15 | 0 | 0 |
| far-ood/tableware | 15 | 13 | 2 | 0 |
| far-ood/electronics | 15 | 15 | 0 | 0 |
| far-ood/furniture | 15 | 15 | 0 | 0 |
| far-ood/animals | 15 | 15 | 0 | 0 |
| far-ood/food_plants | 15 | 15 | 0 | 0 |
| 合计 | 481 | 341 | 140 | 0 |

## B/32 定稿结果

Clean 138 张、Context 69 张、近域未知 61 张、远域未知 73 张。Context 覆盖七类，鞋与项链各仅 1 张，分类指标仍有较大抽样波动。

| 方法 | 校准 | Overall F1 | Clean F1 | Context F1（7 类） | 未知误收/134 | FAR | Near FPR@95 | 已知条件 ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| causal-gla-oof5 | v2-OOF5 | 0.6946 | 0.8335 | 0.2618 | 8 | 0.0597 | 0.4590 | 0.0932 |
| causal-gla-zerofit | fixed | 0.6776 | 0.8828 | 0.4332 | 58 | 0.4328 | 0.5738 | 0.1901 |
| causal-tde-zerofit | fixed | 0.6777 | 0.8040 | 0.2858 | 8 | 0.0597 | 0.4918 | 0.1093 |
| clip-b32-zeroshot | fixed | 0.7407 | 0.8752 | 0.4188 | 8 | 0.0597 | 0.5246 | 0.1026 |
| fp32-onnx-oof5 | v2-OOF5 | 0.6923 | 0.8394 | 0.2065 | 8 | 0.0597 | 0.4262 | 0.0724 |
| fp32-onnx-service | fixed | 0.6711 | 0.8193 | 0.1628 | 7 | 0.0522 | 0.3770 | 0.0890 |
| fp32-onnx-zeroshot | fixed | 0.7678 | 0.9234 | 0.2643 | 9 | 0.0672 | 0.3115 | 0.0789 |
| gla-only-oof5 | v2-OOF5 | 0.7293 | 0.8909 | 0.1605 | 8 | 0.0597 | 0.4754 | 0.0992 |
| int8-qaat-oof5 | v2-OOF5 | 0.6396 | 0.7930 | 0.1386 | 8 | 0.0597 | 0.6557 | 0.0785 |
| trained-causal-gla-onnx-int8 | v2-OOF5 | 0.5813 | 0.7131 | 0.1553 | 7 | 0.0522 | 0.4262 | 0.1029 |

fixed 复用固定模型在相同字节图片上的逐图决定。v2-OOF5 从本地归档的六位小数类别余弦分数重建校准前 logits，在 341 张上按类别与域重新划折并拟合 GLA，seed=42。重建融合分数时采用原实验权重、先验及 λ=1。极小分层无法覆盖每一折；同源多视角也未按来源分折。OOF 仅作本轮探索性对照。所有方法的 ECE 都使用七个已知类条件概率。

[完整指标 CSV](metrics.csv) · [复算脚本](recompute.py) · [逐图结果](predictions.jsonl) · [各折校准参数](folds.json)

## ViT-B/16 论文主表仍待复算

工作区有 v1 汇总数字，本次查找未定位到 B/16 联合权重与匹配骨干，或各方法校准前的逐图 logits。局部 Patch 分支在 v1 predictions.jsonl 中的 cos 字段写的是全局 cos_global，单凭该字段无法重建局部融合 logits。须在原实验环境用 v2 清单重跑 eval_patch_causal.py；五个外部对照也需匹配的 B/16 训练缓存并重跑 eval_external_baselines.py。当前表不含 B/16 推测值，不能用于确认 v1 的联合模型提升。

### 本地查找与原图复验

检索了用户主目录、D 盘下载与同步目录、项目缓存及模型文件。D 盘下载的三个 rely 云端结果压缩包均查验了成员名及运行元数据，记录的骨干为 ViT-B/32。下载目录中的 Adapter 与训练缓存哈希对应已归档的 B/32 实验；另一个临时 Adapter 输入维度为 16。本次在可读范围内没有定位到 B/16 联合权重或校准前分数。
