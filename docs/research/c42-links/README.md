# C42 跨片段证据与冗余干扰

复用 C41 提交 d653521f5a6e 的 37 视频 128 题。筛查归档 summary.json 的 SHA256 为 03123acd20391bc67d4924cc85fdf35c61d00d16d5734f0900f6d2130ef6fa2a。固定题号、抽帧摘要和历史分层，所有题都运行，不按 C42 得分选样。all 为主分析。dual 为 C41 双段答对且纯文本、仅 A、仅 B 均错的 12 题，包含 strict 的 4 题，后者还要求去 A、去 B、两段都去时均错。历史自动判分可能出错。三组嵌套，不合并计数，不作独立验证。

## 干扰诊断

仅诊断使用标注。both 保留 A、B 两段的全部 token。另三组保留相同证据，补齐至 3500。全视频按时间等分 16 区，各区三组使用相同配额和空间采样顺序。按与两段任一时间格的最高视觉余弦相似度降序、随机或升序补入背景。主对照 high→low，辅以 high→random、random→low 和 both→full。检查实际 affinity 及逐题原答。背景可能提供额外线索，具体时间位置仍有差异，不能将相似度直接等同干扰或把标注组当作部署收益。

## 无标注选择器

无题和有题分开。沿用 C41 的 2220 个 STC token 加 32 格各 40 个 token，顺序及位置不变。有题额外预填充只读题干。对每个锚点 a，在 C39 远距候选中选 j。contrast 取 sim(a,j) − max sim(t,j) 最大者，t 遍历其他锚点和已选伙伴。diverse 只保留负项，pair 只保留正项。另测独立选帧 single、随机配对 sham、STC 和全量。主对照为各模式的 pair→contrast，同时检查 diverse→contrast、single→contrast。证据位置、答案、历史层级不输入选择器。保留 token 数相同不代表时延相同。

## 复核

矩阵行是改变前、列是改变后，顺序对、错。每次比较剔除任侧未决并报数量。common_full_matrices 用全量和所有可部署组均可判的共同子集。按题计数，同视频题目相关，报告探索性结果。自动评分沿用 C41 两次标签互换，平局与分歧不算翻转。先复核漏答、错答和翻转，再判断增益。

blind_review.json 按题和原答去重，无方法名。复制到包外，判对填 1、错填 0、未决保留 null。要求覆盖所有被问事实。运行 `python -m research.visual_memory.c42 解包目录 --review 复核副本路径` 另存 reviewed.json。复核矩阵只代表已判样本，不覆盖自动结果。

## 实测结果记录

- **本地归档**：`.rely-data/c42-analysis/c42_links_03ae32a8becc/`（NVIDIA RTX 6000D，提交 `03ae32a8becc038d24497914e61329e7a84f703d`，含 `SHA256SUMS`，因体积 89.5 MiB 留存于本地忽略目录）。
- **自动评分（未人工盲审）**：
  - `all`（共同可判 `common_n = 111`）：`full = 39`、`stc = 37`、`blind_single = 41`、`blind_pair = 35`、`blind_sham = 41`、`blind_diverse = 39`、`blind_contrast = 37`、`query_single = 40`、`query_pair = 42`、`query_sham = 40`、`query_diverse = 41`、`query_contrast = 41`。
  - `dual`（共同可判 `common_n = 9`）：`full = 4`、`blind_single = 3`、`stc / blind_pair / blind_diverse / blind_contrast / query_pair / query_diverse = 2`、`blind_sham / query_single / query_sham / query_contrast = 1`。
  - `strict`（共同可判 `common_n = 4`）：`blind_single / blind_diverse / blind_contrast / query_diverse = 1`，其余均 `0/4`。
