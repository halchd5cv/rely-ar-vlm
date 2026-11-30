# 耳环框标注 v1：冻结标注与准备阶段历史记录

最新状态（2026-11-30）：云端准备与四格推理已完成；实际输入、保存分数和七份源码核验已通过，用户回传同环境裁剪重建 25/25 MATCH。用户暂缓小目标专项，当前不需要重标、重做配对或重跑推理；人工框语义与跨环境/完整权重溯源限制仍保留。详见 [结果核验](../verified-v1/README.md)。以下准备阶段说明及命令供历史复查。

更新：用户已回传云端 Prepared 25 reviewed pairs 日志，准备产物尚待回传核验。随后推理在图片读取处失败：7 张合法裁剪小于服务上传接口要求的 24 像素。现已修复耳环实验读取路径，小尺寸生成 PNG 保留原尺寸进入同一 AutoProcessor；普通图片及其他评测入口继续使用既有读取流程，服务校验不变。无需重做配对或修改图片，更新代码后重跑推理即可。11 项测试及本地 25 原图 + 25 裁剪读取检查通过；真实 GPU 推理尚待成功回传。

2026-11-30。25 张保留图均已标注一只耳环的可见范围，5 张无目标图保持排除。类别与可见性来自用户裁定；数值坐标由助手根据原图和 7 张用户定位截图估计，**不是用户直接给出的精确坐标，也不是分割真值**。不再因缺坐标阻塞配对入口。

## 标注与检查

- review.csv 保存 30 行完整审核记录，25 行有框；bbox_annotator、bbox_quality、bbox_note 区分标注来源与边界限制。已同步到结果根目录及本地候选目录的 review.csv，三个副本字节一致。
- 旧 user-review.json 的审核表哈希/缺框状态记录的是用户仅确认可见性时的快照；本版最新坐标、审核表哈希以 annotation.json 为准，历史证据不回写成“当时已完成”。
- 补齐 002/010/015/016/018/019/020；复查原有 18 张，收紧 011、029、030，避免把耳垂、头饰或头发计入目标尺寸。001 接近原图下边缘，只标可见部分。
- 14 张为普通视觉近似，10 张目标框短边不超过 10 像素，标记 pixel_limited；015 单列 boundary_uncertain。这个像素标记与用户 clear/small 分组不同，不覆盖用户裁定。
- 015 的耳饰与耳垂/衣物边界难分，保守估计框仍不精确。**在看模型结果之前约定**：主表保留全部 25 对，同时补充去掉 015 的 24 对结果，不按哪个分数高选择报告口径。
- 三页预览：[1–10](preview-1.png)、[11–20](preview-2.png)、[21–25](preview-3.png)。红框是目标范围，周边图像按既定 2 倍最长边规则裁剪；最近邻放大只用于显示，未修改原图或模型预处理。

已核对全部原图 SHA、候选身份、保留/排除标签与框边界。真实 prepare 入口通过审核和 25 框解析后，在“缺少完整参考图片”的检查处停止，**未生成正式配对目录**，详见 preflight.json。训练 HF/dual 和 v2 图片在本机覆盖为 0，191 张覆盖完整。未跳过去重、未运行模型、未重训；相关 8 项测试通过。

## 云端执行

先将当前 codex/earring-development-diagnostic 分支代码和新数据包同步到云端仓库；不能只上传数据而使用没有新增入口的旧代码。需具备原训练/诊断图片、两份训练清单、B/16 骨干及既有校准权重。数据根目录可按实际位置调整，分散时重复传 --reference-root。

新包位于上级目录 earring-dev-annotated-v1.tar.gz，2,579,829 字节，SHA-256：

    09c4ab522dbc7054e457bf70b3771cd72c828b8ef4ab60fccb838e621016b7e3

包包含 30 张原图、候选/采集记录、最新审核表和标注说明；不包含模型、训练图片或独立性通过证明。逐张复核包内图像 SHA 和审核表一致性已通过。顶层为新目录 earring-dev-20261130-annotated-v1，避免覆盖旧的审核工作。

在云端仓库根目录执行：

    sha256sum research/results/earring-dev-20261130/earring-dev-annotated-v1.tar.gz
    mkdir -p research/data/raw
    tar -xzf research/results/earring-dev-20261130/earring-dev-annotated-v1.tar.gz -C research/data/raw

先完整去重并生成 25 对输入（若解压目标已存在，先核对现有审核，不直接覆盖）：

    python research/data/earring_dev.py prepare \
      --stage research/data/raw/earring-dev-20261130-annotated-v1 \
      --reference-root /root/autodl-tmp/datasets \
      --out /root/autodl-tmp/earring-dev-pairs-v1

通过后才运行冻结四格对照：

    python research/eval/eval_earring_crops.py \
      --pairs-dir /root/autodl-tmp/earring-dev-pairs-v1 \
      --backbone /root/autodl-tmp/hf_cache/clip-vit-base-patch16 \
      --adapter /root/autodl-tmp/runs/b16-compare-20261128-161430/b16-v1-s42/causal_gla_adapter.npz \
      --out /root/autodl-tmp/runs/earring-dev-crops-v1

所有输出目录必须尚不存在。若去重发现重复，记录具体 ID 和来源，版本化修订名单；不要关掉检查追求跑通。若权重路径改变，可改路径，文件哈希仍须匹配入口绑定的历史校准文件。

回传配对 preparation.json、pairs.json、variants.csv，以及运行目录的 run.json、predictions.jsonl、summary.json。再核对身份并分析全 25 对、按用户 clear/small 分组、去掉 015 的 24 对结果；当前入口默认只输出全体摘要，后两种视图须基于同一份逐图预测补算，不再调参或重新选框。单类开发诊断不用于总体 Macro-F1、未知 FAR、独立风险认证或证明因果机制。
