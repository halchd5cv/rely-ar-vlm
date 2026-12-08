# 优先级 3：模块级 Profile、过程 KV 高水位与两项验收口径（2026-12-08）

> **目的**：落实 [研究方向](../../研究方向.md)（Run 30–32 审核后当前执行入口）中的优先级 3：先在固定 4 个代表性开发视频上完成模块 Profile、边界观测过程 KV 高水位与一致性校验；同时预先明确**（一）合并逐网格向量化验收口径**与**（二）注意力后端（SDPA / FlashAttention-2）验收口径**，避免边改边测或无标准宣称优化完成。

---

## 1. 第一步：代表性 4 视频模块 Profile 与过程 KV 高水位采集

1. **固定输入与测量边界**：
   - 使用 `calibrate_resource_protocol.py` 生成的 4 开发视频 / 12 题清单 `dev4_512f.jsonl`（`7tLtu3QT2OI`、`1wzgMHrkrys`、`1O1TfTrEnss`、`2LDriAWltwM`），在 **`512f cap1900` 主档**运行候选及三个固定对照（`STC`、`Video-MemComp kv1750`、`FluxMem (2,4,0.32)`），统一 `--warmup-items 1 --collect-profile --dtype bfloat16 --attn-impl sdpa`。
   - **分工计时边界**：
     - `prep_ms`：PIL 读图、ChatML 模板、processor 编码与 CPU→GPU 传输（`t_fwd0 - t_wall0`）；
     - `vit_ms`：视觉编码（含 `STC` 缓存复用、`Video-MemComp` / `FluxMem` / 候选全量编码）；
     - `select_or_compress_ms`：候选选择（`select_ms`）、`STC` 剪枝（`prune_ms`）、`FluxMem` 压缩（`compress_ms`）或 `Video-MemComp` 两阶段压缩（`stage1_ms + kv_compress_ms`）；
     - `merge_ms`：候选帧内合并；
     - `prefill_ms`：LM prefill 与 `lm_head`；
     - **审计与索引隔离**：输入哈希与 `kept_indices` 序列化保持在 `wall_ms` 与 `forward_ms` 之外；本轮带 `--collect-profile` 同步打点的诊断运行**不与无 profiler 正式交错测时混用**。
2. **过程 KV 高水位采集口径**：
   - 四组统一通过 `_measure_kv_cache_stats` 采集 `final_kv_mib` 与 `final_max_layer_kv_len`。
   - 对逐块流式更新 KV 缓存的 `Video-MemComp`，在 `--collect-profile` 下额外于 `before_compress`、`after_compress`、`after_chunk_append` 与 `final` 四个边界采集各层 KV 字节与最长层长，记录 `observed_peak_kv_mib`、`observed_peak_max_layer_kv_len` 与 `observed_peak_kv_stage`。
   - **明确边界说明**：上述指标为“缓存更新/压缩边界观测高水位”，**不等价于**注意力核内部所有瞬时临时张量；`peak_gpu_mib` 另行作为 PyTorch allocator 显存峰值报告。
3. **一致性验收门禁**：
   - Profile 输出必须通过 `summarize_profile.py` 核对覆盖全部 4 方法、`non_finite_count == 0`，且相对 Run 24/26/29/30 归档 96 题同题预测 **`parity_pred_flips == 0`**（SDPA 下同权重期望 `max |Δlogit| ≈ 0`），然后才决定是否进入第二步优化。
4. **Run 33 实机 Profile 结论（`dev4_512f`, `c8c3ecf`）**：
   - Candidate与STC相对归档logits零差；VMC为0.25/0翻转，仅答案一致；FluxMem为1.875/5翻转，一致性门禁未通过。跨Run29/30/33漂移原因待固定输入、随机状态、对象状态、预热和profile开关控制定位，不能断言非profiler误差。
   - 模块拆解显示候选较 `STC` 慢 `+853.9 ms` 主要来自全量 ViT（`+656.7 ms`, `76.9%`）与选择（`+112.3 ms`, `13.2%`），`merge_ms` 仅 `84.9 ms`（占前向 `4.0%`）；`VMC` 边界观测 KV 峰值 `109.10 / 112.38 MiB`（`after_chunk_append`）与最终 KV `109.08 / 112.38 MiB` 基本一致。


---

## 2. 验收口径一：合并逐网格向量化（条件触发、数值/速度/显存）

1. **触发前提（不预设必做）**：
   - 仅当第一步 Profile 确认 `merge_ms` 确有值得优化的绝对占比且优化空间明确时，才启动逐网格向量化（当前约 `90 ms` 合并开销即使完全消除，也不足以单独补平对 `STC` 约 `924 ms` 的前向差）。
2. **固定不变量与先存参照**：
   - 保持 `kept_indices` 选择算法、同时间网格最近似锚点合并规则与 `merge_threshold = 0.5` 完全不变，**禁止混改选择器或阈值**。
   - 改动前先固定并保存原 PyTorch 循环实现在 `dev4_512f` 12 题上的逐题参照实物包：`kept_indices`、`anchor_weights`、`merged_vis_feats` 摘要/张量、`option_logits` 与 `pred`。
3. **预注册数值、速度与显存验收标准**：
   - **离散结构零偏差**：`kept_indices`、`merged_dropped_tokens` 与 `anchor_weights` 必须与原实现**完全一致（`0` 差异）**。
   - **特征与输出容差**（因浮点累加顺序改变可能无法逐位相等，预先声明容差）：
     - `merged_vis_feats` 最大绝对差 `<= 1e-3`（既定绝对容差；BF16的ULP随数值大小变化，不能称固定半个ULP）；
     - 端到端 `option_logits` 最大绝对差 `<= 0.05`，且 **`pred` 预测翻转数 `== 0`**（任何超容差或答案翻转必须先定位并解释；若影响开发集结论，须重跑受影响 96 题配置）。
   - **收益保留门禁**：在同机器、同 `warmup` 条件下实测比较向量化前后的 `merge_ms`、`forward_ms` 与 `peak_gpu_mib`。若未测得稳定真实加速或导致峰值显存明显恶化，**回退并保留原实现**。

---

## 3. 验收口径二：注意力后端验收（SDPA 参照 + FlashAttention-2 条件纳入）

1. **主比较基准线（共同可用且语义一致）**：
   - 当前 **`sdpa`** 为全部方法（含需要 4D 加性 `log(w)` 掩码的 `Video-MemComp` 及候选 `merge_with_logw` 消融）共同可用且语义一致的参照后端。
   - 若直接对比主候选 `StreamingZeroProbe_spatial2x2_merge_only`（纯 2D 因果注意力，无需 4D 掩码）与各基线，先在 `sdpa` 下建立完整主表，再视实测验收结果决定是否补充 `FlashAttention-2` 对照组。
2. **`FlashAttention-2` 条件纳入四项硬门槛**（必须**全部**在云端 GPU 实机跑通验证，禁止凭文档推断兼容性）：
   - **接口与版本兼容**：实际加载模型运行不报错（无 `flash_attn` 缺失、dtype/head_dim/packing 异常）。
   - **掩码与位置语义一致**：
     - 确认 3D mRoPE `position_ids` 与序列切片路径在 FA2 下输出与 `sdpa` 一致（`non_finite_count == 0`、`dev4_512f` 预测无异常偏移）；
     - `Video-MemComp` 使用 4D 加性 `log(w)` 注意力偏置掩码，FA2 原生不支持任意 4D 加性浮点掩码，不得强行关闭其掩码或错误映射，应明确标注其保留 `sdpa`（或作为非 FA2 兼容对照）。
   - **公平配置机会**：**禁止只给己方候选开启 FA2 加速，而不给兼容 FA2 的基线（`STC`、`FluxMem`）同等 FA2 配置与对比机会**；也不将“所有方法必须支持 FA2”设为阻止发表的硬门槛。
   - **实测标注纪律**：未在真实 GPU 跑通并记录版本号/硬件的后端或优化，**一律不得标为“已完成”或“可用”**。

---

## 4. 冻结与正式交错测时交接

完成上述第一步（Profile + 过程 KV）、第二步（条件向量化）与第三步（后端验收）后：
- 冻结唯一候选代码提交、模型与 `processor` 完整版本、最终 KV 协议与主/次比较族；
- 在**关闭 `--collect-profile`（`collect_profile=False`）**与保持审计哈希置于计时外的条件下，对候选与三大基线执行统一预热 + 交错多轮重复测时，报告请求/模块耗时中位数与离散度、峰值显存、最终 KV 与边界观测过程 KV，再进入排除全部历史开发/诊断/调参视频的独立长视频一次性盲测。

## 4. Run33审计后的前置补验收

先处理纠错记录104–106，再决定是否进入优化。现有summarize_profile是报告工具而非失败即阻断的验收器：需补四参照存在性、题键/完整有限logits、输入与配置一致性检查和明确PASS/FAIL，缺数据不得按零差通过。

VMC当前观测只覆盖主pkv边界，不含代理缓存深拷贝/代理prefill及重建时并存KV。补这些显式阶段的去重存储字节统计和事件记录；主缓存逻辑字节、全驻留KV字节及allocator峰值分别命名，字节峰值与层长峰值独立更新。旧数据不可离线补齐，需小子集实测。FluxMem优先做同特征全新对象重复及受控profile/warmup开关；VMC补同输入profile开关的数值对照。所有诊断输出保留，不能挑选无翻转的一轮作为通过证据。

- **Run 34 补验收实测结果（`dev4_512f`, `289fb73`/`f003d84`）**：
  - **`FluxMem`（#104）**：在同输入（`Input Hash 12/12`）、同视觉特征（`VisFeats Hash 12/12`）、逐题全新对象、逐题重置 RNG 种子、无 warmup、无 profile 的两次严格重复（`r1` vs `r2`）中，`KeptIdx Hash` 与 `CompEmbeds Hash` 均为 `0/12`（`max |ΔKeptVis| = 248`，`max |ΔLogit| = 2.25`，`1/12` 翻转）；对象复用/预热/profile 开关对照呈同等量级波动，确认非确定性源自上游 `FluxMem.process_memory_streaming`（`6fdbf65`）内部且不受常规种子固定。后续正式/独立评测需按预登记重复次数报告分布，不挑选单次结果。
  - **`Video-MemComp`（#105 & #106）**：补采显式阶段后，主缓存逻辑峰值 `109.10 / 112.38 MiB`（`after_chunk_append`），独立最大层长峰值 `4194`（`after_chunk_append`），而**去重同时存活 KV 存储峰值达 `309.61 / 316.42 MiB`**（`at_cache_rebuild_handoff`，`after_proxy_clone` 为 `220.50 MiB`、`after_proxy_prefill` 为 `220.72 MiB`），PyTorch allocator 峰值 `19409.3 MiB`。同输入 `noprof` vs `prof` 为 `0.375 / 0 翻转`（`max |Δstage1_kept| = 3`，最终 `kv_mib` 零差），与同为 `no_prof` 相对 Run 29 的 `0.250 / 0 翻转` 同属 BF16 边界抖动，非 profiler 误差。
  - **验收门禁（#106）**：`summarize_profile.py` 已升级为显式 `PASS/FAIL` 硬门禁（直接校验四选项完整与数值有限、跨 arm 题键与配置一致、支持 `--require-refs --strict-gate` 失败非零退出），配套 49 项单测全部通过。
  - **Run 35 根因定位结论（`dev4_512f` 子集，RTX 5090 / PyTorch 2.12.1+cu130）**：`FluxMem`（`883-1`）在 `gpu_r1 vs gpu_r2` 首个分歧点为 `_frame_grids`（`OutSeq 1961 vs 1985`），无显式 RNG，`gpu_det_r1/r2` 与 `cpu_r1/r2` 四次均逐位收敛至 `OutSeq=1919`（仍有一条 `_histc_cuda` 警告）；`VMC`（`883-3`, `779-2`）非确定性 `noprof_r1 vs noprof_r2` 均在 `stage1_chunks` 首次分歧（`index_add_`），开启确定性算法后零警告且逐位等价（`max |ΔLogit| = 0.000000`）。详见 [ROOT_CAUSE_REPORT.md](../../research/results/baselines_2026/root_cause_diag_run35/ROOT_CAUSE_REPORT.md)。
  - **Run 36 确定性严格门禁验收（`dev4_512f`, `1321a15`）**：在 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 与 `--deterministic` 下执行 `summarize_profile --require-refs --strict-gate --max-pred-flips 0 --max-logit-diff 0.0`，`FluxMem`（`r1 no_prof` vs `r2 prof`）与 `VideoMemComp`（`no_prof` vs `prof`）均实现 `12/12` 完整有限、`Max |ΔLogit| = 0.000000`、`Pred Flips = 0`、`EXIT_CODE = 0`、`Overall Gate: PASS`；其中 `FluxMem` 最终 KV 均值为 `100.12 MiB`（`5/12`）、`VMC` 最终 KV 为 `109.08 MiB`（`5/12`）。归档见 [PROFILE_REPORT.md](../../research/results/baselines_2026/deterministic_gate_dev4_run36/gate_summary/PROFILE_REPORT.md)。
  - **Run 37 后端验收结论（RTX 5090, `SM 12.0`, `PyTorch 2.12.1+cu130`）**：`flash_attn` 未安装（`FA2_STATUS=UNAVAILABLE`, exit code 2），正式锁定 **`sdpa`** 为全部四方法共同可用且语义一致的唯一冻结后端；合并逐网格向量化（仅占候选前向 `4.0%`）正式跳过。正式冻结协议见 [2026-12-08-frozen-protocol.md](2026-12-08-frozen-protocol.md)。
