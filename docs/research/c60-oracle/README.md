# C60｜已有帧缓存与纯文本顺序诊断

本修订移除 Native Oracle。prepare 与运行仅访问本地 C58 标注和每视频 512 帧缓存。缺失或摘要不符立即停止，均无视频下载入口。中断产生的原视频分卷临时文件与本实验无关。

沿用31视频、9拍摄者、154道题。Full 复用同环境的已核验 C59 logits，否则用现有512帧重跑。Uniform 从512帧等距选取；Cached Oracle 按全部选项的事件时间附近 ±0.6/0.2 秒选择最近缓存帧。每题76–100帧、2,280–3,000视觉token，两组预算一致。原视频PTS已不可用，缓存帧时间按标注时长的512个等距区间中点估算。报告 estimated_mean_abs_time_error_ms，此数值不能作为实测取帧误差。

Bare 只给题干与选项。Ordered 提供全部候选事件按标注时间排列的文本表。Shuffled 提供同一表的固定乱序。重复事件按时刻合并，同一时刻的不同动作并列。证据构造不使用标答选择事件。Ordered 的成绩包含字面顺序匹配能力，不能单独衡量一般时序推理。

主指标并列均分，五次选项轮换，再按题、视频、拍摄者等权。按拍摄者重采样10000次与512种符号翻转，对 cached−uniform、cached−full、ordered−shuffled、ordered−bare、full−bare 五项统一Holm校正。另报严格最高与argmax。

运行 bash scripts/run_c60_autodl.sh --prepare 检查本地缓存，出现 C60 READY 后执行 bash scripts/run_c60_autodl.sh。无需重新下载视频或安装视频解码库。输出目录使用新提交号，避免混用旧版Native结果。Full对照不等预算，因而其差异同时涉及输入数量和证据定位。
