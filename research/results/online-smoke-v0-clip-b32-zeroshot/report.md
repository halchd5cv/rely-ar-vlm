# Report: online-smoke-v0-clip-b32-zeroshot

> 样本量 n=10 < 200：仅用于验证评测流程，置信区间极宽，不能作为论文结论。

n = 10（已知 7 / 未知 3）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.7143 |
| known_macro_f1_ci95 | [0.5000, 1.0000] |
| known_accept_accuracy | 0.7143 |
| known_false_reject_rate | 0.2857 |
| known_confusion_rate | 0.0000 |
| unknown_false_accept_rate | 0.0000 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.8571 |
| auroc_msp | 1.0000 |
| auroc_msp_ci95 | [1.0000, 1.0000] |
| auroc_maxcos | 1.0000 |
| fpr_at_95tpr_msp | 0.0000 |
| aurc_msp | 0.1126 |
| ece_known_msp_15bins | 0.1446 |

## latency_ms

| metric | value |
|---|---|
| median | 66.8250 |
| p95 | 101.1460 |

## per-sample

| id | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---|
| online-01-top | top | other | top | 0.7791 | 0.2793 |
| online-02-pants | pants | pants | pants | 0.9959 | 0.3009 |
| online-03-shoe | shoe | shoe | shoe | 0.9712 | 0.2954 |
| online-04-earrings | earrings | other | necklace | 0.7011 | 0.2742 |
| online-05-necklace | necklace | necklace | necklace | 0.9879 | 0.3016 |
| online-06-ring | ring | ring | ring | 0.9638 | 0.3011 |
| online-07-glasses | glasses | glasses | glasses | 0.9909 | 0.3074 |
| online-08-backpack | other | other | shoe | 0.0027 | 0.2353 |
| online-09-mug | other | other | shoe | 0.0159 | 0.2319 |
| online-10-banana | other | other | ring | 0.3322 | 0.2615 |
