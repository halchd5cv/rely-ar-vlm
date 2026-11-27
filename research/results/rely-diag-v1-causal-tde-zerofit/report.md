# Report: rely-diag-v1-causal-tde-zerofit

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.5196 |
| known_macro_f1_ci95 | [0.4621, 0.5697] |
| known_accept_accuracy | 0.3837 |
| known_false_reject_rate | 0.5770 |
| known_confusion_rate | 0.0393 |
| unknown_false_accept_rate | 0.0600 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6042 |
| auroc_msp | 0.8406 |
| auroc_msp_ci95 | [0.8016, 0.8766] |
| auroc_maxcos | 0.6808 |
| fpr_at_95tpr_msp | 0.5867 |
| aurc_msp | 0.2827 |
| ece_known_msp_15bins | 0.0785 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.4694 |
| closed_top1_drop_clean_to_context | 0.3305 |
| confusion_increase_clean_to_context | 0.0227 |
| false_reject_increase_clean_to_context | 0.3756 |

## latency_ms

| metric | value |
|---|---|
| median | 311.7100 |
| p95 | 471.8200 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.6959 | 0.5714 | 0.7600 | 0.4000 | 0.0286 | - | - | - |
| context | 156 | 0.2265 | 0.1731 | 0.4295 | 0.7756 | 0.0513 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.0400 | 0.8755 | 0.5733 |
| near-ood | 75 | - | - | - | - | - | 0.0800 | 0.8056 | 0.6000 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.5070 | 0.3600 | 0.4600 | 0.5800 | 0.0600 | ring (3) |
| pants | 50 | 0.5915 | 0.4200 | 0.5600 | 0.5600 | 0.0200 | top (1) |
| shoe | 34 | 0.5556 | 0.4412 | 0.6176 | 0.5588 | 0.0000 | - |
| earrings | 47 | 0.2759 | 0.1702 | 0.5319 | 0.7660 | 0.0638 | necklace (2) |
| necklace | 50 | 0.4167 | 0.3000 | 0.6400 | 0.7000 | 0.0000 | - |
| ring | 50 | 0.5405 | 0.4000 | 0.5600 | 0.4800 | 0.1200 | necklace (3) |
| glasses | 50 | 0.7500 | 0.6000 | 0.8600 | 0.4000 | 0.0000 | - |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.0, 0.1] | 10 | 0.0699 | 0.1000 | -0.0301 |
| (0.1, 0.2] | 34 | 0.1583 | 0.1471 | 0.0112 |
| (0.2, 0.3] | 41 | 0.2563 | 0.3415 | -0.0852 |
| (0.3, 0.4] | 44 | 0.3404 | 0.3409 | -0.0005 |
| (0.4, 0.5] | 30 | 0.4504 | 0.5000 | -0.0496 |
| (0.5, 0.6] | 31 | 0.5469 | 0.6452 | -0.0983 |
| (0.6, 0.7] | 30 | 0.6528 | 0.7667 | -0.1139 |
| (0.7, 0.8] | 26 | 0.7511 | 0.8462 | -0.0950 |
| (0.8, 0.9] | 40 | 0.8517 | 1.0000 | -0.1483 |
| (0.9, 1.0] | 45 | 0.9420 | 1.0000 | -0.0580 |

## error-samples (showing 50 of 213 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-001 | clean | top | other | top | 0.2533 | 0.2441 |
| clean-top-002 | clean | top | other | glasses | 0.1783 | 0.2493 |
| clean-top-004 | clean | top | other | pants | 0.2996 | 0.2134 |
| clean-top-005 | clean | top | other | top | 0.7130 | 0.2470 |
| clean-top-007 | clean | top | other | top | 0.3296 | 0.2719 |
| clean-top-010 | clean | top | other | pants | 0.0917 | 0.2356 |
| clean-top-015 | clean | top | other | top | 0.4346 | 0.2412 |
| context-top-001 | context | top | other | shoe | 0.2211 | 0.2241 |
| context-top-002 | context | top | other | shoe | 0.3201 | 0.2264 |
| context-top-003 | context | top | other | pants | 0.1694 | 0.2275 |
| context-top-004 | context | top | other | pants | 0.2262 | 0.2196 |
| context-top-005 | context | top | other | pants | 0.1721 | 0.2352 |
| context-top-006 | context | top | other | shoe | 0.1101 | 0.2233 |
| context-top-007 | context | top | other | shoe | 0.2969 | 0.2406 |
| context-top-008 | context | top | other | top | 0.1561 | 0.2285 |
| context-top-009 | context | top | other | earrings | 0.2103 | 0.2238 |
| context-top-010 | context | top | other | glasses | 0.5333 | 0.2494 |
| context-top-011 | context | top | other | shoe | 0.1206 | 0.2264 |
| context-top-012 | context | top | other | shoe | 0.0693 | 0.2192 |
| context-top-013 | context | top | other | shoe | 0.1198 | 0.2223 |
| context-top-014 | context | top | other | ring | 0.4199 | 0.2248 |
| context-top-015 | context | top | other | ring | 0.3956 | 0.2351 |
| context-top-016 | context | top | other | shoe | 0.1041 | 0.2316 |
| context-top-017 | context | top | other | ring | 0.2700 | 0.2301 |
| context-top-018 | context | top | other | ring | 0.1324 | 0.2283 |
| context-top-019 | context | top | ring | ring | 0.5156 | 0.2443 |
| context-top-020 | context | top | ring | ring | 0.7379 | 0.2390 |
| context-top-021 | context | top | ring | ring | 0.5629 | 0.2420 |
| context-top-022 | context | top | other | ring | 0.4600 | 0.2373 |
| context-top-023 | context | top | other | shoe | 0.2777 | 0.2250 |
| context-top-024 | context | top | other | shoe | 0.3815 | 0.2461 |
| context-top-025 | context | top | other | pants | 0.1796 | 0.2428 |
| clean-pants-003 | clean | pants | other | necklace | 0.3262 | 0.2548 |
| clean-pants-005 | clean | pants | other | top | 0.0948 | 0.2564 |
| clean-pants-007 | clean | pants | other | shoe | 0.0778 | 0.2249 |
| clean-pants-008 | clean | pants | other | earrings | 0.1482 | 0.2212 |
| clean-pants-009 | clean | pants | other | top | 0.1948 | 0.2326 |
| clean-pants-010 | clean | pants | other | shoe | 0.0554 | 0.2195 |
| clean-pants-013 | clean | pants | other | pants | 0.2615 | 0.2512 |
| context-pants-001 | context | pants | other | top | 0.2034 | 0.2424 |
| context-pants-002 | context | pants | top | top | 0.5273 | 0.2558 |
| context-pants-003 | context | pants | other | pants | 0.1311 | 0.2360 |
| context-pants-004 | context | pants | other | pants | 0.5001 | 0.2483 |
| context-pants-005 | context | pants | other | top | 0.4297 | 0.2419 |
| context-pants-006 | context | pants | other | shoe | 0.1618 | 0.2387 |
| context-pants-007 | context | pants | other | glasses | 0.1522 | 0.2171 |
| context-pants-008 | context | pants | other | shoe | 0.2009 | 0.2228 |
| context-pants-009 | context | pants | other | top | 0.2694 | 0.2343 |
| context-pants-010 | context | pants | other | necklace | 0.3172 | 0.2319 |
| context-pants-013 | context | pants | other | top | 0.5136 | 0.2594 |
