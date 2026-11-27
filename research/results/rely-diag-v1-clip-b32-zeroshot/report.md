# Report: rely-diag-v1-clip-b32-zeroshot

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.5670 |
| known_macro_f1_ci95 | [0.5093, 0.6162] |
| known_accept_accuracy | 0.4260 |
| known_false_reject_rate | 0.5287 |
| known_confusion_rate | 0.0453 |
| unknown_false_accept_rate | 0.0600 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6616 |
| auroc_msp | 0.8461 |
| auroc_msp_ci95 | [0.8056, 0.8810] |
| auroc_maxcos | 0.6915 |
| fpr_at_95tpr_msp | 0.5867 |
| aurc_msp | 0.2605 |
| ece_known_msp_15bins | 0.1002 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.5243 |
| closed_top1_drop_clean_to_context | 0.3057 |
| confusion_increase_clean_to_context | 0.0113 |
| false_reject_increase_clean_to_context | 0.4671 |

## latency_ms

| metric | value |
|---|---|
| median | 32.8900 |
| p95 | 43.1000 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.7618 | 0.6514 | 0.8057 | 0.3086 | 0.0400 | - | - | - |
| context | 156 | 0.2376 | 0.1731 | 0.5000 | 0.7756 | 0.0513 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.0133 | 0.8942 | 0.5200 |
| near-ood | 75 | - | - | - | - | - | 0.1067 | 0.7980 | 0.6533 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.5753 | 0.4200 | 0.5200 | 0.5000 | 0.0800 | ring (4) |
| pants | 50 | 0.5915 | 0.4200 | 0.5000 | 0.5600 | 0.0200 | top (1) |
| shoe | 34 | 0.6786 | 0.5588 | 0.7647 | 0.4412 | 0.0000 | - |
| earrings | 47 | 0.3692 | 0.2553 | 0.6383 | 0.7021 | 0.0426 | necklace (1) |
| necklace | 50 | 0.4507 | 0.3200 | 0.7800 | 0.6800 | 0.0000 | - |
| ring | 50 | 0.6024 | 0.5000 | 0.6000 | 0.4000 | 0.1000 | earrings (3) |
| glasses | 50 | 0.7013 | 0.5400 | 0.8600 | 0.4000 | 0.0600 | earrings (3) |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.0, 0.1] | 20 | 0.0662 | 0.3500 | -0.2838 |
| (0.1, 0.2] | 29 | 0.1466 | 0.2414 | -0.0948 |
| (0.2, 0.3] | 37 | 0.2561 | 0.2162 | 0.0399 |
| (0.3, 0.4] | 31 | 0.3421 | 0.5161 | -0.1740 |
| (0.4, 0.5] | 33 | 0.4463 | 0.6061 | -0.1598 |
| (0.5, 0.6] | 15 | 0.5474 | 0.6667 | -0.1193 |
| (0.6, 0.7] | 20 | 0.6562 | 0.8500 | -0.1938 |
| (0.7, 0.8] | 25 | 0.7490 | 0.8800 | -0.1310 |
| (0.8, 0.9] | 38 | 0.8449 | 0.7632 | 0.0818 |
| (0.9, 1.0] | 83 | 0.9571 | 1.0000 | -0.0429 |

## error-samples (showing 50 of 199 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-001 | clean | top | other | top | 0.2533 | 0.2441 |
| clean-top-004 | clean | top | other | pants | 0.1469 | 0.2069 |
| clean-top-010 | clean | top | other | top | 0.0904 | 0.2334 |
| clean-top-015 | clean | top | other | top | 0.4852 | 0.2416 |
| context-top-001 | context | top | other | pants | 0.0876 | 0.2227 |
| context-top-002 | context | top | other | shoe | 0.2404 | 0.2190 |
| context-top-003 | context | top | other | shoe | 0.1493 | 0.2146 |
| context-top-004 | context | top | other | pants | 0.2353 | 0.2196 |
| context-top-005 | context | top | other | pants | 0.2065 | 0.2390 |
| context-top-006 | context | top | other | pants | 0.1217 | 0.2253 |
| context-top-007 | context | top | other | top | 0.1349 | 0.2289 |
| context-top-008 | context | top | other | shoe | 0.2606 | 0.2231 |
| context-top-009 | context | top | other | earrings | 0.3200 | 0.2181 |
| context-top-010 | context | top | other | ring | 0.4768 | 0.2326 |
| context-top-011 | context | top | other | ring | 0.1625 | 0.2094 |
| context-top-012 | context | top | other | shoe | 0.0340 | 0.2221 |
| context-top-013 | context | top | other | shoe | 0.3985 | 0.2368 |
| context-top-014 | context | top | ring | ring | 0.8347 | 0.2407 |
| context-top-015 | context | top | ring | ring | 0.8305 | 0.2393 |
| context-top-016 | context | top | other | ring | 0.3956 | 0.2339 |
| context-top-017 | context | top | ring | ring | 0.8334 | 0.2437 |
| context-top-018 | context | top | other | ring | 0.4153 | 0.2337 |
| context-top-019 | context | top | other | ring | 0.5224 | 0.2449 |
| context-top-020 | context | top | ring | ring | 0.8189 | 0.2405 |
| context-top-021 | context | top | other | ring | 0.3037 | 0.2336 |
| context-top-022 | context | top | other | ring | 0.5177 | 0.2336 |
| context-top-023 | context | top | other | top | 0.2150 | 0.2159 |
| context-top-024 | context | top | other | shoe | 0.3396 | 0.2446 |
| context-top-025 | context | top | other | glasses | 0.0977 | 0.2375 |
| clean-pants-003 | clean | pants | other | necklace | 0.3262 | 0.2548 |
| clean-pants-005 | clean | pants | other | top | 0.0459 | 0.2589 |
| clean-pants-007 | clean | pants | other | ring | 0.0112 | 0.2206 |
| clean-pants-008 | clean | pants | other | top | 0.2594 | 0.2354 |
| clean-pants-009 | clean | pants | other | top | 0.1766 | 0.2378 |
| clean-pants-010 | clean | pants | other | ring | 0.0114 | 0.2164 |
| clean-pants-013 | clean | pants | other | top | 0.3134 | 0.2577 |
| context-pants-001 | context | pants | other | pants | 0.3049 | 0.2306 |
| context-pants-002 | context | pants | other | top | 0.4069 | 0.2488 |
| context-pants-003 | context | pants | other | shoe | 0.2858 | 0.2366 |
| context-pants-005 | context | pants | other | top | 0.3768 | 0.2366 |
| context-pants-006 | context | pants | other | shoe | 0.2544 | 0.2457 |
| context-pants-007 | context | pants | other | shoe | 0.2331 | 0.2162 |
| context-pants-008 | context | pants | other | shoe | 0.1985 | 0.2257 |
| context-pants-009 | context | pants | other | top | 0.2828 | 0.2374 |
| context-pants-010 | context | pants | other | glasses | 0.3514 | 0.2354 |
| context-pants-011 | context | pants | other | pants | 0.3475 | 0.2460 |
| context-pants-013 | context | pants | other | top | 0.2617 | 0.2587 |
| context-pants-014 | context | pants | other | glasses | 0.1304 | 0.2353 |
| context-pants-015 | context | pants | top | top | 0.8349 | 0.2913 |
| context-pants-016 | context | pants | other | pants | 0.0845 | 0.2275 |
