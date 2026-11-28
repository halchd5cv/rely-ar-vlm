# Report: rely-diag-v1-fp32-onnx-zeroshot

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.6311 |
| known_macro_f1_ci95 | [0.5752, 0.6805] |
| known_accept_accuracy | 0.5106 |
| known_false_reject_rate | 0.4260 |
| known_confusion_rate | 0.0634 |
| unknown_false_accept_rate | 0.0667 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6767 |
| auroc_msp | 0.9045 |
| auroc_msp_ci95 | [0.8734, 0.9333] |
| auroc_maxcos | 0.7996 |
| fpr_at_95tpr_msp | 0.3200 |
| aurc_msp | 0.2321 |
| ece_known_msp_15bins | 0.0855 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.4996 |
| closed_top1_drop_clean_to_context | 0.2373 |
| confusion_increase_clean_to_context | 0.0497 |
| false_reject_increase_clean_to_context | 0.3946 |

## latency_ms

| metric | value |
|---|---|
| median | 47.8600 |
| p95 | 68.7700 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.8129 | 0.7200 | 0.7886 | 0.2400 | 0.0400 | - | - | - |
| context | 156 | 0.3133 | 0.2756 | 0.5513 | 0.6346 | 0.0897 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.0267 | 0.9364 | 0.2667 |
| near-ood | 75 | - | - | - | - | - | 0.1067 | 0.8727 | 0.3733 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.5405 | 0.4000 | 0.5000 | 0.5600 | 0.0400 | pants (2) |
| pants | 50 | 0.5714 | 0.4400 | 0.5800 | 0.4800 | 0.0800 | top (4) |
| shoe | 34 | 0.6667 | 0.5294 | 0.7059 | 0.4706 | 0.0000 | - |
| earrings | 47 | 0.5507 | 0.4043 | 0.5106 | 0.3830 | 0.2128 | necklace (8) |
| necklace | 50 | 0.7551 | 0.7400 | 0.8800 | 0.2200 | 0.0400 | earrings (2) |
| ring | 50 | 0.6667 | 0.5400 | 0.6600 | 0.4000 | 0.0600 | pants (2) |
| glasses | 50 | 0.6667 | 0.5200 | 0.9000 | 0.4800 | 0.0000 | - |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.0, 0.1] | 14 | 0.0417 | 0.0000 | 0.0417 |
| (0.1, 0.2] | 17 | 0.1563 | 0.4706 | -0.3143 |
| (0.2, 0.3] | 16 | 0.2587 | 0.3125 | -0.0538 |
| (0.3, 0.4] | 18 | 0.3540 | 0.1111 | 0.2429 |
| (0.4, 0.5] | 27 | 0.4564 | 0.4074 | 0.0490 |
| (0.5, 0.6] | 25 | 0.5562 | 0.4800 | 0.0762 |
| (0.6, 0.7] | 26 | 0.6538 | 0.6923 | -0.0386 |
| (0.7, 0.8] | 20 | 0.7480 | 0.8500 | -0.1020 |
| (0.8, 0.9] | 26 | 0.8641 | 0.6538 | 0.2103 |
| (0.9, 1.0] | 142 | 0.9776 | 0.9437 | 0.0339 |

## error-samples (showing 50 of 172 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-001 | clean | top | other | top | 0.6973 | 0.2634 |
| clean-top-004 | clean | top | other | pants | 0.2516 | 0.2505 |
| clean-top-006 | clean | top | other | top | 0.4861 | 0.2576 |
| clean-top-010 | clean | top | other | pants | 0.1918 | 0.2449 |
| clean-top-015 | clean | top | other | pants | 0.3220 | 0.1989 |
| clean-top-022 | clean | top | other | pants | 0.5896 | 0.2957 |
| context-top-001 | context | top | other | glasses | 0.2741 | 0.2140 |
| context-top-002 | context | top | other | pants | 0.2353 | 0.2071 |
| context-top-003 | context | top | other | pants | 0.2628 | 0.1980 |
| context-top-004 | context | top | pants | pants | 0.8993 | 0.2077 |
| context-top-005 | context | top | other | pants | 0.5764 | 0.2058 |
| context-top-006 | context | top | other | pants | 0.3763 | 0.1845 |
| context-top-008 | context | top | other | pants | 0.0921 | 0.1885 |
| context-top-009 | context | top | other | top | 0.1436 | 0.2219 |
| context-top-010 | context | top | other | glasses | 0.5894 | 0.2188 |
| context-top-011 | context | top | other | glasses | 0.5298 | 0.2348 |
| context-top-012 | context | top | other | pants | 0.0432 | 0.2189 |
| context-top-013 | context | top | other | pants | 0.1382 | 0.2065 |
| context-top-014 | context | top | other | pants | 0.3276 | 0.1848 |
| context-top-015 | context | top | other | pants | 0.4301 | 0.1883 |
| context-top-016 | context | top | other | pants | 0.2397 | 0.1904 |
| context-top-017 | context | top | other | ring | 0.3976 | 0.1908 |
| context-top-018 | context | top | other | pants | 0.2574 | 0.2093 |
| context-top-019 | context | top | other | pants | 0.4797 | 0.2172 |
| context-top-020 | context | top | other | ring | 0.4345 | 0.1919 |
| context-top-021 | context | top | other | pants | 0.3819 | 0.2051 |
| context-top-022 | context | top | other | pants | 0.3762 | 0.2071 |
| context-top-023 | context | top | other | top | 0.1832 | 0.2433 |
| context-top-024 | context | top | pants | pants | 0.9734 | 0.2930 |
| context-top-025 | context | top | other | top | 0.2812 | 0.2363 |
| clean-pants-003 | clean | pants | other | necklace | 0.1018 | 0.2364 |
| clean-pants-005 | clean | pants | other | shoe | 0.0205 | 0.2485 |
| clean-pants-007 | clean | pants | other | earrings | 0.0022 | 0.1892 |
| clean-pants-008 | clean | pants | other | top | 0.4731 | 0.2666 |
| clean-pants-009 | clean | pants | other | top | 0.5488 | 0.2371 |
| clean-pants-010 | clean | pants | other | glasses | 0.0031 | 0.1956 |
| clean-pants-013 | clean | pants | top | top | 0.7344 | 0.2610 |
| context-pants-001 | context | pants | other | top | 0.3811 | 0.2460 |
| context-pants-002 | context | pants | other | top | 0.4762 | 0.2407 |
| context-pants-003 | context | pants | other | shoe | 0.2351 | 0.2307 |
| context-pants-004 | context | pants | other | pants | 0.6989 | 0.2440 |
| context-pants-005 | context | pants | top | top | 0.8854 | 0.2447 |
| context-pants-006 | context | pants | other | shoe | 0.2326 | 0.2342 |
| context-pants-007 | context | pants | other | pants | 0.4056 | 0.2084 |
| context-pants-008 | context | pants | other | top | 0.2584 | 0.2166 |
| context-pants-009 | context | pants | other | pants | 0.5315 | 0.2531 |
| context-pants-013 | context | pants | top | top | 0.7403 | 0.2629 |
| context-pants-014 | context | pants | other | shoe | 0.0565 | 0.2209 |
| context-pants-015 | context | pants | top | top | 0.9151 | 0.2854 |
| context-pants-016 | context | pants | other | top | 0.0450 | 0.2436 |
