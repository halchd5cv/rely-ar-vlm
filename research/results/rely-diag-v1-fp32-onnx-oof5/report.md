# Report: rely-diag-v1-fp32-onnx-oof5

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.6053 |
| known_macro_f1_ci95 | [0.5478, 0.6549] |
| known_accept_accuracy | 0.4985 |
| known_false_reject_rate | 0.4169 |
| known_confusion_rate | 0.0846 |
| unknown_false_accept_rate | 0.0600 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6556 |
| auroc_msp | 0.7935 |
| auroc_msp_ci95 | [0.7484, 0.8323] |
| auroc_knownness | 0.8982 |
| auroc_knownness_ci95 | [0.8652, 0.9281] |
| fpr_at_95tpr_knownness | 0.4133 |
| aurc_knownness | 0.2562 |
| auroc_maxcos | 0.8303 |
| fpr_at_95tpr_msp | 0.8067 |
| aurc_msp | 0.2693 |
| ece_known_msp_15bins | 0.0714 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.4650 |
| closed_top1_drop_clean_to_context | 0.2215 |
| confusion_increase_clean_to_context | 0.0582 |
| false_reject_increase_clean_to_context | 0.3390 |

## latency_ms

| metric | value |
|---|---|
| median | 53.7900 |
| p95 | 102.9500 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.7795 | 0.6857 | 0.7600 | 0.2571 | 0.0571 | - | - | - |
| context | 156 | 0.3146 | 0.2885 | 0.5385 | 0.5962 | 0.1154 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.0133 | 0.8586 | 0.4133 |
| near-ood | 75 | - | - | - | - | - | 0.1067 | 0.7283 | 0.4133 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.5352 | 0.3800 | 0.5000 | 0.5600 | 0.0600 | pants (2) |
| pants | 50 | 0.5676 | 0.4200 | 0.5600 | 0.5400 | 0.0400 | top (2) |
| shoe | 34 | 0.6909 | 0.5588 | 0.7059 | 0.4412 | 0.0000 | - |
| earrings | 47 | 0.3667 | 0.2340 | 0.3404 | 0.3191 | 0.4468 | necklace (12) |
| necklace | 50 | 0.7379 | 0.7600 | 0.8600 | 0.2200 | 0.0200 | earrings (1) |
| ring | 50 | 0.6809 | 0.6400 | 0.7200 | 0.3400 | 0.0200 | necklace (1) |
| glasses | 50 | 0.6579 | 0.5000 | 0.9000 | 0.5000 | 0.0000 | - |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.1, 0.2] | 1 | 0.1989 | 0.0000 | 0.1989 |
| (0.2, 0.3] | 23 | 0.2618 | 0.0870 | 0.1748 |
| (0.3, 0.4] | 31 | 0.3493 | 0.2903 | 0.0590 |
| (0.4, 0.5] | 49 | 0.4486 | 0.4490 | -0.0004 |
| (0.5, 0.6] | 30 | 0.5486 | 0.4667 | 0.0820 |
| (0.6, 0.7] | 29 | 0.6545 | 0.7586 | -0.1041 |
| (0.7, 0.8] | 27 | 0.7530 | 0.6667 | 0.0863 |
| (0.8, 0.9] | 46 | 0.8537 | 0.8696 | -0.0159 |
| (0.9, 1.0] | 95 | 0.9556 | 0.9474 | 0.0082 |

## error-samples (showing 50 of 175 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-001 | clean | top | other | top | 0.6942 | 0.1652 |
| clean-top-004 | clean | top | other | necklace | 0.3867 | 0.1588 |
| clean-top-006 | clean | top | other | top | 0.4905 | 0.0507 |
| clean-top-010 | clean | top | other | pants | 0.5884 | 0.0612 |
| clean-top-015 | clean | top | other | pants | 0.2708 | 0.1063 |
| clean-top-021 | clean | top | other | top | 0.6408 | 0.0766 |
| clean-top-022 | clean | top | other | pants | 0.5771 | 0.0821 |
| context-top-001 | context | top | other | glasses | 0.3005 | 0.1256 |
| context-top-002 | context | top | other | shoe | 0.4227 | 0.1274 |
| context-top-003 | context | top | other | pants | 0.3525 | 0.1219 |
| context-top-004 | context | top | pants | pants | 0.7854 | 0.1370 |
| context-top-005 | context | top | other | pants | 0.5402 | 0.1298 |
| context-top-006 | context | top | other | pants | 0.4669 | 0.1214 |
| context-top-008 | context | top | other | pants | 0.3602 | 0.1048 |
| context-top-009 | context | top | other | top | 0.3731 | 0.1097 |
| context-top-010 | context | top | other | glasses | 0.3940 | 0.1192 |
| context-top-011 | context | top | other | glasses | 0.4126 | 0.0940 |
| context-top-012 | context | top | other | pants | 0.2883 | 0.1455 |
| context-top-013 | context | top | other | earrings | 0.2516 | 0.0963 |
| context-top-014 | context | top | other | pants | 0.2282 | 0.1393 |
| context-top-015 | context | top | other | pants | 0.2421 | 0.1504 |
| context-top-016 | context | top | other | ring | 0.2713 | 0.1377 |
| context-top-017 | context | top | ring | ring | 0.5615 | 0.1341 |
| context-top-018 | context | top | other | pants | 0.2252 | 0.1115 |
| context-top-019 | context | top | other | pants | 0.3312 | 0.1247 |
| context-top-020 | context | top | other | ring | 0.4369 | 0.1443 |
| context-top-021 | context | top | other | pants | 0.2832 | 0.1219 |
| context-top-022 | context | top | other | pants | 0.2599 | 0.1350 |
| context-top-023 | context | top | other | top | 0.3259 | 0.1206 |
| context-top-024 | context | top | pants | pants | 0.8569 | 0.1753 |
| context-top-025 | context | top | other | top | 0.3676 | 0.1342 |
| clean-pants-003 | clean | pants | other | earrings | 0.4816 | 0.1456 |
| clean-pants-005 | clean | pants | other | necklace | 0.2854 | 0.0741 |
| clean-pants-007 | clean | pants | other | earrings | 0.2772 | 0.0592 |
| clean-pants-008 | clean | pants | other | top | 0.5769 | 0.1056 |
| clean-pants-009 | clean | pants | other | top | 0.2742 | 0.0812 |
| clean-pants-010 | clean | pants | other | earrings | 0.2946 | 0.0809 |
| clean-pants-013 | clean | pants | other | top | 0.5094 | 0.0975 |
| context-pants-001 | context | pants | other | top | 0.4377 | 0.1317 |
| context-pants-002 | context | pants | other | top | 0.4538 | 0.1450 |
| context-pants-003 | context | pants | other | shoe | 0.4359 | 0.1603 |
| context-pants-004 | context | pants | other | top | 0.4534 | 0.1476 |
| context-pants-005 | context | pants | top | top | 0.7954 | 0.1569 |
| context-pants-006 | context | pants | other | shoe | 0.3295 | 0.1738 |
| context-pants-007 | context | pants | other | shoe | 0.3774 | 0.1229 |
| context-pants-008 | context | pants | other | top | 0.2348 | 0.1192 |
| context-pants-009 | context | pants | other | pants | 0.4186 | 0.1721 |
| context-pants-011 | context | pants | other | pants | 0.4350 | 0.1762 |
| context-pants-013 | context | pants | other | top | 0.5190 | 0.1611 |
| context-pants-014 | context | pants | other | shoe | 0.4220 | 0.1420 |
