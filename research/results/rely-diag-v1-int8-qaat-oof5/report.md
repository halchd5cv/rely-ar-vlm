# Report: rely-diag-v1-int8-qaat-oof5

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.4856 |
| known_macro_f1_ci95 | [0.4233, 0.5393] |
| known_accept_accuracy | 0.3474 |
| known_false_reject_rate | 0.6254 |
| known_confusion_rate | 0.0272 |
| unknown_false_accept_rate | 0.0667 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6798 |
| auroc_msp | 0.7454 |
| auroc_msp_ci95 | [0.6972, 0.7888] |
| auroc_knownness | 0.8295 |
| auroc_knownness_ci95 | [0.7867, 0.8670] |
| fpr_at_95tpr_knownness | 0.6133 |
| aurc_knownness | 0.2674 |
| auroc_maxcos | 0.7496 |
| fpr_at_95tpr_msp | 0.7933 |
| aurc_msp | 0.2874 |
| ece_known_msp_15bins | 0.0726 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.5743 |
| closed_top1_drop_clean_to_context | 0.2551 |
| confusion_increase_clean_to_context | 0.0334 |
| false_reject_increase_clean_to_context | 0.4176 |

## latency_ms

| metric | value |
|---|---|
| median | 34.3300 |
| p95 | 49.6500 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.6937 | 0.5600 | 0.8000 | 0.4286 | 0.0114 | - | - | - |
| context | 156 | 0.1194 | 0.1090 | 0.5449 | 0.8462 | 0.0449 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.0133 | 0.8410 | 0.4933 |
| near-ood | 75 | - | - | - | - | - | 0.1200 | 0.6497 | 0.7333 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.4638 | 0.3200 | 0.5800 | 0.6000 | 0.0800 | ring (4) |
| pants | 50 | 0.5507 | 0.3800 | 0.6400 | 0.5800 | 0.0400 | top (2) |
| shoe | 34 | 0.6545 | 0.5294 | 0.6176 | 0.4706 | 0.0000 | - |
| earrings | 47 | 0.1923 | 0.1064 | 0.4255 | 0.8723 | 0.0213 | ring (1) |
| necklace | 50 | 0.4507 | 0.3200 | 0.9200 | 0.6800 | 0.0000 | - |
| ring | 50 | 0.6024 | 0.5000 | 0.7000 | 0.4600 | 0.0400 | necklace (2) |
| glasses | 50 | 0.4848 | 0.3200 | 0.8400 | 0.6800 | 0.0000 | - |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.2, 0.3] | 22 | 0.2727 | 0.3636 | -0.0909 |
| (0.3, 0.4] | 56 | 0.3524 | 0.4107 | -0.0583 |
| (0.4, 0.5] | 42 | 0.4548 | 0.5714 | -0.1166 |
| (0.5, 0.6] | 39 | 0.5483 | 0.5641 | -0.0158 |
| (0.6, 0.7] | 21 | 0.6472 | 0.6667 | -0.0194 |
| (0.7, 0.8] | 18 | 0.7490 | 0.5000 | 0.2490 |
| (0.8, 0.9] | 28 | 0.8610 | 0.8929 | -0.0319 |
| (0.9, 1.0] | 105 | 0.9585 | 0.9524 | 0.0061 |

## error-samples (showing 50 of 226 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-001 | clean | top | other | top | 0.4803 | 0.0824 |
| clean-top-003 | clean | top | other | top | 0.6879 | 0.0869 |
| clean-top-004 | clean | top | other | top | 0.2901 | 0.0440 |
| clean-top-007 | clean | top | other | top | 0.8572 | 0.0451 |
| clean-top-010 | clean | top | other | top | 0.5654 | 0.0397 |
| clean-top-013 | clean | top | other | top | 0.8304 | 0.0721 |
| clean-top-014 | clean | top | other | top | 0.8558 | 0.0704 |
| clean-top-015 | clean | top | other | top | 0.8110 | 0.1116 |
| clean-top-016 | clean | top | other | top | 0.7189 | 0.0579 |
| context-top-001 | context | top | other | pants | 0.3542 | 0.1022 |
| context-top-002 | context | top | other | shoe | 0.3902 | 0.1452 |
| context-top-003 | context | top | other | shoe | 0.4730 | 0.1297 |
| context-top-004 | context | top | other | pants | 0.7967 | 0.1045 |
| context-top-005 | context | top | other | pants | 0.7156 | 0.1189 |
| context-top-006 | context | top | other | pants | 0.6207 | 0.1266 |
| context-top-007 | context | top | other | top | 0.2498 | 0.0884 |
| context-top-008 | context | top | other | shoe | 0.2621 | 0.1360 |
| context-top-009 | context | top | other | top | 0.3616 | 0.1289 |
| context-top-010 | context | top | other | ring | 0.5907 | 0.0892 |
| context-top-011 | context | top | other | ring | 0.3985 | 0.0829 |
| context-top-012 | context | top | other | pants | 0.3839 | 0.0991 |
| context-top-013 | context | top | other | shoe | 0.3741 | 0.0901 |
| context-top-014 | context | top | ring | ring | 0.9256 | 0.1316 |
| context-top-015 | context | top | ring | ring | 0.8850 | 0.1245 |
| context-top-016 | context | top | other | ring | 0.7104 | 0.0893 |
| context-top-017 | context | top | ring | ring | 0.9227 | 0.0963 |
| context-top-018 | context | top | other | ring | 0.7294 | 0.0907 |
| context-top-019 | context | top | other | ring | 0.6786 | 0.1069 |
| context-top-020 | context | top | ring | ring | 0.9007 | 0.1127 |
| context-top-021 | context | top | other | ring | 0.5194 | 0.0856 |
| context-top-022 | context | top | other | ring | 0.7247 | 0.0753 |
| context-top-023 | context | top | other | top | 0.5114 | 0.1151 |
| context-top-024 | context | top | other | pants | 0.3936 | 0.1288 |
| context-top-025 | context | top | other | top | 0.4377 | 0.1403 |
| clean-pants-003 | clean | pants | other | necklace | 0.5794 | 0.1391 |
| clean-pants-005 | clean | pants | other | top | 0.5338 | 0.0071 |
| clean-pants-007 | clean | pants | other | ring | 0.4783 | 0.0992 |
| clean-pants-008 | clean | pants | other | top | 0.5671 | 0.0548 |
| clean-pants-009 | clean | pants | other | top | 0.2143 | 0.0753 |
| clean-pants-010 | clean | pants | other | ring | 0.4558 | 0.0893 |
| clean-pants-013 | clean | pants | other | top | 0.4634 | 0.0869 |
| context-pants-001 | context | pants | other | pants | 0.3582 | 0.1025 |
| context-pants-002 | context | pants | other | top | 0.3933 | 0.1056 |
| context-pants-003 | context | pants | other | top | 0.2699 | 0.1138 |
| context-pants-004 | context | pants | other | pants | 0.6751 | 0.1528 |
| context-pants-005 | context | pants | top | top | 0.7727 | 0.1456 |
| context-pants-006 | context | pants | other | shoe | 0.3062 | 0.0936 |
| context-pants-007 | context | pants | other | shoe | 0.2742 | 0.0804 |
| context-pants-008 | context | pants | other | pants | 0.2491 | 0.1059 |
| context-pants-009 | context | pants | other | top | 0.4028 | 0.1016 |
