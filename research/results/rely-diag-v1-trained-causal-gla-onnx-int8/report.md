# Report: rely-diag-v1-trained-causal-gla-onnx-int8

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.4587 |
| known_macro_f1_ci95 | [0.3998, 0.5098] |
| known_accept_accuracy | 0.3233 |
| known_false_reject_rate | 0.6465 |
| known_confusion_rate | 0.0302 |
| unknown_false_accept_rate | 0.0600 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6586 |
| auroc_msp | 0.7568 |
| auroc_msp_ci95 | [0.7093, 0.7998] |
| auroc_knownness | 0.8513 |
| auroc_knownness_ci95 | [0.8115, 0.8862] |
| fpr_at_95tpr_knownness | 0.5733 |
| aurc_knownness | 0.2798 |
| auroc_maxcos | 0.7218 |
| fpr_at_95tpr_msp | 0.8133 |
| aurc_msp | 0.2987 |
| ece_known_msp_15bins | 0.0522 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.4995 |
| closed_top1_drop_clean_to_context | 0.3121 |
| confusion_increase_clean_to_context | 0.0277 |
| false_reject_increase_clean_to_context | 0.3412 |

## latency_ms

| metric | value |
|---|---|
| median | 31.5400 |
| p95 | 42.7800 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.6451 | 0.4971 | 0.8057 | 0.4857 | 0.0171 | - | - | - |
| context | 156 | 0.1456 | 0.1282 | 0.4936 | 0.8269 | 0.0449 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.0133 | 0.8188 | 0.5467 |
| near-ood | 75 | - | - | - | - | - | 0.1067 | 0.6947 | 0.6000 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.3226 | 0.2000 | 0.5000 | 0.7000 | 0.1000 | ring (5) |
| pants | 50 | 0.5075 | 0.3400 | 0.5200 | 0.6400 | 0.0200 | top (1) |
| shoe | 34 | 0.6296 | 0.5000 | 0.6765 | 0.5000 | 0.0000 | - |
| earrings | 47 | 0.2222 | 0.1277 | 0.4043 | 0.8511 | 0.0213 | ring (1) |
| necklace | 50 | 0.3881 | 0.2600 | 0.8600 | 0.7400 | 0.0000 | - |
| ring | 50 | 0.6118 | 0.5200 | 0.7800 | 0.4400 | 0.0400 | necklace (2) |
| glasses | 50 | 0.5294 | 0.3600 | 0.8600 | 0.6200 | 0.0200 | earrings (1) |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.1, 0.2] | 2 | 0.1923 | 1.0000 | -0.8077 |
| (0.2, 0.3] | 25 | 0.2710 | 0.3200 | -0.0490 |
| (0.3, 0.4] | 41 | 0.3535 | 0.3171 | 0.0364 |
| (0.4, 0.5] | 48 | 0.4545 | 0.4583 | -0.0038 |
| (0.5, 0.6] | 37 | 0.5496 | 0.5135 | 0.0361 |
| (0.6, 0.7] | 30 | 0.6500 | 0.7667 | -0.1166 |
| (0.7, 0.8] | 30 | 0.7537 | 0.7333 | 0.0204 |
| (0.8, 0.9] | 32 | 0.8544 | 0.9062 | -0.0518 |
| (0.9, 1.0] | 86 | 0.9536 | 0.9302 | 0.0234 |

## error-samples (showing 50 of 233 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-001 | clean | top | other | top | 0.3693 | 0.1424 |
| clean-top-002 | clean | top | other | top | 0.7782 | 0.1579 |
| clean-top-003 | clean | top | other | necklace | 0.3801 | 0.1515 |
| clean-top-004 | clean | top | other | top | 0.2454 | 0.1356 |
| clean-top-006 | clean | top | other | top | 0.7867 | 0.1078 |
| clean-top-007 | clean | top | other | top | 0.8086 | 0.1183 |
| clean-top-008 | clean | top | other | top | 0.8740 | 0.1093 |
| clean-top-010 | clean | top | other | pants | 0.4948 | 0.1188 |
| clean-top-013 | clean | top | other | top | 0.8295 | 0.1421 |
| clean-top-014 | clean | top | other | top | 0.7849 | 0.1407 |
| clean-top-015 | clean | top | other | top | 0.4702 | 0.1806 |
| clean-top-016 | clean | top | other | top | 0.6150 | 0.1147 |
| clean-top-017 | clean | top | other | top | 0.9469 | 0.1625 |
| clean-top-021 | clean | top | other | top | 0.6787 | 0.1191 |
| clean-top-022 | clean | top | other | top | 0.6719 | 0.1354 |
| context-top-001 | context | top | other | pants | 0.3026 | 0.1617 |
| context-top-002 | context | top | other | shoe | 0.4543 | 0.1789 |
| context-top-003 | context | top | other | shoe | 0.4652 | 0.1727 |
| context-top-004 | context | top | other | pants | 0.7024 | 0.1469 |
| context-top-005 | context | top | other | pants | 0.5505 | 0.1834 |
| context-top-006 | context | top | other | pants | 0.4587 | 0.1750 |
| context-top-007 | context | top | other | top | 0.1940 | 0.1645 |
| context-top-008 | context | top | other | ring | 0.3052 | 0.1637 |
| context-top-009 | context | top | other | earrings | 0.4263 | 0.1643 |
| context-top-010 | context | top | other | ring | 0.6957 | 0.1812 |
| context-top-011 | context | top | other | ring | 0.5167 | 0.1447 |
| context-top-012 | context | top | other | shoe | 0.2924 | 0.1720 |
| context-top-013 | context | top | other | shoe | 0.3803 | 0.1665 |
| context-top-014 | context | top | ring | ring | 0.9177 | 0.2076 |
| context-top-015 | context | top | ring | ring | 0.9466 | 0.2013 |
| context-top-016 | context | top | other | ring | 0.7262 | 0.1902 |
| context-top-017 | context | top | ring | ring | 0.9492 | 0.1862 |
| context-top-018 | context | top | other | ring | 0.8105 | 0.1781 |
| context-top-019 | context | top | ring | ring | 0.7822 | 0.1898 |
| context-top-020 | context | top | ring | ring | 0.9368 | 0.2045 |
| context-top-021 | context | top | other | ring | 0.5413 | 0.1889 |
| context-top-022 | context | top | other | ring | 0.7990 | 0.1754 |
| context-top-023 | context | top | other | top | 0.2416 | 0.1700 |
| context-top-024 | context | top | other | shoe | 0.3349 | 0.2083 |
| context-top-025 | context | top | other | necklace | 0.2008 | 0.1937 |
| clean-pants-003 | clean | pants | other | necklace | 0.6381 | 0.1626 |
| clean-pants-004 | clean | pants | other | pants | 0.7778 | 0.1278 |
| clean-pants-005 | clean | pants | other | top | 0.4925 | 0.1097 |
| clean-pants-007 | clean | pants | other | ring | 0.5520 | 0.1577 |
| clean-pants-008 | clean | pants | other | top | 0.4432 | 0.1210 |
| clean-pants-009 | clean | pants | other | ring | 0.2909 | 0.1392 |
| clean-pants-010 | clean | pants | other | ring | 0.5253 | 0.1481 |
| clean-pants-013 | clean | pants | other | ring | 0.3651 | 0.1621 |
| clean-pants-014 | clean | pants | other | pants | 0.7637 | 0.1659 |
| context-pants-001 | context | pants | other | pants | 0.3219 | 0.1564 |
