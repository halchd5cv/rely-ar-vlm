# Report: rely-diag-v1-fp32-onnx-service

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.5699 |
| known_macro_f1_ci95 | [0.5147, 0.6186] |
| known_accept_accuracy | 0.4713 |
| known_false_reject_rate | 0.4411 |
| known_confusion_rate | 0.0876 |
| unknown_false_accept_rate | 0.0533 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6616 |
| auroc_msp | 0.7923 |
| auroc_msp_ci95 | [0.7506, 0.8325] |
| auroc_knownness | 0.9096 |
| auroc_knownness_ci95 | [0.8791, 0.9363] |
| fpr_at_95tpr_knownness | 0.3267 |
| aurc_knownness | 0.2560 |
| auroc_maxcos | 0.8303 |
| fpr_at_95tpr_msp | 0.7467 |
| aurc_msp | 0.2707 |
| ece_known_msp_15bins | 0.0650 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.4425 |
| closed_top1_drop_clean_to_context | 0.1966 |
| confusion_increase_clean_to_context | 0.0404 |
| false_reject_increase_clean_to_context | 0.3297 |

## latency_ms

| metric | value |
|---|---|
| median | 48.3800 |
| p95 | 66.4000 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.7364 | 0.6457 | 0.7543 | 0.2857 | 0.0686 | - | - | - |
| context | 156 | 0.2939 | 0.2756 | 0.5577 | 0.6154 | 0.1090 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.0133 | 0.8572 | 0.2667 |
| near-ood | 75 | - | - | - | - | - | 0.0933 | 0.7273 | 0.3867 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.4478 | 0.3000 | 0.4800 | 0.6400 | 0.0600 | pants (2) |
| pants | 50 | 0.5676 | 0.4200 | 0.5600 | 0.5400 | 0.0400 | top (2) |
| shoe | 34 | 0.6667 | 0.5294 | 0.6471 | 0.4706 | 0.0000 | - |
| earrings | 47 | 0.2222 | 0.1277 | 0.2766 | 0.4043 | 0.4681 | necklace (11) |
| necklace | 50 | 0.7573 | 0.7800 | 0.9200 | 0.2000 | 0.0200 | earrings (1) |
| ring | 50 | 0.6526 | 0.6200 | 0.8000 | 0.3600 | 0.0200 | necklace (1) |
| glasses | 50 | 0.6753 | 0.5200 | 0.9200 | 0.4800 | 0.0000 | - |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.2, 0.3] | 16 | 0.2682 | 0.2500 | 0.0182 |
| (0.3, 0.4] | 29 | 0.3438 | 0.1724 | 0.1713 |
| (0.4, 0.5] | 42 | 0.4521 | 0.4286 | 0.0235 |
| (0.5, 0.6] | 33 | 0.5478 | 0.5758 | -0.0280 |
| (0.6, 0.7] | 25 | 0.6540 | 0.6000 | 0.0540 |
| (0.7, 0.8] | 18 | 0.7581 | 0.5556 | 0.2026 |
| (0.8, 0.9] | 37 | 0.8588 | 0.6757 | 0.1831 |
| (0.9, 1.0] | 131 | 0.9628 | 0.9389 | 0.0238 |

## error-samples (showing 50 of 183 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-001 | clean | top | other | top | 0.7360 | 0.1652 |
| clean-top-004 | clean | top | other | necklace | 0.4313 | 0.1588 |
| clean-top-006 | clean | top | other | top | 0.4816 | 0.0507 |
| clean-top-007 | clean | top | other | top | 0.8876 | 0.0650 |
| clean-top-008 | clean | top | other | top | 0.8647 | 0.0557 |
| clean-top-010 | clean | top | other | pants | 0.6640 | 0.0612 |
| clean-top-015 | clean | top | other | pants | 0.3065 | 0.1063 |
| clean-top-016 | clean | top | other | top | 0.6616 | 0.0792 |
| clean-top-021 | clean | top | other | top | 0.6566 | 0.0766 |
| clean-top-022 | clean | top | other | pants | 0.6200 | 0.0821 |
| context-top-001 | context | top | other | glasses | 0.3162 | 0.1256 |
| context-top-002 | context | top | other | shoe | 0.4106 | 0.1274 |
| context-top-003 | context | top | other | pants | 0.4308 | 0.1219 |
| context-top-004 | context | top | pants | pants | 0.8653 | 0.1370 |
| context-top-005 | context | top | other | pants | 0.7251 | 0.1298 |
| context-top-006 | context | top | other | pants | 0.5611 | 0.1214 |
| context-top-007 | context | top | other | top | 0.6506 | 0.1333 |
| context-top-008 | context | top | other | pants | 0.4259 | 0.1048 |
| context-top-009 | context | top | other | top | 0.4135 | 0.1097 |
| context-top-010 | context | top | other | glasses | 0.4487 | 0.1192 |
| context-top-011 | context | top | other | glasses | 0.4526 | 0.0940 |
| context-top-012 | context | top | other | pants | 0.3512 | 0.1455 |
| context-top-013 | context | top | other | pants | 0.3090 | 0.0963 |
| context-top-014 | context | top | other | pants | 0.2486 | 0.1393 |
| context-top-015 | context | top | other | pants | 0.2603 | 0.1504 |
| context-top-016 | context | top | other | necklace | 0.3037 | 0.1377 |
| context-top-017 | context | top | ring | ring | 0.6130 | 0.1341 |
| context-top-018 | context | top | other | pants | 0.2776 | 0.1115 |
| context-top-019 | context | top | other | pants | 0.3595 | 0.1247 |
| context-top-020 | context | top | other | ring | 0.5968 | 0.1443 |
| context-top-021 | context | top | other | pants | 0.3245 | 0.1219 |
| context-top-022 | context | top | other | pants | 0.3373 | 0.1350 |
| context-top-023 | context | top | other | top | 0.3548 | 0.1206 |
| context-top-024 | context | top | pants | pants | 0.9002 | 0.1753 |
| context-top-025 | context | top | other | pants | 0.3986 | 0.1342 |
| clean-pants-003 | clean | pants | other | earrings | 0.3770 | 0.1456 |
| clean-pants-005 | clean | pants | other | necklace | 0.3305 | 0.0741 |
| clean-pants-007 | clean | pants | other | ring | 0.2364 | 0.0592 |
| clean-pants-008 | clean | pants | other | top | 0.5808 | 0.1056 |
| clean-pants-009 | clean | pants | other | top | 0.3302 | 0.0812 |
| clean-pants-010 | clean | pants | other | earrings | 0.2551 | 0.0809 |
| clean-pants-013 | clean | pants | other | top | 0.5446 | 0.0975 |
| context-pants-001 | context | pants | other | top | 0.4874 | 0.1317 |
| context-pants-002 | context | pants | other | top | 0.4871 | 0.1450 |
| context-pants-003 | context | pants | other | shoe | 0.4177 | 0.1603 |
| context-pants-004 | context | pants | other | top | 0.4693 | 0.1476 |
| context-pants-005 | context | pants | top | top | 0.8438 | 0.1569 |
| context-pants-006 | context | pants | other | shoe | 0.3070 | 0.1738 |
| context-pants-007 | context | pants | other | shoe | 0.3753 | 0.1229 |
| context-pants-008 | context | pants | other | top | 0.2817 | 0.1192 |
