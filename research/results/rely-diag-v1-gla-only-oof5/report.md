# Report: rely-diag-v1-gla-only-oof5

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.5793 |
| known_macro_f1_ci95 | [0.5223, 0.6280] |
| known_accept_accuracy | 0.4381 |
| known_false_reject_rate | 0.5166 |
| known_confusion_rate | 0.0453 |
| unknown_false_accept_rate | 0.0733 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6586 |
| auroc_msp | 0.7506 |
| auroc_msp_ci95 | [0.7048, 0.7945] |
| auroc_knownness | 0.8452 |
| auroc_knownness_ci95 | [0.8058, 0.8794] |
| fpr_at_95tpr_knownness | 0.6067 |
| aurc_knownness | 0.2589 |
| auroc_maxcos | 0.6915 |
| fpr_at_95tpr_msp | 0.8667 |
| aurc_msp | 0.2866 |
| ece_known_msp_15bins | 0.0692 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.6427 |
| closed_top1_drop_clean_to_context | 0.3121 |
| confusion_increase_clean_to_context | 0.0113 |
| false_reject_increase_clean_to_context | 0.5627 |

## latency_ms

| metric | value |
|---|---|
| median | 103.9000 |
| p95 | 157.2700 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.8058 | 0.7086 | 0.8057 | 0.2514 | 0.0400 | - | - | - |
| context | 156 | 0.1631 | 0.1346 | 0.4936 | 0.8141 | 0.0513 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.0267 | 0.8297 | 0.5200 |
| near-ood | 75 | - | - | - | - | - | 0.1200 | 0.6715 | 0.6933 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.5556 | 0.4000 | 0.5200 | 0.5200 | 0.0800 | ring (4) |
| pants | 50 | 0.5507 | 0.3800 | 0.5000 | 0.6000 | 0.0200 | top (1) |
| shoe | 34 | 0.6545 | 0.5294 | 0.7647 | 0.4706 | 0.0000 | - |
| earrings | 47 | 0.5405 | 0.4255 | 0.6383 | 0.5532 | 0.0213 | ring (1) |
| necklace | 50 | 0.4932 | 0.3600 | 0.7600 | 0.6400 | 0.0000 | - |
| ring | 50 | 0.6024 | 0.5000 | 0.6000 | 0.3600 | 0.1400 | earrings (5) |
| glasses | 50 | 0.6579 | 0.5000 | 0.8600 | 0.4600 | 0.0400 | earrings (2) |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.2, 0.3] | 19 | 0.2533 | 0.3158 | -0.0624 |
| (0.3, 0.4] | 46 | 0.3557 | 0.2174 | 0.1383 |
| (0.4, 0.5] | 43 | 0.4517 | 0.4884 | -0.0367 |
| (0.5, 0.6] | 36 | 0.5438 | 0.5278 | 0.0160 |
| (0.6, 0.7] | 19 | 0.6535 | 0.6316 | 0.0219 |
| (0.7, 0.8] | 32 | 0.7454 | 0.7812 | -0.0359 |
| (0.8, 0.9] | 38 | 0.8633 | 0.7895 | 0.0738 |
| (0.9, 1.0] | 98 | 0.9623 | 0.9694 | -0.0071 |

## error-samples (showing 50 of 197 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-001 | clean | top | other | top | 0.4990 | 0.2441 |
| clean-top-003 | clean | top | other | top | 0.7562 | 0.2913 |
| clean-top-004 | clean | top | other | pants | 0.2761 | 0.2069 |
| clean-top-010 | clean | top | other | top | 0.5270 | 0.2334 |
| clean-top-015 | clean | top | other | top | 0.6133 | 0.2416 |
| context-top-001 | context | top | other | pants | 0.3804 | 0.2227 |
| context-top-002 | context | top | other | shoe | 0.4924 | 0.2190 |
| context-top-003 | context | top | other | shoe | 0.5546 | 0.2146 |
| context-top-004 | context | top | other | pants | 0.7782 | 0.2196 |
| context-top-005 | context | top | other | pants | 0.6853 | 0.2390 |
| context-top-006 | context | top | other | pants | 0.5704 | 0.2253 |
| context-top-007 | context | top | other | top | 0.2275 | 0.2289 |
| context-top-008 | context | top | other | shoe | 0.3466 | 0.2231 |
| context-top-009 | context | top | other | earrings | 0.4779 | 0.2181 |
| context-top-010 | context | top | other | ring | 0.5012 | 0.2326 |
| context-top-011 | context | top | other | ring | 0.3276 | 0.2094 |
| context-top-012 | context | top | other | shoe | 0.3256 | 0.2221 |
| context-top-013 | context | top | other | shoe | 0.4763 | 0.2368 |
| context-top-014 | context | top | ring | ring | 0.9001 | 0.2407 |
| context-top-015 | context | top | ring | ring | 0.8729 | 0.2393 |
| context-top-016 | context | top | other | ring | 0.6338 | 0.2339 |
| context-top-017 | context | top | ring | ring | 0.9054 | 0.2437 |
| context-top-018 | context | top | other | ring | 0.6542 | 0.2337 |
| context-top-019 | context | top | other | ring | 0.5863 | 0.2449 |
| context-top-020 | context | top | ring | ring | 0.8833 | 0.2405 |
| context-top-021 | context | top | other | ring | 0.4328 | 0.2336 |
| context-top-022 | context | top | other | ring | 0.6468 | 0.2336 |
| context-top-023 | context | top | other | top | 0.2522 | 0.2159 |
| context-top-024 | context | top | other | shoe | 0.3595 | 0.2446 |
| context-top-025 | context | top | other | glasses | 0.2076 | 0.2375 |
| clean-pants-003 | clean | pants | other | necklace | 0.5547 | 0.2548 |
| clean-pants-005 | clean | pants | other | top | 0.7478 | 0.2589 |
| clean-pants-007 | clean | pants | other | ring | 0.3778 | 0.2206 |
| clean-pants-008 | clean | pants | other | top | 0.5379 | 0.2354 |
| clean-pants-009 | clean | pants | other | top | 0.2509 | 0.2378 |
| clean-pants-010 | clean | pants | other | ring | 0.3534 | 0.2164 |
| clean-pants-013 | clean | pants | other | top | 0.4483 | 0.2577 |
| context-pants-001 | context | pants | other | pants | 0.3984 | 0.2306 |
| context-pants-002 | context | pants | other | top | 0.4519 | 0.2488 |
| context-pants-003 | context | pants | other | shoe | 0.3587 | 0.2366 |
| context-pants-004 | context | pants | other | pants | 0.6278 | 0.2407 |
| context-pants-005 | context | pants | other | top | 0.5790 | 0.2366 |
| context-pants-006 | context | pants | other | shoe | 0.4352 | 0.2457 |
| context-pants-007 | context | pants | other | shoe | 0.3709 | 0.2162 |
| context-pants-008 | context | pants | other | shoe | 0.2820 | 0.2257 |
| context-pants-009 | context | pants | other | top | 0.3634 | 0.2374 |
| context-pants-010 | context | pants | other | glasses | 0.3998 | 0.2354 |
| context-pants-011 | context | pants | other | pants | 0.3883 | 0.2460 |
| context-pants-013 | context | pants | other | top | 0.4454 | 0.2587 |
| context-pants-014 | context | pants | other | glasses | 0.4693 | 0.2353 |
