# Report: rely-diag-v1-causal-gla-oof5

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.5894 |
| known_macro_f1_ci95 | [0.5335, 0.6389] |
| known_accept_accuracy | 0.4532 |
| known_false_reject_rate | 0.4924 |
| known_confusion_rate | 0.0544 |
| unknown_false_accept_rate | 0.0667 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6103 |
| auroc_msp | 0.7706 |
| auroc_msp_ci95 | [0.7273, 0.8120] |
| auroc_knownness | 0.8461 |
| auroc_knownness_ci95 | [0.8085, 0.8818] |
| fpr_at_95tpr_knownness | 0.5600 |
| aurc_knownness | 0.2781 |
| auroc_maxcos | 0.6808 |
| fpr_at_95tpr_msp | 0.8333 |
| aurc_msp | 0.2948 |
| ece_known_msp_15bins | 0.0800 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.5170 |
| closed_top1_drop_clean_to_context | 0.3177 |
| confusion_increase_clean_to_context | 0.0063 |
| false_reject_increase_clean_to_context | 0.4871 |

## latency_ms

| metric | value |
|---|---|
| median | 311.7100 |
| p95 | 471.8200 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.7831 | 0.6857 | 0.7600 | 0.2629 | 0.0514 | - | - | - |
| context | 156 | 0.2662 | 0.1923 | 0.4423 | 0.7500 | 0.0577 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.0133 | 0.8261 | 0.5467 |
| near-ood | 75 | - | - | - | - | - | 0.1200 | 0.7150 | 0.5733 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.5278 | 0.3800 | 0.4600 | 0.5400 | 0.0800 | ring (3) |
| pants | 50 | 0.5915 | 0.4200 | 0.5600 | 0.5400 | 0.0400 | top (2) |
| shoe | 34 | 0.6316 | 0.5294 | 0.6471 | 0.4706 | 0.0000 | - |
| earrings | 47 | 0.5672 | 0.4043 | 0.4894 | 0.4468 | 0.1489 | necklace (5) |
| necklace | 50 | 0.4878 | 0.4000 | 0.6400 | 0.6000 | 0.0000 | - |
| ring | 50 | 0.5641 | 0.4400 | 0.6000 | 0.4600 | 0.1000 | necklace (3) |
| glasses | 50 | 0.7561 | 0.6200 | 0.8800 | 0.3800 | 0.0000 | - |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.2, 0.3] | 34 | 0.2585 | 0.1471 | 0.1115 |
| (0.3, 0.4] | 51 | 0.3499 | 0.2745 | 0.0754 |
| (0.4, 0.5] | 45 | 0.4501 | 0.4444 | 0.0057 |
| (0.5, 0.6] | 41 | 0.5472 | 0.5610 | -0.0138 |
| (0.6, 0.7] | 25 | 0.6462 | 0.4800 | 0.1662 |
| (0.7, 0.8] | 34 | 0.7491 | 0.8824 | -0.1332 |
| (0.8, 0.9] | 39 | 0.8553 | 0.9231 | -0.0678 |
| (0.9, 1.0] | 62 | 0.9438 | 1.0000 | -0.0562 |

## error-samples (showing 50 of 191 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-001 | clean | top | other | top | 0.4932 | 0.2441 |
| clean-top-002 | clean | top | other | glasses | 0.2910 | 0.2493 |
| clean-top-004 | clean | top | other | pants | 0.3805 | 0.2134 |
| clean-top-007 | clean | top | other | top | 0.8515 | 0.2719 |
| clean-top-010 | clean | top | other | pants | 0.5411 | 0.2356 |
| clean-top-015 | clean | top | other | top | 0.5711 | 0.2412 |
| context-top-001 | context | top | other | shoe | 0.4531 | 0.2241 |
| context-top-002 | context | top | other | shoe | 0.6239 | 0.2264 |
| context-top-003 | context | top | other | pants | 0.3564 | 0.2275 |
| context-top-004 | context | top | other | pants | 0.3588 | 0.2196 |
| context-top-005 | context | top | other | pants | 0.5568 | 0.2352 |
| context-top-006 | context | top | other | shoe | 0.4455 | 0.2233 |
| context-top-007 | context | top | other | shoe | 0.4527 | 0.2406 |
| context-top-008 | context | top | other | top | 0.3218 | 0.2285 |
| context-top-009 | context | top | other | earrings | 0.2664 | 0.2238 |
| context-top-010 | context | top | glasses | glasses | 0.5764 | 0.2494 |
| context-top-011 | context | top | other | shoe | 0.2745 | 0.2264 |
| context-top-012 | context | top | other | shoe | 0.3900 | 0.2192 |
| context-top-013 | context | top | other | shoe | 0.2662 | 0.2223 |
| context-top-014 | context | top | other | ring | 0.5841 | 0.2248 |
| context-top-015 | context | top | other | ring | 0.5000 | 0.2351 |
| context-top-016 | context | top | other | shoe | 0.2594 | 0.2316 |
| context-top-017 | context | top | other | ring | 0.3947 | 0.2301 |
| context-top-018 | context | top | other | ring | 0.2239 | 0.2283 |
| context-top-019 | context | top | ring | ring | 0.6251 | 0.2443 |
| context-top-020 | context | top | ring | ring | 0.8096 | 0.2390 |
| context-top-021 | context | top | ring | ring | 0.6480 | 0.2420 |
| context-top-022 | context | top | other | ring | 0.6173 | 0.2373 |
| context-top-023 | context | top | other | shoe | 0.3165 | 0.2250 |
| context-top-024 | context | top | other | shoe | 0.3943 | 0.2461 |
| context-top-025 | context | top | other | pants | 0.2207 | 0.2428 |
| clean-pants-003 | clean | pants | other | necklace | 0.5317 | 0.2548 |
| clean-pants-005 | clean | pants | other | top | 0.6591 | 0.2564 |
| clean-pants-007 | clean | pants | other | shoe | 0.4043 | 0.2249 |
| clean-pants-008 | clean | pants | other | earrings | 0.2260 | 0.2212 |
| clean-pants-009 | clean | pants | other | top | 0.2565 | 0.2326 |
| clean-pants-010 | clean | pants | other | shoe | 0.3089 | 0.2195 |
| clean-pants-013 | clean | pants | other | pants | 0.3312 | 0.2512 |
| context-pants-001 | context | pants | other | glasses | 0.2238 | 0.2424 |
| context-pants-002 | context | pants | other | top | 0.6134 | 0.2558 |
| context-pants-003 | context | pants | other | pants | 0.3511 | 0.2360 |
| context-pants-005 | context | pants | other | top | 0.5610 | 0.2419 |
| context-pants-006 | context | pants | other | shoe | 0.3314 | 0.2387 |
| context-pants-007 | context | pants | other | glasses | 0.2344 | 0.2171 |
| context-pants-008 | context | pants | other | shoe | 0.2580 | 0.2228 |
| context-pants-009 | context | pants | other | top | 0.3035 | 0.2343 |
| context-pants-010 | context | pants | other | necklace | 0.3075 | 0.2319 |
| context-pants-011 | context | pants | other | pants | 0.4987 | 0.2503 |
| context-pants-013 | context | pants | top | top | 0.5640 | 0.2594 |
| context-pants-014 | context | pants | other | shoe | 0.3791 | 0.2263 |
