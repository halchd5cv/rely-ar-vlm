# Report: rely-diag-v1-causal-gla-zerofit

n = 481（已知 331 / 未知 150）

## operating_point

| metric | value |
|---|---|
| known_macro_f1 | 0.5652 |
| known_macro_f1_ci95 | [0.5138, 0.6132] |
| known_accept_accuracy | 0.5770 |
| known_false_reject_rate | 0.1450 |
| known_confusion_rate | 0.2779 |
| unknown_false_accept_rate | 0.4400 |

## threshold_free

| metric | value |
|---|---|
| closed_set_top1_accuracy | 0.6042 |
| auroc_msp | 0.7660 |
| auroc_msp_ci95 | [0.7226, 0.8079] |
| auroc_knownness | 0.8315 |
| auroc_knownness_ci95 | [0.7908, 0.8684] |
| fpr_at_95tpr_knownness | 0.6067 |
| aurc_knownness | 0.2847 |
| auroc_maxcos | 0.6808 |
| fpr_at_95tpr_msp | 0.8267 |
| aurc_msp | 0.2985 |
| ece_known_msp_15bins | 0.1286 |

## bias_diagnosis

| metric | value |
|---|---|
| macro_f1_drop_clean_to_context | 0.3972 |
| closed_top1_drop_clean_to_context | 0.3305 |
| confusion_increase_clean_to_context | 0.2139 |
| false_reject_increase_clean_to_context | 0.1622 |

## latency_ms

| metric | value |
|---|---|
| median | 311.7100 |
| p95 | 471.8200 |

## by_domain

| domain | n | macro_f1 | accept_acc | closed_top1 | false_rej | confusion | unk_false_acc | auroc_msp | fpr@95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 175 | 0.7785 | 0.7543 | 0.7600 | 0.0686 | 0.1771 | - | - | - |
| context | 156 | 0.3813 | 0.3782 | 0.4295 | 0.2308 | 0.3910 | - | - | - |
| far-ood | 75 | - | - | - | - | - | 0.3867 | 0.8298 | 0.5600 |
| near-ood | 75 | - | - | - | - | - | 0.4933 | 0.7021 | 0.6533 |

## by_class

| class | n | f1 | accept_acc | closed_top1 | false_rej | confusion | top_confused_as |
|---|---:|---:|---:|---:|---:|---:|---|
| top | 50 | 0.4536 | 0.4400 | 0.4600 | 0.1800 | 0.3800 | ring (7) |
| pants | 50 | 0.5474 | 0.5200 | 0.5600 | 0.3000 | 0.1800 | top (7) |
| shoe | 34 | 0.5479 | 0.5882 | 0.6176 | 0.2647 | 0.1471 | top (2) |
| earrings | 47 | 0.4314 | 0.4681 | 0.5319 | 0.1064 | 0.4255 | necklace (14) |
| necklace | 50 | 0.5079 | 0.6400 | 0.6400 | 0.0800 | 0.2800 | earrings (10) |
| ring | 50 | 0.5934 | 0.5400 | 0.5600 | 0.0600 | 0.4000 | earrings (7) |
| glasses | 50 | 0.8750 | 0.8400 | 0.8600 | 0.0600 | 0.1000 | earrings (2) |

## calibration_bins_known (10 equal-width MSP bins)

| bin | n | mean_conf | accuracy | overconfidence |
|---|---:|---:|---:|---:|
| (0.1, 0.2] | 6 | 0.1940 | 0.0000 | 0.1940 |
| (0.2, 0.3] | 58 | 0.2566 | 0.2759 | -0.0193 |
| (0.3, 0.4] | 62 | 0.3475 | 0.3065 | 0.0410 |
| (0.4, 0.5] | 49 | 0.4534 | 0.5102 | -0.0568 |
| (0.5, 0.6] | 34 | 0.5512 | 0.7353 | -0.1841 |
| (0.6, 0.7] | 28 | 0.6330 | 0.7857 | -0.1527 |
| (0.7, 0.8] | 43 | 0.7470 | 0.9767 | -0.2297 |
| (0.8, 0.9] | 39 | 0.8465 | 1.0000 | -0.1535 |
| (0.9, 1.0] | 12 | 0.9277 | 1.0000 | -0.0723 |

## error-samples (showing 50 of 206 errors)

| id | domain | label | decision | top1 | msp | maxcos |
|---|---|---|---|---|---:|---:|
| clean-top-002 | clean | top | other | glasses | 0.2219 | 0.2493 |
| clean-top-004 | clean | top | pants | pants | 0.3135 | 0.2134 |
| clean-top-010 | clean | top | pants | pants | 0.4410 | 0.2356 |
| context-top-001 | context | top | shoe | shoe | 0.3504 | 0.2241 |
| context-top-002 | context | top | shoe | shoe | 0.4943 | 0.2264 |
| context-top-003 | context | top | pants | pants | 0.3043 | 0.2275 |
| context-top-004 | context | top | pants | pants | 0.2950 | 0.2196 |
| context-top-005 | context | top | pants | pants | 0.4405 | 0.2352 |
| context-top-006 | context | top | other | shoe | 0.3528 | 0.2233 |
| context-top-007 | context | top | shoe | shoe | 0.3596 | 0.2406 |
| context-top-008 | context | top | other | top | 0.2762 | 0.2285 |
| context-top-009 | context | top | earrings | earrings | 0.2384 | 0.2238 |
| context-top-010 | context | top | glasses | glasses | 0.4294 | 0.2494 |
| context-top-011 | context | top | other | shoe | 0.2341 | 0.2264 |
| context-top-012 | context | top | other | shoe | 0.3160 | 0.2192 |
| context-top-013 | context | top | other | shoe | 0.2260 | 0.2223 |
| context-top-014 | context | top | ring | ring | 0.4395 | 0.2248 |
| context-top-015 | context | top | ring | ring | 0.3752 | 0.2351 |
| context-top-016 | context | top | other | shoe | 0.2332 | 0.2316 |
| context-top-017 | context | top | ring | ring | 0.3026 | 0.2301 |
| context-top-018 | context | top | other | ring | 0.1859 | 0.2283 |
| context-top-019 | context | top | ring | ring | 0.4811 | 0.2443 |
| context-top-020 | context | top | ring | ring | 0.6260 | 0.2390 |
| context-top-021 | context | top | ring | ring | 0.4903 | 0.2420 |
| context-top-022 | context | top | ring | ring | 0.4493 | 0.2373 |
| context-top-023 | context | top | shoe | shoe | 0.2652 | 0.2250 |
| context-top-024 | context | top | shoe | shoe | 0.3448 | 0.2461 |
| context-top-025 | context | top | other | pants | 0.1965 | 0.2428 |
| clean-pants-003 | clean | pants | necklace | necklace | 0.4473 | 0.2548 |
| clean-pants-005 | clean | pants | top | top | 0.5262 | 0.2564 |
| clean-pants-007 | clean | pants | other | shoe | 0.3188 | 0.2249 |
| clean-pants-008 | clean | pants | other | earrings | 0.2186 | 0.2212 |
| clean-pants-009 | clean | pants | other | top | 0.2303 | 0.2326 |
| clean-pants-010 | clean | pants | other | shoe | 0.2519 | 0.2195 |
| clean-pants-013 | clean | pants | other | pants | 0.2800 | 0.2512 |
| context-pants-001 | context | pants | other | top | 0.2065 | 0.2424 |
| context-pants-002 | context | pants | top | top | 0.4827 | 0.2558 |
| context-pants-003 | context | pants | other | pants | 0.2976 | 0.2360 |
| context-pants-005 | context | pants | top | top | 0.4487 | 0.2419 |
| context-pants-006 | context | pants | other | shoe | 0.2753 | 0.2387 |
| context-pants-007 | context | pants | other | glasses | 0.1905 | 0.2171 |
| context-pants-008 | context | pants | other | shoe | 0.2363 | 0.2228 |
| context-pants-009 | context | pants | top | top | 0.2682 | 0.2343 |
| context-pants-010 | context | pants | necklace | necklace | 0.2877 | 0.2319 |
| context-pants-013 | context | pants | top | top | 0.4542 | 0.2594 |
| context-pants-014 | context | pants | other | shoe | 0.3145 | 0.2263 |
| context-pants-015 | context | pants | top | top | 0.7431 | 0.2763 |
| context-pants-016 | context | pants | top | top | 0.4105 | 0.2368 |
| context-pants-017 | context | pants | other | top | 0.2940 | 0.2463 |
| context-pants-019 | context | pants | other | shoe | 0.2432 | 0.2292 |
