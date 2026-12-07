# Failure Attribution Summary

- Annotations: `research\results\baselines_2026\failure_diagnosis_128f\disagreement_cases.jsonl` (`33` cases)
- Reference: `Full` | Min evidence tokens: `1`

## `Reference=OK, Method=Bad` Breakdown

| Method | Total | Evidence Dropped | Evidence ViT-Cached | Retained Still Wrong | Global/Unannotated | Missing Trace |
|---|---:|---:|---:|---:|---:|---:|
| `Stream50` | 2 | 0 | 0 | 2 | 0 | 0 |
| `Stream25` | 6 | 0 | 0 | 5 | 1 | 0 |
| `Unif25` | 5 | 0 | 0 | 3 | 2 | 0 |
| `STC_g50` | 4 | 0 | 4 | 0 | 0 | 0 |
| `STC_g25` | 11 | 0 | 7 | 0 | 4 | 0 |
| `STC_PO25` | 8 | 0 | 0 | 6 | 2 | 0 |

> **Methodological Scope (#78/#79)**: `retained_still_wrong` only verifies every annotated span has `>= min_evidence_tokens` in its temporal grids (not spatial region coverage). `evidence_vit_cached` checks temporal overlap (`any(t not in vit_encoded_tgrids)`), which is not causal proof of caching error without a fixed-prune-index cache-off intervention.

