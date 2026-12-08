# Step 2B (`128f @ 0.25`) Symmetric Dedup Report

- **Input Hash Parity (`input_sha256_16`)**: `96 / 96`
- **Same-round Candidate Check**: vs Archived Run 24: max_logit_diff=0.000000, pred_flips=0 ([])
- **Accuracy**: `forward` = `47/96` (`0.4896`) vs `symmetric` = `45/96` (`0.4688`), net `-2`
- **Selection Jaccard & Replacement Rate (#90)**: mean Jaccard = `0.5052`, mean one-sided replacement `(1-J)/(1+J)` = `33.30%`
- **GT Margin Delta (`sym - fwd`)**: mean = `-0.0755`
- **Timing (`select / forward / wall` ms)**: `fwd` = `49.88 / 553.32 / 786.90` vs `sym` = `57.76 / 563.85 / 790.83`
- **6x10 Grid Row Distribution (`y=0..5`, 90 questions)**: `fwd` = `[14319, 14481, 14979, 13821, 18087, 10713]` | `sym` = `[12291, 16509, 14319, 14481, 16977, 11823]`
- **0->1 Gained (1)**: `[('815-1', 'A', 'B', 0.0, 0.125)]`
- **1->0 Lost (3)**: `[('875-2', 'A', 'B', 0.0, -0.25), ('646-3', 'D', 'C', 0.5, -0.125), ('788-1', 'C', 'A', 0.125, -0.125)]`
