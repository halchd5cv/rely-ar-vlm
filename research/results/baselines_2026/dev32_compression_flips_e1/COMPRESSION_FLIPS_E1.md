# Experiment E1: Pre- vs Post-Compression Flip Analysis (`dev32`, 96q)

- Scope: `32 dev videos / 96 questions` (zero Run 39 blind data used)
- Near-tie threshold (`top1 - top2` logit gap): `<= 0.50`

## 1. 2x2 Transition Matrices (`512f` Compressed vs `FullVideoNative 512f = 45/96 = 46.9%`)

| Compressed Arm | Acc | `F1->C1` | `F1->C0` (Degrad.) | `F0->C1` (Gain) | `F0->C0` | `F0->C1` / All 96 | `F0->C1` / Full Wrong (51) | Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Candidate (merge_only, 512f)` | `54.2%` | `36` | `9` | `16` | `35` | `16/96 (16.7%)` | `16/51 (31.4%)` | `+7` |
| `Candidate (hard_drop, 512f)` | `51.0%` | `35` | `10` | `14` | `37` | `14/96 (14.6%)` | `14/51 (27.5%)` | `+4` |
| `Uniform (cap1900, 512f)` | `50.0%` | `34` | `11` | `14` | `37` | `14/96 (14.6%)` | `14/51 (27.5%)` | `+3` |
| `STC (gaussian, 512f)` | `50.0%` | `35` | `10` | `13` | `38` | `13/96 (13.5%)` | `13/51 (25.5%)` | `+3` |
| `VideoMemComp (kv1750 det, 512f)` | `41.7%` | `33` | `12` | `7` | `44` | `7/96 (7.3%)` | `7/51 (13.7%)` | `-5` |
| `FluxMem (2,4,0.32 det, 512f)` | `49.0%` | `36` | `9` | `11` | `40` | `11/96 (11.5%)` | `11/51 (21.6%)` | `+2` |

### Frame-Count Context (`128f` vs `512f`)

| Comparison | `A1->B1` | `A1->B0` | `A0->B1` | `A0->B0` | `A0->B1` / All 96 | Net |
|---|---:|---:|---:|---:|---:|---:|
| `128f Full (47/96) -> Cand 0.25 (47/96)` | `43` | `4` | `4` | `45` | `4/96 (4.2%)` | `+0` |
| `128f Full (47/96) -> Uniform 0.25 (42/96)` | `42` | `5` | `0` | `49` | `0/96 (0.0%)` | `-5` |
| `128f Full (47/96) -> 512f Full (45/96)` | `32` | `15` | `13` | `36` | `13/96 (13.5%)` | `-2` |

### Correct counts grouped by Full128 and Full512 correctness

| Full128 | Full512 | N | Candidate | Uniform | STC | VMC | Flux |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 15 | 13 | 11 | 11 | 5 | 9 |
| 0 | 1 | 13 | 5 | 4 | 6 | 5 | 6 |
| 1 | 1 | 32 | 31 | 30 | 29 | 28 | 30 |
| 0 | 0 | 36 | 3 | 3 | 2 | 2 | 2 |

## 2. Cross-Method Consensus & Logit Margins (`Candidate merge_only` vs `Full512`)

- `Full512 = 0` (`51q`) corrected by `[0, 1, 2, 3, 4]` of `{Cand, STC, VMC, Flux}`: `0/4: 33`, `1/4: 5`, `2/4: 3`, `3/4: 4`, `4/4: 6`
- `Full512 = 1` (`45q`) broken by `[0, 1, 2, 3, 4]` of `{Cand, STC, VMC, Flux}`: `0/4: 27`, `1/4: 6`, `2/4: 6`, `3/4: 2`, `4/4: 4`

| Quadrant | N | Full `top1-top2` Med | Cand `top1-top2` Med | Full Near-Tie | Cand Near-Tie | `ΔGT-margin` Med | Zero-tgrid Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F1->C1 (Both Right)` | `36` | `2.125` | `2.312` | `7` | `2` | `+0.000` | `0.000` |
| `F1->C0 (Full Right, Cand Wrong)` | `9` | `0.750` | `0.875` | `4` | `4` | `-2.125` | `0.000` |
| `F0->C1 (Full Wrong, Cand Right)` | `16` | `0.562` | `1.312` | `8` | `4` | `+3.062` | `0.000` |
| `F0->C0 (Both Wrong)` | `35` | `1.125` | `1.375` | `11` | `13` | `-0.375` | `0.000` |

## 3. `128f Full × 512f Full × 512f Candidate` Trajectory Breakdown

- `F0->C1` (`16q`) = `long_context_recovery_candidate` (`128f=1, 512f=0, Cand=1`): **`13`** | `both_full_wrong_compressed_right` (`128f=0, 512f=0, Cand=1`): **`3`**
- `F1->C0` (`9q`) = `both_full_right_compressed_wrong` (`128f=1, 512f=1, Cand=0`): **`1`** | `only_512f_full_right_compressed_wrong` (`128f=0, 512f=1, Cand=0`): **`8`**
- Curated E2-E4 GPU Diagnostic Subset: **`18 videos / 25 flip questions`** (`9 F1->C0 + 16 F0->C1`).

## 4. All `F1->C0` (9q) & `F0->C1` (16q) Questions

| QID | Quadrant | Subgroup (`128f/512f/Cand`) | Task Type | Full->Cand | `ΔGT-margin` | NearTie (F/C) | Other 512f Right |
|---|---|---|---|---|---:|:---:|---|
| `0bwyCF0HteE/792-2` | `f0_c1` | `long_context_recovery_candidate` | `Action Reasoning` | `B->D (gt=D)` | `+1.250` | `Y/N` | `cand_hard,uniform512,stc,flux` |
| `0iED5BojTMI/780-2` | `f0_c1` | `long_context_recovery_candidate` | `Object Recognition` | `C->B (gt=B)` | `+1.500` | `Y/Y` | `-` |
| `1NH5dJ9VRvU/730-1` | `f0_c1` | `both_full_wrong_compressed_right` | `Object Recognition` | `D->B (gt=B)` | `+5.375` | `N/Y` | `uniform512,flux` |
| `1NH5dJ9VRvU/730-2` | `f0_c1` | `long_context_recovery_candidate` | `Information Synopsis` | `D->B (gt=B)` | `+7.750` | `Y/N` | `cand_hard,uniform512,stc,vmc,flux` |
| `1O1TfTrEnss/895-2` | `f0_c1` | `long_context_recovery_candidate` | `Object Reasoning` | `D->C (gt=C)` | `+2.500` | `N/N` | `cand_hard,uniform512,stc,vmc,flux` |
| `1wzgMHrkrys/779-3` | `f0_c1` | `long_context_recovery_candidate` | `Information Synopsis` | `C->A (gt=A)` | `+3.375` | `N/Y` | `cand_hard,uniform512,stc` |
| `3HEYqZgC4ko/856-1` | `f0_c1` | `long_context_recovery_candidate` | `Action Recognition` | `B->D (gt=D)` | `+1.000` | `Y/N` | `cand_hard,uniform512` |
| `4IenX7OHumk/875-2` | `f0_c1` | `both_full_wrong_compressed_right` | `Action Reasoning` | `B->A (gt=A)` | `+2.125` | `N/N` | `cand_hard,uniform512,stc,vmc,flux` |
| `5KlS-p5eYH8/900-3` | `f0_c1` | `long_context_recovery_candidate` | `Information Synopsis` | `B->A (gt=A)` | `+4.500` | `N/N` | `cand_hard,stc,vmc,flux` |
| `5LU_XY0z2ZY/621-1` | `f0_c1` | `long_context_recovery_candidate` | `Information Synopsis` | `D->A (gt=A)` | `+5.125` | `Y/N` | `cand_hard,uniform512,stc,flux` |
| `5LU_XY0z2ZY/621-3` | `f0_c1` | `long_context_recovery_candidate` | `Object Reasoning` | `C->A (gt=A)` | `+5.250` | `Y/N` | `cand_hard,uniform512,stc` |
| `5WIdIs3A9Ok/877-1` | `f0_c1` | `long_context_recovery_candidate` | `Action Reasoning` | `C->A (gt=A)` | `+2.500` | `N/N` | `cand_hard,uniform512,stc,vmc,flux` |
| `5Z2_uRf7ckY/850-2` | `f0_c1` | `long_context_recovery_candidate` | `Object Recognition` | `A->D (gt=D)` | `+3.375` | `N/N` | `cand_hard,uniform512,stc,flux` |
| `7D-gxaie6UI/603-2` | `f0_c1` | `long_context_recovery_candidate` | `Object Recognition` | `C->B (gt=B)` | `+4.125` | `N/N` | `cand_hard,uniform512,stc,flux` |
| `7MFKy7DJsCY/660-3` | `f0_c1` | `long_context_recovery_candidate` | `Object Reasoning` | `C->B (gt=B)` | `+2.750` | `Y/N` | `cand_hard,uniform512,stc,vmc,flux` |
| `7tLtu3QT2OI/776-3` | `f0_c1` | `both_full_wrong_compressed_right` | `OCR Problems` | `A->D (gt=D)` | `+0.375` | `Y/Y` | `-` |
| `0iED5BojTMI/780-3` | `f1_c0` | `both_full_right_compressed_wrong` | `Information Synopsis` | `C->A (gt=C)` | `-2.125` | `N/N` | `uniform512,stc,vmc` |
| `0kRsiSdDFYg/884-1` | `f1_c0` | `only_512f_full_right_compressed_wrong` | `Counting Problem` | `C->B (gt=C)` | `-1.125` | `N/Y` | `stc,vmc` |
| `2LDriAWltwM/883-1` | `f1_c0` | `only_512f_full_right_compressed_wrong` | `Action Reasoning` | `A->B (gt=A)` | `-4.000` | `N/Y` | `stc,vmc` |
| `3HEYqZgC4ko/856-2` | `f1_c0` | `only_512f_full_right_compressed_wrong` | `Action Recognition` | `B->D (gt=B)` | `-3.000` | `Y/Y` | `-` |
| `3HEYqZgC4ko/856-3` | `f1_c0` | `only_512f_full_right_compressed_wrong` | `Temporal Reasoning` | `C->A (gt=C)` | `-1.750` | `N/Y` | `stc` |
| `3MJNKd10kxM/822-1` | `f1_c0` | `only_512f_full_right_compressed_wrong` | `Temporal Reasoning` | `A->B (gt=A)` | `-1.375` | `Y/N` | `-` |
| `74TEQfw6L60/657-1` | `f1_c0` | `only_512f_full_right_compressed_wrong` | `Action Recognition` | `D->B (gt=D)` | `-1.375` | `Y/N` | `-` |
| `74TEQfw6L60/657-3` | `f1_c0` | `only_512f_full_right_compressed_wrong` | `Object Reasoning` | `B->C (gt=B)` | `-2.250` | `Y/N` | `-` |
| `7MFKy7DJsCY/660-2` | `f1_c0` | `only_512f_full_right_compressed_wrong` | `Object Reasoning` | `D->B (gt=D)` | `-5.375` | `N/N` | `flux` |
