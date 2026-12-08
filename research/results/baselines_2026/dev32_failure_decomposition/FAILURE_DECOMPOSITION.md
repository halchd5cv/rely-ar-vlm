# Dev32 (96q, 512f) Evidence-Bounded Failure Decomposition

> 审计说明：以下分类键为预测差异代理，保留用于追溯。selection_loss不是已验证关键证据丢失；merge_pollution_verified仅表示合并相关预测退化，未证明语义污染。需帧/区域证据与控制实验才能作机制归因。

- Scope: `32 dev videos / 96 questions` (zero Run 39 blind data used)

## 1. Method Correctness Overview (Same 96q Dev Set)

| Method | Correct / 96 | Acc |
|---|---:|---:|
| `Candidate (merge_only, cap1900)` | `52 / 96` | `54.2%` |
| `Candidate (hard_drop, cap1900)` | `49 / 96` | `51.0%` |
| `Uniform (cap1900)` | `48 / 96` | `50.0%` |
| `FullVideoNative (512f uncompressed)` | `45 / 96` | `46.9%` |
| `STC (gaussian, cap1900)` | `48 / 96` | `50.0%` |
| `VideoMemComp (kv1750, det)` | `40 / 96` | `41.7%` |
| `FluxMem (2,4,0.32, det)` | `47 / 96` | `49.0%` |

## 2. Candidate vs {STC, VideoMemComp, FluxMem} Disagreement Partition

- `all_four_correct`: `33 / 96`
- `cand_wrong_some_baseline_right`: `7 / 96`
- `cand_right_some_baseline_wrong`: `19 / 96`
- `all_four_wrong`: `37 / 96`

## 3. Candidate Error Taxonomy (`44` wrong questions, Strictly Observable Evidence)

| Error Category | Count | Share of Errors | Verifiable Evidence Meaning |
|---|---:|---:|---|
| `merge_pollution_verified` | `1` | `2.3%` | `hard_drop` right, `merge_only` wrong (same selected indices) |
| `selection_loss_full512_right` | `9` | `20.5%` | `hard_drop` & `merge_only` wrong, uncompressed `FullVideoNative(512f)` right |
| `selection_or_noise_other_compressed_right` | `2` | `4.5%` | `FullVideoNative(512f)` & Candidate wrong, >=1 compressed baseline right |
| `uncertain_all_wrong` | `32` | `72.7%` | All 512f methods wrong (unverified without frame-level labels) |

- Verified merge gains (`hard_drop` wrong -> `merge_only` right): `4` | Verified merge pollutions: `1` | Net merge effect: `+3`

## 4. Breakdown by `task_type`

| Task Type | N | Cand | Hard | Full512 | STC | VMC | Flux | MergePoll | SelLoss(F512) | OtherComp | Uncertain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Action Reasoning` | `21` | `10` | `10` | `8` | `10` | `10` | `9` | `0` | `1` | `1` | `9` |
| `Action Recognition` | `7` | `4` | `4` | `5` | `3` | `3` | `3` | `0` | `2` | `1` | `0` |
| `Attribute Perception` | `1` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `1` |
| `Counting Problem` | `3` | `0` | `0` | `1` | `1` | `1` | `0` | `0` | `1` | `0` | `2` |
| `Information Synopsis` | `16` | `13` | `13` | `10` | `13` | `11` | `12` | `0` | `1` | `0` | `2` |
| `OCR Problems` | `3` | `2` | `1` | `1` | `1` | `1` | `1` | `0` | `0` | `0` | `1` |
| `Object Reasoning` | `19` | `10` | `10` | `9` | `10` | `8` | `10` | `1` | `2` | `0` | `6` |
| `Object Recognition` | `8` | `6` | `4` | `2` | `3` | `1` | `5` | `0` | `0` | `0` | `2` |
| `Spatial Perception` | `1` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `1` |
| `Spatial Reasoning` | `2` | `2` | `2` | `2` | `2` | `2` | `2` | `0` | `0` | `0` | `0` |
| `Temporal Perception` | `1` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `1` |
| `Temporal Reasoning` | `14` | `5` | `5` | `7` | `5` | `3` | `5` | `0` | `2` | `0` | `7` |

## 5. Top Videos with `cand_wrong_some_baseline_right`

| Video ID | Domain | N | Cand | STC | VMC | Flux | CandWrong/BaseRight | Error Breakdown |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `0iED5BojTMI` | `Sports Competition` | `3` | `1` | `1` | `1` | `0` | `1` | `MP=0, SL=1, OC=0, U=1` |
| `0kRsiSdDFYg` | `Life Record` | `3` | `1` | `2` | `2` | `1` | `1` | `MP=0, SL=1, OC=0, U=1` |
| `2LDriAWltwM` | `Life Record` | `3` | `1` | `1` | `1` | `1` | `1` | `MP=0, SL=1, OC=0, U=1` |
| `3HEYqZgC4ko` | `Life Record` | `3` | `1` | `1` | `0` | `0` | `1` | `MP=0, SL=2, OC=0, U=0` |
| `5y5_VyEwZhc` | `Artistic Performance` | `3` | `1` | `1` | `2` | `1` | `1` | `MP=0, SL=0, OC=1, U=1` |
| `7MFKy7DJsCY` | `Knowledge` | `3` | `1` | `1` | `1` | `2` | `1` | `MP=0, SL=1, OC=0, U=1` |
| `8IZvEF4Ui10` | `Knowledge` | `3` | `2` | `3` | `1` | `2` | `1` | `MP=1, SL=0, OC=0, U=0` |

## 6. Recoverable Candidate Error Cases (`merge_pollution` / `selection_loss` / `other_compressed_right`)

| QID | Task Type | Error Category | Right Methods | GT Margin | Question |
|---|---|---|---|---:|---|
| `0iED5BojTMI/780-3` | `Information Synopsis` | `selection_loss_full512_right` | `full512,uniform,stc,vmc` | `-0.875` | What is the main focus of the video? |
| `0kRsiSdDFYg/884-1` | `Counting Problem` | `selection_loss_full512_right` | `full512,stc,vmc` | `-0.375` | How many goals did the player interviewed by the male host at the beginn |
| `1NYQf_OXDqI/700-3` | `Action Reasoning` | `selection_or_noise_other_compressed_right` | `uniform` | `-0.375` | In line with the video evidence, what is the weakness of the villain? |
| `2LDriAWltwM/883-1` | `Action Reasoning` | `selection_loss_full512_right` | `full512,stc,vmc` | `-2.000` | Which move in the video was done in both the warm-up phase and the offic |
| `3HEYqZgC4ko/856-2` | `Action Recognition` | `selection_loss_full512_right` | `full512` | `-2.750` | Which of the following tasks did the heroine not complete while her baby |
| `3HEYqZgC4ko/856-3` | `Temporal Reasoning` | `selection_loss_full512_right` | `full512,stc` | `-0.500` | Which of the following descriptions of the heroine's daily activities in |
| `3MJNKd10kxM/822-1` | `Temporal Reasoning` | `selection_loss_full512_right` | `full512` | `-1.000` | In which order do the following topics are introduced in this video ?
(a |
| `5y5_VyEwZhc/813-1` | `Action Recognition` | `selection_or_noise_other_compressed_right` | `vmc` | `-3.625` | Which acrobatic skill is absent from this video? |
| `74TEQfw6L60/657-1` | `Action Recognition` | `selection_loss_full512_right` | `full512` | `-1.125` | How were the Sawtooth ranges formed? |
| `74TEQfw6L60/657-3` | `Object Reasoning` | `selection_loss_full512_right` | `full512` | `-2.000` | According to the video, what potential changes might occur over tens of  |
| `7MFKy7DJsCY/660-2` | `Object Reasoning` | `selection_loss_full512_right` | `full512,flux` | `-1.875` | What evidence suggests that the Maya at "Stairway to Heaven" were wealth |
| `8IZvEF4Ui10/686-1` | `Object Reasoning` | `merge_pollution_verified` | `cand_hard,stc` | `+0.000` | Which component in the chassis has the most distinct color from the othe |
