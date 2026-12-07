# 128-Frame Same-`videos` Disagreement & Failure Diagnosis Cases

- Manifest: `D:\OneDrive\文档\ChatGPT\衣来rely\research\results\visual_memory_pilot_archive\videomme_unseen_long32_128f.jsonl` (`96` questions)
- Core disagreement methods: `Full, Stream50, Unif50, STC_g50, Stream25, Unif25, STC_g25`
- Disagreement cases: **`33 / 96`**
- Priority breakdown: `P1_Full_ok_Stream_bad`=6, `P2_Full_ok_STC_bad`=7, `P3_Full_bad_Comp_ok`=10, `P4_Other_disagreement`=10

## Method Summary vs Reference (`Full`)

| Method | Correct | Diff Pred vs Ref | Ref OK / M Bad | Ref Bad / M OK | Kept Vis Tokens (min..max, mean) | KV MiB (min..max, mean) |
|---|---:|---:|---:|---:|---:|---:|
| `Full` | 47/96 | 0 | 0 | 0 | 3200..3840 (3800.0) | 179.70..222.09 (213.95) |
| `Stream50` | 47/96 | 7 | 2 | 2 | 1600..1920 (1900.0) | 92.20..117.09 (110.04) |
| `Unif50` | 46/96 | 14 | 5 | 4 | 1600..1920 (1900.0) | 92.20..117.09 (110.04) |
| `STC_g50` | 49/96 | 15 | 4 | 6 | 1600..1920 (1900.0) | 92.20..117.09 (110.04) |
| `Stream25` | 44/96 | 15 | 6 | 3 | 800..960 (950.0) | 48.45..64.59 (58.09) |
| `Unif25` | 42/96 | 13 | 5 | 0 | 800..960 (950.0) | 48.45..64.59 (58.09) |
| `STC_g25` | 42/96 | 24 | 11 | 6 | 768..960 (948.0) | 46.70..64.59 (57.98) |
| `VMC_1950` | 47/96 | 8 | 2 | 2 | 1292..2112 (1948.2) | 76.23..124.04 (112.67) |
| `VMC_1000` | 46/96 | 11 | 4 | 3 | 1060..1184 (1130.3) | 63.60..75.30 (67.95) |

## Disagreements by `task_type`

| Task Type | Total | Disagreements | P1 (Full OK / Stream Bad) | P2 (Full OK / STC Bad) |
|---|---:|---:|---:|---:|
| Object Reasoning | 19 | 8 | 1 | 2 |
| Temporal Reasoning | 14 | 6 | 2 | 0 |
| Action Reasoning | 21 | 4 | 0 | 0 |
| Information Synopsis | 16 | 4 | 1 | 3 |
| Action Recognition | 7 | 4 | 1 | 2 |
| Object Recognition | 8 | 3 | 1 | 0 |
| OCR Problems | 3 | 2 | 0 | 0 |
| Counting Problem | 3 | 1 | 0 | 0 |
| Temporal Perception | 1 | 1 | 0 | 0 |
| Spatial Reasoning | 2 | 0 | 0 | 0 |
| Attribute Perception | 1 | 0 | 0 | 0 |
| Spatial Perception | 1 | 0 | 0 | 0 |

## Disagreement Cases (Sorted by Priority)

Legend: `✓` correct, `✗` wrong (shown as `Pred✓` or `Pred✗`). Annotate `evidence_frame_spans` (`[[start, end], ...]`, 0-indexed frames) in `disagreement_cases.jsonl`.

| Priority | QID | Video | Task Type | Ans | Full | Stream50 | Unif50 | STC_g50 | Stream25 | Unif25 | STC_g25 | VMC_1950 | VMC_1000 | Question |
|---|---|---|---|---|---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:|---|
| `P1_Full_ok_Stream_bad` | `603-2` | `7D-gxaie6UI` | Object Recognition | **B** | B✓ | B✓ | B✓ | B✓ | A✗ | B✓ | B✓ | B✓ | B✓ | What was the event that put an end to the romanticization of TB in th... |
| `P1_Full_ok_Stream_bad` | `780-3` | `0iED5BojTMI` | Information Synopsis | **C** | C✓ | C✓ | A✗ | C✓ | A✗ | C✓ | D✗ | C✓ | C✓ | What is the main focus of the video? |
| `P1_Full_ok_Stream_bad` | `845-3` | `1evyOuQz-jM` | Temporal Reasoning | **C** | C✓ | D✗ | D✗ | D✗ | D✗ | D✗ | D✗ | D✗ | D✗ | Which jewellery piece is being introduced when she takes off her coat? |
| `P1_Full_ok_Stream_bad` | `850-1` | `5Z2_uRf7ckY` | Object Reasoning | **A** | A✓ | A✓ | A✓ | A✓ | B✗ | A✓ | A✓ | B✗ | B✗ | What is the place with the green tin door and the sign that says "GAY... |
| `P1_Full_ok_Stream_bad` | `850-3` | `5Z2_uRf7ckY` | Temporal Reasoning | **B** | B✓ | D✗ | D✗ | D✗ | D✗ | D✗ | D✗ | B✓ | D✗ | What is the correct order of presentation of the following events in ... |
| `P1_Full_ok_Stream_bad` | `856-1` | `3HEYqZgC4ko` | Action Recognition | **D** | D✓ | D✓ | A✗ | B✗ | A✗ | A✗ | B✗ | D✓ | A✗ | In the video, what happened in the car when the heroine came home fro... |
| `P2_Full_ok_STC_bad` | `621-2` | `5LU_XY0z2ZY` | Object Reasoning | **B** | B✓ | B✓ | B✓ | B✓ | B✓ | B✓ | A✗ | B✓ | B✓ | What could be the key to truly combating and even preventing the dise... |
| `P2_Full_ok_STC_bad` | `646-2` | `5iA7wZfxglE` | Object Reasoning | **C** | C✓ | C✓ | C✓ | C✓ | C✓ | C✓ | A✗ | C✓ | C✓ | Which is mentioned in the video as the second line of evidence for da... |
| `P2_Full_ok_STC_bad` | `717-3` | `068rdc75mHM` | Information Synopsis | **A** | A✓ | A✓ | A✓ | B✗ | A✓ | A✓ | B✗ | A✓ | A✓ | According to the video, how did the debate between Einstein and Bohr ... |
| `P2_Full_ok_STC_bad` | `776-1` | `7tLtu3QT2OI` | Information Synopsis | **D** | D✓ | D✓ | C✗ | D✓ | D✓ | C✗ | C✗ | D✓ | D✓ | What is the main focus of the video? |
| `P2_Full_ok_STC_bad` | `788-1` | `6dmTmP4Dsw8` | Information Synopsis | **C** | C✓ | C✓ | C✓ | C✓ | C✓ | C✓ | A✗ | C✓ | C✓ | What overarching story is told in the video? |
| `P2_Full_ok_STC_bad` | `792-3` | `0bwyCF0HteE` | Action Recognition | **B** | B✓ | B✓ | B✓ | B✓ | B✓ | B✓ | C✗ | B✓ | B✓ | What are the magic tricks about? |
| `P2_Full_ok_STC_bad` | `857-1` | `25Pt1AZO9EM` | Action Recognition | **A** | A✓ | A✓ | A✓ | A✓ | A✓ | A✓ | B✗ | A✓ | A✓ | In the video after feeding the ducks, what did the male protagonist d... |
| `P3_Full_bad_Comp_ok` | `646-3` | `5iA7wZfxglE` | Object Recognition | **D** | C✗ | C✗ | D✓ | D✓ | C✗ | C✗ | D✓ | C✗ | C✗ | Which of the following topics is not discussed in detail in the video? |
| `P3_Full_bad_Comp_ok` | `686-1` | `8IZvEF4Ui10` | Object Reasoning | **B** | A✗ | A✗ | A✗ | B✓ | A✗ | A✗ | D✗ | A✗ | A✗ | Which component in the chassis has the most distinct color from the o... |
| `P3_Full_bad_Comp_ok` | `776-3` | `7tLtu3QT2OI` | OCR Problems | **D** | A✗ | A✗ | D✓ | A✗ | B✗ | A✗ | A✗ | A✗ | A✗ | How many scores does Fiji get at the very end of the first half? |
| `P3_Full_bad_Comp_ok` | `792-1` | `0bwyCF0HteE` | Counting Problem | **A** | D✗ | A✓ | D✗ | A✓ | A✓ | D✗ | D✗ | A✓ | A✓ | How many magic shows are included in this video? |
| `P3_Full_bad_Comp_ok` | `815-1` | `7TydWUguPRU` | Object Reasoning | **B** | A✗ | A✗ | A✗ | B✓ | B✓ | A✗ | B✓ | A✗ | A✗ | What do the first five programs have in common? |
| `P3_Full_bad_Comp_ok` | `831-2` | `6Pt3-NDxzRk` | Temporal Perception | **B** | D✗ | B✓ | B✓ | B✓ | A✗ | A✗ | B✓ | B✓ | B✓ | Could you please indicate the specific time in the video when the min... |
| `P3_Full_bad_Comp_ok` | `856-3` | `3HEYqZgC4ko` | Temporal Reasoning | **C** | A✗ | A✗ | A✗ | C✓ | A✗ | A✗ | C✓ | A✗ | A✗ | Which of the following descriptions of the heroine's daily activities... |
| `P3_Full_bad_Comp_ok` | `875-2` | `4IenX7OHumk` | Action Reasoning | **A** | B✗ | B✗ | B✗ | D✗ | A✓ | B✗ | A✓ | B✗ | B✗ | Why does a leopard climb on trees as depicted in the video? |
| `P3_Full_bad_Comp_ok` | `883-2` | `2LDriAWltwM` | Object Reasoning | **D** | C✗ | C✗ | C✗ | C✗ | C✗ | C✗ | D✓ | C✗ | C✗ | What is the difference in appearance between the female lead in the v... |
| `P3_Full_bad_Comp_ok` | `884-2` | `0kRsiSdDFYg` | Action Reasoning | **A** | D✗ | D✗ | A✓ | D✗ | D✗ | D✗ | B✗ | D✗ | D✗ | What is the score of the first game of the semi-finals in the video? |
| `P4_Other_disagreement` | `603-3` | `7D-gxaie6UI` | Object Reasoning | **B** | A✗ | A✗ | D✗ | D✗ | A✗ | A✗ | D✗ | D✗ | D✗ | Based on the video, which of the following statements is correct? |
| `P4_Other_disagreement` | `648-1` | `4iC9Qi3y9q8` | OCR Problems | **D** | C✗ | C✗ | B✗ | C✗ | C✗ | B✗ | C✗ | C✗ | C✗ | Which concept is not described in the video? |
| `P4_Other_disagreement` | `730-3` | `1NH5dJ9VRvU` | Temporal Reasoning | **A** | C✗ | D✗ | C✗ | C✗ | B✗ | B✗ | C✗ | D✗ | D✗ | What is the second news item reported in this news video? |
| `P4_Other_disagreement` | `780-2` | `0iED5BojTMI` | Object Recognition | **B** | B✓ | B✓ | B✓ | B✓ | B✓ | C✗ | B✓ | B✓ | B✓ | Who wins the women's A final? |
| `P4_Other_disagreement` | `815-2` | `7TydWUguPRU` | Object Reasoning | **C** | B✗ | A✗ | A✗ | A✗ | A✗ | A✗ | A✗ | A✗ | A✗ | Which two programs have similarities in the use of the ring? |
| `P4_Other_disagreement` | `822-1` | `3MJNKd10kxM` | Temporal Reasoning | **A** | B✗ | B✗ | B✗ | B✗ | B✗ | C✗ | B✗ | B✗ | B✗ | In which order do the following topics are introduced in this video ?... |
| `P4_Other_disagreement` | `856-2` | `3HEYqZgC4ko` | Action Recognition | **B** | C✗ | D✗ | D✗ | D✗ | D✗ | D✗ | D✗ | D✗ | D✗ | Which of the following tasks did the heroine not complete while her b... |
| `P4_Other_disagreement` | `877-2` | `5WIdIs3A9Ok` | Action Reasoning | **D** | B✗ | B✗ | B✗ | B✗ | C✗ | B✗ | C✗ | B✗ | B✗ | Why do capybaras dive into water in the video? |
| `P4_Other_disagreement` | `883-1` | `2LDriAWltwM` | Action Reasoning | **A** | C✗ | C✗ | B✗ | D✗ | C✗ | B✗ | B✗ | C✗ | C✗ | Which move in the video was done in both the warm-up phase and the of... |
| `P4_Other_disagreement` | `883-3` | `2LDriAWltwM` | Temporal Reasoning | **B** | C✗ | C✗ | C✗ | C✗ | C✗ | A✗ | C✗ | C✗ | C✗ | Which of the following describes the heroine's weekly fitness program... |
