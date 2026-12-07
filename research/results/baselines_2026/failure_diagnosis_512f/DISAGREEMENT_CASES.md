# 128-Frame Same-`videos` Disagreement & Failure Diagnosis Cases

- Manifest: `research\results\visual_memory_pilot_archive\videomme_unseen_long32_128f.jsonl` (`96` questions)
- Core disagreement methods: `Full, Stream50, Unif50, Stream25, Unif25, StreamCap1900, UnifCap1900`
- Disagreement cases: **`40 / 96`**
- Priority breakdown: `P1_Full_ok_Stream_bad`=8, `P3_Full_bad_Comp_ok`=19, `P4_Other_disagreement`=13

## Method Summary vs Reference (`Full`)

| Method | Correct | Diff Pred vs Ref | Ref OK / M Bad | Ref Bad / M OK | Kept Vis Tokens (min..max, mean) | KV MiB (min..max, mean) |
|---|---:|---:|---:|---:|---:|---:|
| `Full` | 45/96 | 0 | 0 | 0 | 12800..15360 (15200.0) | 704.70..852.09 (837.38) |
| `Stream50` | 52/96 | 27 | 6 | 13 | 6400..7680 (7600.0) | 354.70..432.09 (421.76) |
| `Unif50` | 51/96 | 26 | 5 | 11 | 6400..7680 (7600.0) | 354.70..432.09 (421.76) |
| `Stream25` | 54/96 | 29 | 7 | 16 | 3200..3840 (3800.0) | 179.70..222.09 (213.95) |
| `Unif25` | 50/96 | 29 | 6 | 11 | 3200..3840 (3800.0) | 179.70..222.09 (213.95) |
| `StreamCap1900` | 48/96 | 33 | 9 | 12 | 1900..1900 (1900.0) | 108.06..115.99 (110.04) |
| `UnifCap1900` | 48/96 | 34 | 11 | 14 | 1900..1900 (1900.0) | 108.06..115.99 (110.04) |

## Disagreements by `task_type`

| Task Type | Total | Disagreements | P1 (Full OK / Stream Bad) | P2 (Full OK / STC Bad) |
|---|---:|---:|---:|---:|
| Action Reasoning | 21 | 9 | 1 | 0 |
| Object Reasoning | 19 | 6 | 2 | 0 |
| Temporal Reasoning | 14 | 6 | 2 | 0 |
| Information Synopsis | 16 | 5 | 0 | 0 |
| Object Recognition | 8 | 5 | 0 | 0 |
| Action Recognition | 7 | 3 | 2 | 0 |
| Counting Problem | 3 | 3 | 1 | 0 |
| OCR Problems | 3 | 2 | 0 | 0 |
| Temporal Perception | 1 | 1 | 0 | 0 |
| Spatial Reasoning | 2 | 0 | 0 | 0 |
| Attribute Perception | 1 | 0 | 0 | 0 |
| Spatial Perception | 1 | 0 | 0 | 0 |

## Disagreement Cases (Sorted by Priority)

Legend: `✓` correct, `✗` wrong (shown as `Pred✓` or `Pred✗`). Annotate `evidence_frame_spans` (`[[start, end], ...]`, 0-indexed frames) in `disagreement_cases.jsonl`.

| Priority | QID | Video | Task Type | Ans | Full | Stream50 | Unif50 | Stream25 | Unif25 | StreamCap1900 | UnifCap1900 | Question |
|---|---|---|---|---|---: | ---: | ---: | ---: | ---: | ---: | ---:|---|
| `P1_Full_ok_Stream_bad` | `648-2` | `4iC9Qi3y9q8` | Temporal Reasoning | **B** | B✓ | A✗ | A✗ | B✓ | B✓ | B✓ | B✓ | In which sequence are the following introduced in the video? ① The Bi... |
| `P1_Full_ok_Stream_bad` | `657-1` | `74TEQfw6L60` | Action Recognition | **D** | D✓ | B✗ | B✗ | B✗ | B✗ | B✗ | B✗ | How were the Sawtooth ranges formed? |
| `P1_Full_ok_Stream_bad` | `657-3` | `74TEQfw6L60` | Object Reasoning | **B** | B✓ | C✗ | C✗ | C✗ | C✗ | C✗ | C✗ | According to the video, what potential changes might occur over tens ... |
| `P1_Full_ok_Stream_bad` | `660-2` | `7MFKy7DJsCY` | Object Reasoning | **D** | D✓ | A✗ | D✓ | B✗ | D✓ | B✗ | B✗ | What evidence suggests that the Maya at "Stairway to Heaven" were wea... |
| `P1_Full_ok_Stream_bad` | `822-1` | `3MJNKd10kxM` | Temporal Reasoning | **A** | A✓ | B✗ | B✗ | B✗ | A✓ | B✗ | B✗ | In which order do the following topics are introduced in this video ?... |
| `P1_Full_ok_Stream_bad` | `856-2` | `3HEYqZgC4ko` | Action Recognition | **B** | B✓ | C✗ | C✗ | C✗ | C✗ | D✗ | D✗ | Which of the following tasks did the heroine not complete while her b... |
| `P1_Full_ok_Stream_bad` | `858-3` | `5i5Be73ESUc` | Action Reasoning | **D** | D✓ | D✓ | D✓ | C✗ | D✓ | C✗ | C✗ | Why did the heroine in the video go shopping at Trader joe's? |
| `P1_Full_ok_Stream_bad` | `884-1` | `0kRsiSdDFYg` | Counting Problem | **C** | C✓ | C✓ | C✓ | A✗ | A✗ | A✗ | D✗ | How many goals did the player interviewed by the male host at the beg... |
| `P3_Full_bad_Comp_ok` | `603-2` | `7D-gxaie6UI` | Object Recognition | **B** | C✗ | A✗ | A✗ | B✓ | A✗ | B✓ | B✓ | What was the event that put an end to the romanticization of TB in th... |
| `P3_Full_bad_Comp_ok` | `621-1` | `5LU_XY0z2ZY` | Information Synopsis | **A** | D✗ | D✗ | D✗ | A✓ | A✓ | A✓ | A✓ | What is the theme of the video? |
| `P3_Full_bad_Comp_ok` | `621-3` | `5LU_XY0z2ZY` | Object Reasoning | **A** | C✗ | A✓ | A✓ | A✓ | A✓ | A✓ | A✓ | What could we do in our daily life to help prevent the disease that t... |
| `P3_Full_bad_Comp_ok` | `660-3` | `7MFKy7DJsCY` | Object Reasoning | **B** | C✗ | B✓ | B✓ | B✓ | B✓ | B✓ | B✓ | What does the discovery of the feathered serpent carvings at the city... |
| `P3_Full_bad_Comp_ok` | `700-3` | `1NYQf_OXDqI` | Action Reasoning | **A** | C✗ | A✓ | D✗ | A✓ | A✓ | D✗ | A✓ | In line with the video evidence, what is the weakness of the villain? |
| `P3_Full_bad_Comp_ok` | `730-1` | `1NH5dJ9VRvU` | Object Recognition | **B** | D✗ | C✗ | D✗ | C✗ | C✗ | C✗ | B✓ | Which item is not used in the video where the guest demonstrates maki... |
| `P3_Full_bad_Comp_ok` | `730-2` | `1NH5dJ9VRvU` | Information Synopsis | **B** | D✗ | B✓ | B✓ | B✓ | B✓ | B✓ | B✓ | Which of the following events was not reported in this news video? |
| `P3_Full_bad_Comp_ok` | `730-3` | `1NH5dJ9VRvU` | Temporal Reasoning | **A** | D✗ | A✓ | B✗ | A✓ | B✗ | B✗ | B✗ | What is the second news item reported in this news video? |
| `P3_Full_bad_Comp_ok` | `776-3` | `7tLtu3QT2OI` | OCR Problems | **D** | A✗ | A✗ | D✓ | A✗ | A✗ | B✗ | A✗ | How many scores does Fiji get at the very end of the first half? |
| `P3_Full_bad_Comp_ok` | `779-3` | `1wzgMHrkrys` | Information Synopsis | **A** | C✗ | A✓ | A✓ | A✓ | A✓ | C✗ | A✓ | What is the main focus of the video? |
| `P3_Full_bad_Comp_ok` | `780-2` | `0iED5BojTMI` | Object Recognition | **B** | C✗ | D✗ | D✗ | B✓ | D✗ | B✓ | D✗ | Who wins the women's A final? |
| `P3_Full_bad_Comp_ok` | `788-2` | `6dmTmP4Dsw8` | Action Reasoning | **C** | B✗ | C✓ | C✓ | A✗ | A✗ | A✗ | A✗ | What motivates the main character to flee her hometown? |
| `P3_Full_bad_Comp_ok` | `792-2` | `0bwyCF0HteE` | Action Reasoning | **D** | B✗ | D✓ | D✓ | D✓ | D✓ | D✓ | D✓ | What is special about the second magic? |
| `P3_Full_bad_Comp_ok` | `850-2` | `5Z2_uRf7ckY` | Object Recognition | **D** | A✗ | D✓ | D✓ | D✓ | D✓ | D✓ | D✓ | What clothing was not copied in the clip showing the plagiarism again... |
| `P3_Full_bad_Comp_ok` | `856-1` | `3HEYqZgC4ko` | Action Recognition | **D** | B✗ | D✓ | B✗ | D✓ | C✗ | A✗ | D✓ | In the video, what happened in the car when the heroine came home fro... |
| `P3_Full_bad_Comp_ok` | `875-2` | `4IenX7OHumk` | Action Reasoning | **A** | B✗ | A✓ | A✓ | A✓ | A✓ | A✓ | A✓ | Why does a leopard climb on trees as depicted in the video? |
| `P3_Full_bad_Comp_ok` | `877-1` | `5WIdIs3A9Ok` | Action Reasoning | **A** | C✗ | C✗ | C✗ | A✓ | A✓ | A✓ | A✓ | Why is there no male jaguar near the cub? |
| `P3_Full_bad_Comp_ok` | `895-2` | `1O1TfTrEnss` | Object Reasoning | **C** | D✗ | C✓ | C✓ | C✓ | C✓ | C✓ | C✓ | What is special about the board on the lower right corner of the vide... |
| `P3_Full_bad_Comp_ok` | `900-3` | `5KlS-p5eYH8` | Information Synopsis | **A** | B✗ | A✓ | A✓ | A✓ | B✗ | A✓ | B✗ | What is the primary focus of the video? |
| `P4_Other_disagreement` | `648-3` | `4iC9Qi3y9q8` | OCR Problems | **C** | B✗ | A✗ | A✗ | A✗ | A✗ | A✗ | A✗ | What does the video state about the total area of the universe? |
| `P4_Other_disagreement` | `780-1` | `0iED5BojTMI` | Counting Problem | **D** | B✗ | A✗ | A✗ | A✗ | A✗ | A✗ | A✗ | How many games are hosted in this video? |
| `P4_Other_disagreement` | `792-1` | `0bwyCF0HteE` | Counting Problem | **A** | B✗ | B✗ | C✗ | B✗ | D✗ | D✗ | D✗ | How many magic shows are included in this video? |
| `P4_Other_disagreement` | `831-2` | `6Pt3-NDxzRk` | Temporal Perception | **B** | A✗ | A✗ | A✗ | A✗ | A✗ | A✗ | D✗ | Could you please indicate the specific time in the video when the min... |
| `P4_Other_disagreement` | `845-3` | `1evyOuQz-jM` | Temporal Reasoning | **C** | C✓ | C✓ | C✓ | C✓ | C✓ | C✓ | D✗ | Which jewellery piece is being introduced when she takes off her coat? |
| `P4_Other_disagreement` | `850-3` | `5Z2_uRf7ckY` | Temporal Reasoning | **B** | C✗ | C✗ | D✗ | D✗ | D✗ | D✗ | D✗ | What is the correct order of presentation of the following events in ... |
| `P4_Other_disagreement` | `856-3` | `3HEYqZgC4ko` | Temporal Reasoning | **C** | C✓ | C✓ | C✓ | C✓ | A✗ | A✗ | A✗ | Which of the following descriptions of the heroine's daily activities... |
| `P4_Other_disagreement` | `857-2` | `25Pt1AZO9EM` | Action Reasoning | **D** | C✗ | C✗ | C✗ | C✗ | A✗ | A✗ | C✗ | What is the purpose of the man in the video processing the blue plast... |
| `P4_Other_disagreement` | `883-1` | `2LDriAWltwM` | Action Reasoning | **A** | A✓ | A✓ | A✓ | A✓ | B✗ | A✓ | B✗ | Which move in the video was done in both the warm-up phase and the of... |
| `P4_Other_disagreement` | `883-2` | `2LDriAWltwM` | Object Reasoning | **D** | D✓ | D✓ | D✓ | D✓ | D✓ | C✗ | C✗ | What is the difference in appearance between the female lead in the v... |
| `P4_Other_disagreement` | `884-2` | `0kRsiSdDFYg` | Action Reasoning | **A** | B✗ | D✗ | D✗ | B✗ | B✗ | B✗ | B✗ | What is the score of the first game of the semi-finals in the video? |
| `P4_Other_disagreement` | `895-3` | `1O1TfTrEnss` | Object Recognition | **A** | B✗ | D✗ | D✗ | D✗ | D✗ | D✗ | D✗ | As can be seen in the video, which of the items is not placed on the ... |
| `P4_Other_disagreement` | `900-2` | `5KlS-p5eYH8` | Information Synopsis | **C** | B✗ | D✗ | B✗ | B✗ | B✗ | B✗ | B✗ | Which of the following is not discussed in the video when the heroine... |
