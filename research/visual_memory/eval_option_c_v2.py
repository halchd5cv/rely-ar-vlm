"""Option C v2: Coarse-to-Fine Backbone-Attention Retrieval + 2x2-Merged Backbone.

Addresses both structural bottlenecks identified in Option C v1
(``cycle2_optc_v1/OPTC_V1_ANALYSIS.md``):
  1. Group-key dot-product retrieval (`mean(K_group)`) had near-zero correlation
     with GT answer evidence (`rho = -0.02..-0.03`), whereas Gate C2
     in-distribution cross-modal attention on the `1900` `cand` backbone achieved
     `Top-4 = 0.3802` (`raw_L26`) and `0.3932` (`causal_ratio_band_late`).
  2. Unmerged `group_size=16` KV tokens packed too few distinct temporal frames
     into `1900` tokens, losing to `cand_1900`'s `2x2` spatial-merged coverage.

Pipeline (bounded write + single-pass coarse localization + hybrid assembly):
  - Stage 1 (write): Construct `cand_{backbone_cap}` (default `1900`) via
    frame-diff + `2x2` quota + intra-tgrid merging, alongside a 4-bit compressed
    archive (`3/8` of bf16 bytes) for off-backbone high-res recovery.
  - Stage 2a (coarse localization): Run one forward pass on the bounded
    `cand_1900` backbone (`attn_implementation="eager"`) for the neutral prompt
    (once/video) and each question (once/question) to extract segment-level
    cross-modal attentions.
  - Stage 2b (hybrid assembly & QA): Combine `backbone_ratio` temporal anchor
    tokens from `cand_1900` (keeping their `2x2` merged features) with
    `1 - backbone_ratio` high-res visual tokens retrieved from top-scoring
    segments, and evaluate 4 cyclic permutations under controlled positions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory import a1_oracle_headroom as a1
from research.visual_memory import c1_query_retrieval as c1
from research.visual_memory import c2_in_dist_recall as c2
from research.visual_memory import eval_position_controls as epc
from research.visual_memory.eval_position_controls import LETTERS, base, encode_video, load_dev32

DEFAULT_BUDGETS: tuple[int, ...] = (1900, 3800)
MODE_STEMS: tuple[str, ...] = ("l26_raw", "late_raw", "late_causal")


def blend_hybrid_features(
    raw_feats: Any,
    merged_feats: Any,
    selected_idx: Sequence[int] | np.ndarray,
    backbone_idx: Sequence[int] | np.ndarray,
) -> Any:
    """Assemble features for ``selected_idx``: merged on backbone, raw off-backbone.

    Formula for each token ``i in selected_idx``:
        h_hybrid[i] = merged_feats[i]  if i in backbone_idx  else raw_feats[i]
    Supports both ``numpy.ndarray`` and ``torch.Tensor``.
    """
    sel_np = np.asarray(selected_idx, dtype=np.int64)
    back_np = np.asarray(backbone_idx, dtype=np.int64)
    in_back = np.isin(sel_np, back_np)

    if isinstance(raw_feats, np.ndarray):
        raw_sel = raw_feats[sel_np]
        mer_sel = merged_feats[sel_np]
        return np.where(in_back[:, None], mer_sel, raw_sel)

    import torch

    device = raw_feats.device
    sel_t = torch.as_tensor(sel_np, device=device, dtype=torch.long)
    mask_t = torch.as_tensor(in_back, device=device, dtype=torch.bool).unsqueeze(-1)
    return torch.where(mask_t, merged_feats[sel_t].to(raw_feats.dtype), raw_feats[sel_t])


def score_segments_from_c2_attentions(
    raw_seg_attn: np.ndarray,
    null_seg_attn: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Convert per-layer segment attentions ``(L, G)`` into a 1D score vector ``(G,)``.

    Supported modes:
      - ``"l26_raw"``: ``raw[min(26, L - 1)]``
      - ``"late_raw"``: ``mean_{l in late_band} raw[l]``
      - ``"late_causal"``: ``mean_{l in late_band} log((raw[l] + eps) / (null[l] + eps))``
    """
    raw = np.asarray(raw_seg_attn, dtype=np.float64)
    null = np.asarray(null_seg_attn, dtype=np.float64)
    if raw.ndim != 2 or raw.shape != null.shape or raw.shape[0] == 0:
        raise ValueError(f"Expected matching non-empty 2D arrays, got raw={raw.shape}, null={null.shape}")
    num_layers = int(raw.shape[0])
    late_slice = c2._layer_bands(num_layers)["late"]

    if mode == "l26_raw":
        return raw[min(26, num_layers - 1)].copy()
    if mode == "late_raw":
        return raw[late_slice].mean(axis=0)
    if mode == "late_causal":
        return c2.causal_ratio_scores(raw[late_slice], null[late_slice]).mean(axis=0)
    raise ValueError(f"Unsupported Option C v2 scoring mode: {mode}")


def build_optc_v2_arms(budgets: Sequence[int] = DEFAULT_BUDGETS) -> list[str]:
    arms: list[str] = []
    for cap in budgets:
        c = int(cap)
        arms.append(f"cand_{c}")
        for mode in MODE_STEMS:
            arms.append(f"optc_v2_{mode}_{c}")
    return arms


def summarize_optc_v2(
    rows: list[dict[str, Any]],
    keys: Sequence[tuple[str, str]],
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    *,
    seed: int = 55,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Summarize Option C v2 accuracy, full-cost latency/storage, and bootstrap CIs."""
    arms = build_optc_v2_arms(budgets)
    summary = epc.summarize(rows, keys, arms=arms, comparisons=[])

    paired: dict[tuple[str, str], dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        paired[(r["video_id"], r["question_id"])][(r["arm"], int(r["shift"]))] = r
        by_arm[r["arm"]].append(r)

    overhead = {
        arm: {
            "mean_write_ms": float(np.mean([x.get("write_ms", 0.0) for x in by_arm[arm]])),
            "mean_localize_ms": float(np.mean([x.get("localize_ms", 0.0) for x in by_arm[arm]])),
            "mean_read_ms": float(np.mean([x.get("read_ms", 0.0) for x in by_arm[arm]])),
            "mean_archive_bytes_bf16": float(np.mean([x.get("archive_bytes_bf16", 0) for x in by_arm[arm]])),
            "mean_archive_bytes_4bit": float(np.mean([x.get("archive_bytes_4bit", 0) for x in by_arm[arm]])),
            "kept_vis": int(by_arm[arm][0].get("kept_vis", 0)) if by_arm[arm] else 0,
        }
        for arm in arms
    }

    vids = sorted({v for v, _ in keys})
    draws = np.random.default_rng(seed).integers(len(vids), size=(n_boot, len(vids)))

    contrasts: dict[str, Any] = {}
    for cap in budgets:
        c = int(cap)
        pairs = [
            (f"optc_v2_l26_raw_{c}_minus_cand_{c}", f"optc_v2_l26_raw_{c}", f"cand_{c}"),
            (f"optc_v2_late_raw_{c}_minus_cand_{c}", f"optc_v2_late_raw_{c}", f"cand_{c}"),
            (f"optc_v2_late_causal_{c}_minus_cand_{c}", f"optc_v2_late_causal_{c}", f"cand_{c}"),
            (f"optc_v2_late_causal_{c}_minus_late_raw_{c}", f"optc_v2_late_causal_{c}", f"optc_v2_late_raw_{c}"),
        ]
        cap_dict: dict[str, Any] = {}
        for cname, arm_a, arm_b in pairs:
            per_vid = []
            for v in vids:
                q_diffs = [
                    np.mean(
                        [paired[(v, q)][(arm_a, s)]["correct"] - paired[(v, q)][(arm_b, s)]["correct"] for s in range(4)]
                    )
                    for vid, q in keys
                    if vid == v
                ]
                per_vid.append(float(np.mean(q_diffs)))
            arr = np.array(per_vid, dtype=np.float64)
            cap_dict[cname] = {
                "delta": float(arr.mean()),
                "ci95": np.quantile(arr[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                "positive_videos": int((arr > 0).sum()),
            }
        contrasts[str(c)] = cap_dict

    summary["overhead"] = overhead
    summary["optc_v2_contrasts"] = contrasts
    return summary


def evaluate_video(
    items: list[dict[str, Any]],
    model: Any,
    processor: Any,
    sub: dict[str, Any],
    option_ids: dict[str, int],
    audit_path: Path,
    *,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    teacher_mode: str = "T33",
    backbone_cap: int = 1900,
    backbone_ratio: float = 0.5,
    num_segments: int = 16,
    merge_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Evaluate Option C v2 (backbone-attention coarse-to-fine retrieval) on one dev32 video."""
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub)
    n = int(len(feats))
    grids = int(grid[0, 0].item())
    tid = int(model.config.video_token_id)
    hw = base._infer_post_merge_hw(n, grid)
    if hw is None or grids * hw[0] * hw[1] != n:
        raise ValueError(f"Expected uniform grid geometry, got n={n}, grids={grids}, hw={hw}")
    area = int(hw[0] * hw[1])
    segs = a1.segment_bounds(grids, num_segments)
    dim = int(feats.shape[1])

    # Equivalent full-history visual feature archive cost (bf16 vs group_size=16 4-bit = 3/8 bf16)
    archive_bytes_bf16 = int(n * dim * 2)
    archive_bytes_4bit = int(n * dim * 3 // 4)

    has_cuda = bool(torch.cuda.is_available())

    def _sync_time() -> float:
        if has_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    # Stage 1: Construct bounded cand banks (preserving 2x2 merged features)
    timestamps = base._build_timestamps_from_grid(n, grid)
    cand_banks: dict[int, tuple[np.ndarray, Any]] = {}
    t_w0 = _sync_time()
    for c in sorted({int(backbone_cap), *(int(b) for b in budgets)}):
        kept, merged = base._run_candidate_selection_and_merge(
            vis_feats=feats,
            timestamps=timestamps,
            spatial_hw=hw,
            num_tgrids=grids,
            cap=c,
            merge_threshold=merge_threshold,
        )
        if len(np.unique(kept)) != c:
            raise ValueError(f"Candidate budget mismatch for cap={c}")
        cand_banks[c] = (np.sort(kept), merged)
    write_ms = (_sync_time() - t_w0) * 1000.0

    backbone_idx, backbone_merged = cand_banks[int(backbone_cap)]

    # Stage 2a: Neutral query attention on bounded backbone (once per video)
    t_n0 = _sync_time()
    null_tok = c2._extract_prompt_attention(
        sub, processor, backbone_merged, grid, seconds, backbone_idx, c2.NEUTRAL_QUERY, tid, teacher_mode, model.device
    )
    null_mean = c2.aggregate_segment_attention(null_tok, backbone_idx, area, segs, mode="mean")
    null_ms = (_sync_time() - t_n0) * 1000.0

    raw_mean_list: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []

    for item in items:
        t_q0 = _sync_time()
        q_tok = c2._extract_prompt_attention(
            sub, processor, backbone_merged, grid, seconds, backbone_idx, item["question"], tid, teacher_mode, model.device
        )
        raw_mean = c2.aggregate_segment_attention(q_tok, backbone_idx, area, segs, mode="mean")
        q_loc_ms = (_sync_time() - t_q0) * 1000.0
        raw_mean_list.append(raw_mean)

        # Precompute hybrid selection indices and blended feature banks per budget & mode
        arm_inputs: dict[str, tuple[np.ndarray, Any, float, int, int]] = {}
        for cap in budgets:
            c = int(cap)
            c_idx, c_merged = cand_banks[c]
            arm_inputs[f"cand_{c}"] = (c_idx, c_merged, 0.0, 0, 0)

            for mode in MODE_STEMS:
                seg_scores = score_segments_from_c2_attentions(raw_mean, null_mean, mode)
                sel_idx = c1.hybrid_allocate_tokens(
                    seg_scores,
                    backbone_idx,
                    area,
                    grids,
                    cap=c,
                    backbone_ratio=backbone_ratio,
                    segments=segs,
                )
                blended = blend_hybrid_features(feats, backbone_merged, sel_idx, backbone_idx)
                vis_bank = feats.clone()
                vis_bank[torch.as_tensor(sel_idx, device=feats.device, dtype=torch.long)] = blended
                loc_ms = q_loc_ms + (null_ms if mode == "late_causal" else 0.0)
                arm_inputs[f"optc_v2_{mode}_{c}"] = (
                    sel_idx,
                    vis_bank,
                    float(loc_ms),
                    archive_bytes_bf16,
                    archive_bytes_4bit,
                )

        # Stage 2b: Evaluate 4 cyclic option permutations (use_cache=False, output_attentions=False)
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            shift = int(perm["shift"])
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor,
                tokenizer=processor.tokenizer,
                video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n,
                device=model.device,
            )
            raw_pos = base._compute_video_rope_position_ids(
                sub["get_rope_index"],
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                video_grid_thw=grid,
                second_per_grid_ts=seconds,
                mm_token_type_ids=base._video_type_ids(ids, tid),
            ).cpu().numpy()
            visual = (ids[0] == tid).cpu().numpy()
            slots = np.flatnonzero(visual)
            if len(slots) != n:
                raise ValueError("Video slot count mismatch")
            pos = a1.apply_teacher_positions(raw_pos, visual, teacher_mode)

            for arm_name, (idx, vis_bank, loc_ms, arch_bf16, arch_4bit) in arm_inputs.items():
                keep = ~visual
                keep[slots[idx]] = True
                logits, qa_ms = base._run_lm_prefill_with_vis_embeds(
                    submods=sub,
                    input_ids=ids,
                    video_tid=tid,
                    vis_embeds=vis_bank,
                    keep_mask=torch.as_tensor(keep, device=ids.device),
                    position_ids=torch.as_tensor(pos, device=ids.device),
                    compact_pos=False,
                    option_token_ids=option_ids,
                )
                row = base._score_logits_record(
                    logits,
                    perm["answer"],
                    experiment=f"optc_v2_{teacher_mode}",
                    arm=arm_name,
                    item=item,
                    extra=dict(
                        shift=shift,
                        original_answer=item["answer"],
                        kept_vis=len(idx),
                        write_ms=write_ms,
                        localize_ms=loc_ms,
                        read_ms=float(qa_ms + loc_ms),
                        archive_bytes_bf16=arch_bf16,
                        archive_bytes_4bit=arch_4bit,
                    ),
                )
                if row["non_finite_logits"]:
                    raise ValueError(f"Non-finite logits for {item['question_id']} {arm_name}")
                row["original_pred"] = LETTERS[(LETTERS.index(row["pred"]) - shift) % 4]
                rows.append(row)

    np.savez_compressed(
        audit_path,
        grid=grid.cpu().numpy(),
        segment_bounds=np.array(segs, dtype=np.int64),
        cand_1900_idx=backbone_idx,
        null_mean=null_mean,
        raw_mean=np.stack(raw_mean_list, axis=0),
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Option C v2: coarse-to-fine backbone-attention retrieval on dev32.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--teacher", choices=["orig", "T33"], default="T33")
    parser.add_argument("--backbone-cap", type=int, default=1900)
    parser.add_argument("--backbone-ratio", type=float, default=0.5)
    parser.add_argument("--num-segments", type=int, default=16)
    parser.add_argument("--merge-threshold", type=float, default=0.5)
    args = parser.parse_args()

    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if manifest_sha != a1.DEV32_MANIFEST_SHA256:
        raise ValueError(f"Option C v2 dev32 check requires dev32 manifest ({a1.DEV32_MANIFEST_SHA256}), got {manifest_sha}")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups = load_dev32(args.manifest)
    keys = [(v, x["question_id"]) for v in sorted(groups) for x in groups[v]]
    arms = build_optc_v2_arms(args.budgets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        stage="option_c_v2",
        commit=base._git_head_short(base.REPO_ROOT),
        model=args.model_name,
        manifest_sha256=manifest_sha,
        budgets=list(args.budgets),
        teacher=args.teacher,
        backbone_cap=args.backbone_cap,
        backbone_ratio=args.backbone_ratio,
        num_segments=args.num_segments,
        merge_threshold=args.merge_threshold,
        attn_implementation="eager",
        arms=arms,
        transformers=str(transformers.__version__),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    config = args.out_dir / "run.json"
    if config.exists() and json.loads(config.read_text(encoding="utf8")) != meta:
        raise ValueError("Changed configuration; use a fresh --out-dir")
    config.write_text(json.dumps(meta, indent=2), encoding="utf8")

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, dtype=torch.bfloat16, device_map="auto", attn_implementation="eager"
    ).eval()
    sub = base._resolve_qwen_vl_submodules(model)
    option_ids = {a: int(processor.tokenizer.encode(a, add_special_tokens=False)[-1]) for a in LETTERS}

    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for i, vid in enumerate(sorted(groups), 1):
            path = args.out_dir / f"video_{i:02d}.jsonl"
            if path.exists():
                batch = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
            else:
                batch = evaluate_video(
                    groups[vid],
                    model,
                    processor,
                    sub,
                    option_ids,
                    path.with_suffix(".npz"),
                    budgets=args.budgets,
                    teacher_mode=args.teacher,
                    backbone_cap=args.backbone_cap,
                    backbone_ratio=args.backbone_ratio,
                    num_segments=args.num_segments,
                    merge_threshold=args.merge_threshold,
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x) + "\n" for x in batch), encoding="utf8")
                tmp.replace(path)
            epc.summarize(batch, [k for k in keys if k[0] == vid], arms=arms, comparisons=[])
            rows.extend(batch)
            print(f"[{i}/{len(groups)}] {vid} {len(rows)}/{len(keys) * len(arms) * 4}", flush=True)

    report = summarize_optc_v2(rows, keys, budgets=args.budgets)
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
