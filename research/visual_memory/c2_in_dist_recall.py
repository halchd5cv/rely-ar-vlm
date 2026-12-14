"""Gate C2: In-distribution backbone attention recall diagnostic against A1 Oracle.

Before running another full 5,376-row QA evaluation, verifies whether query-to-vision
cross-modal attention inside a true in-distribution forward pass (with real
``<|vision_start|>``, ``<|vision_end|>``, and 3D mRoPE positions on a bounded
1900-token backbone) retrieves the high-utility segments identified by Gate A1
(``q_u_gt``) well above the random baseline (0.250 for Top-4 of 16).

Evaluates three scoring modes across every layer and layer band:
  - ``raw``: query-to-segment attention ``A_raw(q, g)``
  - ``causal_diff``: additive TDE ``A_raw(q, g) - A_null(g)``
  - ``causal_ratio``: multiplicative log-ratio TDE ``log((A_raw(q, g) + eps) / (A_null(g) + eps))``

where ``A_null(g)`` is measured once per video using a neutral prompt
("Describe the main events in this video.") to remove attention-sink and static-hub
confounders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory import a1_oracle_headroom as a1
from research.visual_memory import c1_query_retrieval as c1
from research.visual_memory.eval_position_controls import base, encode_video, load_dev32

NEUTRAL_QUERY = c1.NEUTRAL_QUERY


def aggregate_segment_attention(
    token_attn: np.ndarray,
    kept_idx: np.ndarray,
    tgrid_area: int,
    segments: Sequence[tuple[int, int]],
    mode: str = "mean",
) -> np.ndarray:
    """Aggregate kept-token attention ``(N_kept,)`` or ``(L, N_kept)`` onto ``G`` segments.

    Args:
        token_attn: Attention weights over ``kept_idx`` tokens.
        kept_idx: Sorted 1D original visual token indices of length ``N_kept``.
        tgrid_area: Number of spatial tokens per temporal grid (``H * W``).
        segments: List of ``(start_t, end_t)`` temporal grid intervals.
        mode: ``"mean"`` (normalizes by kept tokens in segment) or ``"sum"``.
    """
    arr = np.asarray(token_attn, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D token_attn, got shape {arr.shape}")
    kept = np.asarray(kept_idx, dtype=np.int64)
    if arr.shape[1] != len(kept):
        raise ValueError(f"Mismatch between attention len {arr.shape[1]} and kept_idx {len(kept)}")
    if mode not in ("mean", "sum"):
        raise ValueError(f"Unsupported aggregation mode: {mode}")

    t_coords = kept // int(tgrid_area)
    out = np.zeros((arr.shape[0], len(segments)), dtype=np.float64)
    for g, (st, ed) in enumerate(segments):
        mask = (t_coords >= st) & (t_coords < ed)
        if not np.any(mask):
            continue
        seg_vals = arr[:, mask]
        out[:, g] = seg_vals.mean(axis=1) if mode == "mean" else seg_vals.sum(axis=1)
    return out[0] if was_1d else out


def causal_ratio_scores(
    raw_scores: np.ndarray,
    null_scores: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute log-ratio causal lift ``log((raw + eps) / (null + eps))`` removing static hubs."""
    raw = np.asarray(raw_scores, dtype=np.float64)
    null = np.asarray(null_scores, dtype=np.float64)
    if raw.shape != null.shape:
        raise ValueError(f"Shape mismatch between raw {raw.shape} and null {null.shape}")
    return np.log((np.maximum(raw, 0.0) + float(eps)) / (np.maximum(null, 0.0) + float(eps)))


def _layer_bands(num_layers: int) -> dict[str, slice]:
    t1 = max(1, num_layers // 3)
    t2 = max(t1 + 1, (2 * num_layers) // 3)
    return {
        "early": slice(0, t1),
        "mid": slice(t1, t2),
        "late": slice(t2, num_layers),
        "all": slice(0, num_layers),
    }


def summarize_c2_recall(
    per_video_scores: dict[str, dict[str, np.ndarray]],
    per_video_oracle: dict[str, np.ndarray],
    *,
    top_k: int = 4,
    seed: int = 55,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Evaluate all layers & bands against A1 ``q_u_gt`` oracle utilities.

    ``per_video_scores[vid]`` maps ``"raw"`` and ``"null"`` to arrays of shape
    ``(Q, L, G)`` and ``(L, G)`` respectively; ``per_video_oracle[vid]`` has shape ``(Q, G)``.
    """
    vids = sorted(per_video_oracle)
    if not vids or set(per_video_scores) != set(vids):
        raise ValueError("Video ID mismatch between scores and oracle utilities")

    sample_raw = per_video_scores[vids[0]]["raw"]
    num_layers = int(sample_raw.shape[1])
    bands = _layer_bands(num_layers)

    def _eval_scorer(name: str, score_fn) -> dict[str, Any]:
        vid_r4, vid_r2, vid_rho = [], [], []
        for v in vids:
            oracle_q = per_video_oracle[v]
            pred_q = score_fn(per_video_scores[v])
            r4_list, r2_list, rho_list = [], [], []
            for qi in range(oracle_q.shape[0]):
                r4, rho = c1.retrieval_recall_vs_oracle(pred_q[qi], oracle_q[qi], top_k=top_k)
                r2, _ = c1.retrieval_recall_vs_oracle(pred_q[qi], oracle_q[qi], top_k=2)
                r4_list.append(r4)
                r2_list.append(r2)
                rho_list.append(rho)
            vid_r4.append(float(np.mean(r4_list)))
            vid_r2.append(float(np.mean(r2_list)))
            vid_rho.append(float(np.mean(rho_list)))
        return {
            "name": name,
            "top4_recall": float(np.mean(vid_r4)),
            "top2_recall": float(np.mean(vid_r2)),
            "spearman": float(np.mean(vid_rho)),
            "_per_video_r4": np.array(vid_r4, dtype=np.float64),
        }

    candidates: dict[str, dict[str, Any]] = {}
    for layer in range(num_layers):
        candidates[f"raw_L{layer:02d}"] = _eval_scorer(
            f"raw_L{layer:02d}", lambda d, l=layer: d["raw"][:, l, :]
        )
        candidates[f"causal_diff_L{layer:02d}"] = _eval_scorer(
            f"causal_diff_L{layer:02d}",
            lambda d, l=layer: c1.causal_debias_scores(
                d["raw"][:, l, :], np.broadcast_to(d["null"][None, l, :], d["raw"][:, l, :].shape)
            ),
        )
        candidates[f"causal_ratio_L{layer:02d}"] = _eval_scorer(
            f"causal_ratio_L{layer:02d}",
            lambda d, l=layer: causal_ratio_scores(
                d["raw"][:, l, :], np.broadcast_to(d["null"][None, l, :], d["raw"][:, l, :].shape)
            ),
        )

    for bname, bslice in bands.items():
        candidates[f"raw_band_{bname}"] = _eval_scorer(
            f"raw_band_{bname}", lambda d, s=bslice: d["raw"][:, s, :].mean(axis=1)
        )
        candidates[f"causal_diff_band_{bname}"] = _eval_scorer(
            f"causal_diff_band_{bname}",
            lambda d, s=bslice: c1.causal_debias_scores(
                d["raw"][:, s, :].mean(axis=1),
                np.broadcast_to(d["null"][None, s, :].mean(axis=1), d["raw"][:, s, :].mean(axis=1).shape),
            ),
        )
        candidates[f"causal_ratio_band_{bname}"] = _eval_scorer(
            f"causal_ratio_band_{bname}",
            lambda d, s=bslice: causal_ratio_scores(
                d["raw"][:, s, :].mean(axis=1),
                np.broadcast_to(d["null"][None, s, :].mean(axis=1), d["raw"][:, s, :].mean(axis=1).shape),
            ),
        )

    raw_keys = [k for k in candidates if k.startswith("raw_")]
    causal_keys = [k for k in candidates if k.startswith("causal_")]
    best_raw_k = max(raw_keys, key=lambda k: candidates[k]["top4_recall"])
    best_causal_k = max(causal_keys, key=lambda k: candidates[k]["top4_recall"])

    draws = np.random.default_rng(seed).integers(len(vids), size=(n_boot, len(vids)))
    best_raw_arr = candidates[best_raw_k]["_per_video_r4"]
    best_causal_arr = candidates[best_causal_k]["_per_video_r4"]
    diff_causal_raw = best_causal_arr - best_raw_arr
    diff_causal_rand = best_causal_arr - (float(top_k) / float(sample_raw.shape[2]))

    band_summary = {
        k: {m: v for m, v in candidates[k].items() if not m.startswith("_")}
        for k in candidates
        if "_band_" in k
    }
    top10 = sorted(
        ({m: v for m, v in info.items() if not m.startswith("_")} for info in candidates.values()),
        key=lambda x: (-x["top4_recall"], -x["spearman"]),
    )[:10]

    return {
        "videos": len(vids),
        "num_layers": num_layers,
        "random_baseline_top4": float(top_k) / float(sample_raw.shape[2]),
        "best_raw": {m: v for m, v in candidates[best_raw_k].items() if not m.startswith("_")},
        "best_causal": {m: v for m, v in candidates[best_causal_k].items() if not m.startswith("_")},
        "contrasts": {
            "best_causal_minus_best_raw": {
                "delta": float(diff_causal_raw.mean()),
                "ci95": np.quantile(diff_causal_raw[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                "positive_videos": int((diff_causal_raw > 0).sum()),
            },
            "best_causal_minus_random": {
                "delta": float(diff_causal_rand.mean()),
                "ci95": np.quantile(diff_causal_rand[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                "positive_videos": int((diff_causal_rand > 0).sum()),
            },
        },
        "bands": band_summary,
        "top10_scorers": top10,
        "gate_pass_recall_040": bool(candidates[best_causal_k]["top4_recall"] >= 0.40),
        "gate_pass_recall_045": bool(candidates[best_causal_k]["top4_recall"] >= 0.45),
    }


def _extract_prompt_attention(
    sub: dict[str, Any],
    processor: Any,
    feats: Any,
    grid: Any,
    seconds: Any,
    kept_idx: np.ndarray,
    prompt_text: str,
    tid: int,
    teacher_mode: str,
    device: Any,
    *, total_vis: int | None = None,
) -> np.ndarray:
    """Run one in-distribution forward pass on ``kept_idx`` and return ``(L, N_kept)`` attention."""
    import torch

    n = len(feats) if total_vis is None else total_vis
    ids = base._build_prompt_ids_from_video_meta(
        processor=processor,
        tokenizer=processor.tokenizer,
        video_tid=tid,
        prompt_text=prompt_text,
        total_vis=n,
        device=device,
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

    keep = ~visual
    keep[slots[kept_idx]] = True
    keep_t = torch.as_tensor(keep, device=device)

    compact_ids = ids[:, keep_t]
    comp_embeds = sub["embed_tokens"](compact_ids).clone()
    selected = feats[torch.as_tensor(kept_idx, device=device)] if total_vis is None else feats
    comp_embeds[0, compact_ids[0] == tid] = selected.to(comp_embeds)
    comp_pos = torch.as_tensor(pos[:, :, keep], device=device)
    comp_attn = torch.ones((1, int(comp_embeds.shape[1])), device=device, dtype=torch.long)

    comp_vis_mask = (ids[0, keep_t] == tid).cpu().numpy()
    vis_pos_comp = np.flatnonzero(comp_vis_mask)
    # Query text tokens start strictly after <|vision_end|> (which is vis_pos_comp[-1] + 1)
    q_start = int(vis_pos_comp[-1]) + 2
    if q_start >= int(comp_embeds.shape[1]):
        raise ValueError("Missing query text tokens after <|vision_end|>")

    lm_out = sub["language_model"](
        inputs_embeds=comp_embeds,
        attention_mask=comp_attn,
        position_ids=comp_pos,
        output_attentions=True,
        use_cache=False,
    )
    vis_idx_t = torch.as_tensor(vis_pos_comp, device=device, dtype=torch.long)
    layer_vecs = [
        layer_att[0, :, q_start:, :][:, :, vis_idx_t].float().mean(dim=(0, 1)).cpu().numpy()
        for layer_att in lm_out.attentions
    ]
    del lm_out
    return np.stack(layer_vecs, axis=0)


def extract_video_attentions(
    items: list[dict[str, Any]],
    model: Any,
    processor: Any,
    sub: dict[str, Any],
    audit_path: Path,
    *,
    backbone_cap: int = 1900,
    num_segments: int = 16,
    teacher_mode: str = "orig",
) -> None:
    """Extract and archive per-layer in-distribution segment attentions for one video."""
    feats, grid, seconds = encode_video(items, model, processor, sub)
    n = int(len(feats))
    grids = int(grid[0, 0].item())
    tid = int(model.config.video_token_id)
    hw = base._infer_post_merge_hw(n, grid)
    if hw is None or grids * hw[0] * hw[1] != n:
        raise ValueError(f"Expected uniform grid geometry, got n={n}, grids={grids}, hw={hw}")
    area = int(hw[0] * hw[1])
    segs = a1.segment_bounds(grids, num_segments)

    kept_idx, merged_feats = base._run_candidate_selection_and_merge(
        vis_feats=feats,
        timestamps=base._build_timestamps_from_grid(n, grid),
        spatial_hw=hw,
        num_tgrids=grids,
        cap=int(backbone_cap),
    )
    kept_idx = np.sort(kept_idx)
    if len(np.unique(kept_idx)) != int(backbone_cap):
        raise ValueError(f"Expected {backbone_cap} unique backbone tokens, got {len(kept_idx)}")

    null_tok = _extract_prompt_attention(
        sub, processor, merged_feats, grid, seconds, kept_idx, NEUTRAL_QUERY, tid, teacher_mode, model.device
    )
    null_mean = aggregate_segment_attention(null_tok, kept_idx, area, segs, mode="mean")
    null_sum = aggregate_segment_attention(null_tok, kept_idx, area, segs, mode="sum")

    raw_mean_list, raw_sum_list = [], []
    for item in items:
        q_tok = _extract_prompt_attention(
            sub, processor, merged_feats, grid, seconds, kept_idx, item["question"], tid, teacher_mode, model.device
        )
        raw_mean_list.append(aggregate_segment_attention(q_tok, kept_idx, area, segs, mode="mean"))
        raw_sum_list.append(aggregate_segment_attention(q_tok, kept_idx, area, segs, mode="sum"))

    np.savez_compressed(
        audit_path,
        grid=grid.cpu().numpy(),
        kept_idx=kept_idx,
        segment_bounds=np.array(segs, dtype=np.int64),
        null_mean=null_mean,
        null_sum=null_sum,
        raw_mean=np.stack(raw_mean_list, axis=0),
        raw_sum=np.stack(raw_sum_list, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate C2: In-distribution attention recall vs A1 Oracle.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--a1-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--backbone-cap", type=int, default=1900)
    parser.add_argument("--num-segments", type=int, default=16)
    parser.add_argument("--teacher", choices=["orig", "T33"], default="orig")
    args = parser.parse_args()

    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if manifest_sha != a1.DEV32_MANIFEST_SHA256:
        raise ValueError(f"Gate C2 requires dev32 manifest ({a1.DEV32_MANIFEST_SHA256}), got {manifest_sha}")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups = load_dev32(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        stage="c2_recall",
        commit=base._git_head_short(base.REPO_ROOT),
        model=args.model_name,
        manifest_sha256=manifest_sha,
        backbone_cap=args.backbone_cap,
        num_segments=args.num_segments,
        teacher=args.teacher,
        attn_implementation="eager",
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

    per_vid_mean: dict[str, dict[str, np.ndarray]] = {}
    per_vid_sum: dict[str, dict[str, np.ndarray]] = {}
    per_vid_oracle_gt: dict[str, np.ndarray] = {}
    per_vid_oracle_kl: dict[str, np.ndarray] = {}

    with torch.inference_mode():
        for i, vid in enumerate(sorted(groups), 1):
            npz_path = args.out_dir / f"video_{i:02d}.npz"
            if not npz_path.exists():
                extract_video_attentions(
                    groups[vid],
                    model,
                    processor,
                    sub,
                    npz_path,
                    backbone_cap=args.backbone_cap,
                    num_segments=args.num_segments,
                    teacher_mode=args.teacher,
                )
            with np.load(npz_path) as z:
                per_vid_mean[vid] = {"raw": z["raw_mean"], "null": z["null_mean"]}
                per_vid_sum[vid] = {"raw": z["raw_sum"], "null": z["null_sum"]}
            a1_npz = args.a1_dir / f"video_{i:02d}.npz"
            if not a1_npz.exists():
                raise FileNotFoundError(f"Missing A1 archive file: {a1_npz}")
            with np.load(a1_npz) as za:
                per_vid_oracle_gt[vid] = za["q_u_gt"]
                per_vid_oracle_kl[vid] = za["q_u_kl"]
            print(f"[{i}/{len(groups)}] {vid} extracted", flush=True)

    report = {
        "mean_pool_vs_u_gt": summarize_c2_recall(per_vid_mean, per_vid_oracle_gt),
        "sum_pool_vs_u_gt": summarize_c2_recall(per_vid_sum, per_vid_oracle_gt),
        "mean_pool_vs_u_kl": summarize_c2_recall(per_vid_mean, per_vid_oracle_kl),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
