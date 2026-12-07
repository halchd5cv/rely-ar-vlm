"""Stage 1 diagnostics runner on the native ``videos`` pipeline.

Encodes ViT visual features once per question and evaluates:
1. ``buf_units``-aware 2x2 decomposition: ``{orig_quota, sp_quota} x {orig_intra, sp_intra}``
   plus diagonal exact-index reconciliation against real streaming runs (``orig_stream``, ``sp_stream``).
2. Reverse intra-frame causal dedup diagnostic (``tril`` vs ``triu``) preserving real 2D
   coordinates, mRoPE position IDs, and inter-frame motion.
3. Source -> anchor 2D grid Euclidean distance and same-2x2-block merge statistics for
   ``merge_only`` (``merge_threshold=0.5``) under ``orig_stream`` vs ``sp_stream``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local CPU envs without PyTorch
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import (  # noqa: E402
    OPTION_LETTERS,
    _measure_kv_cache_bytes,
    _resolve_qwen_vl_submodules,
    _sanitize_json_value,
    _unwrap_visual_features,
    build_mcqa_prompt,
    extract_option_choice,
)
from research.visual_memory.eval_fluxmem import (  # noqa: E402
    _compute_video_rope_position_ids,
    _count_visual_tokens,
    _git_head_short,
)
from research.visual_memory.eval_native_videos import (  # noqa: E402
    _build_dry_run_components,
    _build_timestamps_from_grid,
    _compute_kept_per_tgrid,
    _infer_post_merge_hw,
    _write_outputs,
)
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402
from research.visual_memory.run_probes import (  # noqa: E402
    _compute_spatial_block_ids_np,
    select_streaming_zero_probe,
    select_streaming_zero_probe_with_scores,
)

DIAG_ARMS = (
    ("orig_stream", "StreamingZeroProbe"),
    ("sp_stream", "StreamingZeroProbe_spatial2x2"),
    ("rev_stream", "StreamingZeroProbe_revdedup"),
    ("c00_orig_q_orig_intra", "Stage1_c00_origQ_origIntra"),
    ("c01_orig_q_sp_intra", "Stage1_c01_origQ_spIntra"),
    ("c10_sp_q_orig_intra", "Stage1_c10_spQ_origIntra"),
    ("c11_sp_q_sp_intra", "Stage1_c11_spQ_spIntra"),
)


def select_within_tgrid_fixed_quota(
    raw_scores: np.ndarray,
    quotas: Sequence[int],
    spatial_block_size: int,
    spatial_grid_hw: tuple[int, int],
) -> np.ndarray:
    """Selects exact ``quotas[t]`` tokens per t-grid using fixed ``raw_scores``."""
    h, w = int(spatial_grid_hw[0]), int(spatial_grid_hw[1])
    per_grid = h * w
    scores = np.asarray(raw_scores, dtype=np.float32)
    n_tg = len(quotas)
    if scores.size != n_tg * per_grid:
        raise ValueError(
            f"raw_scores length {scores.size} != len(quotas)*H*W ({n_tg}*{per_grid})"
        )
    block_ids = None
    num_blocks = 0
    if int(spatial_block_size) > 0:
        block_ids, num_blocks = _compute_spatial_block_ids_np(h, w, int(spatial_block_size))

    kept_parts: list[np.ndarray] = []
    local_idx = np.arange(per_grid, dtype=np.int64)
    for t, q_raw in enumerate(quotas):
        q = max(0, min(per_grid, int(q_raw)))
        if q == 0:
            continue
        st = t * per_grid
        if q == per_grid:
            kept_parts.append(st + local_idx)
            continue
        sc = scores[st : st + per_grid].copy()
        order = np.lexsort((local_idx, -sc))
        if block_ids is not None:
            is_rep = np.zeros(per_grid, dtype=bool)
            seen = np.zeros(num_blocks, dtype=bool)
            for pos in order:
                bid = int(block_ids[pos])
                if not seen[bid]:
                    seen[bid] = True
                    is_rep[pos] = True
            sc = (sc + is_rep.astype(np.float32) * 2.0).astype(np.float32)
            order = np.lexsort((local_idx, -sc))
        sel = np.sort(order[:q]) + st
        kept_parts.append(sel.astype(np.int64))
    if not kept_parts:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(kept_parts, axis=0)


def compute_merge_spatial_geometry(
    vis_feats: np.ndarray,
    kept_idx: np.ndarray,
    spatial_grid_hw: tuple[int, int],
    num_tgrids: int,
    *,
    block_size: int = 2,
    merge_threshold: float = 0.5,
) -> dict[str, float]:
    """Measures source->anchor 2D grid Euclidean distance and same-block fraction."""
    feats = np.asarray(vis_feats, dtype=np.float32)
    kept = np.unique(np.asarray(kept_idx, dtype=np.int64))
    h, w = int(spatial_grid_hw[0]), int(spatial_grid_hw[1])
    per_grid = h * w
    total_vis = int(feats.shape[0])
    if total_vis != num_tgrids * per_grid or kept.size == 0 or kept.size >= total_vis:
        return {
            "dropped": float(max(0, total_vis - int(kept.size))),
            "merged": 0.0,
            "mean_l2_dist": 0.0,
            "same_block_merged": 0.0,
            "zero_dist_count": 0.0,
        }

    is_kept = np.zeros(total_vis, dtype=bool)
    is_kept[kept] = True
    dists: list[float] = []
    same_block = 0
    merged = 0
    for t in range(num_tgrids):
        st = t * per_grid
        ed = (t + 1) * per_grid
        kept_loc = kept[(kept >= st) & (kept < ed)] - st
        drop_loc = np.flatnonzero(~is_kept[st:ed])
        if kept_loc.size == 0 or drop_loc.size == 0:
            continue
        k_vec = feats[st + kept_loc]
        d_vec = feats[st + drop_loc]
        k_norm = k_vec / np.maximum(np.linalg.norm(k_vec, axis=1, keepdims=True), 1e-8)
        d_norm = d_vec / np.maximum(np.linalg.norm(d_vec, axis=1, keepdims=True), 1e-8)
        sim = d_norm @ k_norm.T
        best_col = np.argmax(sim, axis=1)
        best_sim = sim[np.arange(drop_loc.size), best_col]
        valid = best_sim >= float(merge_threshold)
        if not np.any(valid):
            continue
        for dl, kc in zip(drop_loc[valid].tolist(), kept_loc[best_col[valid]].tolist()):
            dy, dx = divmod(dl, w)
            ky, kx = divmod(kc, w)
            dists.append(math.hypot(dy - ky, dx - kx))
            if (dy // block_size, dx // block_size) == (ky // block_size, kx // block_size):
                same_block += 1
            merged += 1

    return {
        "dropped": float(total_vis - int(kept.size)),
        "merged": float(merged),
        "mean_l2_dist": float(np.mean(dists)) if dists else 0.0,
        "same_block_merged": float(same_block),
        "zero_dist_count": float(sum(1 for d in dists if d == 0.0)),
    }


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    sa = set(a.tolist())
    sb = set(b.tolist())
    union = sa | sb
    return float(len(sa & sb) / len(union)) if union else 1.0


def _spatial_row_col_counts(kept_idx: np.ndarray, h: int, w: int) -> tuple[Counter[int], Counter[int]]:
    per_grid = h * w
    locs = np.asarray(kept_idx, dtype=np.int64) % per_grid
    ys = (locs // w).tolist()
    xs = (locs % w).tolist()
    return Counter(ys), Counter(xs)


def run_stage1_diagnostics(
    *,
    items: Sequence[dict[str, Any]],
    model: Any,
    processor: Any,
    out_dir: Path,
    budget_ratio: float = 0.25,
    spatial_block_size: int = 2,
    merge_threshold: float = 0.5,
    use_submods: bool = True,
    load_pil_frames: bool = True,
    dtype: Any = None,
) -> dict[str, Any]:
    """Runs Stage 1 diagnostics and writes per-arm predictions + summary report."""
    tokenizer = processor.tokenizer
    option_token_ids = {
        letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
        for letter in OPTION_LETTERS
    }
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    model_device = getattr(model, "device", "cpu")
    submods = _resolve_qwen_vl_submodules(model) if use_submods else None

    pil_image_cls = None
    if load_pil_frames:
        from PIL import Image

        pil_image_cls = Image

    arm_records: dict[str, list[dict[str, Any]]] = {arm: [] for arm, _ in DIAG_ARMS}
    arm_label_map = dict(DIAG_ARMS)

    c00_exact = 0
    c11_exact = 0
    c00_jaccards: list[float] = []
    c11_jaccards: list[float] = []
    orig_vs_rev_jaccards: list[float] = []

    row_counts = {k: Counter() for k in ("orig_stream", "sp_stream", "rev_stream")}
    col_counts = {k: Counter() for k in ("orig_stream", "sp_stream", "rev_stream")}
    merge_geom_acc = {
        "orig_stream": {"dropped": 0.0, "merged": 0.0, "same_block": 0.0, "dist_weighted": 0.0},
        "sp_stream": {"dropped": 0.0, "merged": 0.0, "same_block": 0.0, "dist_weighted": 0.0},
    }
    per_question_diag: list[dict[str, Any]] = []
    seen_videos: set[str] = set()

    infer_ctx = torch.inference_mode() if torch is not None else nullcontext()
    with infer_ctx:
        for item in items:
            vid = str(item["video_id"])
            qid = str(item["question_id"])
            is_cold = vid not in seen_videos
            seen_videos.add(vid)

            if load_pil_frames and pil_image_cls is not None:
                frames_input = [pil_image_cls.open(p).convert("RGB") for p in item["frame_paths"]]
            else:
                frames_input = list(item["frame_paths"])

            prompt_text = build_mcqa_prompt(item["question"], item["options"])
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": frames_input},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            chat_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[chat_text],
                videos=[frames_input],
                padding=True,
                return_tensors="pt",
            )
            if hasattr(inputs, "to"):
                inputs = inputs.to(model_device)

            input_ids = inputs["input_ids"]
            video_grid_thw = inputs.get("video_grid_thw")
            attention_mask = inputs["attention_mask"]
            total_vis = _count_visual_tokens(input_ids, getattr(model, "config", None), tokenizer)
            target_budget = max(1, min(total_vis, int(round(total_vis * float(budget_ratio)))))
            spatial_hw = _infer_post_merge_hw(total_vis, video_grid_thw)
            if spatial_hw is None:
                raise ValueError(f"Cannot infer post-merge (H, W) for {qid}: total_vis={total_vis}, thw={video_grid_thw!r}")
            timestamps = _build_timestamps_from_grid(total_vis, video_grid_thw)

            if submods is not None:
                inputs_embeds = submods["embed_tokens"](input_ids).clone()
                cfg = getattr(model, "config", None)
                video_tid = getattr(cfg, "video_token_id", None)
                if video_tid is None and tokenizer is not None:
                    video_tid = tokenizer.convert_tokens_to_ids("<|video_pad|>")
                pixel_values_videos = inputs.get("pixel_values_videos")
                if dtype is not None and pixel_values_videos is not None:
                    pixel_values_videos = pixel_values_videos.to(dtype=dtype)
                if hasattr(model, "get_video_features"):
                    vis_out = model.get_video_features(pixel_values_videos, video_grid_thw)
                else:
                    vis_out = submods["visual"](pixel_values_videos, grid_thw=video_grid_thw)
                vis_feats_dev = _unwrap_visual_features(vis_out).to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
                vis_mask = input_ids[0] == int(video_tid)
                inputs_embeds[0, vis_mask] = vis_feats_dev
                position_ids = _compute_video_rope_position_ids(
                    submods["get_rope_index"],
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    video_grid_thw=video_grid_thw,
                    second_per_grid_ts=inputs.get("second_per_grid_ts"),
                    mm_token_type_ids=inputs.get("mm_token_type_ids"),
                )
                sel_input = inputs_embeds[0, vis_mask]
                vis_feats_np = sel_input.detach().float().cpu().numpy()
                vis_positions = vis_mask.nonzero(as_tuple=True)[0]
            else:
                rng = np.random.default_rng(7)
                vis_feats_np = rng.normal(size=(total_vis, 16)).astype(np.float32)
                sel_input = vis_feats_np

            kept_orig, raw_scores_orig = select_streaming_zero_probe_with_scores(
                sel_input, timestamps, budget=target_budget, spatial_block_size=0
            )
            kept_sp, _ = select_streaming_zero_probe_with_scores(
                sel_input,
                timestamps,
                budget=target_budget,
                spatial_block_size=int(spatial_block_size),
                spatial_grid_hw=spatial_hw,
            )
            kept_rev = select_streaming_zero_probe(
                sel_input,
                timestamps,
                budget=target_budget,
                spatial_block_size=0,
                intra_frame_dedup_order="reverse",
            )

            n_tg, q_orig = _compute_kept_per_tgrid(total_vis, kept_orig, video_grid_thw)
            _, q_sp = _compute_kept_per_tgrid(total_vis, kept_sp, video_grid_thw)

            c00 = select_within_tgrid_fixed_quota(raw_scores_orig, q_orig, 0, spatial_hw)
            c01 = select_within_tgrid_fixed_quota(raw_scores_orig, q_orig, int(spatial_block_size), spatial_hw)
            c10 = select_within_tgrid_fixed_quota(raw_scores_orig, q_sp, 0, spatial_hw)
            c11 = select_within_tgrid_fixed_quota(raw_scores_orig, q_sp, int(spatial_block_size), spatial_hw)

            is_c00_match = bool(np.array_equal(c00, kept_orig))
            is_c11_match = bool(np.array_equal(c11, kept_sp))
            j00 = _jaccard(c00, kept_orig)
            j11 = _jaccard(c11, kept_sp)
            j_rev = _jaccard(kept_orig, kept_rev)
            c00_exact += int(is_c00_match)
            c11_exact += int(is_c11_match)
            c00_jaccards.append(j00)
            c11_jaccards.append(j11)
            orig_vs_rev_jaccards.append(j_rev)

            for k_name, k_arr in (("orig_stream", kept_orig), ("sp_stream", kept_sp), ("rev_stream", kept_rev)):
                rc, cc = _spatial_row_col_counts(k_arr, spatial_hw[0], spatial_hw[1])
                row_counts[k_name].update(rc)
                col_counts[k_name].update(cc)

            g_orig = compute_merge_spatial_geometry(
                vis_feats_np, kept_orig, spatial_hw, n_tg, block_size=int(spatial_block_size), merge_threshold=merge_threshold
            )
            g_sp = compute_merge_spatial_geometry(
                vis_feats_np, kept_sp, spatial_hw, n_tg, block_size=int(spatial_block_size), merge_threshold=merge_threshold
            )
            for k_name, g_val in (("orig_stream", g_orig), ("sp_stream", g_sp)):
                merge_geom_acc[k_name]["dropped"] += g_val["dropped"]
                merge_geom_acc[k_name]["merged"] += g_val["merged"]
                merge_geom_acc[k_name]["same_block"] += g_val["same_block_merged"]
                merge_geom_acc[k_name]["dist_weighted"] += g_val["mean_l2_dist"] * g_val["merged"]

            per_question_diag.append(
                {
                    "question_id": qid,
                    "video_id": vid,
                    "c00_exact_match": is_c00_match,
                    "c11_exact_match": is_c11_match,
                    "c00_jaccard": j00,
                    "c11_jaccard": j11,
                    "orig_vs_rev_jaccard": j_rev,
                    "orig_merge_geom": g_orig,
                    "sp_merge_geom": g_sp,
                }
            )

            arm_indices = {
                "orig_stream": kept_orig,
                "sp_stream": kept_sp,
                "rev_stream": kept_rev,
                "c00_orig_q_orig_intra": c00,
                "c01_orig_q_sp_intra": c01,
                "c10_sp_q_orig_intra": c10,
                "c11_sp_q_sp_intra": c11,
            }

            prefill_cache: dict[bytes, tuple[dict[str, float], float, str, bool, float, float, int]] = {}
            answer = str(item["answer"]).strip().upper()
            for arm_key, kept_arr in arm_indices.items():
                cache_key = kept_arr.tobytes()
                if cache_key not in prefill_cache:
                    if submods is not None:
                        kept_rel = torch.as_tensor(kept_arr, device=inputs_embeds.device, dtype=torch.long)
                        keep_mask = ~vis_mask
                        if kept_rel.numel() > 0:
                            keep_mask[vis_positions[kept_rel]] = True
                        comp_embeds = inputs_embeds[:, keep_mask, :]
                        comp_attn = attention_mask[:, keep_mask]
                        comp_pos = position_ids[:, :, keep_mask] if position_ids.ndim == 3 else position_ids[:, keep_mask]
                        lm_out = submods["language_model"](
                            inputs_embeds=comp_embeds,
                            attention_mask=comp_attn,
                            position_ids=comp_pos,
                            use_cache=True,
                        )
                        logits_t = submods["lm_head"](lm_out.last_hidden_state[:, -1:, :])[0, -1, :]
                        raw_logits = {
                            letter: float(logits_t[tok_id].detach().cpu().item())
                            for letter, tok_id in option_token_ids.items()
                        }
                        kv_bytes, kv_layers = _measure_kv_cache_bytes(getattr(lm_out, "past_key_values", None))
                        kv_mib = float(kv_bytes / (1024.0 * 1024.0))
                        peak_mib = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if has_cuda else 0.0
                    else:
                        raw_logits = {"A": 2.0, "B": 3.0, "C": 0.5, "D": 0.2}
                        kv_mib = 1.0
                        kv_layers = 2
                        peak_mib = 0.0

                    non_finite = not all(np.isfinite(v) for v in raw_logits.values())
                    if non_finite:
                        pred = "INVALID"
                        entropy = float("nan")
                    else:
                        pred, entropy = extract_option_choice(raw_logits)
                    prefill_cache[cache_key] = (raw_logits, entropy, pred, non_finite, kv_mib, peak_mib, kv_layers)

                raw_logits, entropy, pred, non_finite, kv_mib, peak_mib, kv_layers = prefill_cache[cache_key]
                _, kept_per_tgrid = _compute_kept_per_tgrid(total_vis, kept_arr, video_grid_thw)
                kept_vis = int(kept_arr.size)
                arm_records[arm_key].append(
                    {
                        "method": arm_label_map[arm_key],
                        "base_method": "StreamingZeroProbe",
                        "merge_mode": "hard_drop",
                        "merge_threshold": float(merge_threshold),
                        "budget_ratio": float(budget_ratio),
                        "video_id": vid,
                        "question_id": qid,
                        "duration": str(item["duration"]),
                        "answer": answer,
                        "pred": pred,
                        "correct": int(not non_finite and pred == answer),
                        "non_finite_logits": bool(non_finite),
                        "option_logits": _sanitize_json_value(raw_logits),
                        "option_entropy": _sanitize_json_value(entropy),
                        "total_vis_tokens": int(total_vis),
                        "kept_vis_tokens": kept_vis,
                        "actual_retention_ratio": float(kept_vis / total_vis) if total_vis else 1.0,
                        "num_tgrids": int(n_tg),
                        "kept_per_tgrid": kept_per_tgrid,
                        "merged_dropped_tokens": 0,
                        "mean_anchor_weight": 1.0,
                        "max_anchor_weight": 1.0,
                        "vit_ms": 0.0,
                        "select_ms": 0.0,
                        "merge_ms": 0.0,
                        "prefill_ms": 0.0,
                        "wall_ms": 0.0,
                        "forward_ms": 0.0,
                        "peak_gpu_mib": float(peak_mib),
                        "kv_mib": float(kv_mib),
                        "kv_layers": int(kv_layers),
                        "is_cold": bool(is_cold),
                        "token_cap": None,
                        "decay": 1.0,
                        "kept_indices_sha256_16": hashlib.sha256(kept_arr.tobytes()).hexdigest()[:16],
                    }
                )

    n = len(items)
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_key, eff_name in DIAG_ARMS:
        recs = arm_records[arm_key]
        corr = sum(r["correct"] for r in recs)
        summary = {
            "method": eff_name,
            "base_method": "StreamingZeroProbe",
            "merge_mode": "hard_drop",
            "merge_threshold": float(merge_threshold),
            "budget_ratio": float(budget_ratio),
            "num_questions": n,
            "num_videos": len(seen_videos),
            "correct": int(corr),
            "acc": float(corr / n) if n else 0.0,
            "mean_total_vis_tokens": float(np.mean([r["total_vis_tokens"] for r in recs])) if n else 0.0,
            "mean_kept_vis_tokens": float(np.mean([r["kept_vis_tokens"] for r in recs])) if n else 0.0,
            "mean_actual_retention_ratio": float(np.mean([r["actual_retention_ratio"] for r in recs])) if n else 0.0,
            "mean_merged_dropped_tokens": 0.0,
            "mean_anchor_weight": 1.0,
            "max_anchor_weight": 1.0,
            "mean_vit_ms": 0.0,
            "mean_select_ms": 0.0,
            "mean_merge_ms": 0.0,
            "mean_prefill_ms": 0.0,
            "mean_wall_ms": 0.0,
            "mean_forward_ms": 0.0,
            "max_peak_gpu_mib": float(max(r["peak_gpu_mib"] for r in recs)) if n else 0.0,
            "mean_kv_mib": float(np.mean([r["kv_mib"] for r in recs])) if n else 0.0,
            "non_finite_count": int(sum(1 for r in recs if r["non_finite_logits"])),
        }
        _write_outputs(out_dir=out_dir / arm_key, records=recs, summary=summary)
        arm_summaries[arm_key] = summary

    merge_geom_summary: dict[str, dict[str, float]] = {}
    for k_name, acc_d in merge_geom_acc.items():
        m_cnt = acc_d["merged"]
        d_cnt = acc_d["dropped"]
        merge_geom_summary[k_name] = {
            "total_dropped": d_cnt,
            "total_merged": m_cnt,
            "merge_frac": float(m_cnt / d_cnt) if d_cnt > 0 else 0.0,
            "mean_l2_dist": float(acc_d["dist_weighted"] / m_cnt) if m_cnt > 0 else 0.0,
            "same_2x2_block_frac": float(acc_d["same_block"] / m_cnt) if m_cnt > 0 else 0.0,
        }

    diag_report = {
        "num_questions": n,
        "num_videos": len(seen_videos),
        "budget_ratio": float(budget_ratio),
        "spatial_block_size": int(spatial_block_size),
        "merge_threshold": float(merge_threshold),
        "diagonal_reconciliation": {
            "c00_exact_match": int(c00_exact),
            "c00_mean_jaccard": float(np.mean(c00_jaccards)) if c00_jaccards else 1.0,
            "c11_exact_match": int(c11_exact),
            "c11_mean_jaccard": float(np.mean(c11_jaccards)) if c11_jaccards else 1.0,
        },
        "orig_vs_rev_mean_jaccard": float(np.mean(orig_vs_rev_jaccards)) if orig_vs_rev_jaccards else 1.0,
        "arm_summaries": {k: {"correct": v["correct"], "acc": v["acc"]} for k, v in arm_summaries.items()},
        "row_distributions": {k: dict(sorted(v.items())) for k, v in row_counts.items()},
        "col_distributions": {k: dict(sorted(v.items())) for k, v in col_counts.items()},
        "merge_spatial_geometry": merge_geom_summary,
        "per_question": per_question_diag,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage1_diagnostics.json").write_text(
        json.dumps(_sanitize_json_value(diag_report), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    md_lines = [
        "# Stage 1 Diagnostics Summary",
        "",
        f"- Questions: `{n}` | Videos: `{len(seen_videos)}` | Budget: `{budget_ratio}`",
        f"- Diagonal match (`buf_units` check): `c00 == orig_stream`: `{c00_exact}/{n}` (`mean_jaccard={diag_report['diagonal_reconciliation']['c00_mean_jaccard']:.4f}`), "
        f"`c11 == sp_stream`: `{c11_exact}/{n}` (`mean_jaccard={diag_report['diagonal_reconciliation']['c11_mean_jaccard']:.4f}`)",
        "",
        "## 1. 2x2 Quota x Intra-Grid Selection + Reverse Dedup",
        "",
        "| Arm | Correct / Total | Acc |",
        "|---|---:|---:|",
    ]
    for arm_key, _ in DIAG_ARMS:
        s = arm_summaries[arm_key]
        md_lines.append(f"| `{arm_key}` | {s['correct']} / {n} | {s['acc']:.4f} |")
    md_lines.extend([
        "",
        "## 2. Intra-Frame Dedup Order Row/Col Distributions (`orig_stream` vs `rev_stream`)",
        f"- Mean Jaccard (`orig_stream` vs `rev_stream`): `{diag_report['orig_vs_rev_mean_jaccard']:.4f}`",
        f"- `orig_stream` rows: `{diag_report['row_distributions']['orig_stream']}`",
        f"- `rev_stream` rows: `{diag_report['row_distributions']['rev_stream']}`",
        f"- `sp_stream` rows: `{diag_report['row_distributions']['sp_stream']}`",
        "",
        "## 3. Source -> Anchor 2D Grid Distance (`merge_only`, `th=0.50`)",
        "",
        "| Stream | Merge Frac | Mean 2D Grid L2 Dist | Same-2x2-Block Merge Frac |",
        "|---|---:|---:|---:|",
    ])
    for k_name in ("orig_stream", "sp_stream"):
        g = merge_geom_summary[k_name]
        md_lines.append(
            f"| `{k_name}` | {g['merge_frac']:.1%} | {g['mean_l2_dist']:.3f} | {g['same_2x2_block_frac']:.1%} |"
        )
    (out_dir / "STAGE1_DIAGNOSTICS.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return diag_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1 selector/merge diagnostics runner")
    parser.add_argument("--mode", choices=["cloud", "dry-run"], default="cloud")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--model-name", type=str, default="/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--budget-ratio", type=float, default=0.25)
    parser.add_argument("--spatial-block-size", type=int, default=2)
    parser.add_argument("--merge-threshold", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "dry-run":
        model, processor, items = _build_dry_run_components()
        if args.max_samples is not None:
            items = items[: int(args.max_samples)]
        report = run_stage1_diagnostics(
            items=items,
            model=model,
            processor=processor,
            out_dir=args.out_dir,
            budget_ratio=float(args.budget_ratio),
            spatial_block_size=int(args.spatial_block_size),
            merge_threshold=float(args.merge_threshold),
            use_submods=False,
            load_pil_frames=False,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "per_question"}, indent=2, ensure_ascii=False))
        return 0

    if args.manifest is None or not args.manifest.is_file():
        raise FileNotFoundError(f"Cloud mode requires an existing --manifest JSONL, got {args.manifest!r}")

    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText

        model_cls: Any = AutoModelForImageTextToText
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_cls = Qwen2_5_VLForConditionalGeneration

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]
    raw_items = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if args.max_samples is not None:
        items = items[: int(args.max_samples)]

    processor = AutoProcessor.from_pretrained(args.model_name)
    model_kwargs: dict[str, Any] = {"dtype": torch_dtype, "device_map": "auto"}
    if args.attn_impl:
        model_kwargs["attn_implementation"] = args.attn_impl
    model = model_cls.from_pretrained(args.model_name, **model_kwargs)
    model.eval()

    report = run_stage1_diagnostics(
        items=items,
        model=model,
        processor=processor,
        out_dir=args.out_dir,
        budget_ratio=float(args.budget_ratio),
        spatial_block_size=int(args.spatial_block_size),
        merge_threshold=float(args.merge_threshold),
        use_submods=True,
        load_pil_frames=True,
        dtype=torch_dtype,
    )
    report_meta = {
        "commit": _git_head_short(REPO_ROOT),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "attn_impl": args.attn_impl,
    }
    print(json.dumps(report_meta, indent=2))
    print((args.out_dir / "STAGE1_DIAGNOSTICS.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
