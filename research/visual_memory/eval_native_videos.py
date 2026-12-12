"""Same-path native ``videos`` evaluation runner for StreamingZeroProbe and Uniform.

Evaluates ``StreamingZeroProbe``, ``UniformTemporalPruner``, and ``FullVideoNative``
on the exact same native Transformers 4.x/5.x ``videos`` encoding pipeline
(``temporal_patch_size=2``, ~3,800 tokens on 128-frame Video-MME) used by
``eval_fluxmem.py``, ``eval_videomemcomp.py``, and ``eval_stc.py`` so comparisons
against 2026 CCF-A baselines eliminate ``images`` vs ``videos`` entry differences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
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
    _measure_kv_cache_stats,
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
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402
from research.visual_memory.run_probes import select_streaming_zero_probe  # noqa: E402

VALID_METHODS = ("StreamingZeroProbe", "UniformTemporalPruner", "FullVideoNative")
VALID_MERGE_MODES = ("hard_drop", "merge_only", "merge_zero_bias", "merge_with_logw")


def effective_method_label(
    method: str,
    merge_mode: str = "hard_drop",
    spatial_block_size: int = 0,
    intra_frame_dedup_order: str = "forward",
    query_weight: float = 0.0,
) -> str:
    """Returns record/summary method label, keeping defaults backward-compatible."""
    base = str(method)
    b = int(spatial_block_size)
    if b > 0 and method == "StreamingZeroProbe":
        base = f"{base}_spatial{b}x{b}"
    if intra_frame_dedup_order == "reverse" and method == "StreamingZeroProbe":
        base = f"{base}_revdedup"
    elif intra_frame_dedup_order == "symmetric" and method == "StreamingZeroProbe":
        base = f"{base}_symdedup"
    if merge_mode != "hard_drop" and method != "FullVideoNative":
        base = f"{base}_{merge_mode}"
    if float(query_weight) > 0.0 and method == "StreamingZeroProbe":
        qw_tag = f"{int(round(float(query_weight) * 100)):03d}"
        base = f"{base}_qw{qw_tag}"
    return base


def compute_query_visual_relevance(vis_feats: Any, query_embeds: Any) -> Any:
    """Computes min-max normalized max-token cosine similarity in ``[0.0, 1.0]``."""
    if hasattr(vis_feats, "detach"):
        import torch.nn.functional as F  # type: ignore[import-not-found]

        n_vis = int(vis_feats.shape[0])
        if n_vis == 0:
            return torch.empty((0,), device=vis_feats.device, dtype=torch.float32)
        if query_embeds is None or int(query_embeds.shape[0]) == 0:
            return torch.full((n_vis,), 0.5, device=vis_feats.device, dtype=torch.float32)
        u_vis = F.normalize(vis_feats.float(), p=2, dim=-1)
        u_q = F.normalize(query_embeds.float().to(device=vis_feats.device), p=2, dim=-1)
        raw = torch.matmul(u_vis, u_q.transpose(0, 1)).max(dim=1).values
        r_min = raw.min()
        r_max = raw.max()
        span = r_max - r_min
        if float(span.item()) <= 1e-6:
            return torch.full((n_vis,), 0.5, device=vis_feats.device, dtype=torch.float32)
        return torch.clamp((raw - r_min) / span, 0.0, 1.0)

    v = np.asarray(vis_feats, dtype=np.float32)
    n_vis = int(v.shape[0])
    if n_vis == 0:
        return np.empty((0,), dtype=np.float32)
    if query_embeds is None or int(np.asarray(query_embeds).shape[0]) == 0:
        return np.full((n_vis,), 0.5, dtype=np.float32)
    q = np.asarray(query_embeds, dtype=np.float32)
    u_v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    u_q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    raw = np.max(u_v @ u_q.T, axis=1)
    r_min = float(np.min(raw))
    r_max = float(np.max(raw))
    span = r_max - r_min
    if span <= 1e-6:
        return np.full((n_vis,), 0.5, dtype=np.float32)
    return np.clip((raw - r_min) / span, 0.0, 1.0).astype(np.float32)


def _compute_input_sha256_16(inputs: dict[str, Any]) -> str:
    """Computes a compact 16-hex SHA-256 digest over ``input_ids``, ``video_grid_thw``, and ``pixel_values_videos``."""
    h = hashlib.sha256()
    for key in ("input_ids", "video_grid_thw", "pixel_values_videos"):
        val = inputs.get(key)
        if val is None:
            h.update(f"{key}:None;".encode("utf-8"))
            continue
        if hasattr(val, "detach"):
            arr = np.ascontiguousarray(val.detach().cpu().numpy())
        else:
            arr = np.ascontiguousarray(np.asarray(val))
        h.update(f"{key}:{arr.dtype}:{arr.shape}:".encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def _compute_kept_indices_sha256_16(kept_indices: Sequence[int] | np.ndarray | None) -> str | None:
    """Computes a compact 16-hex SHA-256 digest of kept visual token indices."""
    if kept_indices is None:
        return None
    arr = np.ascontiguousarray(np.asarray(kept_indices, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _infer_post_merge_hw(total_vis: int, video_grid_thw: Any) -> tuple[int, int] | None:
    """Infers post-merge ``(H, W)`` per temporal grid from ``video_grid_thw``."""
    if (
        total_vis <= 0
        or video_grid_thw is None
        or getattr(video_grid_thw, "ndim", 0) < 2
        or int(video_grid_thw.shape[0]) != 1
    ):
        return None
    t_raw, h_raw, w_raw = (
        int(x.item()) if hasattr(x, "item") else int(x)
        for x in video_grid_thw[0, :3]
    )
    if t_raw <= 0 or h_raw <= 0 or w_raw <= 0 or total_vis % t_raw != 0:
        return None
    per_grid = total_vis // t_raw
    raw_area = h_raw * w_raw
    if raw_area < per_grid or raw_area % per_grid != 0:
        return None
    ratio = raw_area // per_grid
    s = math.isqrt(ratio)
    if s * s != ratio or h_raw % s != 0 or w_raw % s != 0:
        return None
    return (h_raw // s, w_raw // s)


def select_uniform_temporal_indices_np(total_tokens: int, budget: int) -> np.ndarray:
    """Selects ``min(total_tokens, budget)`` uniformly spaced indices in ascending order."""
    n = int(total_tokens)
    k = int(budget)
    if n <= 0 or k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    idx = np.linspace(0, n - 1, num=k, dtype=np.int64)
    return np.unique(idx)


def _build_timestamps_from_grid(total_vis: int, video_grid_thw: Any) -> np.ndarray:
    """Assigns monotonic temporal-grid timestamps to native ``videos`` visual tokens."""
    if total_vis <= 0:
        return np.empty(0, dtype=np.float32)
    if video_grid_thw is not None and getattr(video_grid_thw, "ndim", 0) >= 2 and int(video_grid_thw.shape[0]) == 1:
        t_val = video_grid_thw[0, 0]
        t_grid = int(t_val.item()) if hasattr(t_val, "item") else int(t_val)
        if t_grid > 0 and total_vis % t_grid == 0:
            per_grid = total_vis // t_grid
            return np.repeat(np.arange(t_grid, dtype=np.float32), per_grid)
    return np.arange(total_vis, dtype=np.float32)


def _compute_kept_per_tgrid(
    total_vis: int,
    kept_indices: np.ndarray | None,
    video_grid_thw: Any,
) -> tuple[int, list[int]]:
    """Computes temporal grid count and kept token counts per temporal grid."""
    if total_vis <= 0 or video_grid_thw is None or getattr(video_grid_thw, "ndim", 0) < 2 or int(video_grid_thw.shape[0]) != 1:
        return 0, []
    t_val = video_grid_thw[0, 0]
    t_grid = int(t_val.item()) if hasattr(t_val, "item") else int(t_val)
    if t_grid <= 0 or total_vis % t_grid != 0:
        return 0, []
    per_grid = total_vis // t_grid
    if kept_indices is None:
        return t_grid, [per_grid] * t_grid
    if kept_indices.size == 0:
        return t_grid, [0] * t_grid
    t_idx = np.asarray(kept_indices, dtype=np.int64) // per_grid
    valid = t_idx[(t_idx >= 0) & (t_idx < t_grid)]
    counts = np.bincount(valid, minlength=t_grid)[:t_grid]
    return t_grid, [int(x) for x in counts.tolist()]


def merge_dropped_into_kept_intra_tgrid_np(
    vis_feats: np.ndarray,
    kept_idx: Sequence[int] | np.ndarray,
    num_tgrids: int,
    *,
    merge_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Merges dropped visual tokens into highest-similarity kept anchors within each t-grid.

    Returns ``(merged_kept_feats, anchor_weights, merged_dropped_count)`` where
    ``anchor_weights[k] = 1 + |M_k|`` counts total source tokens represented by anchor ``k``.
    """
    feats = np.asarray(vis_feats, dtype=np.float32)
    kept = np.unique(np.asarray(kept_idx, dtype=np.int64))
    total_vis = int(feats.shape[0])
    k_len = int(kept.size)
    if (
        k_len == 0
        or num_tgrids <= 0
        or total_vis <= 0
        or total_vis % int(num_tgrids) != 0
        or k_len >= total_vis
    ):
        out_f = feats[kept] if k_len > 0 else np.empty((0, feats.shape[1]), dtype=np.float32)
        return out_f.astype(vis_feats.dtype, copy=False), np.ones((k_len,), dtype=np.float32), 0

    per_grid = total_vis // int(num_tgrids)
    is_kept = np.zeros((total_vis,), dtype=bool)
    is_kept[kept] = True
    merged_feats = feats[kept].copy()
    weights = np.ones((k_len,), dtype=np.float32)
    merged_count = 0

    for t in range(int(num_tgrids)):
        start = t * per_grid
        end = (t + 1) * per_grid
        kept_pos = np.where((kept >= start) & (kept < end))[0]
        if kept_pos.size == 0:
            continue
        dropped_local = np.where(~is_kept[start:end])[0]
        if dropped_local.size == 0:
            continue

        k_vecs = feats[kept[kept_pos]]
        d_vecs = feats[start + dropped_local]
        k_norm = k_vecs / np.maximum(np.linalg.norm(k_vecs, axis=1, keepdims=True), 1e-8)
        d_norm = d_vecs / np.maximum(np.linalg.norm(d_vecs, axis=1, keepdims=True), 1e-8)
        sim = d_norm @ k_norm.T
        best_col = np.argmax(sim, axis=1)
        best_sim = sim[np.arange(d_vecs.shape[0]), best_col]

        sum_vecs = np.zeros_like(k_vecs)
        cnt_adds = np.zeros((kept_pos.size,), dtype=np.float32)
        for j_idx in range(d_vecs.shape[0]):
            if float(best_sim[j_idx]) >= float(merge_threshold):
                col = int(best_col[j_idx])
                sum_vecs[col] += d_vecs[j_idx]
                cnt_adds[col] += 1.0
                merged_count += 1

        new_w = 1.0 + cnt_adds
        merged_feats[kept_pos] = (k_vecs + sum_vecs) / new_w[:, None]
        weights[kept_pos] = new_w

    return merged_feats.astype(vis_feats.dtype, copy=False), weights, merged_count


def merge_dropped_into_kept_intra_tgrid_torch(
    vis_feats: Any,
    kept_idx: Any,
    num_tgrids: int,
    *,
    merge_threshold: float = 0.5,
    routing_feats: Any = None,
    destinations: Any = None,
) -> tuple[Any, Any, int]:
    """PyTorch device-native version of ``merge_dropped_into_kept_intra_tgrid_np``."""
    import torch.nn.functional as F  # type: ignore[import-not-found]

    feats_f = vis_feats.float()
    # E23 can freeze assignment on clean features while pooling edited values.
    routing = feats_f if routing_feats is None else routing_feats.float()
    kept = torch.unique(kept_idx.long(), sorted=True)
    if destinations is not None:
        destinations.fill_(-1)
        destinations[kept] = kept
    total_vis = int(feats_f.shape[0])
    k_len = int(kept.numel())
    if (
        k_len == 0
        or num_tgrids <= 0
        or total_vis <= 0
        or total_vis % int(num_tgrids) != 0
        or k_len >= total_vis
    ):
        out_f = vis_feats.index_select(0, kept) if k_len > 0 else vis_feats[:0]
        return out_f, torch.ones((k_len,), device=vis_feats.device, dtype=torch.float32), 0

    per_grid = total_vis // int(num_tgrids)
    is_kept = torch.zeros((total_vis,), device=vis_feats.device, dtype=torch.bool)
    is_kept[kept] = True
    merged_feats = feats_f.index_select(0, kept).clone()
    weights = torch.ones((k_len,), device=vis_feats.device, dtype=torch.float32)
    merged_count_t = torch.zeros((), device=vis_feats.device, dtype=torch.long)

    for t in range(int(num_tgrids)):
        start = t * per_grid
        end = (t + 1) * per_grid
        kept_pos = torch.nonzero((kept >= start) & (kept < end), as_tuple=True)[0]
        if kept_pos.numel() == 0:
            continue
        dropped_local = torch.nonzero(~is_kept[start:end], as_tuple=True)[0]
        if dropped_local.numel() == 0:
            continue

        k_vecs = feats_f.index_select(0, kept[kept_pos])
        d_vecs = feats_f.index_select(0, start + dropped_local)
        k_norm = F.normalize(k_vecs if routing_feats is None else routing[kept[kept_pos]], p=2, dim=-1)
        d_norm = F.normalize(d_vecs if routing_feats is None else routing[start + dropped_local], p=2, dim=-1)
        sim = d_norm @ k_norm.transpose(0, 1)
        best_sim, best_col = sim.max(dim=1)
        valid_mask = best_sim >= float(merge_threshold)
        if bool(valid_mask.any()):
            merged_count_t = merged_count_t + valid_mask.sum()
            sel_cols = best_col[valid_mask]
            if destinations is not None:
                destinations[start + dropped_local[valid_mask]] = kept[kept_pos[sel_cols]]
            sel_vecs = d_vecs[valid_mask]
            sum_vecs = torch.zeros_like(k_vecs)
            cnt_adds = torch.zeros((kept_pos.numel(),), device=vis_feats.device, dtype=torch.float32)
            sum_vecs.index_add_(0, sel_cols, sel_vecs)
            cnt_adds.index_add_(0, sel_cols, torch.ones((sel_cols.numel(),), device=vis_feats.device, dtype=torch.float32))
            new_w = 1.0 + cnt_adds
            merged_feats[kept_pos] = (k_vecs + sum_vecs) / new_w.unsqueeze(-1)
            weights[kept_pos] = new_w

    return merged_feats.to(dtype=vis_feats.dtype), weights, int(merged_count_t.item())


def build_4d_causal_logw_attention_mask_np(
    seq_len: int,
    vis_keep_positions: Sequence[int] | np.ndarray,
    anchor_weights: Sequence[float] | np.ndarray,
    *,
    fill_value: float = -1e9,
) -> np.ndarray:
    """Builds 4D causal + approximate ``+log(w_k)`` SDPA additive mask ``(1, 1, L, L)``."""
    L = int(seq_len)
    mask = np.zeros((1, 1, L, L), dtype=np.float32)
    vis_pos = np.asarray(vis_keep_positions, dtype=np.int64)
    w = np.clip(np.asarray(anchor_weights, dtype=np.float32), 1.0, None)
    if vis_pos.size > 0:
        mask[:, :, :, vis_pos] += np.log(w)[None, None, None, :]
    if L > 1:
        upper = np.triu(np.ones((L, L), dtype=bool), k=1)
        mask[:, :, upper] = float(fill_value)
    return mask


def build_4d_causal_logw_attention_mask_torch(
    seq_len: int,
    vis_keep_positions: Any,
    anchor_weights: Any,
    *,
    comp_attn_2d: Any = None,
    device: Any,
    dtype: Any,
) -> Any:
    """Builds 4D causal + approximate ``+log(w_k)`` SDPA additive mask ``(1, 1, L, L)``.

    Note (#81): injects ``+log(w_k)`` across all decoder layers as an approximate
    multiplicity compensation for merged visual anchors; requires ``sdpa`` / ``eager``
    attention (not FlashAttention-2).
    """
    L = int(seq_len)
    mask = torch.zeros((1, 1, L, L), device=device, dtype=dtype)
    if vis_keep_positions.numel() > 0:
        w_clamped = torch.clamp(anchor_weights.to(device=device, dtype=dtype), min=1.0)
        mask[:, :, :, vis_keep_positions] += torch.log(w_clamped).view(1, 1, 1, -1)
    min_val = torch.finfo(dtype).min
    if comp_attn_2d is not None:
        pad_mask = (comp_attn_2d == 0).view(1, 1, 1, L)
        mask.masked_fill_(pad_mask, min_val)
    if L > 1:
        causal_upper = torch.triu(torch.ones((L, L), device=device, dtype=torch.bool), diagonal=1)
        mask[:, :, causal_upper] = min_val
    return mask


def _infer_kept_visual_tokens(
    outputs: Any,
    *,
    input_seq_len: int,
    total_vis_tokens: int,
) -> int:
    """Infers kept visual token count from output metadata or sequence length."""
    stats = getattr(outputs, "native_stats", None)
    if isinstance(stats, dict) and "kept_vis_tokens" in stats:
        return max(0, min(int(total_vis_tokens), int(stats["kept_vis_tokens"])))

    text_tokens = max(0, int(input_seq_len) - int(total_vis_tokens))
    out_seq_len_attr = getattr(outputs, "out_seq_len", None)
    if out_seq_len_attr is not None:
        return max(0, min(int(total_vis_tokens), int(out_seq_len_attr) - text_tokens))

    logits = getattr(outputs, "logits", None)
    if logits is not None and getattr(logits, "ndim", 0) >= 2:
        return max(0, min(int(total_vis_tokens), int(logits.shape[1]) - text_tokens))

    past_kv = getattr(outputs, "past_key_values", None)
    if past_kv is not None and hasattr(past_kv, "get_seq_length"):
        return max(0, min(int(total_vis_tokens), int(past_kv.get_seq_length()) - text_tokens))

    return int(total_vis_tokens)


def _run_native_videos_forward(
    *,
    model: Any,
    submods: dict[str, Any],
    inputs: dict[str, Any],
    method: str,
    budget_ratio: float,
    token_cap: int | None,
    decay: float,
    merge_mode: str = "hard_drop",
    merge_threshold: float = 0.5,
    spatial_block_size: int = 0,
    intra_frame_dedup_order: str = "forward",
    query_ids: Any = None,
    query_weight: float = 0.0,
    dtype: Any,
    tokenizer: Any,
) -> Any:
    """Runs native Qwen2.5-VL ``videos`` ViT -> optional selector -> LM prefill."""
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    video_grid_thw = inputs.get("video_grid_thw")
    pixel_values_videos = inputs.get("pixel_values_videos")

    has_cuda = bool(torch is not None and torch.cuda.is_available())
    inputs_embeds = submods["embed_tokens"](input_ids).clone()
    cfg = getattr(model, "config", None)
    video_tid = getattr(cfg, "video_token_id", None)
    if video_tid is None and tokenizer is not None:
        tid = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if isinstance(tid, int) and tid >= 0:
            video_tid = tid

    if has_cuda:
        torch.cuda.synchronize()
    t_vit0 = time.perf_counter()
    vis_mask = None
    if pixel_values_videos is not None and video_tid is not None:
        if dtype is not None:
            pixel_values_videos = pixel_values_videos.to(dtype=dtype)
        if hasattr(model, "get_video_features"):
            vis_out = model.get_video_features(pixel_values_videos, video_grid_thw)
        else:
            vis_out = submods["visual"](pixel_values_videos, grid_thw=video_grid_thw)
        vis_feats = _unwrap_visual_features(vis_out).to(
            device=inputs_embeds.device, dtype=inputs_embeds.dtype
        )
        vis_mask = input_ids[0] == int(video_tid)
        inputs_embeds[0, vis_mask] = vis_feats
    if has_cuda:
        torch.cuda.synchronize()
    vit_ms = (time.perf_counter() - t_vit0) * 1000.0

    position_ids = _compute_video_rope_position_ids(
        submods["get_rope_index"],
        input_ids=input_ids,
        attention_mask=attention_mask,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=inputs.get("second_per_grid_ts"),
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
    )

    if has_cuda:
        torch.cuda.synchronize()
    t_sel0 = time.perf_counter()
    kept_np_trace: np.ndarray | None = None
    kept_rel: Any = None
    keep_mask: Any = None
    total_vis_count = int(vis_mask.sum().item()) if vis_mask is not None else 0
    if method != "FullVideoNative" and vis_mask is not None and bool(vis_mask.any()):
        total_vis = total_vis_count
        target_budget = (
            max(1, min(total_vis, int(token_cap)))
            if token_cap is not None
            else max(1, min(total_vis, int(round(total_vis * float(budget_ratio)))))
        )
        if target_budget < total_vis:
            if method == "StreamingZeroProbe":
                timestamps = _build_timestamps_from_grid(total_vis, video_grid_thw)
                spatial_hw = None
                if int(spatial_block_size) > 0:
                    spatial_hw = _infer_post_merge_hw(total_vis, video_grid_thw)
                    if spatial_hw is None:
                        raise ValueError(
                            f"Cannot infer post-merge (H, W) for spatial_block_size={spatial_block_size} "
                            f"from total_vis={total_vis}, video_grid_thw={video_grid_thw!r}"
                        )
                query_rel = None
                if float(query_weight) > 0.0 and query_ids is not None:
                    q_embeds = submods["embed_tokens"](query_ids)
                    if getattr(q_embeds, "ndim", 2) == 3:
                        q_embeds = q_embeds[0]
                    query_rel = compute_query_visual_relevance(inputs_embeds[0, vis_mask], q_embeds)
                kept_np = select_streaming_zero_probe(
                    inputs_embeds[0, vis_mask],
                    timestamps,
                    budget=target_budget,
                    decay=float(decay),
                    spatial_block_size=int(spatial_block_size),
                    spatial_grid_hw=spatial_hw,
                    intra_frame_dedup_order=str(intra_frame_dedup_order),
                    query_relevance=query_rel,
                    query_weight=float(query_weight),
                )
            else:  # UniformTemporalPruner
                kept_np = select_uniform_temporal_indices_np(total_vis, target_budget)
            kept_np_trace = kept_np
            kept_rel = torch.as_tensor(kept_np, device=inputs_embeds.device, dtype=torch.long)
            vis_positions = vis_mask.nonzero(as_tuple=True)[0]
            keep_mask = ~vis_mask
            if kept_rel.numel() > 0:
                keep_mask[vis_positions[kept_rel]] = True
            comp_embeds = inputs_embeds[:, keep_mask, :]
            comp_attn = attention_mask[:, keep_mask]
            comp_pos = position_ids[:, :, keep_mask] if position_ids.ndim == 3 else position_ids[:, keep_mask]
            kept_vis_count = int(kept_rel.numel())
        else:
            comp_embeds, comp_attn, comp_pos = inputs_embeds, attention_mask, position_ids
            kept_vis_count = total_vis
    else:
        comp_embeds, comp_attn, comp_pos = inputs_embeds, attention_mask, position_ids
        kept_vis_count = total_vis_count
    if has_cuda:
        torch.cuda.synchronize()
    select_ms = (time.perf_counter() - t_sel0) * 1000.0
    num_tgrids, kept_per_tgrid = _compute_kept_per_tgrid(total_vis_count, kept_np_trace, video_grid_thw)

    merge_ms = 0.0
    merged_dropped_tokens = 0
    mean_anchor_weight = 1.0
    max_anchor_weight = 1.0
    if (
        merge_mode != "hard_drop"
        and method != "FullVideoNative"
        and vis_mask is not None
        and kept_rel is not None
        and keep_mask is not None
        and kept_vis_count < total_vis_count
    ):
        if has_cuda:
            torch.cuda.synchronize()
        t_merge0 = time.perf_counter()
        t_grid_merge = num_tgrids if num_tgrids > 0 else 1
        merged_vis_feats, anchor_weights, merged_dropped_tokens = merge_dropped_into_kept_intra_tgrid_torch(
            inputs_embeds[0, vis_mask],
            kept_rel,
            t_grid_merge,
            merge_threshold=float(merge_threshold),
        )
        comp_vis_positions = torch.nonzero(input_ids[0, keep_mask] == int(video_tid), as_tuple=True)[0]
        comp_embeds = comp_embeds.clone()
        comp_embeds[0, comp_vis_positions] = merged_vis_feats
        mean_anchor_weight = float(anchor_weights.mean().item()) if anchor_weights.numel() > 0 else 1.0
        max_anchor_weight = float(anchor_weights.max().item()) if anchor_weights.numel() > 0 else 1.0
        if merge_mode in ("merge_zero_bias", "merge_with_logw"):
            mask_weights = torch.ones_like(anchor_weights) if merge_mode == "merge_zero_bias" else anchor_weights
            comp_attn = build_4d_causal_logw_attention_mask_torch(
                int(comp_embeds.shape[1]),
                comp_vis_positions,
                mask_weights,
                comp_attn_2d=comp_attn,
                device=comp_embeds.device,
                dtype=comp_embeds.dtype,
            )
        if has_cuda:
            torch.cuda.synchronize()
        merge_ms = (time.perf_counter() - t_merge0) * 1000.0

    if has_cuda:
        torch.cuda.synchronize()
    t_prefill0 = time.perf_counter()
    lm_out = submods["language_model"](
        inputs_embeds=comp_embeds,
        attention_mask=comp_attn,
        position_ids=comp_pos,
        use_cache=True,
    )
    last_hidden = lm_out.last_hidden_state[:, -1:, :]
    logits = submods["lm_head"](last_hidden)
    if has_cuda:
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

    return type(
        "NativeVideosEvalOut",
        (),
        {
            "logits": logits,
            "past_key_values": getattr(lm_out, "past_key_values", None),
            "out_seq_len": int(comp_embeds.shape[1]),
            "native_stats": {
                "kept_vis_tokens": kept_vis_count,
                "num_tgrids": int(num_tgrids),
                "kept_per_tgrid": kept_per_tgrid,
                "kept_indices_np": kept_np_trace,
                "vit_ms": float(vit_ms),
                "select_ms": float(select_ms),
                "merge_ms": float(merge_ms),
                "prefill_ms": float(prefill_ms),
                "merged_dropped_tokens": int(merged_dropped_tokens),
                "mean_anchor_weight": float(mean_anchor_weight),
                "max_anchor_weight": float(max_anchor_weight),
            },
        },
    )()


def evaluate_native_videos_items(
    *,
    items: Sequence[dict[str, Any]],
    model: Any,
    processor: Any,
    method: str,
    budget_ratio: float,
    token_cap: int | None = None,
    decay: float = 1.0,
    merge_mode: str = "hard_drop",
    merge_threshold: float = 0.5,
    spatial_block_size: int = 0,
    intra_frame_dedup_order: str = "forward",
    query_weight: float = 0.0,
    save_kept_indices: bool = False,
    compute_audit_hashes: bool = True,
    warmup_items: int = 0,
    collect_profile: bool = False,
    use_submods: bool = True,
    load_pil_frames: bool = True,
    dtype: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scores Video-MME items on the shared native ``videos`` input pipeline."""
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {VALID_METHODS}")
    if merge_mode not in VALID_MERGE_MODES:
        raise ValueError(f"Unsupported merge_mode {merge_mode!r}; expected one of {VALID_MERGE_MODES}")
    if int(spatial_block_size) < 0:
        raise ValueError(f"spatial_block_size must be >= 0, got {spatial_block_size}")
    if intra_frame_dedup_order not in ("forward", "reverse", "symmetric"):
        raise ValueError(
            f"intra_frame_dedup_order must be 'forward', 'reverse', or 'symmetric', got {intra_frame_dedup_order!r}"
        )
    if not (0.0 <= float(query_weight) <= 1.0):
        raise ValueError(f"query_weight must be in [0.0, 1.0], got {query_weight}")
    eff_method = effective_method_label(
        method,
        merge_mode,
        spatial_block_size=int(spatial_block_size),
        intra_frame_dedup_order=str(intra_frame_dedup_order),
        query_weight=float(query_weight),
    )

    tokenizer = processor.tokenizer
    option_token_ids = {
        letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
        for letter in OPTION_LETTERS
    }
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    model_device = getattr(model, "device", "cpu")
    submods = _resolve_qwen_vl_submodules(model) if use_submods else None
    seen_videos: set[str] = set()
    records: list[dict[str, Any]] = []
    pil_image_cls = None
    if load_pil_frames:
        from PIL import Image

        pil_image_cls = Image

    infer_ctx = torch.inference_mode() if torch is not None else nullcontext()
    total_items = len(items)
    n_warmup = max(0, min(total_items, int(warmup_items)))
    schedule: list[tuple[bool, int, dict[str, Any]]] = [
        (True, 0, item) for item in items[:n_warmup]
    ] + [
        (False, idx, item) for idx, item in enumerate(items, start=1)
    ]
    with infer_ctx:
        for is_warmup, idx, item in schedule:
            vid = str(item["video_id"])
            qid = str(item["question_id"])
            is_cold = False if is_warmup else (vid not in seen_videos)
            if not is_warmup:
                seen_videos.add(vid)

            if has_cuda:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t_wall0 = time.perf_counter()

            frames_input: list[Any]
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
            input_seq_len = int(input_ids.shape[1])
            total_vis_tokens = _count_visual_tokens(input_ids, getattr(model, "config", None), tokenizer)
            query_ids = None
            if float(query_weight) > 0.0 and method == "StreamingZeroProbe" and submods is not None and torch is not None:
                q_text = f"{item['question']} {' '.join(item['options'])}"
                if callable(tokenizer):
                    q_enc = tokenizer(q_text, add_special_tokens=False, return_tensors="pt")
                    query_ids = q_enc["input_ids"].to(model_device)
                else:
                    q_toks = tokenizer.encode(q_text, add_special_tokens=False)
                    query_ids = torch.tensor([q_toks], dtype=torch.long, device=model_device)

            if has_cuda:
                torch.cuda.synchronize()
            t_fwd0 = time.perf_counter()

            if submods is not None:
                outputs = _run_native_videos_forward(
                    model=model,
                    submods=submods,
                    inputs=inputs,
                    method=method,
                    budget_ratio=float(budget_ratio),
                    token_cap=token_cap,
                    decay=float(decay),
                    merge_mode=str(merge_mode),
                    merge_threshold=float(merge_threshold),
                    spatial_block_size=int(spatial_block_size),
                    intra_frame_dedup_order=str(intra_frame_dedup_order),
                    query_ids=query_ids,
                    query_weight=float(query_weight),
                    dtype=dtype,
                    tokenizer=tokenizer,
                )
            else:
                outputs = model(
                    **inputs,
                    use_cache=True,
                    return_dict=True,
                    method=method,
                    budget_ratio=float(budget_ratio),
                    token_cap=token_cap,
                    decay=float(decay),
                    merge_mode=str(merge_mode),
                    merge_threshold=float(merge_threshold),
                    spatial_block_size=int(spatial_block_size),
                    intra_frame_dedup_order=str(intra_frame_dedup_order),
                    query_weight=float(query_weight),
                )

            if has_cuda:
                torch.cuda.synchronize()
            forward_ms = (time.perf_counter() - t_fwd0) * 1000.0
            wall_ms = (time.perf_counter() - t_wall0) * 1000.0
            prep_ms = (t_fwd0 - t_wall0) * 1000.0
            if is_warmup:
                continue

            peak_gpu_mib = (
                float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                if has_cuda
                else 0.0
            )
            input_sha256_16 = _compute_input_sha256_16(inputs) if compute_audit_hashes else None
            kv_bytes, kv_layers, final_max_layer_kv_len = _measure_kv_cache_stats(
                getattr(outputs, "past_key_values", None)
            )
            kv_mib = float(kv_bytes / (1024.0 * 1024.0))

            kept_vis_tokens = _infer_kept_visual_tokens(
                outputs,
                input_seq_len=input_seq_len,
                total_vis_tokens=total_vis_tokens,
            )
            n_stats = getattr(outputs, "native_stats", None) or {}
            vit_ms = float(n_stats.get("vit_ms", 0.0))
            select_ms = float(n_stats.get("select_ms", 0.0))
            merge_ms = float(n_stats.get("merge_ms", 0.0))
            prefill_ms = float(n_stats.get("prefill_ms", 0.0))
            num_tgrids = int(n_stats.get("num_tgrids", 0))
            kept_per_tgrid = [int(x) for x in (n_stats.get("kept_per_tgrid") or [])]
            kept_raw = n_stats.get("kept_indices_np")
            if kept_raw is None:
                kept_raw = n_stats.get("kept_indices")
            kept_indices_sha256_16 = n_stats.get("kept_indices_sha256_16") if compute_audit_hashes else None
            if kept_indices_sha256_16 is None and compute_audit_hashes and kept_raw is not None:
                kept_indices_sha256_16 = _compute_kept_indices_sha256_16(kept_raw)
            kept_indices_list = (
                [int(x) for x in np.asarray(kept_raw, dtype=np.int64).tolist()]
                if (save_kept_indices and kept_raw is not None)
                else None
            )
            merged_dropped_tokens = int(n_stats.get("merged_dropped_tokens", 0))
            mean_anchor_weight = float(n_stats.get("mean_anchor_weight", 1.0))
            max_anchor_weight = float(n_stats.get("max_anchor_weight", 1.0))

            last_logits = outputs.logits[0, -1, :]
            raw_option_logits = {
                letter: float(
                    last_logits[tok_id].detach().cpu().item()
                    if hasattr(last_logits[tok_id], "detach")
                    else last_logits[tok_id]
                )
                for letter, tok_id in option_token_ids.items()
            }
            non_finite = not all(np.isfinite(v) for v in raw_option_logits.values())
            if non_finite:
                pred = "INVALID"
                entropy = float("nan")
            else:
                pred, entropy = extract_option_choice(raw_option_logits)

            answer = str(item["answer"]).strip().upper()
            correct = int(not non_finite and pred == answer)
            retention_ratio = (
                float(kept_vis_tokens) / float(total_vis_tokens)
                if total_vis_tokens > 0
                else 1.0
            )

            records.append(
                {
                    "method": eff_method,
                    "base_method": method,
                    "merge_mode": str(merge_mode),
                    "merge_threshold": float(merge_threshold),
                    "budget_ratio": float(budget_ratio),
                    "video_id": vid,
                    "question_id": qid,
                    "duration": str(item["duration"]),
                    "answer": answer,
                    "pred": pred,
                    "correct": correct,
                    "non_finite_logits": bool(non_finite),
                    "option_logits": _sanitize_json_value(raw_option_logits),
                    "option_entropy": _sanitize_json_value(entropy),
                    "total_vis_tokens": int(total_vis_tokens),
                    "kept_vis_tokens": int(kept_vis_tokens),
                    "actual_retention_ratio": float(retention_ratio),
                    "num_tgrids": int(num_tgrids),
                    "kept_per_tgrid": kept_per_tgrid,
                    "merged_dropped_tokens": int(merged_dropped_tokens),
                    "mean_anchor_weight": float(mean_anchor_weight),
                    "max_anchor_weight": float(max_anchor_weight),
                    "vit_ms": float(vit_ms),
                    "select_ms": float(select_ms),
                    "merge_ms": float(merge_ms),
                    "prefill_ms": float(prefill_ms),
                    "prep_ms": float(prep_ms),
                    "wall_ms": float(wall_ms),
                    "forward_ms": float(forward_ms),
                    "peak_gpu_mib": float(peak_gpu_mib),
                    "kv_mib": float(kv_mib),
                    "kv_layers": int(kv_layers),
                    "final_max_layer_kv_len": int(final_max_layer_kv_len),
                    "observed_peak_kv_mib": float(kv_mib) if collect_profile else None,
                    "observed_peak_max_layer_kv_len": int(final_max_layer_kv_len) if collect_profile else None,
                    "observed_peak_kv_stage": "single_pass_prefill" if collect_profile else None,
                    "is_cold": bool(is_cold),
                    "token_cap": token_cap,
                    "decay": float(decay),
                    "spatial_block_size": int(spatial_block_size),
                    "intra_frame_dedup_order": str(intra_frame_dedup_order),
                    "query_weight": float(query_weight),
                    "input_sha256_16": input_sha256_16,
                    "kept_indices_sha256_16": kept_indices_sha256_16,
                    **({"kept_indices": kept_indices_list} if kept_indices_list is not None else {}),
                }
            )
            if idx % 16 == 0 or idx == total_items:
                print(
                    f"[eval_native_videos] {eff_method} [{idx}/{total_items}] kept={kept_vis_tokens}/{total_vis_tokens} "
                    f"acc={sum(r['correct'] for r in records)}/{idx}",
                    flush=True,
                )

    n = len(records)
    correct_count = sum(r["correct"] for r in records)
    summary = {
        "method": eff_method,
        "base_method": method,
        "merge_mode": str(merge_mode),
        "merge_threshold": float(merge_threshold),
        "budget_ratio": float(budget_ratio),
        "num_questions": n,
        "num_videos": len(seen_videos),
        "correct": int(correct_count),
        "acc": float(correct_count / n) if n else 0.0,
        "mean_total_vis_tokens": float(np.mean([r["total_vis_tokens"] for r in records])) if n else 0.0,
        "mean_kept_vis_tokens": float(np.mean([r["kept_vis_tokens"] for r in records])) if n else 0.0,
        "mean_actual_retention_ratio": float(np.mean([r["actual_retention_ratio"] for r in records])) if n else 0.0,
        "mean_merged_dropped_tokens": float(np.mean([r["merged_dropped_tokens"] for r in records])) if n else 0.0,
        "mean_anchor_weight": float(np.mean([r["mean_anchor_weight"] for r in records])) if n else 1.0,
        "max_anchor_weight": float(max(r["max_anchor_weight"] for r in records)) if n else 1.0,
        "mean_vit_ms": float(np.mean([r["vit_ms"] for r in records])) if n else 0.0,
        "mean_select_ms": float(np.mean([r["select_ms"] for r in records])) if n else 0.0,
        "mean_merge_ms": float(np.mean([r["merge_ms"] for r in records])) if n else 0.0,
        "mean_prefill_ms": float(np.mean([r["prefill_ms"] for r in records])) if n else 0.0,
        "mean_prep_ms": float(np.mean([r["prep_ms"] for r in records])) if n else 0.0,
        "mean_wall_ms": float(np.mean([r["wall_ms"] for r in records])) if n else 0.0,
        "mean_forward_ms": float(np.mean([r["forward_ms"] for r in records])) if n else 0.0,
        "max_peak_gpu_mib": float(max(r["peak_gpu_mib"] for r in records)) if n else 0.0,
        "mean_kv_mib": float(np.mean([r["kv_mib"] for r in records])) if n else 0.0,
        "max_observed_peak_kv_mib": (
            float(max(r["observed_peak_kv_mib"] for r in records if r["observed_peak_kv_mib"] is not None))
            if (n and collect_profile)
            else None
        ),
        "max_observed_peak_layer_kv_len": (
            int(max(r["observed_peak_max_layer_kv_len"] for r in records if r["observed_peak_max_layer_kv_len"] is not None))
            if (n and collect_profile)
            else None
        ),
        "non_finite_count": int(sum(1 for r in records if r["non_finite_logits"])),
        "token_cap": token_cap,
        "decay": float(decay),
        "spatial_block_size": int(spatial_block_size),
        "intra_frame_dedup_order": str(intra_frame_dedup_order),
        "query_weight": float(query_weight),
        "audit_timing_scope": "outside_wall_and_forward",
        "compute_audit_hashes": bool(compute_audit_hashes),
        "save_kept_indices": bool(save_kept_indices),
        "warmup_items": int(n_warmup),
        "collect_profile": bool(collect_profile),
    }
    return records, summary


def _build_dry_run_components(num_frames: int = 16) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Builds lightweight synthetic model, processor, and items for CPU dry-runs."""

    class _DryTokenizer:
        _MAP = {"A": 10, "B": 11, "C": 12, "D": 13}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [self._MAP[text.strip().upper()]]

        def convert_tokens_to_ids(self, tok: str) -> int:
            if tok == "<|video_pad|>":
                return 99
            return -1

    class _DryProcessor:
        def __init__(self) -> None:
            self.tokenizer = _DryTokenizer()

        def apply_chat_template(
            self, messages: list[dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = True
        ) -> str:
            return str(messages[0]["content"][-1]["text"])

        def __call__(
            self,
            *,
            text: list[str],
            videos: list[list[Any]],
            padding: bool = True,
            return_tensors: str = "pt",
        ) -> dict[str, Any]:
            n_frames = len(videos[0])
            n_grids = max(1, n_frames // 2)
            n_vis = n_grids * 8
            ids = [99] * n_vis + [1, 2, 3, 4, 5, 6]
            return {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                "video_grid_thw": np.array([[n_grids, 4, 2]], dtype=np.int64),
            }

    class _DryNativeVideosModel:
        def __init__(self) -> None:
            self.device = "cpu"
            self.config = type("Cfg", (), {"video_token_id": 99, "image_token_id": 98})()

        def __call__(self, **kwargs: Any) -> Any:
            return self.forward(**kwargs)

        def forward(self, **kwargs: Any) -> Any:
            input_ids = kwargs["input_ids"]
            thw = kwargs["video_grid_thw"]
            seq_len = int(input_ids.shape[1])
            n_vis = int(np.sum(input_ids[0] == 99))
            n_txt = seq_len - n_vis
            method = str(kwargs.get("method", "FullVideoNative"))
            budget_ratio = float(kwargs.get("budget_ratio", 0.25))
            token_cap = kwargs.get("token_cap")
            decay = float(kwargs.get("decay", 1.0))
            merge_mode = str(kwargs.get("merge_mode", "hard_drop"))
            merge_threshold = float(kwargs.get("merge_threshold", 0.5))
            spatial_block_size = int(kwargs.get("spatial_block_size", 0))
            intra_frame_dedup_order = str(kwargs.get("intra_frame_dedup_order", "forward"))
            query_weight = float(kwargs.get("query_weight", 0.0))

            kept_idx_trace: np.ndarray | None = None
            merged_dropped = 0
            mean_w = 1.0
            max_w = 1.0
            if method == "FullVideoNative":
                kept_vis = n_vis
            else:
                target = max(1, min(n_vis, int(token_cap))) if token_cap is not None else max(1, min(n_vis, int(round(n_vis * budget_ratio))))
                rng = np.random.default_rng(7)
                vis_feats = rng.normal(size=(n_vis, 16)).astype(np.float32)
                if method == "StreamingZeroProbe":
                    ts = _build_timestamps_from_grid(n_vis, thw)
                    spatial_hw = _infer_post_merge_hw(n_vis, thw) if spatial_block_size > 0 else None
                    q_rel = None
                    if query_weight > 0.0:
                        q_emb = rng.normal(size=(4, 16)).astype(np.float32)
                        q_rel = compute_query_visual_relevance(vis_feats, q_emb)
                    kept_idx = select_streaming_zero_probe(
                        vis_feats,
                        ts,
                        budget=target,
                        decay=decay,
                        spatial_block_size=spatial_block_size,
                        spatial_grid_hw=spatial_hw,
                        intra_frame_dedup_order=intra_frame_dedup_order,
                        query_relevance=q_rel,
                        query_weight=query_weight,
                    )
                    kept_vis = int(kept_idx.size)
                else:
                    kept_idx = select_uniform_temporal_indices_np(n_vis, target)
                    kept_vis = int(kept_idx.size)
                kept_idx_trace = kept_idx
                if merge_mode != "hard_drop" and kept_vis < n_vis:
                    n_tg, _ = _compute_kept_per_tgrid(n_vis, kept_idx_trace, thw)
                    _, w_arr, merged_dropped = merge_dropped_into_kept_intra_tgrid_np(
                        vis_feats, kept_idx, max(1, n_tg), merge_threshold=merge_threshold
                    )
                    mean_w = float(np.mean(w_arr)) if w_arr.size else 1.0
                    max_w = float(np.max(w_arr)) if w_arr.size else 1.0
                    if merge_mode in ("merge_zero_bias", "merge_with_logw"):
                        mask_weights = np.ones_like(w_arr) if merge_mode == "merge_zero_bias" else w_arr
                        _ = build_4d_causal_logw_attention_mask_np(
                            kept_vis + n_txt, np.arange(kept_vis, dtype=np.int64), mask_weights
                        )
            num_tgrids, kept_per_tgrid = _compute_kept_per_tgrid(n_vis, kept_idx_trace, thw)

            out_seq = kept_vis + n_txt
            logits = np.zeros((1, 1, 20), dtype=np.float32)
            logits[0, -1, 10] = 2.0
            logits[0, -1, 11] = 3.0 if method == "StreamingZeroProbe" else 1.0
            logits[0, -1, 12] = 0.5
            logits[0, -1, 13] = 0.2
            k = np.zeros((1, 2, out_seq, 8), dtype=np.float16)
            v = np.zeros((1, 2, out_seq, 8), dtype=np.float16)
            past_kv = tuple((k, v) for _ in range(2))
            return type(
                "DryOut",
                (),
                {
                    "logits": logits,
                    "past_key_values": past_kv,
                    "out_seq_len": out_seq,
                    "native_stats": {
                        "kept_vis_tokens": kept_vis,
                        "num_tgrids": int(num_tgrids),
                        "kept_per_tgrid": kept_per_tgrid,
                        "kept_indices": [int(x) for x in kept_idx_trace.tolist()] if kept_idx_trace is not None else None,
                        "kept_indices_sha256_16": _compute_kept_indices_sha256_16(kept_idx_trace),
                        "vit_ms": 1.0,
                        "select_ms": 0.3 if method != "FullVideoNative" else 0.0,
                        "merge_ms": 0.1 if merge_mode != "hard_drop" else 0.0,
                        "prefill_ms": 2.0,
                        "merged_dropped_tokens": merged_dropped,
                        "mean_anchor_weight": mean_w,
                        "max_anchor_weight": max_w,
                    },
                },
            )()

    items = [
        {
            "video_id": f"dry_vid_{i // 3}",
            "question_id": f"dry_{i}",
            "duration": "long",
            "question": f"Synthetic question {i}",
            "options": ["opt A", "opt B", "opt C", "opt D"],
            "answer": "B" if i % 2 == 0 else "A",
            "frame_paths": [f"frame_{j:03d}.jpg" for j in range(num_frames)],
        }
        for i in range(6)
    ]
    return _DryNativeVideosModel(), _DryProcessor(), items


def _write_outputs(
    *,
    out_dir: Path,
    records: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    """Writes predictions.jsonl, summary.json, and RESULTS.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    (out_dir / "summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    md = (
        f"# {summary['method']} (Native Videos) Evaluation Summary\n\n"
        f"- Questions: `{summary['correct']} / {summary['num_questions']}` (`{summary['acc']:.3f}`)\n"
        f"- Videos: `{summary['num_videos']}`\n"
        f"- Mean Vis Tokens: `{summary['mean_kept_vis_tokens']:.1f} / {summary['mean_total_vis_tokens']:.1f}` "
        f"(`{summary['mean_actual_retention_ratio']:.1%}`)\n"
        f"- Mean ViT / Select / Prefill (ms): `{summary['mean_vit_ms']:.2f}` / "
        f"`{summary['mean_select_ms']:.2f}` / `{summary['mean_prefill_ms']:.2f}`\n"
        f"- Mean Wall / Forward (ms): `{summary['mean_wall_ms']:.2f}` / `{summary['mean_forward_ms']:.2f}`\n"
        f"- Mean KV (MiB): `{summary['mean_kv_mib']:.2f}` | Max Peak GPU (MiB): `{summary['max_peak_gpu_mib']:.1f}`\n"
    )
    (out_dir / "RESULTS.md").write_text(md, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate StreamingZeroProbe / Uniform on native videos path")
    parser.add_argument("--mode", choices=["cloud", "dry-run"], default="cloud")
    parser.add_argument("--method", choices=list(VALID_METHODS), default="StreamingZeroProbe")
    parser.add_argument("--manifest", type=Path, default=None, help="Video-MME JSONL manifest")
    parser.add_argument(
        "--model-name",
        type=str,
        default="/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--budget-ratio",
        type=float,
        default=0.25,
        help="Target visual retention ratio on native videos tokens (and compare_runs tag)",
    )
    parser.add_argument(
        "--token-cap",
        type=int,
        default=None,
        help="Optional explicit visual token cap (overrides round(total_vis * budget_ratio))",
    )
    parser.add_argument("--decay", type=float, default=1.0, help="StreamingZeroProbe decay factor")
    parser.add_argument(
        "--spatial-block-size",
        type=int,
        default=0,
        help="Optional 2D block size (e.g. 2 for 2x2) prioritizing intra-grid spatial coverage (0 disables)",
    )
    parser.add_argument(
        "--intra-frame-dedup-order",
        choices=["forward", "reverse", "symmetric"],
        default="forward",
        help="Intra-frame dedup scan mode (forward=tril, reverse=triu diagnostic, symmetric=priority-ordered)",
    )
    parser.add_argument(
        "--query-weight",
        type=float,
        default=0.0,
        help="Cycle 2 ablation weight in [0, 1] mixing query-visual relevance into StreamingZeroProbe scores (0.0 disables)",
    )
    parser.add_argument(
        "--save-kept-indices",
        action="store_true",
        help="Persist full per-question kept_indices list in predictions.jsonl",
    )
    parser.add_argument(
        "--no-audit-hashes",
        action="store_true",
        help="Disable per-question input_sha256_16 and kept_indices_sha256_16 computation",
    )
    parser.add_argument(
        "--merge-mode",
        choices=list(VALID_MERGE_MODES),
        default="hard_drop",
        help="Post-selection intra-tgrid handling for dropped tokens (#81 ablation)",
    )
    parser.add_argument(
        "--merge-threshold",
        type=float,
        default=0.5,
        help="Minimum intra-tgrid cosine similarity to merge a dropped token into a kept anchor",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--warmup-items", type=int, default=0, help="Unrecorded warmup items before measured loop")
    parser.add_argument("--collect-profile", action="store_true", help="Record profile and observed KV high-watermark fields")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--attn-impl", type=str, default=None, help="Optional attention backend (e.g. sdpa)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.mode == "dry-run":
        model, processor, items = _build_dry_run_components()
        if args.max_samples is not None:
            items = items[: int(args.max_samples)]
        records, summary = evaluate_native_videos_items(
            items=items,
            model=model,
            processor=processor,
            method=args.method,
            budget_ratio=float(args.budget_ratio),
            token_cap=args.token_cap,
            decay=float(args.decay),
            merge_mode=str(args.merge_mode),
            merge_threshold=float(args.merge_threshold),
            spatial_block_size=int(args.spatial_block_size),
            intra_frame_dedup_order=str(args.intra_frame_dedup_order),
            query_weight=float(args.query_weight),
            save_kept_indices=bool(args.save_kept_indices),
            compute_audit_hashes=not bool(args.no_audit_hashes),
            warmup_items=int(args.warmup_items),
            collect_profile=bool(args.collect_profile),
            use_submods=False,
            load_pil_frames=False,
        )
        summary["mode"] = "dry-run"
        _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.manifest is None or not args.manifest.is_file():
        raise FileNotFoundError(f"Cloud mode requires an existing --manifest JSONL, got {args.manifest!r}")

    import transformers
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText

        model_cls: Any = AutoModelForImageTextToText
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_cls = Qwen2_5_VLForConditionalGeneration

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]

    manifest_bytes = args.manifest.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    raw_items = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if args.max_samples is not None:
        items = items[: int(args.max_samples)]

    print(f"[eval_native_videos] Loading {args.model_name} ({args.dtype}) with method={args.method} ...")
    processor = AutoProcessor.from_pretrained(args.model_name)
    model_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": "auto",
    }
    if args.attn_impl:
        model_kwargs["attn_implementation"] = args.attn_impl
    model = model_cls.from_pretrained(args.model_name, **model_kwargs)
    model.eval()

    records, summary = evaluate_native_videos_items(
        items=items,
        model=model,
        processor=processor,
        method=args.method,
        budget_ratio=float(args.budget_ratio),
        token_cap=args.token_cap,
        decay=float(args.decay),
        merge_mode=str(args.merge_mode),
        merge_threshold=float(args.merge_threshold),
        spatial_block_size=int(args.spatial_block_size),
        intra_frame_dedup_order=str(args.intra_frame_dedup_order),
        query_weight=float(args.query_weight),
        save_kept_indices=bool(args.save_kept_indices),
        compute_audit_hashes=not bool(args.no_audit_hashes),
        warmup_items=int(args.warmup_items),
        collect_profile=bool(args.collect_profile),
        use_submods=True,
        load_pil_frames=True,
        dtype=torch_dtype,
    )
    summary["mode"] = "cloud"
    summary["model_name"] = str(args.model_name)
    summary["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    summary["attn_impl"] = args.attn_impl
    summary["manifest"] = str(args.manifest)
    summary["manifest_sha256"] = manifest_sha256
    summary["torch_version"] = getattr(torch, "__version__", None)
    summary["transformers_version"] = getattr(transformers, "__version__", None)
    summary["rely_commit"] = _git_head_short(REPO_ROOT)

    _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
