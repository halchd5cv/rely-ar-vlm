"""Unified, isolated-process evaluation runner for STC (CVPR 2026) on Video-MME.

Implements **STC (Streaming Token Compression)** from ``lern-to-write/STC``
(commit ``cf53f781d8740df5c07d7924756acc429641ffd0``) directly atop the native
Transformers 4.x/5.x ``Qwen2.5-VL-7B-Instruct`` stack, supporting ``STC``
(``STC-Cacher + STC-Pruner``), ``STC_PrunerOnly`` (``STC-Pruner`` ablation without
ViT caching), and the strictly matched same-path control ``FullVideoNative`` in a
schema joinable by ``research.visual_memory.compare_runs``.

Core mathematical formulation:
  1. **STC-Cacher (Qwen2.5-VL temporal-grid adaptation)**:
     - Upstream ``stc/integrations/hf_vit.py`` targets pre-LN CLIP/SigLIP ViTs;
       Qwen2.5-VL uses a 3D-conv + 2D windowed-RoPE ViT (``temporal_patch_size=2``).
       Because Qwen2.5-VL's ViT applies spatial 2D RoPE identically per temporal
       grid, we adapt STC-Cacher at the temporal-grid level: every
       ``cache_interval`` grid (``t % cache_interval == 0``) is a keyframe;
       non-keyframes are scored against their preceding keyframe in patch space
       using STC's ``token_similarity`` (``cosine``, ``l1``, ``l2``, or ``dot``);
       only the ``update_token_ratio`` most dynamic non-keyframe grids run
       through native ``visual`` while static grids reuse keyframe embeddings.
  2. **STC-Pruner (exact upstream algorithm, query-agnostic)**:
     - Low-variance channel filtering keeps ``channel_keep_ratio`` channels with
       smallest variance (fixed causally on the first chunk so streaming memory
       coordinates stay aligned).
     - Streaming running temporal anchor ``mu_temp`` updates causally every
       ``encode_chunk_size`` grids.
     - ``gaussian`` (released default): multi-scale RBF similarity
       ``S(x, mu) = sum_{a in {2^-3..2^1}} exp(-||x - mu||^2 / (2a))`` against
       both frame spatial mean and ``mu_temp``, keeping the ``tokens_per_frame``
       tokens with *lowest* combined similarity (highest novelty).
     - ``dual_anchor`` (paper pseudocode):
       ``alpha * (1 - cos(x, mu_temp)) + (1 - alpha) * (1 - cos(x, mu_spat))``,
       keeping the ``tokens_per_frame`` tokens with *highest* novelty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local CPU envs without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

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
from research.visual_memory.eval_native_videos import _compute_kept_per_tgrid  # noqa: E402
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402

VALID_METHODS = ("STC", "STC_PrunerOnly", "FullVideoNative")
VALID_CACHER_STRATEGIES = ("selective", "none")
VALID_PRUNE_STRATEGIES = ("gaussian", "dual_anchor")
VALID_SELECTOR_METRICS = ("cosine", "l1", "l2", "dot")
GAUSSIAN_ALPHAS: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0, 2.0)


def select_dynamic_grid_indices_np(
    grid_patches: np.ndarray,
    *,
    cache_interval: int = 2,
    update_token_ratio: float = 0.25,
    metric: str = "cosine",
) -> tuple[list[int], list[int]]:
    """Selects keyframe + dynamic non-keyframe temporal grids using STC's metric.

    Args:
        grid_patches: Array of shape ``(T_grid, P, D)`` (or ``(T_grid, D)``).
        cache_interval: Interval between full keyframe grids (``>= 1``).
        update_token_ratio: Fraction of non-keyframe grids to recompute in ``(0, 1]``.
        metric: Similarity metric in ``{"cosine", "l1", "l2", "dot"}``.

    Returns:
        ``(encoded_grid_indices, ref_map)`` where ``encoded_grid_indices`` is sorted
        and ``ref_map[t]`` gives the source grid index whose ViT embedding grid
        ``t`` uses (``ref_map[t] == t`` iff ``t in encoded_grid_indices``).
    """
    if metric not in VALID_SELECTOR_METRICS:
        raise ValueError(f"Unsupported selector metric {metric!r}; expected {VALID_SELECTOR_METRICS}")
    if cache_interval < 1:
        raise ValueError(f"cache_interval must be >= 1, got {cache_interval}")
    if not 0.0 < float(update_token_ratio) <= 1.0:
        raise ValueError(f"update_token_ratio must be in (0, 1], got {update_token_ratio}")

    arr = np.asarray(grid_patches, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3:
        raise ValueError(f"grid_patches must be 2D or 3D, got shape {arr.shape}")

    t_grid = int(arr.shape[0])
    if t_grid <= 1 or cache_interval == 1:
        ident = list(range(t_grid))
        return ident, ident

    keyframes = [t for t in range(t_grid) if t % cache_interval == 0]
    non_keyframes = [t for t in range(t_grid) if t % cache_interval != 0]
    if not non_keyframes:
        ident = list(range(t_grid))
        return ident, ident

    if float(update_token_ratio) >= 1.0:
        ident = list(range(t_grid))
        return ident, ident

    scores: list[float] = []
    for t in non_keyframes:
        ref_idx = (t // cache_interval) * cache_interval
        cur = arr[t]
        ref = arr[ref_idx]
        if metric == "cosine":
            cur_n = np.linalg.norm(cur, axis=-1, keepdims=True)
            ref_n = np.linalg.norm(ref, axis=-1, keepdims=True)
            sim = np.sum((cur / np.maximum(cur_n, 1e-8)) * (ref / np.maximum(ref_n, 1e-8)), axis=-1)
            scores.append(float(np.mean(sim)))
        elif metric == "dot":
            scores.append(float(np.mean(np.sum(cur * ref, axis=-1))))
        elif metric == "l1":
            scores.append(float(-np.mean(np.sum(np.abs(cur - ref), axis=-1))))
        else:  # l2
            scores.append(float(-np.mean(np.linalg.norm(cur - ref, ord=2, axis=-1))))

    k_dyn = max(1, min(len(non_keyframes), int(len(non_keyframes) * float(update_token_ratio))))
    order = np.argsort(np.asarray(scores, dtype=np.float64), kind="stable")[:k_dyn]
    dyn_selected = [non_keyframes[int(i)] for i in order]
    encoded = sorted(set(keyframes) | set(dyn_selected))
    encoded_set = set(encoded)
    ref_map = [t if t in encoded_set else (t // cache_interval) * cache_interval for t in range(t_grid)]
    return encoded, ref_map


def _l2_normalize_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def _gaussian_similarity_np(
    features: np.ndarray,
    target: np.ndarray,
    alphas: Sequence[float] = GAUSSIAN_ALPHAS,
) -> np.ndarray:
    diff = features - target
    dist_sq = np.sum(diff * diff, axis=-1)
    out = np.zeros_like(dist_sq, dtype=np.float32)
    for alpha in alphas:
        out += np.exp(-dist_sq / (2.0 * float(alpha))).astype(np.float32)
    return out


def _compute_per_grid_budgets(
    num_grids: int,
    tokens_per_grid: int,
    *,
    token_cap: int | None = None,
    tokens_per_frame: int | None = None,
    budget_ratio: float = 0.25,
) -> list[int]:
    """Computes kept token budgets per temporal grid.

    When ``token_cap`` is positive, distributes ``min(token_cap, num_grids * tokens_per_grid)``
    evenly across all temporal grids via cumulative rounding so ``sum(budgets) == token_cap``
    with zero front-loading bias. Otherwise uses uniform ``tokens_per_frame`` or
    ``round(tokens_per_grid * budget_ratio)``.
    """
    if num_grids <= 0:
        return []
    if tokens_per_grid <= 0:
        return [0] * num_grids

    if token_cap is not None and int(token_cap) > 0:
        cap = int(token_cap)
        total = num_grids * tokens_per_grid
        if cap >= total:
            return [tokens_per_grid] * num_grids
        budgets: list[int] = []
        prev = 0
        for t in range(num_grids):
            cur = int(round((t + 1) * cap / float(num_grids)))
            q = max(0, min(tokens_per_grid, cur - prev))
            budgets.append(q)
            prev = cur
        return budgets

    target_tpf = (
        int(tokens_per_frame)
        if tokens_per_frame is not None
        else max(1, int(round(tokens_per_grid * float(budget_ratio))))
    )
    budget = max(1, min(target_tpf, tokens_per_grid))
    return [budget] * num_grids


def stc_prune_visual_tokens_np(
    vis_feats: np.ndarray,
    *,
    num_grids: int,
    tokens_per_frame: int = 1,
    token_cap: int | None = None,
    budget_ratio: float = 0.25,
    prune_strategy: str = "gaussian",
    channel_keep_ratio: float = 0.5,
    spatial_temporal_alpha: float = 0.5,
    encode_chunk_size: int = 1,
) -> np.ndarray:
    """Prunes visual tokens using STC-Pruner's exact channel-filtered spatio-temporal scoring.

    Args:
        vis_feats: Visual embeddings of shape ``(num_grids * N_per_grid, D)``.
        num_grids: Number of temporal grids ``T_grid``.
        tokens_per_frame: Kept token budget per temporal grid (used when ``token_cap`` is None).
        token_cap: Optional global kept visual token cap evenly distributed across grids.
        budget_ratio: Fallback ratio when ``token_cap`` and ``tokens_per_frame`` are not set.
        prune_strategy: ``"gaussian"`` (multi-scale RBF, smallest-k) or
            ``"dual_anchor"`` (cosine distance blend, largest-k).
        channel_keep_ratio: Fraction of lowest-variance channels used for scoring.
        spatial_temporal_alpha: Weight on temporal novelty for ``dual_anchor``.
        encode_chunk_size: Streaming chunk size in temporal grids (causality boundary).

    Returns:
        Sorted 1D int64 array of kept global token indices in ``[0, vis_feats.shape[0])``.
    """
    if prune_strategy not in VALID_PRUNE_STRATEGIES:
        raise ValueError(f"Unknown prune_strategy {prune_strategy!r}; expected {VALID_PRUNE_STRATEGIES}")
    if not 0.0 < float(channel_keep_ratio) <= 1.0:
        raise ValueError(f"channel_keep_ratio must be in (0, 1], got {channel_keep_ratio}")
    if not 0.0 <= float(spatial_temporal_alpha) <= 1.0:
        raise ValueError(f"spatial_temporal_alpha must be in [0, 1], got {spatial_temporal_alpha}")

    feats = np.asarray(vis_feats, dtype=np.float32)
    if feats.ndim != 2:
        raise ValueError(f"vis_feats must be 2D, got shape {feats.shape}")
    total_tokens, dim = feats.shape
    if total_tokens == 0 or num_grids <= 0 or total_tokens % num_grids != 0:
        return np.arange(total_tokens, dtype=np.int64)

    tokens_per_grid = total_tokens // num_grids
    budgets = _compute_per_grid_budgets(
        num_grids,
        tokens_per_grid,
        token_cap=token_cap,
        tokens_per_frame=tokens_per_frame if token_cap is None else None,
        budget_ratio=budget_ratio,
    )
    if all(b >= tokens_per_grid for b in budgets):
        return np.arange(total_tokens, dtype=np.int64)

    reshaped = feats.reshape(num_grids, tokens_per_grid, dim)
    chunk_sz = max(1, int(encode_chunk_size))
    kept_channels = max(1, int(dim * float(channel_keep_ratio)))

    channel_idx: np.ndarray | None = None
    past_chunk_means: list[np.ndarray] = []
    kept_global: list[np.ndarray] = []

    for start in range(0, num_grids, chunk_sz):
        end = min(num_grids, start + chunk_sz)
        chunk = reshaped[start:end]  # (C, N, D)
        if channel_idx is None:
            flat_first = chunk.reshape(-1, dim)
            ch_var = np.var(flat_first, axis=0)
            channel_idx = np.argsort(ch_var, kind="stable")[:kept_channels]

        chunk_sel = chunk[:, :, channel_idx]  # (C, N, D_sel)
        cur_mean = np.mean(chunk_sel, axis=(0, 1), keepdims=True)  # (1, 1, D_sel)
        past_chunk_means.append(cur_mean[0])  # (1, D_sel)
        mem_anchor = np.mean(np.stack(past_chunk_means, axis=0), axis=0)  # (1, D_sel)

        feat_norm = _l2_normalize_np(chunk_sel, axis=-1)
        if prune_strategy == "gaussian":
            frame_mean = np.mean(feat_norm, axis=1, keepdims=True)
            frame_scores = _gaussian_similarity_np(feat_norm, frame_mean)
            mem_norm = _l2_normalize_np(mem_anchor, axis=-1)[None, :, :]
            mem_scores = _gaussian_similarity_np(feat_norm, mem_norm)
            scores = frame_scores + mem_scores
            largest = False
        else:
            spat_norm = _l2_normalize_np(np.mean(chunk_sel, axis=1, keepdims=True), axis=-1)
            temp_norm = _l2_normalize_np(mem_anchor, axis=-1)[None, :, :]
            spat_dist = 1.0 - np.sum(feat_norm * spat_norm, axis=-1)
            temp_dist = 1.0 - np.sum(feat_norm * temp_norm, axis=-1)
            alpha = float(spatial_temporal_alpha)
            scores = alpha * temp_dist + (1.0 - alpha) * spat_dist
            largest = True

        for local_t in range(end - start):
            global_t = start + local_t
            b = budgets[global_t]
            if b <= 0:
                continue
            if b >= tokens_per_grid:
                kept_global.append(global_t * tokens_per_grid + np.arange(tokens_per_grid, dtype=np.int64))
                continue
            row = scores[local_t]
            order = np.argsort(-row if largest else row, kind="stable")[:b]
            local_kept = np.sort(order).astype(np.int64)
            kept_global.append(global_t * tokens_per_grid + local_kept)

    return np.concatenate(kept_global, axis=0) if kept_global else np.empty((0,), dtype=np.int64)


def select_dynamic_grid_indices_torch(
    grid_patches: Any,
    *,
    cache_interval: int = 2,
    update_token_ratio: float = 0.25,
    metric: str = "cosine",
) -> tuple[list[int], list[int]]:
    """Device-native GPU/CPU version of ``select_dynamic_grid_indices_np`` without host copies."""
    if metric not in VALID_SELECTOR_METRICS:
        raise ValueError(f"Unsupported selector metric {metric!r}; expected {VALID_SELECTOR_METRICS}")
    if cache_interval < 1:
        raise ValueError(f"cache_interval must be >= 1, got {cache_interval}")
    if not 0.0 < float(update_token_ratio) <= 1.0:
        raise ValueError(f"update_token_ratio must be in (0, 1], got {update_token_ratio}")

    t_grid = int(grid_patches.shape[0])
    if t_grid <= 1 or cache_interval == 1 or float(update_token_ratio) >= 1.0:
        ident = list(range(t_grid))
        return ident, ident

    keyframes = [t for t in range(t_grid) if t % cache_interval == 0]
    non_keyframes = [t for t in range(t_grid) if t % cache_interval != 0]
    if not non_keyframes:
        ident = list(range(t_grid))
        return ident, ident

    patches_f = grid_patches.detach().float()
    if patches_f.ndim == 2:
        patches_f = patches_f.unsqueeze(1)
    non_idx = torch.tensor(non_keyframes, device=patches_f.device, dtype=torch.long)
    ref_idx = torch.tensor(
        [(t // cache_interval) * cache_interval for t in non_keyframes],
        device=patches_f.device,
        dtype=torch.long,
    )
    cur = patches_f.index_select(0, non_idx)
    ref = patches_f.index_select(0, ref_idx)

    if metric == "cosine":
        scores = F.cosine_similarity(cur, ref, dim=-1).mean(dim=-1)
    elif metric == "dot":
        scores = (cur * ref).sum(dim=-1).mean(dim=-1)
    elif metric == "l1":
        scores = -(cur - ref).abs().sum(dim=-1).mean(dim=-1)
    else:  # l2
        scores = -torch.linalg.vector_norm(cur - ref, ord=2, dim=-1).mean(dim=-1)

    k_dyn = max(1, min(len(non_keyframes), int(len(non_keyframes) * float(update_token_ratio))))
    _, top_rel = torch.topk(scores, k=k_dyn, largest=False)
    dyn_selected = [non_keyframes[int(i)] for i in top_rel.tolist()]
    encoded = sorted(set(keyframes) | set(dyn_selected))
    encoded_set = set(encoded)
    ref_map = [t if t in encoded_set else (t // cache_interval) * cache_interval for t in range(t_grid)]
    return encoded, ref_map


class STCEngine:
    """Native Transformers 4/5 implementation of STC (Cacher + Pruner)."""

    def __init__(
        self,
        *,
        cacher_strategy: str = "selective",
        cache_interval: int = 2,
        update_token_ratio: float = 0.25,
        selector_metric: str = "cosine",
        prune_strategy: str = "gaussian",
        channel_keep_ratio: float = 0.5,
        spatial_temporal_alpha: float = 0.5,
        encode_chunk_size: int = 1,
        tokens_per_frame: int | None = None,
        token_cap: int | None = None,
        budget_ratio: float = 0.25,
    ) -> None:
        if cacher_strategy not in VALID_CACHER_STRATEGIES:
            raise ValueError(f"Unsupported cacher_strategy {cacher_strategy!r}")
        if selector_metric not in VALID_SELECTOR_METRICS:
            raise ValueError(f"Unsupported selector_metric {selector_metric!r}")
        if prune_strategy not in VALID_PRUNE_STRATEGIES:
            raise ValueError(f"Unsupported prune_strategy {prune_strategy!r}")
        self.cacher_strategy = str(cacher_strategy)
        self.cache_interval = int(cache_interval)
        self.update_token_ratio = float(update_token_ratio)
        self.selector_metric = str(selector_metric)
        self.prune_strategy = str(prune_strategy)
        self.channel_keep_ratio = float(channel_keep_ratio)
        self.spatial_temporal_alpha = float(spatial_temporal_alpha)
        self.encode_chunk_size = int(encode_chunk_size)
        self.tokens_per_frame = int(tokens_per_frame) if tokens_per_frame is not None else None
        self.token_cap = int(token_cap) if token_cap is not None else None
        self.budget_ratio = float(budget_ratio)

    def encode_video_with_cacher(
        self,
        *,
        model: Any,
        submods: dict[str, Any],
        pixel_values_videos: Any,
        video_grid_thw: Any,
        dtype: Any,
    ) -> tuple[Any, dict[str, int]]:
        """Encodes video patches with optional temporal-grid STC-Cacher reuse."""
        if dtype is not None:
            pixel_values_videos = pixel_values_videos.to(dtype=dtype)

        def _full_encode(pv: Any, thw: Any) -> Any:
            if hasattr(model, "get_video_features"):
                out = model.get_video_features(pv, thw)
            else:
                out = submods["visual"](pv, grid_thw=thw)
            return _unwrap_visual_features(out)

        if (
            self.cacher_strategy != "selective"
            or video_grid_thw is None
            or int(video_grid_thw.shape[0]) != 1
        ):
            t_grid = int(video_grid_thw[0, 0].item()) if video_grid_thw is not None else 1
            vis_feats = _full_encode(pixel_values_videos, video_grid_thw)
            return vis_feats, {
                "vit_total_grids": t_grid,
                "vit_encoded_grids": t_grid,
                "vit_cached_grids": 0,
                "vit_encoded_tgrids": list(range(max(0, t_grid))),
            }

        t_grid, h_p, w_p = [int(x) for x in video_grid_thw[0].tolist()]
        patches_per_grid = h_p * w_p
        expected_rows = t_grid * patches_per_grid
        if t_grid < 2 or int(pixel_values_videos.shape[0]) != expected_rows:
            vis_feats = _full_encode(pixel_values_videos, video_grid_thw)
            return vis_feats, {
                "vit_total_grids": t_grid,
                "vit_encoded_grids": t_grid,
                "vit_cached_grids": 0,
                "vit_encoded_tgrids": list(range(max(0, t_grid))),
            }

        pv_grids = pixel_values_videos.view(t_grid, patches_per_grid, -1)
        encoded_idx, ref_map = select_dynamic_grid_indices_torch(
            pv_grids,
            cache_interval=self.cache_interval,
            update_token_ratio=self.update_token_ratio,
            metric=self.selector_metric,
        )

        if len(encoded_idx) >= t_grid:
            vis_feats = _full_encode(pixel_values_videos, video_grid_thw)
            return vis_feats, {
                "vit_total_grids": t_grid,
                "vit_encoded_grids": t_grid,
                "vit_cached_grids": 0,
                "vit_encoded_tgrids": list(range(max(0, t_grid))),
            }

        enc_tensor = torch.tensor(encoded_idx, device=pv_grids.device, dtype=torch.long)
        pv_sel = pv_grids.index_select(0, enc_tensor).reshape(-1, pv_grids.shape[-1])
        sel_thw = torch.tensor([[len(encoded_idx), h_p, w_p]], device=video_grid_thw.device, dtype=video_grid_thw.dtype)
        vis_sel = _full_encode(pv_sel, sel_thw)

        tokens_per_grid = int(vis_sel.shape[0]) // len(encoded_idx)
        vis_sel_grid = vis_sel.view(len(encoded_idx), tokens_per_grid, -1)
        enc_lookup = {g: pos for pos, g in enumerate(encoded_idx)}
        gather_idx = torch.tensor([enc_lookup[r] for r in ref_map], device=vis_sel.device, dtype=torch.long)
        vis_full = vis_sel_grid.index_select(0, gather_idx).reshape(t_grid * tokens_per_grid, -1)

        return vis_full, {
            "vit_total_grids": t_grid,
            "vit_encoded_grids": len(encoded_idx),
            "vit_cached_grids": t_grid - len(encoded_idx),
            "vit_encoded_tgrids": [int(x) for x in encoded_idx],
        }

    def prune_visual_tokens_torch(
        self,
        vis_feats: Any,
        *,
        num_grids: int,
    ) -> Any:
        """Executes PyTorch STC-Pruner on ``(T_grid * N_per_grid, D)`` visual features."""
        total_tokens, dim = int(vis_feats.shape[0]), int(vis_feats.shape[1])
        if total_tokens == 0 or num_grids <= 0 or total_tokens % num_grids != 0:
            return torch.arange(total_tokens, device=vis_feats.device, dtype=torch.long)

        tokens_per_grid = total_tokens // num_grids
        budgets = _compute_per_grid_budgets(
            num_grids,
            tokens_per_grid,
            token_cap=self.token_cap,
            tokens_per_frame=self.tokens_per_frame,
            budget_ratio=self.budget_ratio,
        )
        if all(b >= tokens_per_grid for b in budgets):
            return torch.arange(total_tokens, device=vis_feats.device, dtype=torch.long)

        reshaped = vis_feats.float().view(num_grids, tokens_per_grid, dim)
        chunk_sz = max(1, int(self.encode_chunk_size))
        kept_channels = max(1, int(dim * self.channel_keep_ratio))

        channel_idx = None
        past_chunk_means: list[Any] = []
        kept_global: list[Any] = []

        for start in range(0, num_grids, chunk_sz):
            end = min(num_grids, start + chunk_sz)
            chunk = reshaped[start:end]
            if channel_idx is None:
                flat_first = chunk.reshape(-1, dim)
                ch_var = flat_first.var(dim=0, unbiased=False)
                _, channel_idx = torch.topk(ch_var, k=kept_channels, largest=False)

            chunk_sel = chunk.index_select(2, channel_idx)
            cur_mean = chunk_sel.mean(dim=(0, 1), keepdim=True)
            past_chunk_means.append(cur_mean[0].detach())
            mem_anchor = torch.mean(torch.stack(past_chunk_means, dim=0), dim=0)

            feat_norm = F.normalize(chunk_sel, dim=-1)
            if self.prune_strategy == "gaussian":
                frame_mean = feat_norm.mean(dim=1, keepdim=True)
                diff_f = feat_norm - frame_mean
                dist_f = torch.sum(diff_f * diff_f, dim=-1)
                mem_norm = F.normalize(mem_anchor, dim=-1).unsqueeze(0)
                diff_m = feat_norm - mem_norm
                dist_m = torch.sum(diff_m * diff_m, dim=-1)
                frame_scores = sum(torch.exp(-dist_f / (2.0 * a)) for a in GAUSSIAN_ALPHAS)
                mem_scores = sum(torch.exp(-dist_m / (2.0 * a)) for a in GAUSSIAN_ALPHAS)
                scores = frame_scores + mem_scores
                largest = False
            else:
                spat_norm = F.normalize(chunk_sel.mean(dim=1, keepdim=True), dim=-1)
                temp_norm = F.normalize(mem_anchor, dim=-1).unsqueeze(0)
                spat_dist = 1.0 - F.cosine_similarity(feat_norm, spat_norm, dim=-1)
                temp_dist = 1.0 - F.cosine_similarity(feat_norm, temp_norm, dim=-1)
                scores = self.spatial_temporal_alpha * temp_dist + (1.0 - self.spatial_temporal_alpha) * spat_dist
                largest = True

            for local_t in range(end - start):
                global_t = start + local_t
                b = budgets[global_t]
                if b <= 0:
                    continue
                if b >= tokens_per_grid:
                    kept_global.append(
                        global_t * tokens_per_grid
                        + torch.arange(tokens_per_grid, device=vis_feats.device, dtype=torch.long)
                    )
                    continue
                _, top_idx = torch.topk(scores[local_t], k=b, largest=largest)
                local_kept = torch.sort(top_idx).values
                kept_global.append(global_t * tokens_per_grid + local_kept)

        return torch.cat(kept_global, dim=0) if kept_global else torch.empty((0,), device=vis_feats.device, dtype=torch.long)


def _infer_kept_visual_tokens(
    outputs: Any,
    *,
    input_seq_len: int,
    total_vis_tokens: int,
) -> int:
    """Infers post-STC kept visual token count from output metadata or sequence length."""
    stats = getattr(outputs, "stc_stats", None)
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


def _run_native_stc_forward(
    *,
    model: Any,
    submods: dict[str, Any],
    inputs: dict[str, Any],
    engine: STCEngine,
    use_stc: bool,
    dtype: Any,
    tokenizer: Any,
) -> Any:
    """Runs native Qwen2.5-VL vision encode (with optional STC-Cacher) -> STC-Pruner -> LM prefill."""
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    video_grid_thw = inputs.get("video_grid_thw")
    pixel_values_videos = inputs.get("pixel_values_videos")

    inputs_embeds = submods["embed_tokens"](input_ids).clone()
    cfg = getattr(model, "config", None)
    video_tid = getattr(cfg, "video_token_id", None)
    if video_tid is None and tokenizer is not None:
        tid = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if isinstance(tid, int) and tid >= 0:
            video_tid = tid

    has_cuda = bool(torch is not None and torch.cuda.is_available())
    if has_cuda:
        torch.cuda.synchronize()
    t_vit0 = time.perf_counter()
    vit_stats: dict[str, Any] = {
        "vit_total_grids": 0,
        "vit_encoded_grids": 0,
        "vit_cached_grids": 0,
        "vit_encoded_tgrids": [],
    }
    vis_mask = None
    if pixel_values_videos is not None and video_tid is not None:
        if use_stc:
            vis_feats, vit_stats = engine.encode_video_with_cacher(
                model=model,
                submods=submods,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                dtype=dtype,
            )
        else:
            if dtype is not None:
                pixel_values_videos = pixel_values_videos.to(dtype=dtype)
            if hasattr(model, "get_video_features"):
                vis_out = model.get_video_features(pixel_values_videos, video_grid_thw)
            else:
                vis_out = submods["visual"](pixel_values_videos, grid_thw=video_grid_thw)
            vis_feats = _unwrap_visual_features(vis_out)
            t_grid = int(video_grid_thw[0, 0].item()) if video_grid_thw is not None else 0
            vit_stats = {
                "vit_total_grids": t_grid,
                "vit_encoded_grids": t_grid,
                "vit_cached_grids": 0,
                "vit_encoded_tgrids": list(range(max(0, t_grid))),
            }

        vis_feats = vis_feats.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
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
    t_prune0 = time.perf_counter()
    total_vis_count = int(vis_mask.sum().item()) if vis_mask is not None else 0
    kept_vis_rel_trace = None
    if use_stc and vis_mask is not None and bool(vis_mask.any()):
        num_grids = int(video_grid_thw[0, 0].item()) if video_grid_thw is not None else 1
        kept_vis_rel = engine.prune_visual_tokens_torch(inputs_embeds[0, vis_mask], num_grids=num_grids)
        kept_vis_rel_trace = kept_vis_rel
        vis_positions = vis_mask.nonzero(as_tuple=True)[0]
        keep_mask = ~vis_mask
        if kept_vis_rel.numel() > 0:
            keep_mask[vis_positions[kept_vis_rel]] = True
        comp_embeds = inputs_embeds[:, keep_mask, :]
        comp_attn = attention_mask[:, keep_mask]
        comp_pos = position_ids[:, :, keep_mask] if position_ids.ndim == 3 else position_ids[:, keep_mask]
        kept_vis_count = int(kept_vis_rel.numel())
    else:
        comp_embeds, comp_attn, comp_pos = inputs_embeds, attention_mask, position_ids
        kept_vis_count = total_vis_count
    if has_cuda:
        torch.cuda.synchronize()
    prune_ms = (time.perf_counter() - t_prune0) * 1000.0
    kept_np_trace = (
        kept_vis_rel_trace.detach().cpu().numpy() if kept_vis_rel_trace is not None else None
    )
    num_tgrids, kept_per_tgrid = _compute_kept_per_tgrid(total_vis_count, kept_np_trace, video_grid_thw)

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
        "STCEvalOut",
        (),
        {
            "logits": logits,
            "past_key_values": getattr(lm_out, "past_key_values", None),
            "out_seq_len": int(comp_embeds.shape[1]),
            "stc_stats": {
                **vit_stats,
                "kept_vis_tokens": kept_vis_count,
                "num_tgrids": int(num_tgrids),
                "kept_per_tgrid": kept_per_tgrid,
                "vit_ms": float(vit_ms),
                "prune_ms": float(prune_ms),
                "prefill_ms": float(prefill_ms),
            },
        },
    )()


def evaluate_stc_items(
    *,
    items: Sequence[dict[str, Any]],
    model: Any,
    processor: Any,
    method: str,
    budget_ratio: float,
    tokens_per_frame: int | None = None,
    cacher_strategy: str = "selective",
    cache_interval: int = 2,
    update_token_ratio: float = 0.25,
    selector_metric: str = "cosine",
    prune_strategy: str = "gaussian",
    channel_keep_ratio: float = 0.5,
    spatial_temporal_alpha: float = 0.5,
    encode_chunk_size: int = 1,
    token_cap: int | None = None,
    engine: STCEngine | None = None,
    warmup_items: int = 0,
    collect_profile: bool = False,
    load_pil_frames: bool = True,
    dtype: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scores Video-MME items using ``STC``, ``STC_PrunerOnly``, or ``FullVideoNative``."""
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {VALID_METHODS}")
    if method == "STC_PrunerOnly":
        cacher_strategy = "none"
    use_stc = method in ("STC", "STC_PrunerOnly")

    tokenizer = processor.tokenizer
    option_token_ids = {
        letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
        for letter in OPTION_LETTERS
    }
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    model_device = getattr(model, "device", "cpu")
    submods = _resolve_qwen_vl_submodules(model) if engine is not None else None
    seen_videos: set[str] = set()
    records: list[dict[str, Any]] = []
    warned_no_compression = False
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

            if has_cuda:
                torch.cuda.synchronize()
            t_fwd0 = time.perf_counter()

            if submods is not None and engine is not None:
                outputs = _run_native_stc_forward(
                    model=model,
                    submods=submods,
                    inputs=inputs,
                    engine=engine,
                    use_stc=use_stc,
                    dtype=dtype,
                    tokenizer=tokenizer,
                )
            else:
                outputs = model(
                    **inputs,
                    use_cache=True,
                    return_dict=True,
                    use_stc=use_stc,
                    budget_ratio=float(budget_ratio),
                    tokens_per_frame=tokens_per_frame,
                    token_cap=token_cap,
                    cacher_strategy=str(cacher_strategy),
                    cache_interval=int(cache_interval),
                    update_token_ratio=float(update_token_ratio),
                    selector_metric=str(selector_metric),
                    prune_strategy=str(prune_strategy),
                    channel_keep_ratio=float(channel_keep_ratio),
                    spatial_temporal_alpha=float(spatial_temporal_alpha),
                    encode_chunk_size=int(encode_chunk_size),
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
            kv_bytes, kv_layers, final_max_layer_kv_len = _measure_kv_cache_stats(
                getattr(outputs, "past_key_values", None)
            )
            kv_mib = float(kv_bytes / (1024.0 * 1024.0))

            kept_vis_tokens = _infer_kept_visual_tokens(
                outputs,
                input_seq_len=input_seq_len,
                total_vis_tokens=total_vis_tokens,
            )
            stc_stats = getattr(outputs, "stc_stats", None) or {}
            vit_total_grids = int(stc_stats.get("vit_total_grids", 0))
            vit_encoded_grids = int(stc_stats.get("vit_encoded_grids", vit_total_grids))
            vit_cached_grids = int(stc_stats.get("vit_cached_grids", 0))
            vit_encoded_tgrids = [int(x) for x in (stc_stats.get("vit_encoded_tgrids") or [])]
            num_tgrids = int(stc_stats.get("num_tgrids", 0))
            kept_per_tgrid = [int(x) for x in (stc_stats.get("kept_per_tgrid") or [])]
            vit_ms = float(stc_stats.get("vit_ms", 0.0))
            prune_ms = float(stc_stats.get("prune_ms", 0.0))
            prefill_ms = float(stc_stats.get("prefill_ms", 0.0))

            if use_stc and total_vis_tokens > 0 and kept_vis_tokens >= total_vis_tokens and not warned_no_compression:
                print(
                    f"[eval_stc][warn] {method} kept {kept_vis_tokens}/{total_vis_tokens} visual tokens "
                    f"on {vid}-{qid}; verify --budget-ratio or --tokens-per-frame."
                )
                warned_no_compression = True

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
                    "method": method,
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
                    "vit_total_grids": int(vit_total_grids),
                    "vit_encoded_grids": int(vit_encoded_grids),
                    "vit_cached_grids": int(vit_cached_grids),
                    "vit_encoded_tgrids": vit_encoded_tgrids,
                    "vit_ms": float(vit_ms),
                    "prune_ms": float(prune_ms),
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
                    "cacher_strategy": str(cacher_strategy),
                    "cache_interval": int(cache_interval),
                    "update_token_ratio": float(update_token_ratio),
                    "selector_metric": str(selector_metric),
                    "prune_strategy": str(prune_strategy),
                    "channel_keep_ratio": float(channel_keep_ratio),
                    "spatial_temporal_alpha": float(spatial_temporal_alpha),
                    "encode_chunk_size": int(encode_chunk_size),
                    "tokens_per_frame": tokens_per_frame,
                    "token_cap": token_cap,
                }
            )
            if idx % 16 == 0 or idx == total_items:
                print(
                    f"[eval_stc] {method} [{idx}/{total_items}] kept={kept_vis_tokens}/{total_vis_tokens} "
                    f"acc={sum(r['correct'] for r in records)}/{idx}",
                    flush=True,
                )

    n = len(records)
    correct_count = sum(r["correct"] for r in records)
    tot_grids = sum(r["vit_total_grids"] for r in records)
    cached_grids = sum(r["vit_cached_grids"] for r in records)
    summary = {
        "method": method,
        "budget_ratio": float(budget_ratio),
        "num_questions": n,
        "num_videos": len(seen_videos),
        "correct": int(correct_count),
        "acc": float(correct_count / n) if n else 0.0,
        "mean_total_vis_tokens": float(np.mean([r["total_vis_tokens"] for r in records])) if n else 0.0,
        "mean_kept_vis_tokens": float(np.mean([r["kept_vis_tokens"] for r in records])) if n else 0.0,
        "mean_actual_retention_ratio": float(np.mean([r["actual_retention_ratio"] for r in records])) if n else 0.0,
        "mean_vit_total_grids": float(np.mean([r["vit_total_grids"] for r in records])) if n else 0.0,
        "mean_vit_encoded_grids": float(np.mean([r["vit_encoded_grids"] for r in records])) if n else 0.0,
        "mean_vit_cached_grids": float(np.mean([r["vit_cached_grids"] for r in records])) if n else 0.0,
        "vit_cache_reuse_ratio": float(cached_grids / tot_grids) if tot_grids > 0 else 0.0,
        "mean_vit_ms": float(np.mean([r["vit_ms"] for r in records])) if n else 0.0,
        "mean_prune_ms": float(np.mean([r["prune_ms"] for r in records])) if n else 0.0,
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
        "warmup_items": int(n_warmup),
        "collect_profile": bool(collect_profile),
        "non_finite_count": int(sum(1 for r in records if r["non_finite_logits"])),
        "cacher_strategy": str(cacher_strategy),
        "cache_interval": int(cache_interval),
        "update_token_ratio": float(update_token_ratio),
        "selector_metric": str(selector_metric),
        "prune_strategy": str(prune_strategy),
        "channel_keep_ratio": float(channel_keep_ratio),
        "spatial_temporal_alpha": float(spatial_temporal_alpha),
        "encode_chunk_size": int(encode_chunk_size),
        "tokens_per_frame": tokens_per_frame,
        "token_cap": token_cap,
    }
    return records, summary


def _build_dry_run_components(num_frames: int = 16) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Builds lightweight synthetic STC-compatible model, processor, and items for CPU dry-runs."""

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

    class _DrySTCModel:
        def __init__(self) -> None:
            self.device = "cpu"
            self.config = type("Cfg", (), {"video_token_id": 99, "image_token_id": 98})()

        def __call__(self, **kwargs: Any) -> Any:
            return self.forward(**kwargs)

        def forward(self, **kwargs: Any) -> Any:
            input_ids = kwargs["input_ids"]
            thw = kwargs["video_grid_thw"]
            t_grids = int(thw[0, 0])
            seq_len = int(input_ids.shape[1])
            n_vis = int(np.sum(input_ids[0] == 99))
            n_txt = seq_len - n_vis
            use_stc = bool(kwargs.get("use_stc", False))
            cacher_strategy = str(kwargs.get("cacher_strategy", "selective"))
            cache_interval = int(kwargs.get("cache_interval", 2))
            update_ratio = float(kwargs.get("update_token_ratio", 0.25))
            budget_ratio = float(kwargs.get("budget_ratio", 0.25))
            tpf = kwargs.get("tokens_per_frame")
            token_cap = kwargs.get("token_cap")

            if use_stc:
                tok_per_grid = max(1, n_vis // max(1, t_grids))
                kept_per_tgrid = _compute_per_grid_budgets(
                    t_grids,
                    tok_per_grid,
                    token_cap=token_cap,
                    tokens_per_frame=tpf,
                    budget_ratio=budget_ratio,
                )
                kept_vis = min(n_vis, sum(kept_per_tgrid))
                if cacher_strategy == "selective" and t_grids >= 2 and update_ratio < 1.0:
                    keyframes = [t for t in range(t_grids) if t % cache_interval == 0]
                    non_keys = [t for t in range(t_grids) if t % cache_interval != 0]
                    n_dyn = max(1, min(len(non_keys), int(len(non_keys) * update_ratio))) if non_keys else 0
                    encoded_tgrids = sorted(keyframes + non_keys[:n_dyn])
                    enc_grids = len(encoded_tgrids)
                    cached_grids = t_grids - enc_grids
                else:
                    encoded_tgrids = list(range(t_grids))
                    enc_grids = t_grids
                    cached_grids = 0
            else:
                tok_per_grid = max(1, n_vis // max(1, t_grids))
                kept_vis = n_vis
                kept_per_tgrid = [tok_per_grid] * t_grids
                encoded_tgrids = list(range(t_grids))
                enc_grids = t_grids
                cached_grids = 0

            out_seq = kept_vis + n_txt
            logits = np.zeros((1, 1, 20), dtype=np.float32)
            logits[0, -1, 10] = 2.0
            logits[0, -1, 11] = 3.0 if use_stc else 1.0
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
                    "stc_stats": {
                        "vit_total_grids": t_grids,
                        "vit_encoded_grids": enc_grids,
                        "vit_cached_grids": cached_grids,
                        "vit_encoded_tgrids": encoded_tgrids,
                        "kept_vis_tokens": kept_vis,
                        "num_tgrids": t_grids,
                        "kept_per_tgrid": kept_per_tgrid,
                        "vit_ms": 1.0,
                        "prune_ms": 0.2 if use_stc else 0.0,
                        "prefill_ms": 2.0,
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
    return _DrySTCModel(), _DryProcessor(), items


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
        f"# {summary['method']} Evaluation Summary\n\n"
        f"- Questions: `{summary['correct']} / {summary['num_questions']}` (`{summary['acc']:.3f}`)\n"
        f"- Videos: `{summary['num_videos']}`\n"
        f"- Mean Vis Tokens: `{summary['mean_kept_vis_tokens']:.1f} / {summary['mean_total_vis_tokens']:.1f}` "
        f"(`{summary['mean_actual_retention_ratio']:.1%}`)\n"
        f"- ViT Grids (Encoded / Total / Reuse): `{summary['mean_vit_encoded_grids']:.1f}` / "
        f"`{summary['mean_vit_total_grids']:.1f}` (`{summary['vit_cache_reuse_ratio']:.1%}` cached)\n"
        f"- Mean ViT / Prune / Prefill (ms): `{summary['mean_vit_ms']:.2f}` / "
        f"`{summary['mean_prune_ms']:.2f}` / `{summary['mean_prefill_ms']:.2f}`\n"
        f"- Mean Wall / Forward (ms): `{summary['mean_wall_ms']:.2f}` / `{summary['mean_forward_ms']:.2f}`\n"
        f"- Mean KV (MiB): `{summary['mean_kv_mib']:.2f}` | Max Peak GPU (MiB): `{summary['max_peak_gpu_mib']:.1f}`\n"
    )
    (out_dir / "RESULTS.md").write_text(md, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate STC (CVPR 2026) on Video-MME")
    parser.add_argument("--mode", choices=["cloud", "dry-run"], default="cloud")
    parser.add_argument("--method", choices=list(VALID_METHODS), default="STC")
    parser.add_argument("--manifest", type=Path, default=None, help="Video-MME JSONL manifest")
    parser.add_argument(
        "--model-name",
        type=str,
        default="/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument(
        "--stc-repo",
        type=Path,
        default=Path("/root/autodl-tmp/baselines_2026/STC"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--budget-ratio",
        type=float,
        default=0.25,
        help="Target visual retention ratio (used when --tokens-per-frame is omitted) and compare_runs join tag",
    )
    parser.add_argument(
        "--tokens-per-frame",
        type=int,
        default=None,
        help="Optional explicit kept visual tokens per temporal grid (overrides --budget-ratio sizing)",
    )
    parser.add_argument(
        "--token-cap",
        type=int,
        default=None,
        help="Optional exact global visual token cap evenly distributed across temporal grids",
    )
    parser.add_argument("--cacher-strategy", choices=list(VALID_CACHER_STRATEGIES), default="selective")
    parser.add_argument("--cache-interval", type=int, default=2)
    parser.add_argument("--update-token-ratio", type=float, default=0.25)
    parser.add_argument("--selector-metric", choices=list(VALID_SELECTOR_METRICS), default="cosine")
    parser.add_argument("--prune-strategy", choices=list(VALID_PRUNE_STRATEGIES), default="gaussian")
    parser.add_argument("--channel-keep-ratio", type=float, default=0.5)
    parser.add_argument("--spatial-temporal-alpha", type=float, default=0.5)
    parser.add_argument("--encode-chunk-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--warmup-items", type=int, default=0, help="Unrecorded warmup items before measured loop")
    parser.add_argument("--collect-profile", action="store_true", help="Record profile and observed KV high-watermark fields")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--attn-impl", type=str, default=None, help="Optional attention implementation (e.g. sdpa)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cacher_strategy = "none" if args.method == "STC_PrunerOnly" else str(args.cacher_strategy)

    if args.mode == "dry-run":
        model, processor, items = _build_dry_run_components()
        if args.max_samples is not None:
            items = items[: int(args.max_samples)]
        records, summary = evaluate_stc_items(
            items=items,
            model=model,
            processor=processor,
            method=args.method,
            budget_ratio=float(args.budget_ratio),
            tokens_per_frame=args.tokens_per_frame,
            cacher_strategy=cacher_strategy,
            cache_interval=int(args.cache_interval),
            update_token_ratio=float(args.update_token_ratio),
            selector_metric=str(args.selector_metric),
            prune_strategy=str(args.prune_strategy),
            channel_keep_ratio=float(args.channel_keep_ratio),
            spatial_temporal_alpha=float(args.spatial_temporal_alpha),
            encode_chunk_size=int(args.encode_chunk_size),
            token_cap=args.token_cap,
            warmup_items=int(args.warmup_items),
            collect_profile=bool(args.collect_profile),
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

    print(f"[eval_stc] Loading {args.model_name} ({args.dtype}) with method={args.method} ...")
    processor = AutoProcessor.from_pretrained(args.model_name)
    model_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": "auto",
    }
    if args.attn_impl:
        model_kwargs["attn_implementation"] = args.attn_impl
    model = model_cls.from_pretrained(args.model_name, **model_kwargs)
    model.eval()

    engine = STCEngine(
        cacher_strategy=cacher_strategy,
        cache_interval=int(args.cache_interval),
        update_token_ratio=float(args.update_token_ratio),
        selector_metric=str(args.selector_metric),
        prune_strategy=str(args.prune_strategy),
        channel_keep_ratio=float(args.channel_keep_ratio),
        spatial_temporal_alpha=float(args.spatial_temporal_alpha),
        encode_chunk_size=int(args.encode_chunk_size),
        tokens_per_frame=args.tokens_per_frame,
        token_cap=args.token_cap,
        budget_ratio=float(args.budget_ratio),
    )

    records, summary = evaluate_stc_items(
        items=items,
        model=model,
        processor=processor,
        method=args.method,
        budget_ratio=float(args.budget_ratio),
        tokens_per_frame=args.tokens_per_frame,
        cacher_strategy=cacher_strategy,
        cache_interval=int(args.cache_interval),
        update_token_ratio=float(args.update_token_ratio),
        selector_metric=str(args.selector_metric),
        prune_strategy=str(args.prune_strategy),
        channel_keep_ratio=float(args.channel_keep_ratio),
        spatial_temporal_alpha=float(args.spatial_temporal_alpha),
        encode_chunk_size=int(args.encode_chunk_size),
        token_cap=args.token_cap,
        engine=engine,
        warmup_items=int(args.warmup_items),
        collect_profile=bool(args.collect_profile),
        load_pil_frames=True,
        dtype=torch_dtype,
    )
    summary["mode"] = "cloud"
    summary["model_name"] = str(args.model_name)
    summary["gpu_name"] = torch.cuda.get_device_name(0) if (torch is not None and torch.cuda.is_available()) else None
    summary["attn_impl"] = args.attn_impl
    summary["manifest"] = str(args.manifest)
    summary["manifest_sha256"] = manifest_sha256
    summary["torch_version"] = getattr(torch, "__version__", None)
    summary["transformers_version"] = getattr(transformers, "__version__", None)
    summary["stc_repo"] = str(args.stc_repo)
    summary["stc_commit"] = _git_head_short(args.stc_repo)
    summary["rely_commit"] = _git_head_short(REPO_ROOT)
    summary["adaptation_note"] = (
        "Local Qwen2.5-VL temporal-grid adaptation of lern-to-write/STC@cf53f78 "
        "(upstream hf_vit.py targets CLIP/SigLIP); "
        + (
            f"exact global token_cap={args.token_cap} distributed evenly across temporal grids"
            if args.token_cap is not None
            else "uniform per-grid retention quota"
        )
    )

    _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
