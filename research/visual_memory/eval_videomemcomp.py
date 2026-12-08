"""Unified, isolated-process evaluation runner for Video-MemComp (ACM MM 2026) on Video-MME.

Implements the exact Taylor-Guided Sensitivity-Aware KV memory compression algorithm
from ``hhnk666/VideoMemComp`` (commit ``754fcc407bfe1a641970e687719af4d067f272ed``)
directly atop the native Transformers 4.x/5.x ``Qwen2.5-VL-7B-Instruct`` stack,
avoiding Transformers-version-specific model forks while supporting both
``VideoMemComp`` and a strictly matched same-path control ``FullVideoNative`` in a
schema joinable by ``research.visual_memory.compare_runs``.

Core mathematical formulation:
  1. Stage 1 (Pre-RoPE per-frame compression):
     - Inter-frame redundancy drop via cosine similarity against the previous frame.
     - Intra-frame recursive bipartite merging (``max_bipartite_iters=10``) with
       mass-conserving soft-assignment aggregation:
       ``M = softmax(G_sim * T, dim=0)``, ``w_k = sum_j M_{k,j} >= 1``,
       ``h'_k = (M @ h)_k / sum_j M_{k,j}``.
     - Pre-RoPE conservation logit bias ``+log(w_k)`` injected into SDPA 4D
       additive attention masks so merged tokens retain their original mass.
  2. Stage 2 (Taylor-Guided Sensitivity-Aware O(1) KV cache compression):
     - Triggered whenever total KV length across layers exceeds
       ``num_layers * kv_budget_per_layer``.
     - Uses proxy response tokens to compute rotated proxy queries ``Q_proxy``
       and per-layer token scores ``s^(l) = mean_{h,q}(Q_proxy K^(l)^T) + sqrt(log(w_k) + 1)``.
     - Layer-wise structural sensitivity combines value-norm-weighted score entropy
       ``H_l = log(1 + Entropy(softmax(s^(l)))) * mean(log(||V^(l)||_2 + 1e-9))``
       with a Tri-Hybrid allocation:
       ``p_l = 0.35 * u_l + 0.625 * s_l + 0.025 * h_l``.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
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
    _measure_live_kv_storage_bytes,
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

VALID_METHODS = ("VideoMemComp", "FullVideoNative")
VALID_BUDGET_STRATEGIES = ("tri_hybrid", "uniform", "static")

# Upstream Video-MemComp layer sensitivity priors (hhnk666/VideoMemComp, commit 754fcc4).
STATIC_RATIOS_7B: tuple[float, ...] = (
    8.95, 7.5, 7.0, 7.01, 6.41, 6.11, 5.80, 5.53, 4.90, 4.29, 3.74, 3.60, 3.52, 3.16,
    3.04, 2.98, 2.86, 2.74, 2.58, 2.35, 2.12, 1.74, 1.5, 1.23, 1.03, 0.85, 0.71, 0.39,
)
STATIC_RATIOS_3B: tuple[float, ...] = (
    60.0, 43.0, 41.0, 40.0, 38.0, 37.0, 35.0, 34.0, 34.0, 33.0, 32.0, 31.0,
    30.0, 32.0, 31.0, 33.0, 32.0, 32.0, 32.0, 31.0, 30.0, 29.0, 29.0, 28.0,
    26.0, 25.0, 23.0, 22.0, 20.0, 18.0, 15.0, 13.0, 11.0, 9.0, 8.0, 7.0,
)
# ChatML assistant-turn proxy tokens (<|im_end|>\n<|im_start|>assistant\n in Qwen2.5-VL).
PROXY_TOKEN_IDS: tuple[int, ...] = (151645, 151644, 77091, 198)


def allocate_tri_hybrid_budgets_np(
    layer_lens: Sequence[int],
    layer_entropies: Sequence[float],
    total_budget: int,
    *,
    strategy: str = "tri_hybrid",
    weight_uniform: float = 0.35,
    weight_static: float = 0.625,
) -> list[int]:
    """Allocates integer per-layer KV budgets under Tri-Hybrid sensitivity weighting.

    Combines uniform ``u_l = 1/L``, static backbone prior ``s_l``, and normalized
    dynamic entropy ``h_l`` via ``p_l = w_u u_l + w_s s_l + (1 - w_u - w_s) h_l``,
    caps each layer at ``layer_lens[l]``, iteratively redistributes excess budget
    to under-allocated layers, and applies largest-remainder rounding so that
    ``sum(budgets) == min(total_budget, sum(layer_lens))``.
    """
    if strategy not in VALID_BUDGET_STRATEGIES:
        raise ValueError(f"Unsupported budget strategy {strategy!r}; expected {VALID_BUDGET_STRATEGIES}")

    num_layers = len(layer_lens)
    if num_layers == 0:
        return []
    if len(layer_entropies) != num_layers:
        raise ValueError(
            f"layer_entropies length ({len(layer_entropies)}) != layer_lens length ({num_layers})"
        )

    lens = np.maximum(0, np.asarray(layer_lens, dtype=np.int64))
    target_total = max(0, int(total_budget))
    if target_total == 0:
        return [0] * num_layers
    cap_sum = int(np.sum(lens))
    if target_total >= cap_sum:
        return [int(x) for x in lens.tolist()]

    uniform_p = np.full((num_layers,), 1.0 / float(num_layers), dtype=np.float64)

    if num_layers == len(STATIC_RATIOS_7B):
        static_raw = np.asarray(STATIC_RATIOS_7B, dtype=np.float64)
    elif num_layers == len(STATIC_RATIOS_3B):
        static_raw = np.asarray(STATIC_RATIOS_3B, dtype=np.float64)
    else:
        x_old = np.linspace(0.0, 1.0, len(STATIC_RATIOS_7B), dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num_layers, dtype=np.float64)
        static_raw = np.interp(x_new, x_old, np.asarray(STATIC_RATIOS_7B, dtype=np.float64))
    static_p = static_raw / max(float(np.sum(static_raw)), 1e-12)

    ent = np.asarray(layer_entropies, dtype=np.float64)
    ent = np.where(np.isfinite(ent), ent, 0.0)
    ent = ent - float(np.min(ent))
    ent_sum = float(np.sum(ent))
    entropy_p = uniform_p.copy() if ent_sum <= 1e-9 else (ent / ent_sum)

    if strategy == "uniform":
        props = uniform_p
    elif strategy == "static":
        props = static_p
    else:
        weight_entropy = max(0.0, 1.0 - float(weight_uniform) - float(weight_static))
        props = (
            float(weight_uniform) * uniform_p
            + float(weight_static) * static_p
            + weight_entropy * entropy_p
        )
    props = props / max(float(np.sum(props)), 1e-12)

    lens_f = lens.astype(np.float64)
    num_to_keep = props * float(target_total)
    for _ in range(num_layers):
        over = num_to_keep > lens_f
        if not np.any(over):
            break
        excess = float(np.sum(num_to_keep[over] - lens_f[over]))
        num_to_keep = np.minimum(num_to_keep, lens_f)
        if excess <= 1e-9:
            break
        under = (~over) & (num_to_keep < lens_f)
        if not np.any(under):
            break
        p_under = props[under]
        p_sum = float(np.sum(p_under))
        p_under = (np.ones_like(p_under) / float(p_under.size)) if p_sum <= 1e-12 else (p_under / p_sum)
        num_to_keep[under] = np.minimum(lens_f[under], num_to_keep[under] + p_under * excess)

    floored = np.minimum(np.floor(num_to_keep).astype(np.int64), lens)
    remainder = int(target_total - int(np.sum(floored)))
    if remainder > 0:
        frac = num_to_keep - floored.astype(np.float64)
        frac[floored >= lens] = -1.0
        for idx in np.argsort(-frac, kind="stable"):
            if remainder <= 0:
                break
            if floored[idx] < lens[idx]:
                floored[idx] += 1
                remainder -= 1
    return [int(x) for x in floored.tolist()]


def _cache_get_layer_kv(cache: Any, layer_idx: int) -> tuple[Any, Any]:
    """Reads ``(key, value)`` tensors for ``layer_idx`` across Transformers 4.x/5.x caches."""
    if cache is None:
        return None, None
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and layer_idx < len(layers):
        layer = layers[layer_idx]
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        if k is None and isinstance(layer, (list, tuple)) and len(layer) >= 2:
            k, v = layer[0], layer[1]
        return k, v
    key_cache = getattr(cache, "key_cache", None)
    val_cache = getattr(cache, "value_cache", None)
    if isinstance(key_cache, (list, tuple)) and isinstance(val_cache, (list, tuple)):
        if layer_idx < len(key_cache) and layer_idx < len(val_cache):
            return key_cache[layer_idx], val_cache[layer_idx]
    try:
        entry = cache[layer_idx]
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            return entry[0], entry[1]
    except Exception:
        pass
    return None, None


def _cache_get_seq_len(cache: Any, layer_idx: int = 0) -> int:
    """Returns cached sequence length for ``layer_idx`` across Transformers 4.x/5.x."""
    k, _ = _cache_get_layer_kv(cache, layer_idx)
    if k is not None and getattr(k, "ndim", 0) >= 3:
        return int(k.shape[2])
    if cache is not None and hasattr(cache, "get_seq_length"):
        try:
            return int(cache.get_seq_length(layer_idx))
        except TypeError:
            return int(cache.get_seq_length())
    return 0


def _cache_create(config: Any = None) -> Any:
    """Instantiates an empty ``DynamicCache`` compatible with Transformers 4.x and 5.x."""
    from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]

    if config is not None:
        try:
            return DynamicCache(config=config)
        except TypeError:
            pass
    return DynamicCache()


def _cache_clone(cache: Any, num_layers: int, config: Any = None) -> Any:
    """Deep-clones a ``DynamicCache`` for temporary proxy prefill scoring."""
    cloned = _cache_create(config=config)
    for layer_idx in range(num_layers):
        k, v = _cache_get_layer_kv(cache, layer_idx)
        if k is not None and v is not None and int(k.shape[2]) > 0:
            cloned.update(k.clone(), v.clone(), layer_idx=layer_idx)
    return cloned


def _cache_rebuild(
    new_keys: Sequence[Any],
    new_values: Sequence[Any],
    config: Any = None,
) -> Any:
    """Rebuilds a fresh ``DynamicCache`` from compressed per-layer ``(K, V)`` tensors."""
    rebuilt = _cache_create(config=config)
    for layer_idx, (k, v) in enumerate(zip(new_keys, new_values)):
        if k is not None and v is not None and int(k.shape[2]) > 0:
            rebuilt.update(k, v, layer_idx=layer_idx)
    return rebuilt


def _rotate_half(x: Any) -> Any:
    """Rotates half the hidden dims of the input for RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_mrope_q(q: Any, cos: Any, sin: Any, mrope_section: Sequence[int]) -> Any:
    """Applies 3D multimodal RoPE to query tensor ``q`` of shape ``(B, H, Q, D)``.

    Supports both Transformers 4.x (``cos``/``sin`` of shape ``(3, B, Q, D)``) and
    Transformers 5.x (already mRoPE-interleaved ``(B, Q, D)``).
    """
    if cos.ndim == 4 and cos.shape[0] == 3:
        sections = list(mrope_section) * 2
        cos_m = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sections, dim=-1))], dim=-1).unsqueeze(1)
        sin_m = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sections, dim=-1))], dim=-1).unsqueeze(1)
    else:
        cos_m = cos.unsqueeze(1) if cos.ndim == 3 else cos
        sin_m = sin.unsqueeze(1) if sin.ndim == 3 else sin
    return (q * cos_m) + (_rotate_half(q) * sin_m)


def _repeat_kv(hidden_states: Any, n_rep: int) -> Any:
    """Expands GQA key/value heads from ``(B, H_kv, S, D)`` to ``(B, H_kv * n_rep, S, D)``."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return expanded.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _resolve_mrope_section(config: Any) -> list[int]:
    """Resolves ``mrope_section`` across Transformers 4.x (``rope_scaling``) and 5.x."""
    for attr in ("rope_scaling", "rope_parameters"):
        mapping = getattr(config, attr, None)
        if isinstance(mapping, dict):
            if "mrope_section" in mapping:
                return [int(x) for x in mapping["mrope_section"]]
            default_sub = mapping.get("default")
            if isinstance(default_sub, dict) and "mrope_section" in default_sub:
                return [int(x) for x in default_sub["mrope_section"]]
    direct = getattr(config, "mrope_section", None)
    if direct is not None:
        return [int(x) for x in direct]
    return [16, 24, 24]


class VideoMemCompEngine:
    """Native Transformers 4/5 implementation of Video-MemComp (ACM MM 2026)."""

    def __init__(
        self,
        *,
        drop_threshold: float = 0.5,
        in_frame_threshold: float = 0.75,
        kv_budget_per_layer: int = 6000,
        budget_strategy: str = "tri_hybrid",
        use_logit_bias: bool = True,
        max_bipartite_iters: int = 10,
        soft_sim_threshold: float = 0.5,
        soft_temp: float = 150.0,
    ) -> None:
        if budget_strategy not in VALID_BUDGET_STRATEGIES:
            raise ValueError(f"Unsupported budget_strategy {budget_strategy!r}")
        self.drop_threshold = float(drop_threshold)
        self.in_frame_threshold = float(in_frame_threshold)
        self.kv_budget_per_layer = int(kv_budget_per_layer)
        self.budget_strategy = str(budget_strategy)
        self.use_logit_bias = bool(use_logit_bias)
        self.max_bipartite_iters = int(max_bipartite_iters)
        self.soft_sim_threshold = float(soft_sim_threshold)
        self.soft_temp = float(soft_temp)

    @staticmethod
    def _bipartite_merge_single(frame_hs: Any, threshold: float) -> tuple[Any, Any]:
        """Performs one even-odd bipartite cosine merge pass on ``(N, D)`` tokens."""
        if frame_hs.shape[0] < 2:
            return frame_hs, torch.empty((0,), dtype=torch.long, device=frame_hs.device)

        hs_det = frame_hs.detach()
        norms = torch.clamp(hs_det.norm(dim=-1, keepdim=True), min=1e-8)
        metric_norm = (hs_det / norms).unsqueeze(0)
        a, b = metric_norm[:, ::2, :], metric_norm[:, 1::2, :]
        if a.shape[1] == 0 or b.shape[1] == 0:
            return frame_hs, torch.empty((0,), dtype=torch.long, device=frame_hs.device)

        scores = a @ b.transpose(-1, -2)
        node_max, node_idx = scores.max(dim=-1)
        edge_idx = (node_max > threshold).squeeze(0)
        if not bool(edge_idx.any()):
            return frame_hs, torch.empty((0,), dtype=torch.long, device=frame_hs.device)

        a_rel = torch.arange(a.shape[1], device=frame_hs.device)
        dropped_rel = a_rel[edge_idx] * 2

        updated = frame_hs.clone()
        a_orig, b_orig = frame_hs[::2, :], frame_hs[1::2, :]
        merged_sum = torch.zeros_like(b_orig, dtype=frame_hs.dtype)
        counts = torch.zeros(b_orig.shape[0], dtype=torch.int64, device=frame_hs.device)

        b_dest_map = node_idx.squeeze(0)[edge_idx]
        merged_sum.index_add_(0, b_dest_map, a_orig[edge_idx])
        counts.index_add_(0, b_dest_map, torch.ones_like(b_dest_map, dtype=torch.int64))

        b_consumed = torch.unique(b_dest_map)
        merged_sum.index_add_(0, b_consumed, b_orig[b_consumed])
        counts.index_add_(0, b_consumed, torch.ones_like(b_consumed, dtype=torch.int64))

        merged_vecs = merged_sum[b_consumed] / counts[b_consumed].unsqueeze(-1).to(frame_hs.dtype)
        updated[b_consumed * 2 + 1] = merged_vecs
        return updated, dropped_rel

    def _bipartite_merge_recursive(self, frame_hs: Any) -> tuple[Any, Any]:
        """Recursively merges similar tokens up to ``max_bipartite_iters`` rounds."""
        if frame_hs.shape[0] < 2:
            return frame_hs, torch.empty((0,), dtype=torch.long, device=frame_hs.device)

        current_hs = frame_hs
        all_dropped: list[Any] = []
        orig_map = torch.arange(frame_hs.shape[0], device=frame_hs.device)

        for _ in range(self.max_bipartite_iters):
            if current_hs.shape[0] < 2:
                break
            updated_hs, dropped_cur = self._bipartite_merge_single(current_hs, self.in_frame_threshold)
            if dropped_cur.numel() == 0:
                break
            all_dropped.append(orig_map[dropped_cur])
            keep_mask = torch.ones(current_hs.shape[0], dtype=torch.bool, device=frame_hs.device)
            keep_mask[dropped_cur] = False
            orig_map = orig_map[keep_mask]
            current_hs = updated_hs[keep_mask]

        final_dropped = (
            torch.cat(all_dropped, dim=0)
            if all_dropped
            else torch.empty((0,), dtype=torch.long, device=frame_hs.device)
        )
        final_hs = frame_hs.clone()
        final_hs[orig_map] = current_hs
        return final_hs, final_dropped

    def _build_streaming_attention_mask(
        self,
        *,
        q_len: int,
        past_len: int,
        combined_fusion_counts: Any,
        device: Any,
        dtype: Any,
    ) -> Any:
        """Builds 4D additive causal + Pre-RoPE conservation logit-bias mask ``(1, 1, Q, KV)``."""
        if q_len == 0:
            return None
        total_kv_len = past_len + q_len
        attn_bias = torch.zeros((1, 1, q_len, total_kv_len), device=device, dtype=dtype)
        if q_len > 1:
            causal_bool = torch.triu(torch.ones((q_len, q_len), dtype=torch.bool, device=device), diagonal=1)
            attn_bias[..., :, past_len:].masked_fill_(causal_bool, torch.finfo(dtype).min)

        if self.use_logit_bias and combined_fusion_counts is not None and combined_fusion_counts.numel() > 0:
            corr_len = min(total_kv_len, int(combined_fusion_counts.shape[-1]))
            if corr_len > 0:
                fc = torch.clamp(combined_fusion_counts[..., :corr_len].to(device=device, dtype=dtype), min=1.0)
                attn_bias[..., :corr_len] += torch.log(fc).view(1, 1, 1, corr_len)
        return attn_bias

    def _build_stage1_chunks(
        self,
        *,
        inputs_embeds: Any,
        position_ids: Any,
        input_ids: Any,
        vision_start_id: int | None,
        vision_end_id: int | None,
        video_token_id: int | None,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Runs Stage 1 Pre-RoPE inter-frame drop + intra-frame bipartite soft-merge."""
        seq_len = int(inputs_embeds.shape[1])
        ids_1d = input_ids[0]
        device = inputs_embeds.device

        vis_mask = torch.zeros((seq_len,), dtype=torch.bool, device=device)
        if vision_start_id is not None and vision_end_id is not None:
            starts = (ids_1d == int(vision_start_id)).nonzero(as_tuple=True)[0]
            ends = (ids_1d == int(vision_end_id)).nonzero(as_tuple=True)[0]
            for s_idx, e_idx in zip(starts.tolist(), ends.tolist()):
                if e_idx > s_idx + 1:
                    vis_mask[s_idx + 1 : e_idx] = True
        if not bool(vis_mask.any()) and video_token_id is not None:
            vis_mask = ids_1d == int(video_token_id)

        time_ids = position_ids[0, 0, :] if position_ids.ndim == 3 else position_ids[0, :]
        # Preserve contiguous segments in original sequence order; coalesce adjacent text tokens.
        segments: list[tuple[bool, Any]] = []
        pos = 0
        while pos < seq_len:
            is_vis = bool(vis_mask[pos].item())
            if not is_vis:
                end = pos + 1
                while end < seq_len and not bool(vis_mask[end].item()):
                    end += 1
                segments.append((False, torch.arange(pos, end, device=device, dtype=torch.long)))
                pos = end
            else:
                t_val = time_ids[pos]
                end = pos + 1
                while end < seq_len and bool(vis_mask[end].item()) and time_ids[end] == t_val:
                    end += 1
                segments.append((True, torch.arange(pos, end, device=device, dtype=torch.long)))
                pos = end

        chunks: list[dict[str, Any]] = []
        last_frame_hs = None
        stats = {
            "total_vis_tokens_seen": 0,
            "inter_dropped_tokens": 0,
            "intra_dropped_tokens": 0,
            "stage1_kept_vis_tokens": 0,
            "final_text_tokens": 0,
        }

        for is_video_seg, seg_indices in segments:
            if not is_video_seg:
                seg_embeds = inputs_embeds[:, seg_indices, :]
                seg_pos = position_ids[:, :, seg_indices] if position_ids.ndim == 3 else position_ids[:, seg_indices]
                seg_fc = torch.ones((seg_embeds.shape[1],), device=device, dtype=torch.float32)
                stats["final_text_tokens"] += int(seg_embeds.shape[1])
                chunks.append({"embeds": seg_embeds, "pos_ids": seg_pos, "fusion_counts": seg_fc, "is_video": False})
                continue

            stats["total_vis_tokens_seen"] += int(seg_indices.numel())
            frame_embeds = inputs_embeds[:, seg_indices, :]
            inter_keep = torch.ones((frame_embeds.shape[1],), dtype=torch.bool, device=device)
            if last_frame_hs is not None and last_frame_hs.shape[1:] == frame_embeds.shape[1:]:
                sim = F.cosine_similarity(last_frame_hs.squeeze(0).detach(), frame_embeds.squeeze(0).detach(), dim=-1)
                inter_keep = sim <= self.drop_threshold
            stats["inter_dropped_tokens"] += int((~inter_keep).sum().item())
            last_frame_hs = frame_embeds.clone()

            surv_embeds = frame_embeds[:, inter_keep, :]
            surv_indices = seg_indices[inter_keep]
            if surv_embeds.shape[1] == 0:
                continue

            intra_keep = torch.ones((surv_embeds.shape[1],), dtype=torch.bool, device=device)
            if surv_embeds.shape[1] > 1:
                merged_hs, dropped_rel = self._bipartite_merge_recursive(surv_embeds.squeeze(0))
                if dropped_rel.numel() > 0:
                    intra_keep[dropped_rel] = False
                    stats["intra_dropped_tokens"] += int(dropped_rel.numel())
                surv_after_merge = merged_hs[intra_keep]
            else:
                surv_after_merge = surv_embeds.squeeze(0)

            kept_indices = surv_indices[intra_keep]
            if kept_indices.numel() == 0:
                continue

            tokens_before_intra = surv_embeds.squeeze(0)
            surv_norm = F.normalize(surv_after_merge, p=2, dim=-1)
            orig_norm = F.normalize(tokens_before_intra, p=2, dim=-1)
            cos_sim = torch.matmul(surv_norm, orig_norm.t())
            gsim = torch.where(cos_sim >= self.soft_sim_threshold, cos_sim, torch.zeros_like(cos_sim))
            m_mat = F.softmax(gsim * self.soft_temp, dim=0)
            s_factors = torch.clamp(torch.sum(m_mat, dim=1), min=1.0).float()
            w_mat = m_mat / (torch.sum(m_mat, dim=1, keepdim=True) + 1e-8)
            transformed = torch.matmul(w_mat, tokens_before_intra).unsqueeze(0)

            seg_pos = position_ids[:, :, kept_indices] if position_ids.ndim == 3 else position_ids[:, kept_indices]
            stats["stage1_kept_vis_tokens"] += int(transformed.shape[1])
            chunks.append(
                {
                    "embeds": transformed,
                    "pos_ids": seg_pos,
                    "fusion_counts": s_factors,
                    "is_video": True,
                }
            )

        return chunks, stats

    @staticmethod
    def _call_decoder_layer(
        layer: Any,
        hidden_states: Any,
        *,
        attention_mask: Any,
        past_key_values: Any,
        position_embeddings: Any,
        cache_position: Any,
        use_cache: bool = True,
    ) -> Any:
        """Calls a Qwen2.5-VL decoder layer across Transformers 4.x/5.x signatures."""
        try:
            params = inspect.signature(layer.forward).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            has_var_kw = True

        cand: dict[str, Any] = {
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "past_key_value": past_key_values,
            "position_embeddings": position_embeddings,
            "cache_position": cache_position,
            "use_cache": use_cache,
        }
        kwargs = cand if has_var_kw else {k: v for k, v in cand.items() if k in params}
        out = layer(hidden_states, **kwargs)
        h = out[0] if isinstance(out, (tuple, list)) else out
        if getattr(h, "ndim", 3) == 2:
            h = h.unsqueeze(0)
        return h

    def _proxy_prefill_and_get_queries(
        self,
        *,
        language_model: Any,
        embed_tokens: Any,
        pkv_clone: Any,
        logic_pos: int,
        fusion_counts_history: Sequence[Any],
    ) -> list[Any]:
        """Prefills proxy assistant-turn tokens over cloned KV to score historical keys."""
        device = embed_tokens.weight.device
        layers = language_model.layers
        cfg = language_model.config
        mrope_section = _resolve_mrope_section(cfg)

        proxy_ids = torch.tensor([list(PROXY_TOKEN_IDS)], device=device, dtype=torch.long)
        proxy_embeds = embed_tokens(proxy_ids)
        q_len = int(proxy_ids.shape[1])
        proxy_pos = torch.arange(logic_pos, logic_pos + q_len, device=device, dtype=torch.long).view(1, -1)
        proxy_pos_ids = proxy_pos.unsqueeze(0).expand(3, -1, -1)
        proxy_pos_embeds = language_model.rotary_emb(proxy_embeds, proxy_pos_ids)
        cos_p, sin_p = proxy_pos_embeds

        proxy_queries: list[Any] = []
        hidden_states = proxy_embeds
        for layer_idx, layer in enumerate(layers):
            normed = layer.input_layernorm(hidden_states)
            q_proj = layer.self_attn.q_proj(normed)
            bsz = int(q_proj.shape[0])
            num_heads = int(getattr(layer.self_attn, "num_heads", getattr(cfg, "num_attention_heads", 28)))
            head_dim = int(getattr(layer.self_attn, "head_dim", cfg.hidden_size // num_heads))
            q_vec = q_proj.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
            q_rot = _apply_mrope_q(q_vec, cos_p, sin_p, mrope_section)
            proxy_queries.append(q_rot)

            past_len = _cache_get_seq_len(pkv_clone, layer_idx)
            fc_hist = fusion_counts_history[layer_idx] if layer_idx < len(fusion_counts_history) else None
            attn_bias = self._build_streaming_attention_mask(
                q_len=q_len,
                past_len=past_len,
                combined_fusion_counts=fc_hist,
                device=device,
                dtype=hidden_states.dtype,
            )
            cache_pos = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)
            hidden_states = self._call_decoder_layer(
                layer,
                hidden_states,
                attention_mask=attn_bias,
                past_key_values=pkv_clone,
                position_embeddings=proxy_pos_embeds,
                cache_position=cache_pos,
                use_cache=True,
            )

        return proxy_queries

    def _compress_kv_cache(
        self,
        *,
        language_model: Any,
        embed_tokens: Any,
        pkv: Any,
        fusion_counts: list[Any],
        logic_pos: int,
        probe_fn: Any = None,
    ) -> tuple[Any, list[Any], float]:
        """Executes Stage 2 Taylor-guided sensitivity-aware O(1) KV cache compression."""
        layers = language_model.layers
        num_layers = len(layers)
        cfg = language_model.config
        layer_lens = [_cache_get_seq_len(pkv, i) for i in range(num_layers)]
        total_budget = int(self.kv_budget_per_layer) * num_layers
        current_total = sum(layer_lens)
        if current_total <= total_budget or current_total == 0:
            return pkv, fusion_counts, 0.0

        pkv_clone = _cache_clone(pkv, num_layers, config=cfg)
        if probe_fn is not None:
            probe_fn("after_proxy_clone", primary_cache=pkv, extra_caches=(pkv_clone,))
        proxy_queries = self._proxy_prefill_and_get_queries(
            language_model=language_model,
            embed_tokens=embed_tokens,
            pkv_clone=pkv_clone,
            logic_pos=logic_pos,
            fusion_counts_history=fusion_counts,
        )
        if probe_fn is not None:
            probe_fn("after_proxy_prefill", primary_cache=pkv, extra_caches=(pkv_clone,))

        num_heads = int(getattr(layers[0].self_attn, "num_heads", getattr(cfg, "num_attention_heads", 28)))
        num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
        num_kv_groups = int(getattr(layers[0].self_attn, "num_key_value_groups", max(1, num_heads // num_kv_heads)))

        layer_scores: list[Any] = []
        layer_entropies: list[float] = []
        for layer_idx in range(num_layers):
            k_layer, v_layer = _cache_get_layer_kv(pkv, layer_idx)
            if k_layer is None or v_layer is None or int(k_layer.shape[2]) == 0:
                layer_scores.append(torch.empty((0,), device=embed_tokens.weight.device, dtype=torch.float32))
                layer_entropies.append(0.0)
                continue

            q_proxy = proxy_queries[layer_idx]
            k_rep = _repeat_kv(k_layer, num_kv_groups)
            attn_scores = torch.matmul(q_proxy.float(), k_rep.float().transpose(-2, -1))
            scores = attn_scores.mean(dim=2).mean(dim=1).squeeze(0)

            fc_layer = fusion_counts[layer_idx]
            if self.use_logit_bias and fc_layer is not None and fc_layer.numel() == scores.numel():
                fc_clamped = torch.clamp(fc_layer.reshape(-1).to(device=scores.device, dtype=torch.float32), min=1.0)
                scores = scores + torch.sqrt(torch.log(fc_clamped) + 1.0)

            v_norm = v_layer.float().norm(p=2, dim=-1).mean(dim=1).squeeze(0)
            log_v_norm = torch.log(v_norm + 1e-9)
            probs = F.softmax(scores, dim=0)
            entropy = -torch.sum(probs * torch.log(probs + 1e-9))
            layer_ent = float((torch.log1p(entropy) * log_v_norm.mean()).item())
            layer_scores.append(scores)
            layer_entropies.append(layer_ent)

        budgets = allocate_tri_hybrid_budgets_np(
            layer_lens,
            layer_entropies,
            total_budget,
            strategy=self.budget_strategy,
        )

        new_keys: list[Any] = [None] * num_layers
        new_values: list[Any] = [None] * num_layers
        new_fcs: list[Any] = [None] * num_layers
        device = embed_tokens.weight.device

        for layer_idx in range(num_layers):
            k_layer, v_layer = _cache_get_layer_kv(pkv, layer_idx)
            fc_layer = fusion_counts[layer_idx]
            cur_len = layer_lens[layer_idx]
            budget = budgets[layer_idx]

            if k_layer is None or cur_len == 0 or budget <= 0:
                if k_layer is not None:
                    new_keys[layer_idx] = k_layer[..., :0, :]
                    new_values[layer_idx] = v_layer[..., :0, :]
                new_fcs[layer_idx] = torch.empty((0,), device=device, dtype=torch.float32)
                continue

            if cur_len <= budget:
                new_keys[layer_idx] = k_layer
                new_values[layer_idx] = v_layer
                new_fcs[layer_idx] = fc_layer
                continue

            _, top_idx = torch.topk(layer_scores[layer_idx], k=budget)
            sorted_idx = torch.sort(top_idx).values
            new_keys[layer_idx] = k_layer.index_select(2, sorted_idx)
            new_values[layer_idx] = v_layer.index_select(2, sorted_idx)
            new_fcs[layer_idx] = fc_layer.index_select(0, sorted_idx)

        rebuilt_cache = _cache_rebuild(new_keys, new_values, config=cfg)
        if probe_fn is not None:
            probe_fn("at_cache_rebuild_handoff", primary_cache=rebuilt_cache, extra_caches=(pkv, pkv_clone))
        after_total = sum(_cache_get_seq_len(rebuilt_cache, i) for i in range(num_layers))
        mean_evicted = float(current_total - after_total) / float(num_layers)
        return rebuilt_cache, new_fcs, mean_evicted

    def forward(
        self,
        *,
        submods: dict[str, Any],
        inputs_embeds: Any,
        position_ids: Any,
        input_ids: Any,
        config: Any,
        tokenizer: Any,
        collect_profile: bool = False,
    ) -> dict[str, Any]:
        """Runs Stage 1 Pre-RoPE merge + Stage 2 Taylor O(1) streaming KV prefill."""
        has_cuda = bool(collect_profile and torch is not None and torch.cuda.is_available())
        language_model = submods["language_model"]
        embed_tokens = submods["embed_tokens"]
        lm_head = submods["lm_head"]
        layers = language_model.layers
        num_layers = len(layers)
        device = inputs_embeds.device

        v_start = getattr(config, "vision_start_token_id", None)
        if v_start is None and tokenizer is not None:
            tid = tokenizer.convert_tokens_to_ids("<|vision_start|>")
            v_start = tid if isinstance(tid, int) and tid >= 0 else None
        v_end = getattr(config, "vision_end_token_id", None)
        if v_end is None and tokenizer is not None:
            tid = tokenizer.convert_tokens_to_ids("<|vision_end|>")
            v_end = tid if isinstance(tid, int) and tid >= 0 else None
        v_pad = getattr(config, "video_token_id", None)
        if v_pad is None and tokenizer is not None:
            tid = tokenizer.convert_tokens_to_ids("<|video_pad|>")
            v_pad = tid if isinstance(tid, int) and tid >= 0 else None

        if collect_profile:
            if has_cuda:
                torch.cuda.synchronize()
            t_s1_0 = time.perf_counter()
        chunks, stage1_stats = self._build_stage1_chunks(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            input_ids=input_ids,
            vision_start_id=v_start,
            vision_end_id=v_end,
            video_token_id=v_pad,
        )
        if collect_profile:
            if has_cuda:
                torch.cuda.synchronize()
            stage1_ms = (time.perf_counter() - t_s1_0) * 1000.0
        else:
            stage1_ms = 0.0

        lm_cfg = getattr(language_model, "config", config)
        pkv = _cache_create(config=lm_cfg)
        fusion_counts: list[Any] = [torch.empty((0,), device=device, dtype=torch.float32) for _ in range(num_layers)]
        logic_pos = 0
        kv_compress_calls = 0
        kv_evicted_total = 0.0
        kv_compress_ms = 0.0
        prefill_ms = 0.0
        obs_peak_bytes = 0
        obs_peak_stage = "final"
        obs_peak_live_storage_bytes = 0
        obs_peak_live_storage_stage = "final"
        obs_peak_max_len = 0
        obs_peak_max_len_stage = "final"
        obs_kv_events: list[dict[str, Any]] = []
        current_chunk_idx = -1
        last_hidden = None

        def _probe_kv(
            stage_name: str,
            *,
            primary_cache: Any = None,
            extra_caches: Sequence[Any] = (),
        ) -> None:
            nonlocal obs_peak_bytes, obs_peak_stage
            nonlocal obs_peak_live_storage_bytes, obs_peak_live_storage_stage
            nonlocal obs_peak_max_len, obs_peak_max_len_stage
            target = pkv if primary_cache is None else primary_cache
            primary_bytes, _, ml = _measure_kv_cache_stats(target)
            live_storage_bytes = _measure_live_kv_storage_bytes(target, *extra_caches)
            if primary_bytes > obs_peak_bytes:
                obs_peak_bytes = primary_bytes
                obs_peak_stage = stage_name
            if live_storage_bytes > obs_peak_live_storage_bytes:
                obs_peak_live_storage_bytes = live_storage_bytes
                obs_peak_live_storage_stage = stage_name
            if ml > obs_peak_max_len:
                obs_peak_max_len = ml
                obs_peak_max_len_stage = stage_name
            obs_kv_events.append(
                {
                    "chunk_idx": int(current_chunk_idx),
                    "stage": str(stage_name),
                    "primary_kv_mib": float(primary_bytes / (1024.0 * 1024.0)),
                    "live_kv_storage_mib": float(live_storage_bytes / (1024.0 * 1024.0)),
                    "max_layer_kv_len": int(ml),
                }
            )

        for chunk_idx, chunk in enumerate(chunks):
            current_chunk_idx = chunk_idx
            if chunk["is_video"] and int(chunk["embeds"].shape[1]) > 1:
                if collect_profile:
                    _probe_kv("before_compress")
                total_kv = sum(_cache_get_seq_len(pkv, i) for i in range(num_layers))
                if total_kv > int(self.kv_budget_per_layer) * num_layers:
                    if collect_profile:
                        if has_cuda:
                            torch.cuda.synchronize()
                        t_kvc0 = time.perf_counter()
                    pkv, fusion_counts, mean_evicted = self._compress_kv_cache(
                        language_model=language_model,
                        embed_tokens=embed_tokens,
                        pkv=pkv,
                        fusion_counts=fusion_counts,
                        logic_pos=logic_pos,
                        probe_fn=_probe_kv if collect_profile else None,
                    )
                    if collect_profile:
                        if has_cuda:
                            torch.cuda.synchronize()
                        kv_compress_ms += (time.perf_counter() - t_kvc0) * 1000.0
                        _probe_kv("after_compress")
                    kv_compress_calls += 1
                    kv_evicted_total += mean_evicted

            if collect_profile:
                if has_cuda:
                    torch.cuda.synchronize()
                t_pre0 = time.perf_counter()
            hidden_chunk = chunk["embeds"]
            pos_ids_chunk = chunk["pos_ids"]
            fc_chunk = chunk["fusion_counts"]
            if pos_ids_chunk.numel() > 0:
                logic_pos = max(logic_pos, int(pos_ids_chunk.max().item()) + 1)

            pos_embeds_chunk = language_model.rotary_emb(hidden_chunk, pos_ids_chunk)
            q_len = int(hidden_chunk.shape[1])
            for layer_idx, layer in enumerate(layers):
                past_len = _cache_get_seq_len(pkv, layer_idx)
                combined_fc = torch.cat([fusion_counts[layer_idx], fc_chunk])
                attn_bias = self._build_streaming_attention_mask(
                    q_len=q_len,
                    past_len=past_len,
                    combined_fusion_counts=combined_fc,
                    device=device,
                    dtype=hidden_chunk.dtype,
                )
                cache_pos = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)
                hidden_chunk = self._call_decoder_layer(
                    layer,
                    hidden_chunk,
                    attention_mask=attn_bias,
                    past_key_values=pkv,
                    position_embeddings=pos_embeds_chunk,
                    cache_position=cache_pos,
                    use_cache=True,
                )

            fusion_counts = [torch.cat([fc, fc_chunk]) for fc in fusion_counts]
            last_hidden = hidden_chunk
            if collect_profile:
                if has_cuda:
                    torch.cuda.synchronize()
                prefill_ms += (time.perf_counter() - t_pre0) * 1000.0
                _probe_kv("after_chunk_append")

        if collect_profile:
            if has_cuda:
                torch.cuda.synchronize()
            t_tail0 = time.perf_counter()
        if last_hidden is None:
            last_hidden = torch.zeros_like(inputs_embeds[:, :1, :])
        norm_fn = getattr(language_model, "norm", None)
        if norm_fn is not None:
            last_hidden = norm_fn(last_hidden)
        logits = lm_head(last_hidden[:, -1:, :])
        if collect_profile:
            if has_cuda:
                torch.cuda.synchronize()
            prefill_ms += (time.perf_counter() - t_tail0) * 1000.0
            _probe_kv("final")

        layer_lens_final = [_cache_get_seq_len(pkv, i) for i in range(num_layers)]
        final_kv_mean = float(sum(layer_lens_final)) / float(max(1, num_layers))
        final_kv_max = int(max(layer_lens_final)) if layer_lens_final else 0
        stats = {
            **stage1_stats,
            "kv_compress_calls": int(kv_compress_calls),
            "kv_evicted_tokens": float(kv_evicted_total),
            "final_kv_tokens_mean": float(final_kv_mean),
            "max_layer_kv_len": int(final_kv_max),
            "stage1_ms": float(stage1_ms),
            "kv_compress_ms": float(kv_compress_ms),
            "prefill_ms": float(prefill_ms),
            "observed_peak_kv_mib": float(obs_peak_bytes / (1024.0 * 1024.0)) if collect_profile else None,
            "observed_peak_kv_stage": obs_peak_stage if collect_profile else None,
            "observed_peak_live_kv_storage_mib": (
                float(obs_peak_live_storage_bytes / (1024.0 * 1024.0)) if collect_profile else None
            ),
            "observed_peak_live_kv_storage_stage": obs_peak_live_storage_stage if collect_profile else None,
            "observed_peak_max_layer_kv_len": int(obs_peak_max_len) if collect_profile else None,
            "observed_peak_max_layer_kv_stage": obs_peak_max_len_stage if collect_profile else None,
            "observed_kv_events": obs_kv_events if collect_profile else None,
        }
        return {
            "logits": logits,
            "past_key_values": pkv,
            "out_seq_len": int(round(final_kv_mean)),
            "videomemcomp_stats": stats,
        }


def _infer_kept_visual_tokens(
    outputs: Any,
    *,
    input_seq_len: int,
    total_vis_tokens: int,
) -> int:
    """Infers effective kept visual tokens per layer from Video-MemComp or control outputs."""
    text_tokens = max(0, int(input_seq_len) - int(total_vis_tokens))
    stats = getattr(outputs, "videomemcomp_stats", None)
    if isinstance(stats, dict):
        final_text = int(stats.get("final_text_tokens", text_tokens))
        final_kv_mean = stats.get("final_kv_tokens_mean")
        if final_kv_mean is not None:
            est = int(round(float(final_kv_mean))) - final_text
            return max(0, min(int(total_vis_tokens), est))
        if "stage1_kept_vis_tokens" in stats:
            return max(0, min(int(total_vis_tokens), int(stats["stage1_kept_vis_tokens"])))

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


def _run_native_videomemcomp_forward(
    *,
    model: Any,
    submods: dict[str, Any],
    inputs: dict[str, Any],
    engine: VideoMemCompEngine,
    use_videomemcomp: bool,
    dtype: Any,
    tokenizer: Any,
    collect_profile: bool = False,
) -> Any:
    """Runs native Qwen2.5-VL vision encode -> Video-MemComp or FullVideoNative LM prefill."""
    has_cuda = bool(collect_profile and torch is not None and torch.cuda.is_available())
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

    if collect_profile:
        if has_cuda:
            torch.cuda.synchronize()
        t_vit0 = time.perf_counter()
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
    if collect_profile:
        if has_cuda:
            torch.cuda.synchronize()
        vit_ms = (time.perf_counter() - t_vit0) * 1000.0
    else:
        vit_ms = 0.0

    position_ids = _compute_video_rope_position_ids(
        submods["get_rope_index"],
        input_ids=input_ids,
        attention_mask=attention_mask,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=inputs.get("second_per_grid_ts"),
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
    )

    if use_videomemcomp and video_grid_thw is not None and inputs_embeds.shape[1] > 1:
        res = engine.forward(
            submods=submods,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            input_ids=input_ids,
            config=cfg,
            tokenizer=tokenizer,
            collect_profile=collect_profile,
        )
        if isinstance(res.get("videomemcomp_stats"), dict):
            res["videomemcomp_stats"]["vit_ms"] = float(vit_ms)
        return type("VideoMemCompEvalOut", (), res)()

    if collect_profile:
        if has_cuda:
            torch.cuda.synchronize()
        t_pre0 = time.perf_counter()
    lm_out = submods["language_model"](
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
    )
    last_hidden = lm_out.last_hidden_state[:, -1:, :]
    logits = submods["lm_head"](last_hidden)
    if collect_profile:
        if has_cuda:
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
    else:
        prefill_ms = 0.0
    return type(
        "VideoMemCompEvalOut",
        (),
        {
            "logits": logits,
            "past_key_values": getattr(lm_out, "past_key_values", None),
            "out_seq_len": int(inputs_embeds.shape[1]),
            "videomemcomp_stats": (
                {"vit_ms": float(vit_ms), "stage1_ms": 0.0, "kv_compress_ms": 0.0, "prefill_ms": float(prefill_ms)}
                if collect_profile
                else None
            ),
        },
    )()


def evaluate_videomemcomp_items(
    *,
    items: Sequence[dict[str, Any]],
    model: Any,
    processor: Any,
    method: str,
    budget_ratio: float,
    drop_threshold: float = 0.5,
    in_frame_threshold: float = 0.75,
    kv_budget_per_layer: int = 6000,
    budget_strategy: str = "tri_hybrid",
    use_logit_bias: bool = True,
    engine: VideoMemCompEngine | None = None,
    warmup_items: int = 0,
    collect_profile: bool = False,
    deterministic: bool = False,
    load_pil_frames: bool = True,
    dtype: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scores Video-MME items using ``VideoMemComp`` or ``FullVideoNative``."""
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {VALID_METHODS}")
    if budget_strategy not in VALID_BUDGET_STRATEGIES:
        raise ValueError(f"Unsupported budget_strategy {budget_strategy!r}; expected {VALID_BUDGET_STRATEGIES}")
    use_vmc = method == "VideoMemComp"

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
                outputs = _run_native_videomemcomp_forward(
                    model=model,
                    submods=submods,
                    inputs=inputs,
                    engine=engine,
                    use_videomemcomp=use_vmc,
                    dtype=dtype,
                    tokenizer=tokenizer,
                    collect_profile=bool(collect_profile),
                )
            else:
                outputs = model(
                    **inputs,
                    use_cache=True,
                    return_dict=True,
                    use_videomemcomp=use_vmc,
                    drop_threshold=float(drop_threshold),
                    in_frame_threshold=float(in_frame_threshold),
                    kv_budget_per_layer=int(kv_budget_per_layer),
                    budget_strategy=str(budget_strategy),
                    use_logit_bias=bool(use_logit_bias),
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
            vmc_stats = getattr(outputs, "videomemcomp_stats", None) or {}
            stage1_kept = int(vmc_stats.get("stage1_kept_vis_tokens", kept_vis_tokens))
            inter_dropped = int(vmc_stats.get("inter_dropped_tokens", 0))
            intra_dropped = int(vmc_stats.get("intra_dropped_tokens", 0))
            kv_compress_calls = int(vmc_stats.get("kv_compress_calls", 0))
            kv_evicted_tokens = float(vmc_stats.get("kv_evicted_tokens", 0.0))
            max_layer_kv_len = int(vmc_stats.get("max_layer_kv_len", final_max_layer_kv_len or round(float(vmc_stats.get("final_kv_tokens_mean", 0.0)))))
            vit_ms = float(vmc_stats.get("vit_ms", 0.0))
            stage1_ms = float(vmc_stats.get("stage1_ms", 0.0))
            kv_compress_ms = float(vmc_stats.get("kv_compress_ms", 0.0))
            prefill_ms = float(vmc_stats.get("prefill_ms", 0.0))
            obs_peak_kv_mib = (
                float(vmc_stats["observed_peak_kv_mib"])
                if (collect_profile and vmc_stats.get("observed_peak_kv_mib") is not None)
                else (float(kv_mib) if collect_profile else None)
            )
            obs_peak_max_len = (
                int(vmc_stats["observed_peak_max_layer_kv_len"])
                if (collect_profile and vmc_stats.get("observed_peak_max_layer_kv_len") is not None)
                else (int(final_max_layer_kv_len or max_layer_kv_len) if collect_profile else None)
            )
            obs_peak_stage = (
                str(vmc_stats["observed_peak_kv_stage"])
                if (collect_profile and vmc_stats.get("observed_peak_kv_stage") is not None)
                else ("final" if collect_profile else None)
            )
            obs_peak_live_storage_mib = (
                float(vmc_stats["observed_peak_live_kv_storage_mib"])
                if (collect_profile and vmc_stats.get("observed_peak_live_kv_storage_mib") is not None)
                else (float(kv_mib) if collect_profile else None)
            )
            obs_peak_live_storage_stage = (
                str(vmc_stats["observed_peak_live_kv_storage_stage"])
                if (collect_profile and vmc_stats.get("observed_peak_live_kv_storage_stage") is not None)
                else ("final" if collect_profile else None)
            )
            obs_peak_max_len_stage = (
                str(vmc_stats["observed_peak_max_layer_kv_stage"])
                if (collect_profile and vmc_stats.get("observed_peak_max_layer_kv_stage") is not None)
                else ("final" if collect_profile else None)
            )
            obs_kv_events = (
                list(vmc_stats["observed_kv_events"])
                if (collect_profile and isinstance(vmc_stats.get("observed_kv_events"), list))
                else None
            )

            if use_vmc and total_vis_tokens > 0 and kept_vis_tokens >= total_vis_tokens and not warned_no_compression:
                print(
                    f"[eval_videomemcomp][warn] VideoMemComp kept {kept_vis_tokens}/{total_vis_tokens} visual tokens "
                    f"on {vid}-{qid}; verify drop_threshold/kv_budget_per_layer."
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
                    "stage1_kept_vis_tokens": int(stage1_kept),
                    "kept_vis_tokens": int(kept_vis_tokens),
                    "actual_retention_ratio": float(retention_ratio),
                    "inter_dropped_tokens": int(inter_dropped),
                    "intra_dropped_tokens": int(intra_dropped),
                    "kv_compress_calls": int(kv_compress_calls),
                    "kv_evicted_tokens": float(kv_evicted_tokens),
                    "max_layer_kv_len": int(max_layer_kv_len),
                    "final_max_layer_kv_len": int(final_max_layer_kv_len or max_layer_kv_len),
                    "observed_peak_kv_mib": obs_peak_kv_mib,
                    "observed_peak_kv_stage": obs_peak_stage,
                    "observed_peak_live_kv_storage_mib": obs_peak_live_storage_mib,
                    "observed_peak_live_kv_storage_stage": obs_peak_live_storage_stage,
                    "observed_peak_max_layer_kv_len": obs_peak_max_len,
                    "observed_peak_max_layer_kv_stage": obs_peak_max_len_stage,
                    "observed_kv_events": obs_kv_events,
                    "vit_ms": float(vit_ms),
                    "stage1_ms": float(stage1_ms),
                    "kv_compress_ms": float(kv_compress_ms),
                    "prefill_ms": float(prefill_ms),
                    "prep_ms": float(prep_ms),
                    "wall_ms": float(wall_ms),
                    "forward_ms": float(forward_ms),
                    "peak_gpu_mib": float(peak_gpu_mib),
                    "kv_mib": float(kv_mib),
                    "kv_layers": int(kv_layers),
                    "is_cold": bool(is_cold),
                    "drop_threshold": float(drop_threshold),
                    "in_frame_threshold": float(in_frame_threshold),
                    "kv_budget_per_layer": int(kv_budget_per_layer),
                    "budget_strategy": str(budget_strategy),
                    "use_logit_bias": bool(use_logit_bias),
                }
            )
            if idx % 16 == 0 or idx == total_items:
                print(
                    f"[eval_videomemcomp] {method} [{idx}/{total_items}] kept={kept_vis_tokens}/{total_vis_tokens} "
                    f"acc={sum(r['correct'] for r in records)}/{idx}",
                    flush=True,
                )

    n = len(records)
    correct_count = sum(r["correct"] for r in records)
    summary = {
        "method": method,
        "budget_ratio": float(budget_ratio),
        "num_questions": n,
        "num_videos": len(seen_videos),
        "correct": int(correct_count),
        "acc": float(correct_count / n) if n else 0.0,
        "mean_total_vis_tokens": float(np.mean([r["total_vis_tokens"] for r in records])) if n else 0.0,
        "mean_stage1_kept_vis_tokens": float(np.mean([r["stage1_kept_vis_tokens"] for r in records])) if n else 0.0,
        "mean_kept_vis_tokens": float(np.mean([r["kept_vis_tokens"] for r in records])) if n else 0.0,
        "mean_actual_retention_ratio": float(np.mean([r["actual_retention_ratio"] for r in records])) if n else 0.0,
        "mean_inter_dropped_tokens": float(np.mean([r["inter_dropped_tokens"] for r in records])) if n else 0.0,
        "mean_intra_dropped_tokens": float(np.mean([r["intra_dropped_tokens"] for r in records])) if n else 0.0,
        "total_kv_compress_calls": int(sum(r["kv_compress_calls"] for r in records)),
        "mean_kv_evicted_tokens": float(np.mean([r["kv_evicted_tokens"] for r in records])) if n else 0.0,
        "mean_max_layer_kv_len": float(np.mean([r["max_layer_kv_len"] for r in records])) if n else 0.0,
        "max_layer_kv_len": int(max(r["max_layer_kv_len"] for r in records)) if n else 0,
        "mean_vit_ms": float(np.mean([r["vit_ms"] for r in records])) if n else 0.0,
        "mean_stage1_ms": float(np.mean([r["stage1_ms"] for r in records])) if n else 0.0,
        "mean_kv_compress_ms": float(np.mean([r["kv_compress_ms"] for r in records])) if n else 0.0,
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
        "drop_threshold": float(drop_threshold),
        "in_frame_threshold": float(in_frame_threshold),
        "kv_budget_per_layer": int(kv_budget_per_layer),
        "budget_strategy": str(budget_strategy),
        "use_logit_bias": bool(use_logit_bias),
        "warmup_items": int(n_warmup),
        "collect_profile": bool(collect_profile),
        "deterministic": bool(deterministic),
    }
    return records, summary


def _build_dry_run_components(num_frames: int = 16) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Builds lightweight synthetic Video-MemComp model, processor, and items for CPU dry-runs."""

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
            n_vis = n_frames * 4
            ids = [99] * n_vis + [1, 2, 3, 4, 5, 6]
            return {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                "video_grid_thw": np.array([[max(1, n_frames // 2), 2, 2]], dtype=np.int64),
            }

    class _DryVideoMemCompModel:
        def __init__(self) -> None:
            self.device = "cpu"
            self.config = type("Cfg", (), {"video_token_id": 99, "image_token_id": 98})()

        def __call__(self, **kwargs: Any) -> Any:
            return self.forward(**kwargs)

        def forward(self, **kwargs: Any) -> Any:
            input_ids = kwargs["input_ids"]
            seq_len = int(input_ids.shape[1])
            n_vis = int(np.sum(input_ids[0] == 99))
            n_txt = seq_len - n_vis
            use_vmc = bool(kwargs.get("use_videomemcomp", False))
            kv_budget = int(kwargs.get("kv_budget_per_layer", 6000))
            if use_vmc:
                stage1_vis = max(4, n_vis // 2)
                inter_drop = max(0, (n_vis - stage1_vis) // 2)
                intra_drop = max(0, n_vis - stage1_vis - inter_drop)
                cap_vis = max(1, kv_budget - n_txt) if kv_budget < (stage1_vis + n_txt) else stage1_vis
                kept_vis = min(stage1_vis, cap_vis)
                kv_calls = 1 if kept_vis < stage1_vis else 0
                kv_evicted = float(stage1_vis - kept_vis)
            else:
                stage1_vis = n_vis
                inter_drop = 0
                intra_drop = 0
                kept_vis = n_vis
                kv_calls = 0
                kv_evicted = 0.0

            out_seq = kept_vis + n_txt
            logits = np.zeros((1, 1, 20), dtype=np.float32)
            logits[0, -1, 10] = 2.0
            logits[0, -1, 11] = 3.0 if use_vmc else 1.0
            logits[0, -1, 12] = 0.5
            logits[0, -1, 13] = 0.2
            k = np.zeros((1, 2, out_seq, 8), dtype=np.float16)
            v = np.zeros((1, 2, out_seq, 8), dtype=np.float16)
            past_kv = tuple((k, v) for _ in range(2))
            stats = (
                {
                    "total_vis_tokens_seen": n_vis,
                    "inter_dropped_tokens": inter_drop,
                    "intra_dropped_tokens": intra_drop,
                    "stage1_kept_vis_tokens": stage1_vis,
                    "final_text_tokens": n_txt,
                    "kv_compress_calls": kv_calls,
                    "kv_evicted_tokens": kv_evicted,
                    "final_kv_tokens_mean": float(out_seq),
                }
                if use_vmc
                else None
            )
            return type(
                "DryOut",
                (),
                {
                    "logits": logits,
                    "past_key_values": past_kv,
                    "out_seq_len": out_seq,
                    "videomemcomp_stats": stats,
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
    return _DryVideoMemCompModel(), _DryProcessor(), items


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
        f"- Mean Vis Tokens (Final / Stage-1 / Orig): "
        f"`{summary['mean_kept_vis_tokens']:.1f}` / `{summary['mean_stage1_kept_vis_tokens']:.1f}` / "
        f"`{summary['mean_total_vis_tokens']:.1f}` (`{summary['mean_actual_retention_ratio']:.1%}`)\n"
        f"- Stage-1 Drops (Inter / Intra): `{summary['mean_inter_dropped_tokens']:.1f}` / "
        f"`{summary['mean_intra_dropped_tokens']:.1f}` | Stage-2 Calls: `{summary['total_kv_compress_calls']}` "
        f"(Evicted/q: `{summary['mean_kv_evicted_tokens']:.1f}`)\n"
        f"- Mean Wall / Forward (ms): `{summary['mean_wall_ms']:.2f}` / `{summary['mean_forward_ms']:.2f}`\n"
        f"- Mean KV (MiB): `{summary['mean_kv_mib']:.2f}` | Max Peak GPU (MiB): `{summary['max_peak_gpu_mib']:.1f}`\n"
    )
    (out_dir / "RESULTS.md").write_text(md, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Video-MemComp (ACM MM 2026) on Video-MME")
    parser.add_argument("--mode", choices=["cloud", "dry-run"], default="cloud")
    parser.add_argument("--method", choices=list(VALID_METHODS), default="VideoMemComp")
    parser.add_argument("--manifest", type=Path, default=None, help="Video-MME JSONL manifest")
    parser.add_argument(
        "--model-name",
        type=str,
        default="/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument(
        "--videomemcomp-repo",
        type=Path,
        default=Path("/root/autodl-tmp/baselines_2026/VideoMemComp"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--budget-ratio",
        type=float,
        default=0.25,
        help="Nominal budget label written to predictions.jsonl for compare_runs alignment",
    )
    parser.add_argument("--drop-threshold", type=float, default=0.5, help="Inter-frame cosine drop threshold")
    parser.add_argument("--in-frame-threshold", type=float, default=0.75, help="Intra-frame bipartite merge threshold")
    parser.add_argument(
        "--kv-budget-per-layer",
        type=int,
        default=6000,
        help="Stage-2 O(1) KV cache per-layer trigger budget (checked before appending each video chunk; final chunk may transiently exceed)",
    )
    parser.add_argument(
        "--budget-strategy",
        choices=list(VALID_BUDGET_STRATEGIES),
        default="tri_hybrid",
        help="Layer-wise KV budget allocation strategy",
    )
    parser.add_argument(
        "--disable-logit-bias",
        action="store_true",
        help="Ablate Pre-RoPE fusion-count logit bias log(w_k) in SDPA masks and Stage-2 scoring",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--warmup-items", type=int, default=0, help="Unrecorded warmup items before measured loop")
    parser.add_argument("--collect-profile", action="store_true", help="Record profile and observed KV high-watermark fields")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable torch.use_deterministic_algorithms(True, warn_only=True)",
    )
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument(
        "--attn-impl",
        type=str,
        default="sdpa",
        help="Attention backend (use sdpa so 4D additive Pre-RoPE logit bias masks apply)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    use_logit_bias = not bool(args.disable_logit_bias)

    if args.mode == "dry-run":
        model, processor, items = _build_dry_run_components()
        if args.max_samples is not None:
            items = items[: int(args.max_samples)]
        records, summary = evaluate_videomemcomp_items(
            items=items,
            model=model,
            processor=processor,
            method=args.method,
            budget_ratio=float(args.budget_ratio),
            drop_threshold=float(args.drop_threshold),
            in_frame_threshold=float(args.in_frame_threshold),
            kv_budget_per_layer=int(args.kv_budget_per_layer),
            budget_strategy=str(args.budget_strategy),
            use_logit_bias=use_logit_bias,
            warmup_items=int(args.warmup_items),
            collect_profile=bool(args.collect_profile),
            deterministic=bool(args.deterministic),
            load_pil_frames=False,
        )
        summary["mode"] = "dry-run"
        _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.manifest is None or not args.manifest.is_file():
        raise FileNotFoundError(f"Cloud mode requires an existing --manifest JSONL, got {args.manifest!r}")

    if args.deterministic and torch is not None:
        torch.use_deterministic_algorithms(True, warn_only=True)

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

    print(
        f"[eval_videomemcomp] Loading {args.model_name} ({args.dtype}, attn={args.attn_impl}) "
        f"with method={args.method} ..."
    )
    processor = AutoProcessor.from_pretrained(args.model_name)
    model_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": "auto",
    }
    if args.attn_impl:
        model_kwargs["attn_implementation"] = args.attn_impl
    model = model_cls.from_pretrained(args.model_name, **model_kwargs)
    model.eval()

    engine = VideoMemCompEngine(
        drop_threshold=float(args.drop_threshold),
        in_frame_threshold=float(args.in_frame_threshold),
        kv_budget_per_layer=int(args.kv_budget_per_layer),
        budget_strategy=str(args.budget_strategy),
        use_logit_bias=use_logit_bias,
    )

    records, summary = evaluate_videomemcomp_items(
        items=items,
        model=model,
        processor=processor,
        method=args.method,
        budget_ratio=float(args.budget_ratio),
        drop_threshold=float(args.drop_threshold),
        in_frame_threshold=float(args.in_frame_threshold),
        kv_budget_per_layer=int(args.kv_budget_per_layer),
        budget_strategy=str(args.budget_strategy),
        use_logit_bias=use_logit_bias,
        engine=engine,
        warmup_items=int(args.warmup_items),
        collect_profile=bool(args.collect_profile),
        deterministic=bool(args.deterministic),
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
    summary["videomemcomp_repo"] = str(args.videomemcomp_repo)
    summary["videomemcomp_commit"] = _git_head_short(args.videomemcomp_repo)
    summary["rely_commit"] = _git_head_short(REPO_ROOT)
    summary["adaptation_note"] = (
        "Native Transformers 4/5 VideoMemCompEngine local adaptation of "
        f"hhnk666/VideoMemComp@754fcc4 (kv_budget_per_layer={args.kv_budget_per_layer}, "
        f"budget_strategy={args.budget_strategy}, use_logit_bias={use_logit_bias})"
    )

    _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
