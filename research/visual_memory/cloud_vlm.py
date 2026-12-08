"""Cloud GPU VLM evaluation pipeline for Direction 3 (Video-MME + Qwen2.5-VL / Qwen3-VL).

Pure-NumPy sequence slicing, mRoPE position preservation, motion-weight, and
MCQA option-scoring helpers live at module top level so they can be unit-tested
locally without PyTorch or GPU hardware. PyTorch/Transformers are imported
lazily inside `run_videomme_cloud_eval`.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory.compressor import (
    AttentionTopKPruner,
    DeconfoundedMemoryCompressor,
    FullMemoryBaseline,
    MemoryTokenBatch,
    SimilarityMergePruner,
    UniformTemporalPruner,
)
from research.visual_memory.metrics import (
    compute_auabc,
    compute_pareto_summary,
    estimate_prefill_flops_reduction,
    estimate_total_kv_saving,
    exact_mcnemar_pvalue,
    grouped_paired_bootstrap,
)
from research.visual_memory.prepare_videomme import validate_manifest_items

OPTION_LETTERS = ("A", "B", "C", "D")


def _validate_budgets(budget_ratios: Sequence[float], primary_ratio: float) -> None:
    """Validates that all budget fractions are finite and strictly within (0, 1]."""
    if not budget_ratios:
        raise ValueError("budget_ratios must be non-empty")
    for name, val in [*[(f"budget_ratios[{i}]", v) for i, v in enumerate(budget_ratios)], ("primary_ratio", primary_ratio)]:
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0 or fval > 1.0:
            raise ValueError(f"{name} must be finite and in (0, 1], got {val!r}")


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively converts non-finite floats (NaN/Inf) to None for strict JSON output."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _tensor_nbytes(t: Any) -> int:
    """Returns byte footprint of a torch Tensor or numpy ndarray."""
    if t is None:
        return 0
    if hasattr(t, "nbytes"):
        return int(t.nbytes)
    if hasattr(t, "numel") and hasattr(t, "element_size"):
        return int(t.numel()) * int(t.element_size())
    return 0


def _kv_seq_len(t: Any) -> int:
    if t is None:
        return 0
    shape = getattr(t, "shape", None)
    if shape is not None and len(shape) >= 3:
        return int(shape[2])
    return 0


def _measure_kv_cache_stats(past_kv: Any) -> tuple[int, int, int]:
    """Measures ``(total_bytes, populated_layers, max_layer_seq_len)`` of a KV cache."""
    if past_kv is None:
        return 0, 0, 0

    total_bytes = 0
    populated_layers = 0
    max_layer_len = 0

    layers = getattr(past_kv, "layers", None)
    if isinstance(layers, (list, tuple)):
        for layer in layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None and isinstance(layer, (list, tuple)) and len(layer) >= 2:
                k, v = layer[0], layer[1]
            lb = _tensor_nbytes(k) + _tensor_nbytes(v)
            if lb > 0:
                total_bytes += lb
                populated_layers += 1
                max_layer_len = max(max_layer_len, _kv_seq_len(k))
        return total_bytes, populated_layers, max_layer_len

    key_cache = getattr(past_kv, "key_cache", None)
    val_cache = getattr(past_kv, "value_cache", None)
    if isinstance(key_cache, (list, tuple)) and isinstance(val_cache, (list, tuple)):
        for k, v in zip(key_cache, val_cache):
            lb = _tensor_nbytes(k) + _tensor_nbytes(v)
            if lb > 0:
                total_bytes += lb
                populated_layers += 1
                max_layer_len = max(max_layer_len, _kv_seq_len(k))
        return total_bytes, populated_layers, max_layer_len

    if isinstance(past_kv, (list, tuple)):
        for entry in past_kv:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                lb = _tensor_nbytes(entry[0]) + _tensor_nbytes(entry[1])
                if lb > 0:
                    total_bytes += lb
                    populated_layers += 1
                    max_layer_len = max(max_layer_len, _kv_seq_len(entry[0]))
    return total_bytes, populated_layers, max_layer_len


def _iter_kv_cache_tensors(past_kv: Any) -> list[Any]:
    """Extracts all non-None ``(K, V)`` tensors from a KV cache across Transformers 4.x/5.x."""
    if past_kv is None:
        return []
    tensors: list[Any] = []
    layers = getattr(past_kv, "layers", None)
    if isinstance(layers, (list, tuple)):
        for layer in layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None and isinstance(layer, (list, tuple)) and len(layer) >= 2:
                k, v = layer[0], layer[1]
            if k is not None:
                tensors.append(k)
            if v is not None:
                tensors.append(v)
        return tensors

    key_cache = getattr(past_kv, "key_cache", None)
    val_cache = getattr(past_kv, "value_cache", None)
    if isinstance(key_cache, (list, tuple)) and isinstance(val_cache, (list, tuple)):
        for k, v in zip(key_cache, val_cache):
            if k is not None:
                tensors.append(k)
            if v is not None:
                tensors.append(v)
        return tensors

    if isinstance(past_kv, (list, tuple)):
        for entry in past_kv:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                if entry[0] is not None:
                    tensors.append(entry[0])
                if entry[1] is not None:
                    tensors.append(entry[1])
    return tensors


def _measure_live_kv_storage_bytes(*caches: Any) -> int:
    """Measures deduplicated underlying storage bytes across all concurrently live KV caches.

    Deduplicates by underlying storage pointer/size (``untyped_storage`` for PyTorch tensors,
    base buffer pointer for NumPy arrays) so aliased views reused across cache rebuilds are
    not double-counted while deep-cloned proxy caches and newly rebuilt tensors are summed.
    """
    seen: set[tuple[str, int, int]] = set()
    total = 0
    for cache in caches:
        for tensor in _iter_kv_cache_tensors(cache):
            if hasattr(tensor, "untyped_storage"):
                try:
                    storage = tensor.untyped_storage()
                    nbytes = int(storage.nbytes())
                    ptr = int(storage.data_ptr())
                    if nbytes <= 0 or ptr == 0:
                        continue
                    key = ("torch", ptr, nbytes)
                except Exception:
                    nbytes = _tensor_nbytes(tensor)
                    if nbytes <= 0:
                        continue
                    key = ("obj", id(tensor), nbytes)
            elif isinstance(tensor, np.ndarray):
                base = tensor.base if isinstance(tensor.base, np.ndarray) else tensor
                nbytes = int(base.nbytes)
                if nbytes <= 0:
                    continue
                ptr = int(base.__array_interface__["data"][0])
                key = ("np", ptr, nbytes)
            else:
                nbytes = _tensor_nbytes(tensor)
                if nbytes <= 0:
                    continue
                key = ("obj", id(tensor), nbytes)

            if key not in seen:
                seen.add(key)
                total += nbytes
    return total


def _measure_kv_cache_bytes(past_kv: Any) -> tuple[int, int]:
    """Measures real allocated bytes and populated layer count of a KV cache."""
    total_bytes, populated_layers, _ = _measure_kv_cache_stats(past_kv)
    return total_bytes, populated_layers


def build_mcqa_prompt(question: str, options: Sequence[str]) -> str:
    """Formats a Video-MME multiple-choice question for single-token logit scoring."""
    formatted_opts: list[str] = []
    for idx, opt in enumerate(options[:4]):
        text = str(opt).strip()
        letter = OPTION_LETTERS[idx]
        # Avoid duplicating prefix if option already starts with "A." or "A:"
        if len(text) >= 2 and text[0].upper() == letter and text[1] in (".", ":", ")"):
            formatted_opts.append(text)
        else:
            formatted_opts.append(f"{letter}. {text}")
    opts_block = "\n".join(formatted_opts)
    return (
        "Watch the video frames carefully and answer the multiple-choice question.\n"
        f"Question: {question.strip()}\n"
        f"{opts_block}\n"
        "Respond with ONLY the single option letter (A, B, C, or D)."
    )


def build_keep_mask_from_visual_indices(
    visual_mask: np.ndarray,
    kept_visual_indices: np.ndarray,
) -> np.ndarray:
    """Builds a full-sequence boolean keep mask preserving all text tokens.

    Args:
        visual_mask: Boolean mask of shape ``(L,)`` where True marks visual tokens.
        kept_visual_indices: Indices in ``[0, num_visual - 1]`` selected by a
            visual memory compressor.

    Returns:
        Boolean mask of shape ``(L,)`` keeping every non-visual token and only
        the selected visual tokens in their original sequence order.
    """
    vmask = np.asarray(visual_mask, dtype=bool)
    if vmask.ndim != 1:
        raise ValueError(f"visual_mask must be 1D, got shape {vmask.shape}")

    visual_positions = np.flatnonzero(vmask)
    keep_mask = ~vmask
    kept_idx = np.asarray(kept_visual_indices, dtype=np.int64)
    if kept_idx.size > 0:
        if np.any(kept_idx < 0) or np.any(kept_idx >= visual_positions.size):
            raise IndexError("kept_visual_indices out of bounds for visual_mask")
        keep_mask[visual_positions[kept_idx]] = True
    return keep_mask


def slice_multimodal_inputs_np(
    embeds: np.ndarray,
    attention_mask: np.ndarray,
    position_ids: np.ndarray,
    keep_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slices embeddings, attention_mask, and 2D/3D mRoPE position_ids by keep_mask.

    Supports both standard 2D ``position_ids`` of shape ``(B, L)`` and Qwen2.5-VL /
    Qwen3-VL 3D multimodal RoPE ``position_ids`` of shape ``(3, B, L)``.
    """
    mask = np.asarray(keep_mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError(f"keep_mask must be 1D, got shape {mask.shape}")

    sliced_embeds = embeds[:, mask, :]
    sliced_attn = attention_mask[:, mask]
    if position_ids.ndim == 3:
        sliced_pos = position_ids[:, :, mask]
    elif position_ids.ndim == 2:
        sliced_pos = position_ids[:, mask]
    else:
        raise ValueError(f"Unsupported position_ids ndim={position_ids.ndim}")
    return sliced_embeds, sliced_attn, sliced_pos


def compute_frame_motion_weights(
    visual_tokens: np.ndarray,
    timestamps: np.ndarray,
) -> np.ndarray:
    """Computes inter-frame feature change weights as video motion/action priors.

    Tokens at frame ``t`` are compared against corresponding spatial positions in
    frame ``t - 1`` (or frame mean similarity when spatial patch counts differ).
    Tokens exhibiting strong visual change receive higher weights, suppressing
    static scenes across consecutive video frames.
    """
    tokens = np.asarray(visual_tokens, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float32)
    n = tokens.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)

    norms = np.linalg.norm(tokens, axis=1, keepdims=True)
    unit = tokens / np.maximum(norms, 1e-8)

    unique_ts = np.unique(ts)
    weights = np.ones(n, dtype=np.float32)
    if unique_ts.size <= 1:
        return weights

    prev_idx = np.flatnonzero(ts == unique_ts[0])
    # First frame has no prior frame; assign neutral mid-high saliency.
    weights[prev_idx] = 0.5

    for t_val in unique_ts[1:]:
        cur_idx = np.flatnonzero(ts == t_val)
        if cur_idx.size == prev_idx.size:
            cos_sim = np.sum(unit[cur_idx] * unit[prev_idx], axis=1)
            motion = 1.0 - np.clip(cos_sim, -1.0, 1.0)
        else:
            prev_mean = np.mean(unit[prev_idx], axis=0)
            prev_mean /= max(float(np.linalg.norm(prev_mean)), 1e-8)
            motion = 1.0 - np.clip(np.dot(unit[cur_idx], prev_mean), -1.0, 1.0)
        weights[cur_idx] = np.clip(motion * 0.5, 0.0, 1.0).astype(np.float32)
        prev_idx = cur_idx
    return weights


def extract_option_choice(option_logits: dict[str, float]) -> tuple[str, float]:
    """Picks highest-logit option letter and computes normalized Shannon entropy."""
    if not option_logits:
        raise ValueError("option_logits must be non-empty")
    letters = list(option_logits.keys())
    vals = np.array([float(option_logits[k]) for k in letters], dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"Non-finite option logits encountered: {option_logits}")
    best_idx = int(np.argmax(vals))
    if vals.size <= 1:
        return letters[best_idx], 0.0

    shifted = vals - np.max(vals)
    probs = np.exp(shifted)
    probs = probs / np.maximum(np.sum(probs), 1e-12)
    probs = np.clip(probs, 1e-12, 1.0)
    entropy = float(-np.sum(probs * np.log(probs)) / np.log(vals.size))
    return letters[best_idx], entropy


def compute_exact_recall_prefix_plan(
    pass1_keep_mask: np.ndarray,
    pass2_keep_mask: np.ndarray,
) -> tuple[int, int, np.ndarray]:
    """Computes common-prefix KV reuse plan preserving exact causal order.

    Returns ``(shared_prefix_len, trim_len, suffix_mask)`` where ``shared_prefix_len``
    is the number of kept tokens strictly before the earliest Pass-2 insertion,
    ``trim_len`` is the Pass-1 suffix KV length to crop, and ``suffix_mask`` selects
    all Pass-2 tokens from ``first_diff`` onward in their original sequence order.
    """
    p1 = np.asarray(pass1_keep_mask, dtype=bool)
    p2 = np.asarray(pass2_keep_mask, dtype=bool)
    if p1.ndim != 1 or p1.shape != p2.shape:
        raise ValueError("pass1_keep_mask and pass2_keep_mask must be 1D with identical shapes")
    diffs = np.flatnonzero(p1 != p2)
    if diffs.size == 0:
        return int(np.sum(p1)), 0, np.zeros_like(p2)
    first_diff = int(diffs[0])
    shared_prefix_len = int(np.sum(p1[:first_diff]))
    trim_len = int(np.sum(p1)) - shared_prefix_len
    suffix_mask = p2.copy()
    suffix_mask[:first_diff] = False
    return shared_prefix_len, trim_len, suffix_mask


def _infer_visual_timestamps_checked(
    num_visual_tokens: int,
    image_grid_thw: np.ndarray | None,
    spatial_merge_size: int = 2,
) -> tuple[np.ndarray, bool]:
    """Assigns each visual token to its exact source frame index and flags grid fallback."""
    if image_grid_thw is not None and image_grid_thw.ndim == 2 and image_grid_thw.shape[0] > 0:
        merge_sq = max(int(spatial_merge_size) ** 2, 1)
        counts = ((image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]) // merge_sq).astype(int)
        if int(np.sum(counts)) == num_visual_tokens:
            ts_parts = [np.full(int(c), float(idx), dtype=np.float32) for idx, c in enumerate(counts)]
            return np.concatenate(ts_parts, axis=0), False
    fallback = np.linspace(0.0, 1.0, num=max(num_visual_tokens, 1), dtype=np.float32)[:num_visual_tokens]
    return fallback, True


def _infer_visual_timestamps(
    num_visual_tokens: int,
    image_grid_thw: np.ndarray | None,
    spatial_merge_size: int = 2,
) -> np.ndarray:
    """Assigns each visual token to its exact source frame index."""
    ts, _ = _infer_visual_timestamps_checked(num_visual_tokens, image_grid_thw, spatial_merge_size)
    return ts


def _unwrap_visual_features(vis_out: Any) -> Any:
    """Unwraps Transformers 4/5 visual encoder outputs into a 2D ``(N_vis, D)`` tensor/array.

    In Transformers 5.x, ``model.get_image_features(...)`` returns a
    ``BaseModelOutputWithPooling`` whose ``pooler_output`` holds either a tuple
    of per-image merged embeddings or a single tensor, whereas older versions or
    ``model.visual(...)`` return a tensor or tuple directly.
    """
    if hasattr(vis_out, "pooler_output") and getattr(vis_out, "pooler_output") is not None:
        vis_out = vis_out.pooler_output
    elif hasattr(vis_out, "last_hidden_state") and getattr(vis_out, "last_hidden_state") is not None:
        vis_out = vis_out.last_hidden_state

    if isinstance(vis_out, (tuple, list)):
        if not vis_out:
            raise ValueError("Empty tuple/list returned by visual encoder")
        parts = [p.reshape(-1, p.shape[-1]) for p in vis_out]
        if isinstance(parts[0], np.ndarray):
            return np.concatenate(parts, axis=0)
        import torch

        return torch.cat(parts, dim=0)

    if getattr(vis_out, "ndim", 2) != 2:
        return vis_out.reshape(-1, vis_out.shape[-1])
    return vis_out


def _compute_rope_position_ids(
    get_rope_index_fn: Any,
    input_ids: Any,
    attention_mask: Any,
    image_grid_thw: Any,
    mm_token_type_ids: Any = None,
    visual_mask: Any = None,
) -> Any:
    """Computes mRoPE position_ids across Transformers 4.x and 5.x get_rope_index signatures."""
    if get_rope_index_fn is None:
        import torch

        seq_len = input_ids.shape[1]
        return torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

    if mm_token_type_ids is None and visual_mask is not None:
        # Qwen2.5-VL / Qwen3-VL convention: 0 = text, 1 = image.
        if hasattr(visual_mask, "long"):
            mm_token_type_ids = visual_mask.long().unsqueeze(0)
        else:
            mm_token_type_ids = np.asarray(visual_mask, dtype=np.int64)[None, :]

    candidate_kwargs = {
        "input_ids": input_ids,
        "mm_token_type_ids": mm_token_type_ids,
        "image_grid_thw": image_grid_thw,
        "attention_mask": attention_mask,
    }
    try:
        params = inspect.signature(get_rope_index_fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        call_kwargs = (
            candidate_kwargs
            if has_var_kw
            else {k: v for k, v in candidate_kwargs.items() if k in params}
        )
    except (TypeError, ValueError):
        call_kwargs = candidate_kwargs

    rope_out = get_rope_index_fn(**call_kwargs)
    return rope_out[0] if isinstance(rope_out, tuple) else rope_out


class _ProbeStopException(Exception):
    """Internal control-flow signal used to halt LLM forward right after probe_layer."""


def _extract_shallow_layer_hidden(
    language_model: Any,
    inputs_embeds: Any,
    attention_mask: Any,
    position_ids: Any,
    probe_layer: int = 2,
) -> Any:
    """Extracts aligned multimodal hidden states from `language_model.layers[probe_layer]`.

    Short-circuits immediately after `probe_layer` via a temporary forward hook
    so deeper layers (> probe_layer) do not execute. Falls back to `inputs_embeds`
    if `probe_layer <= 0` or no `.layers` module list is exposed.
    """
    if probe_layer <= 0:
        return inputs_embeds
    layers = getattr(language_model, "layers", None)
    if layers is None or len(layers) <= probe_layer:
        return inputs_embeds

    captured: list[Any] = []

    def _hook(_module: Any, _inp: Any, output: Any) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        if getattr(tensor, "ndim", 3) == 2:
            tensor = tensor.unsqueeze(0)
        captured.append(tensor.detach())
        raise _ProbeStopException()

    handle = layers[probe_layer].register_forward_hook(_hook)
    try:
        try:
            language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
        except _ProbeStopException:
            pass
    finally:
        handle.remove()

    return captured[0] if captured else inputs_embeds


def _compute_gqa_cross_attention_np(
    q_text: np.ndarray,
    k_vis: np.ndarray,
    num_heads: int,
    num_kv_heads: int,
) -> np.ndarray:
    """Computes head-averaged rectangular softmax(Q_text @ K_vis^T / sqrt(d)) with GQA support.

    Args:
        q_text: Projected text query tensor of shape ``(T_text, num_heads * head_dim)``.
        k_vis: Projected visual key tensor of shape ``(N_vis, num_kv_heads * head_dim)``.
        num_heads: Number of query attention heads.
        num_kv_heads: Number of key/value attention heads (must divide ``num_heads``).

    Returns:
        1D array of shape ``(N_vis,)`` giving mean attention weight from text tokens
        onto each visual token.
    """
    t_txt = q_text.shape[0]
    n_vis = k_vis.shape[0]
    if t_txt == 0 or n_vis == 0:
        return np.zeros(n_vis, dtype=np.float32)

    head_dim = q_text.shape[1] // num_heads
    q_h = q_text.reshape(t_txt, num_heads, head_dim).transpose(1, 0, 2)  # (H, T, D_h)
    k_h = k_vis.reshape(n_vis, num_kv_heads, head_dim).transpose(1, 0, 2)  # (H_kv, N, D_h)
    rep = max(1, num_heads // max(num_kv_heads, 1))
    if rep > 1:
        k_h = np.repeat(k_h, rep, axis=0)

    logits = np.matmul(q_h, np.transpose(k_h, (0, 2, 1))) / math.sqrt(float(max(head_dim, 1)))
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-12)
    return np.mean(probs, axis=(0, 1)).astype(np.float32)


def _extract_shallow_layer_probe(
    language_model: Any,
    inputs_embeds: Any,
    attention_mask: Any,
    position_ids: Any,
    visual_mask_t: Any,
    text_tail_mask: Any,
    probe_layer: int = 2,
) -> tuple[Any, np.ndarray | None]:
    """Extracts aligned shallow hidden states and rectangular GQA Q_text @ K_vis^T attention."""
    if probe_layer <= 0:
        return inputs_embeds, None
    layers = getattr(language_model, "layers", None)
    if layers is None or len(layers) <= probe_layer:
        return inputs_embeds, None

    captured_in: list[Any] = []
    captured_out: list[Any] = []

    def _pre_hook(_module: Any, inp: Any) -> None:
        if inp and hasattr(inp[0], "detach"):
            t = inp[0].detach()
            if getattr(t, "ndim", 3) == 2:
                t = t.unsqueeze(0)
            captured_in.append(t)

    def _hook(_module: Any, _inp: Any, output: Any) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        if getattr(tensor, "ndim", 3) == 2:
            tensor = tensor.unsqueeze(0)
        captured_out.append(tensor.detach())
        raise _ProbeStopException()

    layer = layers[probe_layer]
    h_pre = layer.register_forward_pre_hook(_pre_hook)
    h_post = layer.register_forward_hook(_hook)
    try:
        try:
            language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
        except _ProbeStopException:
            pass
    finally:
        h_pre.remove()
        h_post.remove()

    probe_hidden = captured_out[0] if captured_out else inputs_embeds
    query_attn_np: np.ndarray | None = None
    if captured_in and hasattr(layer, "self_attn"):
        try:
            import torch

            layer_in = captured_in[0]
            norm_fn = getattr(layer, "input_layernorm", None)
            attn = layer.self_attn
            if hasattr(attn, "q_proj") and hasattr(attn, "k_proj"):
                vis_h = layer_in[0, visual_mask_t]
                txt_h = layer_in[0, text_tail_mask]
                if norm_fn is not None:
                    vis_h = norm_fn(vis_h)
                    txt_h = norm_fn(txt_h)
                q_txt = attn.q_proj(txt_h)
                k_vis = attn.k_proj(vis_h)

                cfg = getattr(language_model, "config", None)
                num_heads = int(
                    getattr(attn, "num_heads", None)
                    or getattr(cfg, "num_attention_heads", 0)
                    or max(q_txt.shape[-1] // max(int(getattr(attn, "head_dim", 128)), 1), 1)
                )
                head_dim = int(getattr(attn, "head_dim", q_txt.shape[-1] // max(num_heads, 1)))
                num_kv_heads = int(
                    getattr(attn, "num_key_value_heads", None)
                    or getattr(cfg, "num_key_value_heads", 0)
                    or max(k_vis.shape[-1] // max(head_dim, 1), 1)
                )
                q_h = q_txt.float().reshape(q_txt.shape[0], num_heads, head_dim).transpose(0, 1)
                k_h = k_vis.float().reshape(k_vis.shape[0], num_kv_heads, head_dim).transpose(0, 1)
                rep = max(1, num_heads // max(num_kv_heads, 1))
                if rep > 1:
                    k_h = k_h.repeat_interleave(rep, dim=0)
                logits = torch.matmul(q_h, k_h.transpose(-1, -2)) / math.sqrt(float(max(head_dim, 1)))
                probs = torch.softmax(logits, dim=-1)
                query_attn_np = probs.mean(dim=(0, 1)).detach().cpu().numpy().astype(np.float32)
        except Exception:
            query_attn_np = None

    return probe_hidden, query_attn_np


def _compute_temporal_novelty_gpu(vis_tensor: Any, timestamps_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes strict-causal temporal novelty (1 - max_prior_cos) on GPU in ~2ms."""
    import torch

    n = int(vis_tensor.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    vis_f = vis_tensor.float()
    vis_unit = vis_f / torch.clamp(torch.linalg.norm(vis_f, dim=1, keepdim=True), min=1e-8)
    sim_mat = torch.matmul(vis_unit, vis_unit.transpose(0, 1))
    ts_t = torch.as_tensor(timestamps_np, device=vis_tensor.device, dtype=torch.float32)
    prior_mask = ts_t.unsqueeze(1) > ts_t.unsqueeze(0)
    masked = torch.where(prior_mask, sim_mat, torch.full_like(sim_mat, -1.0))
    has_prior = torch.any(prior_mask, dim=1)
    max_prior = torch.zeros(n, device=vis_tensor.device, dtype=torch.float32)
    if torch.any(has_prior):
        max_prior[has_prior] = torch.clamp(torch.max(masked[has_prior], dim=1).values, min=0.0)
    novelty = 1.0 - max_prior
    nov_np = novelty.cpu().numpy().astype(np.float32)
    max_np = max_prior.cpu().numpy().astype(np.float32)
    del vis_f, vis_unit, sim_mat, ts_t, prior_mask, masked, has_prior, max_prior, novelty
    return nov_np, max_np


def _compute_frame_motion_weights_gpu(vis_tensor: Any, timestamps_np: np.ndarray) -> np.ndarray:
    """Computes inter-frame motion weights on GPU matching `compute_frame_motion_weights`."""
    import torch

    n = int(vis_tensor.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32)

    vis_f = vis_tensor.float()
    unit = vis_f / torch.clamp(torch.linalg.norm(vis_f, dim=1, keepdim=True), min=1e-8)
    ts_t = torch.as_tensor(timestamps_np, device=vis_tensor.device, dtype=torch.float32)
    unique_ts = torch.unique(ts_t)
    weights = torch.ones(n, device=vis_tensor.device, dtype=torch.float32)
    if unique_ts.numel() <= 1:
        out = weights.cpu().numpy().astype(np.float32)
        del vis_f, unit, ts_t, unique_ts, weights
        return out

    prev_idx = torch.nonzero(ts_t == unique_ts[0], as_tuple=False).squeeze(1)
    weights[prev_idx] = 0.5
    for t_val in unique_ts[1:]:
        cur_idx = torch.nonzero(ts_t == t_val, as_tuple=False).squeeze(1)
        if cur_idx.numel() == prev_idx.numel():
            cos_sim = torch.sum(unit[cur_idx] * unit[prev_idx], dim=1)
        else:
            prev_mean = torch.mean(unit[prev_idx], dim=0)
            prev_mean = prev_mean / torch.clamp(torch.linalg.norm(prev_mean), min=1e-8)
            cos_sim = torch.matmul(unit[cur_idx], prev_mean)
        motion = 1.0 - torch.clamp(cos_sim, -1.0, 1.0)
        weights[cur_idx] = torch.clamp(motion * 0.5, 0.0, 1.0)
        prev_idx = cur_idx

    out = weights.cpu().numpy().astype(np.float32)
    del vis_f, unit, ts_t, unique_ts, weights
    return out


def _compute_visual_distinctiveness_gpu(vis_tensor: Any) -> np.ndarray:
    """Computes query-agnostic visual distinctiveness (0.5 * (1 - cos(x, mean))) on GPU."""
    import torch

    n = int(vis_tensor.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32)

    vis_f = vis_tensor.float()
    vis_unit = vis_f / torch.clamp(torch.linalg.norm(vis_f, dim=1, keepdim=True), min=1e-8)
    mean_vec = torch.mean(vis_unit, dim=0)
    mean_unit = mean_vec / torch.clamp(torch.linalg.norm(mean_vec), min=1e-8)
    distinct = torch.clamp(0.5 * (1.0 - torch.matmul(vis_unit, mean_unit)), 0.0, 1.0)
    out = distinct.detach().cpu().numpy().astype(np.float32)
    del vis_f, vis_unit, mean_vec, mean_unit, distinct
    return out


def extract_question_only_mask_np(
    token_ids: np.ndarray,
    question_token_ids: Sequence[int],
    last_vis: int,
) -> np.ndarray:
    """Locates question stem tokens after `last_vis`, falling back to full text tail."""
    ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    mask = np.zeros(ids.shape[0], dtype=bool)
    tail_start = min(max(int(last_vis) + 1, 0), ids.shape[0])
    q_arr = np.asarray(list(question_token_ids), dtype=np.int64).reshape(-1)
    q_len = int(q_arr.size)
    if q_len > 0 and tail_start + q_len <= ids.shape[0]:
        for start in range(tail_start, ids.shape[0] - q_len + 1):
            if np.array_equal(ids[start : start + q_len], q_arr):
                mask[start : start + q_len] = True
                return mask
    mask[tail_start:] = True
    return mask


def _resolve_qwen_vl_submodules(model: Any) -> dict[str, Any]:
    """Resolves visual tower, language model, lm_head, and rope helper across Transformers 4/5."""
    inner = getattr(model, "model", model)
    language_model = getattr(model, "language_model", None) or getattr(inner, "language_model", None)
    if language_model is None:
        language_model = inner
    visual = getattr(model, "visual", None) or getattr(inner, "visual", None)
    lm_head = getattr(model, "lm_head", None) or model.get_output_embeddings()
    embed_tokens = model.get_input_embeddings()
    get_rope_index = getattr(model, "get_rope_index", None) or getattr(inner, "get_rope_index", None)
    return {
        "inner": inner,
        "visual": visual,
        "language_model": language_model,
        "lm_head": lm_head,
        "embed_tokens": embed_tokens,
        "get_rope_index": get_rope_index,
    }


def _build_4d_causal_mask_torch(q_len: int, kv_len: int, dtype: Any, device: Any) -> Any:
    """Builds an additive 4D causal mask (1, 1, q_len, kv_len) for incremental suffix prefill."""
    import torch

    past_len = kv_len - q_len
    mask = torch.zeros((q_len, kv_len), dtype=dtype, device=device)
    if q_len > 0 and kv_len > 0:
        q_pos = torch.arange(past_len, kv_len, device=device).unsqueeze(1)
        k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
        mask = mask.masked_fill(k_pos > q_pos, torch.finfo(dtype).min)
    return mask.unsqueeze(0).unsqueeze(0)


def _run_layers_from_probe(
    language_model: Any,
    lm_head: Any,
    hidden_states: Any,
    position_ids: Any,
    start_layer: int,
    *,
    past_key_values: Any = None,
    cache_position: Any = None,
    use_cache: bool = True,
    cache_kwarg_name: str = "past_key_values",
) -> tuple[Any, Any]:
    """Continues decoder execution from `layers[start_layer:]` without re-running shallow layers."""
    layers = getattr(language_model, "layers", None)
    if layers is None or start_layer >= len(layers):
        raise RuntimeError("language_model does not expose valid `.layers` for in-flight pruning")

    if use_cache and past_key_values is None:
        try:
            from transformers.cache_utils import DynamicCache  # type: ignore

            cfg = getattr(language_model, "config", None)
            try:
                past_key_values = DynamicCache(config=cfg) if cfg is not None else DynamicCache()
            except TypeError:
                past_key_values = DynamicCache()
        except ImportError:
            past_key_values = None

    rotary_emb = getattr(language_model, "rotary_emb", None)
    position_embeddings = rotary_emb(hidden_states, position_ids) if rotary_emb is not None else None

    attn_mask = None
    if past_key_values is not None and hasattr(past_key_values, "get_seq_length"):
        try:
            past_len = int(past_key_values.get_seq_length(layer_idx=start_layer))
        except TypeError:
            past_len = int(past_key_values.get_seq_length())
        q_len = int(hidden_states.shape[1])
        cfg = getattr(language_model, "config", None)
        attn_impl = getattr(cfg, "_attn_implementation", "sdpa") if cfg is not None else "sdpa"
        if past_len > 0 and q_len > 1 and attn_impl != "flash_attention_2" and hasattr(hidden_states, "device"):
            attn_mask = _build_4d_causal_mask_torch(
                q_len, past_len + q_len, hidden_states.dtype, hidden_states.device
            )

    h = hidden_states
    for layer in layers[start_layer:]:
        try:
            target_fn = layer.forward if hasattr(layer, "forward") else layer
            params = inspect.signature(target_fn).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            has_var_kw = True

        cand: dict[str, Any] = {
            "attention_mask": attn_mask,
            "position_ids": position_ids,
            "position_embeddings": position_embeddings,
            cache_kwarg_name: past_key_values,
            "past_key_value": past_key_values,
            "cache_position": cache_position,
            "use_cache": use_cache,
        }
        kwargs = cand if has_var_kw else {k: v for k, v in cand.items() if k in params}
        out = layer(h, **kwargs)
        h = out[0] if isinstance(out, (tuple, list)) else out
        if getattr(h, "ndim", 3) == 2:
            h = h.unsqueeze(0)

    norm_fn = getattr(language_model, "norm", None)
    if norm_fn is not None:
        h = norm_fn(h)
    logits = lm_head(h[:, -1:, :])[0, 0]
    return logits, past_key_values


def _build_cloud_registry(method_names: Sequence[str] | None) -> dict[str, Any]:
    """Builds baseline and ablation compressors requested for cloud evaluation."""
    best_kwargs = dict(
        use_proportional_skeleton=False,
        use_structured_frame_budget=False,
        use_temporal_coverage=True,
        min_tokens_per_frame=1,
        defer_recall_to_external=True,
        uncertainty_threshold=0.78,
    )
    fixed_kwargs = {k: v for k, v in best_kwargs.items() if k != "defer_recall_to_external"}
    zero_probe_kwargs = {**best_kwargs, "use_query_relevance": False}
    all_methods: dict[str, Any] = {
        "FullMemoryBaseline": FullMemoryBaseline(),
        "UniformTemporalPruner": UniformTemporalPruner(),
        "AttentionTopKPruner": AttentionTopKPruner(),
        "SimilarityMergePruner": SimilarityMergePruner(merge_threshold=0.90),
        "DeconfoundedMemoryCompressor": DeconfoundedMemoryCompressor(**best_kwargs),
        "Deconfounded_AppendRecall": DeconfoundedMemoryCompressor(**best_kwargs),
        "Deconfounded_ZeroProbe": DeconfoundedMemoryCompressor(**zero_probe_kwargs),
        "Deconfounded_ZeroProbe_Append": DeconfoundedMemoryCompressor(**zero_probe_kwargs),
        "Deconfounded_ZeroProbe_SinglePass": DeconfoundedMemoryCompressor(
            use_query_relevance=False,
            use_redundancy_suppression=True,
            use_action_grounding=True,
            use_uncertainty_recall=False,
            use_temporal_coverage=True,
            min_tokens_per_frame=1,
            defer_recall_to_external=False,
        ),
        "Deconfounded_v4_Proportional": DeconfoundedMemoryCompressor(
            use_proportional_skeleton=True,
            skeleton_budget_share=0.40,
            defer_recall_to_external=True,
            uncertainty_threshold=0.78,
        ),
        "Deconfounded_v1_Flat": DeconfoundedMemoryCompressor(
            use_proportional_skeleton=False,
            use_structured_frame_budget=False,
            use_temporal_coverage=False,
            defer_recall_to_external=False,
        ),
        "Ablation_wo_QueryRel": DeconfoundedMemoryCompressor(use_query_relevance=False, **best_kwargs),
        "Ablation_wo_Redundancy": DeconfoundedMemoryCompressor(use_redundancy_suppression=False, **best_kwargs),
        "Ablation_wo_ActionPrior": DeconfoundedMemoryCompressor(use_action_grounding=False, **best_kwargs),
        "Ablation_wo_UncRecall": DeconfoundedMemoryCompressor(use_uncertainty_recall=False, **best_kwargs),
        "Ablation_Fixed15": DeconfoundedMemoryCompressor(use_uncertainty_recall=False, **fixed_kwargs),
        "Ablation_RandomRecall": DeconfoundedMemoryCompressor(**best_kwargs),
    }
    if not method_names:
        return {
            k: all_methods[k]
            for k in (
                "FullMemoryBaseline",
                "UniformTemporalPruner",
                "AttentionTopKPruner",
                "SimilarityMergePruner",
                "DeconfoundedMemoryCompressor",
            )
        }
    unknown = [m for m in method_names if m not in all_methods]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}. Available: {list(all_methods.keys())}")
    return {k: all_methods[k] for k in method_names}


def run_videomme_cloud_eval(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    budget_ratios: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50),
    primary_ratio: float = 0.20,
    max_samples: int | None = None,
    method_names: Sequence[str] | None = None,
    dtype_name: str = "bfloat16",
    probe_layer: int = 2,
    use_gqa_attn: bool = False,
    in_flight_prune: bool = True,
    question_only_query: bool = False,
) -> dict[str, Any]:
    """Runs real GPU inference + physical visual token pruning on Video-MME."""
    try:
        import torch
        from PIL import Image
        from transformers import AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Cloud mode requires `torch`, `transformers`, and `Pillow`."
        ) from exc

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. "
            "Run `python research/visual_memory/prepare_videomme.py` first."
        )

    _validate_budgets(budget_ratios, primary_ratio)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    items = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    items = validate_manifest_items(items, require_frames=True)
    if max_samples is not None:
        items = items[: int(max_samples)]
    if not items:
        raise ValueError(f"Manifest {manifest_path} contains 0 items")

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_name, torch.bfloat16)

    # Load model cleanly across Transformers 4.5x and 5.x
    model_cls: Any
    try:
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_cls = Qwen2_5_VLForConditionalGeneration

    print(f"[cloud] Loading processor & model: {model_name} ({dtype_name}) ...")
    processor = AutoProcessor.from_pretrained(model_name)
    model = model_cls.from_pretrained(
        model_name,
        dtype=torch_dtype,
        device_map="auto",
    )
    model.eval()
    submods = _resolve_qwen_vl_submodules(model)
    tokenizer = processor.tokenizer

    option_token_ids = {
        letter: tokenizer.encode(letter, add_special_tokens=False)[-1]
        for letter in OPTION_LETTERS
    }
    image_token_id = getattr(model.config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    spatial_merge_size = int(getattr(getattr(model.config, "vision_config", None), "spatial_merge_size", 2))

    registry = _build_cloud_registry(method_names)
    eval_budgets = sorted({*budget_ratios, primary_ratio})
    predictions_path = out_dir / "predictions.jsonl"

    try:
        lm_fwd_params = inspect.signature(submods["language_model"].forward).parameters
        cache_kwarg_name = "cache" if "cache" in lm_fwd_params else "past_key_values"
    except (TypeError, ValueError):
        cache_kwarg_name = "past_key_values"

    # Collect per-(method, budget) raw measurements
    metrics_store: dict[tuple[str, float], list[dict[str, Any]]] = {
        (m_name, b): [] for m_name in registry for b in eval_budgets
    }
    warned_inc_fallback = False
    warned_inflight_fallback = False
    warned_ts_fallback = False
    invalid_logit_count = 0

    with predictions_path.open("w", encoding="utf-8") as pred_f, torch.inference_mode():
        for q_idx, item in enumerate(items):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t_io0 = time.perf_counter()

            pil_frames = [Image.open(p).convert("RGB") for p in item["frame_paths"]]
            prompt_text = build_mcqa_prompt(item["question"], item["options"])
            content = [{"type": "image", "image": img} for img in pil_frames]
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]

            chat_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[chat_text],
                images=pil_frames,
                padding=True,
                return_tensors="pt",
            ).to(model.device)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            io_prep_ms = (time.perf_counter() - t_io0) * 1000.0
            t_vis0 = time.perf_counter()

            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]
            pixel_values = inputs["pixel_values"].to(dtype=torch_dtype)
            image_grid_thw = inputs.get("image_grid_thw")

            inputs_embeds = submods["embed_tokens"](input_ids).clone()
            visual_mask_t = input_ids[0] == int(image_token_id)

            if hasattr(model, "get_image_features"):
                vis_out = model.get_image_features(pixel_values, image_grid_thw)
            else:
                vis_out = submods["visual"](pixel_values, grid_thw=image_grid_thw)

            vis_feats = _unwrap_visual_features(vis_out)
            vis_feats = vis_feats.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            inputs_embeds[0, visual_mask_t] = vis_feats

            mm_token_type_ids = inputs.get("mm_token_type_ids")
            position_ids = _compute_rope_position_ids(
                submods["get_rope_index"],
                input_ids=input_ids,
                attention_mask=attention_mask,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                visual_mask=visual_mask_t,
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            vision_encode_ms = (time.perf_counter() - t_vis0) * 1000.0
            prep_peak_vram_mb = (
                float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                if torch.cuda.is_available()
                else 0.0
            )

            visual_mask_np = visual_mask_t.detach().cpu().numpy()
            num_vis = int(vis_feats.shape[0])
            full_seq_len = int(inputs_embeds.shape[1])
            dummy_tokens_np = np.zeros((num_vis, 1), dtype=np.float32)

            grid_np = image_grid_thw.detach().cpu().numpy() if image_grid_thw is not None else None
            timestamps_np, ts_fallback = _infer_visual_timestamps_checked(
                num_vis, grid_np, spatial_merge_size
            )
            if ts_fallback and not warned_ts_fallback:
                print(
                    f"[cloud][warn] image_grid_thw token count mismatch (num_vis={num_vis}); "
                    "falling back to linear timestamps."
                )
                warned_ts_fallback = True

            vis_pos = np.flatnonzero(visual_mask_np)
            last_vis = int(vis_pos[-1]) if vis_pos.size > 0 else 0
            text_tail_mask = torch.zeros_like(visual_mask_t)
            text_tail_mask[last_vis + 1 :] = True

            query_pool_mask = text_tail_mask
            if question_only_query:
                q_text = str(item.get("question", "")).strip()
                input_ids_np = input_ids[0].detach().cpu().numpy()
                q_mask_np = None
                for prefix in (" ", ""):
                    q_ids = tokenizer.encode(prefix + q_text, add_special_tokens=False)
                    cand_mask = extract_question_only_mask_np(input_ids_np, q_ids, last_vis)
                    if int(np.sum(cand_mask)) < int(input_ids_np.shape[0] - (last_vis + 1)):
                        q_mask_np = cand_mask
                        break
                if q_mask_np is not None and np.any(q_mask_np):
                    query_pool_mask = torch.from_numpy(q_mask_np).to(device=visual_mask_t.device)

            minimal_batch = MemoryTokenBatch(
                tokens=dummy_tokens_np,
                timestamps=timestamps_np,
                attention_scores=np.ones(num_vis, dtype=np.float32),
            )

            # Free raw image tensors before timed LLM measurements.
            del pixel_values, inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            probe_state: dict[str, Any] | None = None
            vit_state: dict[str, Any] | None = None
            raw_visual_np: np.ndarray | None = None

            def _ensure_vit_zero_probe_state() -> dict[str, Any]:
                nonlocal vit_state
                if vit_state is not None:
                    return vit_state

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t_v0 = time.perf_counter()

                vit_motion_np = _compute_frame_motion_weights_gpu(vis_feats, timestamps_np)
                vit_nov_np, vit_max_sim_np = _compute_temporal_novelty_gpu(vis_feats, timestamps_np)
                vit_distinct_np = _compute_visual_distinctiveness_gpu(vis_feats)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                vit_score_ms = (time.perf_counter() - t_v0) * 1000.0
                vit_peak_mb = (
                    float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                    if torch.cuda.is_available()
                    else 0.0
                )

                vit_batch = MemoryTokenBatch(
                    tokens=dummy_tokens_np,
                    timestamps=timestamps_np,
                    attention_scores=vit_distinct_np,
                    action_weights=vit_motion_np,
                    temporal_novelty=vit_nov_np,
                    max_prior_sim=vit_max_sim_np,
                )
                vit_state = {
                    "batch": vit_batch,
                    "vit_score_ms": vit_score_ms,
                    "vit_peak_mb": vit_peak_mb,
                }
                return vit_state

            def _ensure_probe_state() -> dict[str, Any]:
                nonlocal probe_state
                if probe_state is not None:
                    return probe_state

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t_p0 = time.perf_counter()

                motion_weights_np = _compute_frame_motion_weights_gpu(vis_feats, timestamps_np)
                if use_gqa_attn:
                    probe_hidden, query_attn_np = _extract_shallow_layer_probe(
                        submods["language_model"],
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        visual_mask_t=visual_mask_t,
                        text_tail_mask=query_pool_mask,
                        probe_layer=probe_layer,
                    )
                else:
                    probe_hidden = _extract_shallow_layer_hidden(
                        submods["language_model"],
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        probe_layer=probe_layer,
                    )
                    query_attn_np = None

                aligned_visual_t = probe_hidden[0, visual_mask_t]
                aligned_nov_np, aligned_max_sim_np = _compute_temporal_novelty_gpu(
                    aligned_visual_t, timestamps_np
                )

                vis_f = aligned_visual_t.float()
                vis_unit_t = vis_f / torch.clamp(torch.linalg.norm(vis_f, dim=1, keepdim=True), min=1e-8)

                if query_attn_np is not None:
                    query_rel_np = query_attn_np
                else:
                    q_t = probe_hidden[0, query_pool_mask].mean(dim=0).float()
                    q_unit_t = q_t / torch.clamp(torch.linalg.norm(q_t), min=1e-8)
                    query_rel_np = torch.matmul(vis_unit_t, q_unit_t).detach().cpu().numpy().astype(np.float32)

                anc_t = probe_hidden[0, ~visual_mask_t].mean(dim=0).float()
                anc_unit_t = anc_t / torch.clamp(torch.linalg.norm(anc_t), min=1e-8)
                attn_prior_np = (
                    (0.5 * (torch.matmul(vis_unit_t, anc_unit_t) + 1.0))
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                del aligned_visual_t, vis_f, vis_unit_t

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                probe_ms = (time.perf_counter() - t_p0) * 1000.0
                probe_peak_mb = (
                    float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                    if torch.cuda.is_available()
                    else 0.0
                )

                # Zero-copy batch: passes lightweight 1D GPU-precomputed score vectors instead of (N, D) floats.
                batch = MemoryTokenBatch(
                    tokens=dummy_tokens_np,
                    timestamps=timestamps_np,
                    attention_scores=attn_prior_np,
                    action_weights=motion_weights_np,
                    query_attention_scores=query_rel_np,
                    temporal_novelty=aligned_nov_np,
                    max_prior_sim=aligned_max_sim_np,
                )
                probe_state = {
                    "probe_hidden": probe_hidden,
                    "batch": batch,
                    "attn_prior_np": attn_prior_np,
                    "motion_weights_np": motion_weights_np,
                    "query_rel_np": query_rel_np,
                    "aligned_nov_np": aligned_nov_np,
                    "aligned_max_sim_np": aligned_max_sim_np,
                    "probe_ms": probe_ms,
                    "probe_peak_mb": probe_peak_mb,
                }
                return probe_state

            def _get_raw_batch(pstate: dict[str, Any]) -> MemoryTokenBatch:
                nonlocal raw_visual_np
                if "raw_batch" not in pstate:
                    if raw_visual_np is None:
                        raw_visual_np = vis_feats.detach().float().cpu().numpy()
                    pstate["raw_batch"] = MemoryTokenBatch(
                        tokens=raw_visual_np,
                        timestamps=timestamps_np,
                        attention_scores=pstate["attn_prior_np"],
                        action_weights=pstate["motion_weights_np"],
                        query_attention_scores=pstate["query_rel_np"],
                        temporal_novelty=pstate["aligned_nov_np"],
                        max_prior_sim=pstate["aligned_max_sim_np"],
                    )
                return pstate["raw_batch"]

            def _score_logits(logits: Any) -> tuple[str, float, dict[str, float], bool]:
                opt_logits = {
                    letter: float(logits[tok_id].item())
                    for letter, tok_id in option_token_ids.items()
                }
                try:
                    pred_letter, vlm_entropy = extract_option_choice(opt_logits)
                    return pred_letter, vlm_entropy, opt_logits, False
                except ValueError:
                    return "INVALID", 1.0, opt_logits, True

            def _run_prefill(
                keep_mask_np: np.ndarray,
                override_vis: np.ndarray | None = None,
                use_in_flight: bool = False,
            ) -> tuple[str, float, dict[str, float], bool, float, int, float, Any, str]:
                nonlocal warned_inflight_fallback
                keep_t = torch.from_numpy(keep_mask_np).to(device=inputs_embeds.device)
                comp_pos = position_ids[:, :, keep_t] if position_ids.ndim == 3 else position_ids[:, keep_t]
                comp_len = int(keep_t.sum().item())

                if (
                    use_in_flight
                    and override_vis is None
                    and probe_layer > 0
                    and probe_state is not None
                ):
                    try:
                        comp_h = probe_state["probe_hidden"][:, keep_t, :]
                        cache_pos = torch.arange(0, comp_len, device=inputs_embeds.device, dtype=torch.long)
                        if torch.cuda.is_available():
                            torch.cuda.reset_peak_memory_stats()
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        logits, kv_cache_out = _run_layers_from_probe(
                            submods["language_model"],
                            submods["lm_head"],
                            comp_h,
                            comp_pos,
                            probe_layer + 1,
                            past_key_values=None,
                            cache_position=cache_pos,
                            use_cache=True,
                            cache_kwarg_name=cache_kwarg_name,
                        )
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        dec_ms = (time.perf_counter() - t0) * 1000.0
                        peak_mb = (
                            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                            if torch.cuda.is_available()
                            else 0.0
                        )
                        pred_letter, vlm_entropy, opt_logits, is_invalid = _score_logits(logits)
                        return (
                            pred_letter,
                            vlm_entropy,
                            opt_logits,
                            is_invalid,
                            dec_ms,
                            comp_len,
                            peak_mb,
                            kv_cache_out,
                            "in_flight_layer2",
                        )
                    except Exception as exc:
                        if not warned_inflight_fallback:
                            print(
                                f"[cloud][warn] Layer-{probe_layer} in-flight pruning fallback to Layer-0: "
                                f"{type(exc).__name__}: {exc}"
                            )
                            warned_inflight_fallback = True

                comp_embeds = inputs_embeds[:, keep_t, :].clone()
                if override_vis is not None:
                    kept_vis_mask = torch.from_numpy(visual_mask_np[keep_mask_np]).to(device=comp_embeds.device)
                    comp_embeds[0, kept_vis_mask] = torch.from_numpy(override_vis).to(
                        device=comp_embeds.device, dtype=comp_embeds.dtype
                    )
                comp_attn = attention_mask[:, keep_t]

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                lm_out = submods["language_model"](
                    inputs_embeds=comp_embeds,
                    attention_mask=comp_attn,
                    position_ids=comp_pos,
                    use_cache=True,
                )
                last_hidden = lm_out.last_hidden_state[:, -1:, :]
                logits = submods["lm_head"](last_hidden)[0, 0]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dec_ms = (time.perf_counter() - t0) * 1000.0
                peak_mb = (
                    float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                    if torch.cuda.is_available()
                    else 0.0
                )
                pred_letter, vlm_entropy, opt_logits, is_invalid = _score_logits(logits)
                kv_cache_out = getattr(lm_out, "past_key_values", None)
                if kv_cache_out is None:
                    kv_cache_out = getattr(lm_out, "cache", None)
                return (
                    pred_letter,
                    vlm_entropy,
                    opt_logits,
                    is_invalid,
                    dec_ms,
                    int(comp_embeds.shape[1]),
                    peak_mb,
                    kv_cache_out,
                    "layer0_reslice",
                )

            def _crop_kv_cache(past_kv: Any, trim_len: int, keep_prefix_len: int) -> None:
                if trim_len <= 0:
                    return
                try:
                    past_kv.crop(-trim_len)
                except ValueError:
                    past_kv.crop(keep_prefix_len)

            def _run_exact_prefix_recall(
                shared_prefix_len: int,
                trim_len: int,
                suffix_mask_np: np.ndarray,
                past_kv: Any,
                use_in_flight: bool = False,
            ) -> tuple[str, float, dict[str, float], bool, float, int, float]:
                """Crops Pass-1 KV to common prefix and runs Pass-2 suffix in exact causal order."""
                if past_kv is None or not hasattr(past_kv, "crop") or shared_prefix_len <= 0:
                    raise RuntimeError("Exact prefix KV crop unavailable")
                _crop_kv_cache(past_kv, trim_len, shared_prefix_len)

                suffix_t = torch.from_numpy(suffix_mask_np).to(device=inputs_embeds.device)
                suffix_pos = position_ids[:, :, suffix_t] if position_ids.ndim == 3 else position_ids[:, suffix_t]
                suffix_len = int(suffix_t.sum().item())
                total_len = shared_prefix_len + suffix_len
                cache_pos = torch.arange(shared_prefix_len, total_len, device=inputs_embeds.device, dtype=torch.long)

                if use_in_flight and probe_layer > 0 and probe_state is not None:
                    suffix_h = probe_state["probe_hidden"][:, suffix_t, :]
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    logits, _ = _run_layers_from_probe(
                        submods["language_model"],
                        submods["lm_head"],
                        suffix_h,
                        suffix_pos,
                        probe_layer + 1,
                        past_key_values=past_kv,
                        cache_position=cache_pos,
                        use_cache=True,
                        cache_kwarg_name=cache_kwarg_name,
                    )
                else:
                    suffix_embeds = inputs_embeds[:, suffix_t, :]
                    inc_attn = torch.ones((1, total_len), dtype=attention_mask.dtype, device=attention_mask.device)
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    lm_kwargs = {
                        "inputs_embeds": suffix_embeds,
                        "attention_mask": inc_attn,
                        "position_ids": suffix_pos,
                        cache_kwarg_name: past_kv,
                        "cache_position": cache_pos,
                        "use_cache": True,
                    }
                    lm_out = submods["language_model"](**lm_kwargs)
                    last_hidden = lm_out.last_hidden_state[:, -1:, :]
                    logits = submods["lm_head"](last_hidden)[0, 0]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dec2_ms = (time.perf_counter() - t0) * 1000.0
                peak2_mb = (
                    float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                    if torch.cuda.is_available()
                    else 0.0
                )
                pred_letter, vlm_entropy, opt_logits, is_invalid = _score_logits(logits)
                return pred_letter, vlm_entropy, opt_logits, is_invalid, dec2_ms, total_len, peak2_mb

            def _run_append_recall(
                pass1_keep_mask: np.ndarray,
                recalled_vis_indices: np.ndarray,
                past_kv: Any,
                use_in_flight: bool = False,
            ) -> tuple[str, float, dict[str, float], bool, float, int, float]:
                """Approximate append-only recall (keeps Pass-1 visual prefix, appends recalled+tail)."""
                prefix_vis_len = int(np.sum(pass1_keep_mask[: last_vis + 1]))
                tail_len = int(np.sum(pass1_keep_mask[last_vis + 1 :]))
                if past_kv is None or not hasattr(past_kv, "crop") or recalled_vis_indices.size == 0:
                    raise RuntimeError("Incremental KV crop unsupported")

                _crop_kv_cache(past_kv, tail_len, prefix_vis_len)
                delta_mask_np = np.zeros_like(pass1_keep_mask)
                delta_mask_np[vis_pos[recalled_vis_indices]] = True
                delta_mask_np[last_vis + 1 :] = True
                delta_t = torch.from_numpy(delta_mask_np).to(device=inputs_embeds.device)
                delta_pos = position_ids[:, :, delta_t] if position_ids.ndim == 3 else position_ids[:, delta_t]
                delta_len = int(delta_t.sum().item())
                total_len = prefix_vis_len + delta_len
                cache_pos = torch.arange(prefix_vis_len, total_len, device=inputs_embeds.device, dtype=torch.long)

                if use_in_flight and probe_layer > 0 and probe_state is not None:
                    delta_h = probe_state["probe_hidden"][:, delta_t, :]
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    logits, _ = _run_layers_from_probe(
                        submods["language_model"],
                        submods["lm_head"],
                        delta_h,
                        delta_pos,
                        probe_layer + 1,
                        past_key_values=past_kv,
                        cache_position=cache_pos,
                        use_cache=True,
                        cache_kwarg_name=cache_kwarg_name,
                    )
                else:
                    delta_embeds = inputs_embeds[:, delta_t, :]
                    inc_attn = torch.ones((1, total_len), dtype=attention_mask.dtype, device=attention_mask.device)
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    lm_kwargs = {
                        "inputs_embeds": delta_embeds,
                        "attention_mask": inc_attn,
                        "position_ids": delta_pos,
                        cache_kwarg_name: past_kv,
                        "cache_position": cache_pos,
                        "use_cache": True,
                    }
                    lm_out = submods["language_model"](**lm_kwargs)
                    last_hidden = lm_out.last_hidden_state[:, -1:, :]
                    logits = submods["lm_head"](last_hidden)[0, 0]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dec2_ms = (time.perf_counter() - t0) * 1000.0
                peak2_mb = (
                    float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                    if torch.cuda.is_available()
                    else 0.0
                )
                pred_letter, vlm_entropy, opt_logits, is_invalid = _score_logits(logits)
                return pred_letter, vlm_entropy, opt_logits, is_invalid, dec2_ms, total_len, peak2_mb

            zero_probe_methods = (
                "Deconfounded_ZeroProbe",
                "Deconfounded_ZeroProbe_Append",
                "Deconfounded_ZeroProbe_SinglePass",
            )
            full_cached_rec: dict[str, Any] | None = None
            for m_name, compressor in registry.items():
                is_zero_probe = m_name in zero_probe_methods
                uses_probe = m_name not in ("FullMemoryBaseline", "UniformTemporalPruner", *zero_probe_methods)
                allow_inflight = bool(
                    in_flight_prune
                    and uses_probe
                    and m_name != "SimilarityMergePruner"
                    and probe_layer > 0
                )

                for ratio in eval_budgets:
                    if m_name == "FullMemoryBaseline" and full_cached_rec is not None:
                        rec = dict(full_cached_rec, budget_ratio=ratio)
                        metrics_store[(m_name, ratio)].append(rec)
                        pred_f.write(json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
                        continue

                    vit_score_ms = 0.0
                    if uses_probe:
                        pstate = _ensure_probe_state()
                        active_batch = pstate["batch"]
                        probe_ms = pstate["probe_ms"]
                        probe_peak_mb = pstate["probe_peak_mb"]
                    elif is_zero_probe:
                        vstate = _ensure_vit_zero_probe_state()
                        active_batch = vstate["batch"]
                        vit_score_ms = vstate["vit_score_ms"]
                        probe_ms = 0.0
                        probe_peak_mb = vstate["vit_peak_mb"]
                    else:
                        active_batch = minimal_batch
                        probe_ms = 0.0
                        probe_peak_mb = 0.0

                    if m_name == "FullMemoryBaseline":
                        budget = num_vis
                    elif m_name == "Ablation_Fixed15":
                        nominal_b = max(1, int(round(num_vis * ratio)))
                        recall_b = (
                            min(max(1, int(np.floor(nominal_b * 0.25))), max(nominal_b - 1, 0))
                            if nominal_b >= 2
                            else 0
                        )
                        budget = max(1, nominal_b - recall_b)
                    else:
                        budget = max(1, int(round(num_vis * ratio)))

                    t_sel0 = time.perf_counter()
                    if m_name == "SimilarityMergePruner":
                        active_batch = _get_raw_batch(pstate)
                    res = compressor.compress(active_batch, query_embedding=None, budget=budget)
                    pass1_internal_recall = bool(res.recall_triggered)
                    keep_mask = build_keep_mask_from_visual_indices(visual_mask_np, res.kept_indices)
                    override = res.compressed_tokens if m_name == "SimilarityMergePruner" else None
                    select_ms = vit_score_ms + (time.perf_counter() - t_sel0) * 1000.0

                    (
                        pass1_pred,
                        pass1_entropy,
                        pass1_logits,
                        is_invalid1,
                        dec_ms,
                        kv_tokens,
                        peak_mb,
                        past_kv,
                        pruning_mode,
                    ) = _run_prefill(keep_mask, override_vis=override, use_in_flight=allow_inflight)

                    pred_letter = pass1_pred
                    vlm_entropy = pass1_entropy
                    pass2_logits: dict[str, float] | None = None
                    is_invalid = is_invalid1
                    pass1_kept_count = res.kept_count
                    pass2_added_count = 0
                    pass2_triggered = False
                    recall_path = "none"
                    fallback_kv_measured: tuple[int, int] | None = None

                    should_trigger_pass2 = False
                    ext_unc_arg = pass1_entropy
                    if isinstance(compressor, DeconfoundedMemoryCompressor) and compressor.use_uncertainty_recall:
                        if m_name == "Ablation_RandomRecall" and not res.recall_triggered:
                            digest = hashlib.sha256(f"{item['question_id']}:{ratio}".encode("utf-8")).digest()
                            u_rand = int.from_bytes(digest[:4], "little") / float(2**32)
                            should_trigger_pass2 = u_rand < 0.383
                            ext_unc_arg = 1.0
                        elif not res.recall_triggered and not is_invalid1 and pass1_entropy > compressor.uncertainty_threshold:
                            should_trigger_pass2 = True

                    if should_trigger_pass2:
                        t_sel2 = time.perf_counter()
                        res2 = compressor.compress(
                            active_batch,
                            query_embedding=None,
                            budget=budget,
                            external_uncertainty=ext_unc_arg,
                        )
                        select_ms += (time.perf_counter() - t_sel2) * 1000.0

                        if res2.kept_count > res.kept_count:
                            pass2_triggered = True
                            pass2_added_count = int(res2.kept_count - res.kept_count)
                            recalled_extra = np.setdiff1d(res2.kept_indices, res.kept_indices)
                            keep_mask2 = build_keep_mask_from_visual_indices(visual_mask_np, res2.kept_indices)
                            use_inf2 = pruning_mode == "in_flight_layer2"

                            if m_name in ("Deconfounded_AppendRecall", "Deconfounded_ZeroProbe_Append"):
                                try:
                                    (
                                        pred_letter,
                                        vlm_entropy,
                                        pass2_logits,
                                        is_invalid,
                                        dec2_ms,
                                        kv_tokens,
                                        peak_mb2,
                                    ) = _run_append_recall(
                                        keep_mask, recalled_extra, past_kv, use_in_flight=use_inf2
                                    )
                                    recall_path = "approx_append"
                                except Exception as exc:
                                    if not warned_inc_fallback:
                                        print(
                                            f"[cloud][warn] Append recall fallback: "
                                            f"{type(exc).__name__}: {exc}"
                                        )
                                        warned_inc_fallback = True
                                    (
                                        pred_letter,
                                        vlm_entropy,
                                        pass2_logits,
                                        is_invalid,
                                        dec2_ms,
                                        kv_tokens,
                                        peak_mb2,
                                        past_kv2,
                                        _,
                                    ) = _run_prefill(keep_mask2, use_in_flight=use_inf2)
                                    fallback_kv_measured = _measure_kv_cache_bytes(past_kv2)
                                    del past_kv2
                                    recall_path = "exact_full_recompute"
                            else:
                                shared_prefix_len, trim_len, suffix_mask = compute_exact_recall_prefix_plan(
                                    keep_mask, keep_mask2
                                )
                                if shared_prefix_len > 0 and past_kv is not None and hasattr(past_kv, "crop"):
                                    try:
                                        (
                                            pred_letter,
                                            vlm_entropy,
                                            pass2_logits,
                                            is_invalid,
                                            dec2_ms,
                                            kv_tokens,
                                            peak_mb2,
                                        ) = _run_exact_prefix_recall(
                                            shared_prefix_len,
                                            trim_len,
                                            suffix_mask,
                                            past_kv,
                                            use_in_flight=use_inf2,
                                        )
                                        recall_path = "exact_prefix_reuse"
                                    except Exception as exc:
                                        if not warned_inc_fallback:
                                            print(
                                                f"[cloud][warn] Exact prefix KV recall fallback: "
                                                f"{type(exc).__name__}: {exc}"
                                            )
                                            warned_inc_fallback = True
                                        (
                                            pred_letter,
                                            vlm_entropy,
                                            pass2_logits,
                                            is_invalid,
                                            dec2_ms,
                                            kv_tokens,
                                            peak_mb2,
                                            past_kv2,
                                            _,
                                        ) = _run_prefill(keep_mask2, use_in_flight=use_inf2)
                                        fallback_kv_measured = _measure_kv_cache_bytes(past_kv2)
                                        del past_kv2
                                        recall_path = "exact_full_recompute"
                                else:
                                    (
                                        pred_letter,
                                        vlm_entropy,
                                        pass2_logits,
                                        is_invalid,
                                        dec2_ms,
                                        kv_tokens,
                                        peak_mb2,
                                        past_kv2,
                                        _,
                                    ) = _run_prefill(keep_mask2, use_in_flight=use_inf2)
                                    fallback_kv_measured = _measure_kv_cache_bytes(past_kv2)
                                    del past_kv2
                                    recall_path = "exact_full_recompute"

                            dec_ms += dec2_ms
                            peak_mb = max(peak_mb, peak_mb2)
                            res = res2
                    if fallback_kv_measured is not None:
                        kv_bytes, kv_layers_populated = fallback_kv_measured
                    else:
                        kv_bytes, kv_layers_populated = _measure_kv_cache_bytes(past_kv)
                    del past_kv

                    if is_invalid:
                        invalid_logit_count += 1
                    post_vit_ms = probe_ms + select_ms + dec_ms
                    cold_request_ms = io_prep_ms + vision_encode_ms + post_vit_ms
                    peak_vram_mb = max(probe_peak_mb, peak_mb) if (uses_probe or is_zero_probe) else peak_mb
                    request_peak_vram_mb = max(prep_peak_vram_mb, peak_vram_mb)
                    kv_mib = float(kv_bytes) / (1024.0 * 1024.0)
                    total_kv_saving = estimate_total_kv_saving(full_seq_len, kv_tokens)
                    correct = 0.0 if is_invalid else float(pred_letter == item["answer"])

                    rec = {
                        "question_id": item["question_id"],
                        "video_id": item["video_id"],
                        "duration": item["duration"],
                        "method": m_name,
                        "budget_ratio": ratio,
                        "answer": item["answer"],
                        "pred": pred_letter,
                        "correct": correct,
                        "non_finite_logits": is_invalid,
                        "pass1_pred": pass1_pred,
                        "pass1_entropy": pass1_entropy,
                        "pass1_logits": pass1_logits,
                        "pass2_logits": pass2_logits,
                        "vlm_entropy": vlm_entropy,
                        "recall_path": recall_path,
                        "pruning_mode": pruning_mode,
                        "io_prep_ms": io_prep_ms,
                        "vision_encode_ms": vision_encode_ms,
                        "probe_ms": probe_ms,
                        "select_ms": select_ms,
                        "decoder_ms": dec_ms,
                        "post_vit_ms": post_vit_ms,
                        "end_to_end_ms": post_vit_ms,
                        "cold_request_ms": cold_request_ms,
                        "ttft_ms": dec_ms,
                        "full_seq_len": full_seq_len,
                        "kv_tokens": kv_tokens,
                        "kv_bytes": kv_bytes,
                        "kv_mib": kv_mib,
                        "kv_layers_populated": kv_layers_populated,
                        "total_kv_saving_ratio": total_kv_saving,
                        "kept_visual_tokens": res.kept_count,
                        "pass1_kept_count": pass1_kept_count,
                        "pass2_added_count": pass2_added_count,
                        "original_visual_tokens": res.original_count,
                        "compression_ratio": res.compression_ratio,
                        "kv_saving_ratio": total_kv_saving,
                        "peak_vram_mb": peak_vram_mb,
                        "request_peak_vram_mb": request_peak_vram_mb,
                        "recall_triggered": bool(pass1_internal_recall or pass2_triggered),
                        "internal_recall_triggered": pass1_internal_recall,
                        "external_pass2_triggered": bool(pass2_triggered),
                        "timestamp_fallback": ts_fallback,
                    }
                    if m_name == "FullMemoryBaseline":
                        full_cached_rec = rec
                    metrics_store[(m_name, ratio)].append(rec)
                    pred_f.write(
                        json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n"
                    )

            if probe_state is not None:
                del probe_state
            if vit_state is not None:
                del vit_state
            del vis_feats, inputs_embeds, attention_mask, position_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if (q_idx + 1) % 5 == 0 or q_idx + 1 == len(items):
                print(f"[cloud] Processed {q_idx + 1}/{len(items)} questions")

    full_rows = metrics_store.get(("FullMemoryBaseline", primary_ratio), [])
    full_times = {
        key: float(np.mean([r[key] for r in full_rows]))
        for key in ("end_to_end_ms", "decoder_ms", "cold_request_ms") if full_rows
    }

    primary_records: list[dict[str, Any]] = []
    by_budget: dict[str, dict[str, float]] = {}
    for b in eval_budgets:
        by_budget[str(b)] = {
            m_name: float(np.mean([r["correct"] for r in metrics_store[(m_name, b)]]))
            for m_name in registry
        }

    for m_name in registry:
        recs = metrics_store[(m_name, primary_ratio)]
        auabc: float | None
        if m_name == "FullMemoryBaseline":
            auabc = None
        else:
            auabc = compute_auabc(
                list(budget_ratios),
                [float(np.mean([r["correct"] for r in metrics_store[(m_name, b)]])) for b in budget_ratios],
            )
        mean_dec = float(np.mean([r["decoder_ms"] for r in recs]))
        e2e_arr = np.array([r["end_to_end_ms"] for r in recs], dtype=np.float64)
        cold_arr = np.array([r["cold_request_ms"] for r in recs], dtype=np.float64)
        mean_e2e = float(np.mean(e2e_arr))
        mean_cold = float(np.mean(cold_arr))
        primary_records.append(
            {
                "method": m_name,
                "budget_ratio": primary_ratio,
                "accuracy": float(np.mean([r["correct"] for r in recs])),
                "compression_ratio": float(np.mean([r["compression_ratio"] for r in recs])),
                "total_kv_saving_ratio": float(np.mean([r["total_kv_saving_ratio"] for r in recs])),
                "kv_saving_ratio": float(np.mean([r["total_kv_saving_ratio"] for r in recs])),
                "mean_kv_mib": float(np.mean([r["kv_mib"] for r in recs])),
                "prefill_flops_reduction": float(
                    np.mean(
                        [
                            estimate_prefill_flops_reduction(
                                r["original_visual_tokens"], r["kept_visual_tokens"]
                            )
                            for r in recs
                        ]
                    )
                ),
                "decoder_ms": mean_dec,
                "dec_speedup": full_times["decoder_ms"] / max(mean_dec, 1e-6) if full_rows else None,
                "end_to_end_ms": mean_e2e,
                "post_vit_p50_ms": float(np.percentile(e2e_arr, 50)),
                "post_vit_p95_ms": float(np.percentile(e2e_arr, 95)),
                "cold_request_ms": mean_cold,
                "cold_p50_ms": float(np.percentile(cold_arr, 50)),
                "cold_p95_ms": float(np.percentile(cold_arr, 95)),
                "cold_speedup": full_times["cold_request_ms"] / max(mean_cold, 1e-6) if full_rows else None,
                "ttft_ms": mean_dec,
                "speedup": full_times["end_to_end_ms"] / max(mean_e2e, 1e-6) if full_rows else None,
                "peak_vram_mb": float(np.max([r["peak_vram_mb"] for r in recs])),
                "request_peak_vram_mb": float(np.max([r["request_peak_vram_mb"] for r in recs])),
                "auabc": auabc,
                "recall_trigger_rate": float(np.mean([r["recall_triggered"] for r in recs])),
            }
        )

    if full_rows:
        pareto_records = compute_pareto_summary(primary_records)
    else:
        pareto_records = [dict(row, is_pareto_optimal=None) for row in primary_records]

    stats_comparisons: dict[str, Any] = {}
    if ("DeconfoundedMemoryCompressor", primary_ratio) in metrics_store:
        ours_recs = metrics_store[("DeconfoundedMemoryCompressor", primary_ratio)]
        ours_scores = [r["correct"] for r in ours_recs]
        group_ids = [r["video_id"] for r in ours_recs]
        for base_name in registry:
            if base_name == "DeconfoundedMemoryCompressor":
                continue
            base_scores = [r["correct"] for r in metrics_store[(base_name, primary_ratio)]]
            stats_comparisons[f"Deconfounded_vs_{base_name}"] = {
                "bootstrap": grouped_paired_bootstrap(group_ids, ours_scores, base_scores),
                "mcnemar": exact_mcnemar_pvalue(
                    [x > 0.5 for x in ours_scores],
                    [x > 0.5 for x in base_scores],
                ),
            }

    durations_present = sorted({str(it.get("duration", "unknown")).lower() for it in items})
    by_duration: dict[str, dict[str, Any]] = {}
    for dur in durations_present:
        dur_methods: dict[str, float] = {}
        n_dur = 0
        for m_name in registry:
            drecs = [r for r in metrics_store[(m_name, primary_ratio)] if str(r.get("duration", "")).lower() == dur]
            if drecs:
                n_dur = len(drecs)
                dur_methods[m_name] = float(np.mean([r["correct"] for r in drecs]))
        if dur_methods:
            by_duration[dur] = {"num_videos": len({it["video_id"] for it in items if it["duration"] == dur}), "num_questions": n_dur, "accuracy": dur_methods}

    summary = {
        "mode": "cloud",
        "model": model_name,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "probe_layer": probe_layer,
        "in_flight_prune": in_flight_prune,
        "question_only_query": question_only_query,
        "invalid_logit_count": invalid_logit_count,
        "speedup_reference": "FullMemoryBaseline" if full_rows else None,
        "timing_definition": "end_to_end_ms = post_vit_ms; cold_request_ms is the sum of timed stages; ttft_ms = decoder_ms. Cache-hit latency was not measured.",
        "num_questions": len(items),
        "num_videos": len({it["video_id"] for it in items}),
        "primary_budget_ratio": primary_ratio,
        "budget_ratios": list(budget_ratios),
        "methods": pareto_records,
        "by_budget": by_budget,
        "by_duration": by_duration,
        "paired_statistics": stats_comparisons,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    md_lines = [
        "# Video-MME Cloud GPU Evaluation Report",
        "",
        f"- Model: `{model_name}` (`{dtype_name}`), `probe_layer={probe_layer}`, `in_flight_prune={in_flight_prune}`",
        f"- Questions: `{len(items)}` across `{summary['num_videos']}` independent videos (`manifest_sha256={manifest_sha256[:12]}`)",
        f"- Primary Budget Ratio: `{primary_ratio:.0%}` (AUABC grid: `{list(budget_ratios)}`)",
        "",
        "## 1. Main Comparison (3D Pareto: Accuracy × Vis. Del. × Post-ViT Speedup)",
        "",
        "| Method | Acc ↑ | Vis. Del. ↑ | Sequence length reduction ↑ | KV (MiB) ↓ | Dec. (ms) ↓ | Post-ViT (ms) ↓ | Post-ViT Spd ↑ | Timed stage sum (ms) ↓ | Stage sum speedup ↑ | Stage peak allocated (MiB) ↓ | Recall % | AUABC ↑ | Pareto |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in pareto_records:
        star = "YES" if r["is_pareto_optimal"] else "-"
        auabc_str = "-" if r["auabc"] is None else f"{r['auabc']:.3f}"
        speed = "-" if r["speedup"] is None else f"{r['speedup']:.2f}x"
        cold_speed = "-" if r["cold_speedup"] is None else f"{r['cold_speedup']:.2f}x"
        md_lines.append(
            f"| `{r['method']}` | {r['accuracy']:.3f} | {r['compression_ratio']:.1%} | "
            f"{r['total_kv_saving_ratio']:.1%} | {r['mean_kv_mib']:.2f} | {r['decoder_ms']:.2f} | "
            f"{r['end_to_end_ms']:.2f} | {speed} | {r['cold_request_ms']:.2f} | "
            f"{cold_speed} | {r['request_peak_vram_mb']:.1f} | "
            f"{r['recall_trigger_rate']:.1%} | {auabc_str} | {star} |"
        )

    if stats_comparisons:
        md_lines.extend(
            [
                "",
                "## 2. Video-Grouped Paired Significance (vs Baselines)",
                "",
                "| Comparison | Mean ΔAcc | 95% Bootstrap CI | Perm. p-value | McNemar p-value |",
                "|---|---:|---|---:|---:|",
            ]
        )
        for cname, cval in stats_comparisons.items():
            bs = cval["bootstrap"]
            mc = cval["mcnemar"]
            md_lines.append(
                f"| `{cname}` | {bs['mean_delta']:+.3f} | "
                f"[{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}] | {bs['p_value']:.4f} | {mc['p_value']:.4f} |"
            )

    if len(by_duration) > 1:
        dur_headers = [
            f"{d} ({by_duration[d]['num_videos']}v/{by_duration[d]['num_questions']}q)"
            for d in by_duration
        ]
        md_lines.extend(
            [
                "",
                "## 3. Accuracy by Video Duration (Primary Budget)",
                "",
                "| Method | " + " | ".join(dur_headers) + " |",
                "|---|" + "|".join(["---:"] * len(dur_headers)) + "|",
            ]
        )
        for m_name in registry:
            vals = [f"{by_duration[d]['accuracy'].get(m_name, 0.0):.3f}" for d in by_duration]
            md_lines.append(f"| `{m_name}` | " + " | ".join(vals) + " |")

    (out_dir / "RESULTS.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary
