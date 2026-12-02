"""Patch-Level Spatial Causal Debiasing (PatchCausal-GLA) for Open-Set Product VLM.

Extracts spatially aligned local patch embeddings from frozen CLIP ViT in a single
forward pass (using last-layer Value projection, following MaskCLIP / ClearCLIP),
suppresses human/scene confounder patches, aggregates Top-K de-confounded foreground
patches, and subtracts counterfactual background patch bias before Open-Set GLA.

No external segmentation model (u2netp) is required at inference time.
"""
from dataclasses import dataclass
import numpy as np


# Pure non-body environmental background confounder prototypes.
# Intentionally excludes face/skin/hair/hand so worn accessories (earrings/glasses/ring)
# adjacent to body parts are never suppressed as confounders.
PATCH_CONFOUNDER_PROMPTS = [
    "an indoor wall, floor, or ceiling",
    "indoor furniture, sofa, or room background",
    "an outdoor street, sidewalk, or asphalt road",
    "outdoor trees, grass, sky, or buildings",
    "a wooden table, shelf, or studio backdrop",
    "a plain white or gray studio background",
    "a museum display case or glass shelf",
    "blurred background scenery",
]


@dataclass(frozen=True)
class PatchCausalConfig:
    alpha_loc: float = 0.45       # weight of de-confounded Top-K local patch score
    beta_conf: float = 0.15       # mild environmental confounder suppression inside patch ranking
    beta_bg: float = 0.10         # counterfactual background patch bias subtraction (TDE)
    top_k: int = 8                # number of top de-confounded local patches per class
    patch_temp: float = 0.05      # temperature for soft Top-K patch aggregation
    bg_ratio: float = 0.25        # top fraction of high-confounder patches for counterfactual bg
    logit_scale: float = 100.0
    other_alpha_loc: float = 0.45 # symmetric local blending for 'other' reference prompt


def _unit_np(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def extract_clearclip_patch_features(clip_model, pixel_values):
    """Single-pass extraction of L2-normalized (cls_emb [B, D], patch_embs [B, M, D]).

    Uses the MaskCLIP/ClearCLIP last-layer Value-projection path so local patch tokens
    preserve sharp spatial localization without Q-K global mixing, while `cls_emb`
    matches standard `clip_model.get_image_features` exactly.
    """
    import torch
    import torch.nn.functional as F

    vision = clip_model.vision_model
    hidden_states = vision.embeddings(pixel_values)
    hidden_states = vision.pre_layrnorm(hidden_states)

    layers = vision.encoder.layers
    for layer in layers[:-1]:
        out = layer(hidden_states, attention_mask=None, causal_attention_mask=None)
        hidden_states = out[0] if isinstance(out, tuple) else out

    # Standard last layer for exact global CLS embedding
    last_layer = layers[-1]
    last_out = last_layer(hidden_states, attention_mask=None, causal_attention_mask=None)
    last_hidden = last_out[0] if isinstance(last_out, tuple) else last_out
    cls_pooled = vision.post_layernorm(last_hidden[:, 0, :])
    cls_emb = F.normalize(clip_model.visual_projection(cls_pooled).float(), dim=-1)

    # ClearCLIP / MaskCLIP spatially-aligned patch projection (skip Q-K mixing on last block)
    normed = last_layer.layer_norm1(hidden_states[:, 1:, :])
    v = last_layer.self_attn.v_proj(normed)
    v = last_layer.self_attn.out_proj(v)
    patch_proj = clip_model.visual_projection(vision.post_layernorm(v))
    patch_embs = F.normalize(patch_proj.float(), dim=-1)
    return cls_emb, patch_embs


def _group_max(sims, prompt_offsets):
    return np.maximum.reduceat(sims, prompt_offsets[:-1], axis=-1)


def zero_shot_control_logits(global_result, local_result, weights):
    """Factorial frozen controls. Apply the same b = -gamma_zs log(pi_zs) after fusion.

    The two alpha settings have identical prior strength. Only known logits receive b.
    """
    gamma = float(weights.get("gamma_zs", 0.5))
    prior = np.asarray(weights.get("prior_zs"), dtype=np.float64)
    n_known = global_result["z_known"].shape[1]
    if prior.shape != (n_known,) or not np.isfinite(prior).all() or (prior < 0).any() or not prior.any():
        raise ValueError("Expected a finite source zero-shot prior with one entry per known class")
    adjustment = -gamma * np.log(np.clip(prior, 1e-6, None))
    for name, result in (("global", global_result), ("local", local_result)):
        yield f"zs-{name}-no-prior", result["z_known"], result["z_other"]
        yield f"zs-{name}-source-prior", result["z_known"] + adjustment, result["z_other"]


def compute_patch_causal_logits(
    cls_embs,
    patch_embs,
    text_embeds,
    confounder_embeds,
    prompt_offsets,
    known_idx,
    other_idx,
    config=PatchCausalConfig(),
):
    """Compute Patch-Level Spatial Causal TDE logits from global + local patch embeddings.

    Args:
        cls_embs:          [N, D] L2-normalized global CLS embeddings
        patch_embs:        [N, M, D] L2-normalized spatially-aligned patch embeddings
        text_embeds:       [P, D] L2-normalized category prompt embeddings
        confounder_embeds: [C, D] L2-normalized human/scene confounder embeddings
        prompt_offsets:    category slice offsets of length (K + 2)
        known_idx:         list of known category indices (length K)
        other_idx:         integer index of 'other' reference category
        config:            PatchCausalConfig

    Returns:
        dict with 'z_known' [N, K], 'z_other' [N], 'cos_global' [N, K+1], 'cos_local' [N, K+1]
    """
    cls_embs = _unit_np(np.asarray(cls_embs, dtype=np.float32))
    patch_embs = _unit_np(np.asarray(patch_embs, dtype=np.float32))
    text_embeds = _unit_np(np.asarray(text_embeds, dtype=np.float32))
    confounder_embeds = _unit_np(np.asarray(confounder_embeds, dtype=np.float32))
    offsets = np.asarray(prompt_offsets, dtype=np.int64)

    n, m, _ = patch_embs.shape
    # 1. Global CLS category cosine similarities: [N, K+1]
    cos_global = _group_max(cls_embs @ text_embeds.T, offsets)

    # 2. Local patch-to-category similarities: [N, M, K+1]
    patch_text_sims = np.einsum("nmd,pd->nmp", patch_embs, text_embeds, optimize=True)
    s_patch = _group_max(patch_text_sims, offsets)  # [N, M, K+1]

    # 3. Local patch-to-confounder activation: [N, M]
    conf_sims = np.einsum("nmd,cd->nmc", patch_embs, confounder_embeds, optimize=True)
    c_patch = np.max(conf_sims, axis=-1)  # [N, M]

    # 4. De-confounded patch ranking & Top-K soft aggregation for known classes
    s_known = s_patch[:, :, known_idx]  # [N, M, K]
    r_known = s_known - float(config.beta_conf) * c_patch[:, :, None]  # [N, M, K]

    k_top = max(1, min(int(config.top_k), m))
    # Partition indices of Top-K de-confounded patches per sample and per class
    top_idx = np.argpartition(r_known, m - k_top, axis=1)[:, m - k_top :, :]  # [N, k_top, K]
    n_grid = np.arange(n)[:, None, None]
    k_grid = np.arange(len(known_idx))[None, None, :]
    top_r = r_known[n_grid, top_idx, k_grid]  # [N, k_top, K]
    top_s = s_known[n_grid, top_idx, k_grid]  # [N, k_top, K]

    temp = max(float(config.patch_temp), 1e-4)
    shifted = (top_r - np.max(top_r, axis=1, keepdims=True)) / temp
    weights = np.exp(shifted)
    weights = weights / np.sum(weights, axis=1, keepdims=True)
    patch_score_known = np.sum(weights * top_s, axis=1)  # [N, K]

    # Top-K local score for 'other' reference prompt (no confounder subtraction)
    s_other = s_patch[:, :, other_idx]  # [N, M]
    top_o_idx = np.argpartition(s_other, m - k_top, axis=1)[:, m - k_top :]
    top_o = np.take_along_axis(s_other, top_o_idx, axis=1)
    patch_score_other = np.mean(top_o, axis=1)  # [N]

    # 5. Counterfactual background patch bias z_tilde_bg from top high-confounder patches
    n_bg = max(1, int(round(m * float(config.bg_ratio))))
    bg_idx = np.argpartition(c_patch, m - n_bg, axis=1)[:, m - n_bg :]  # [N, n_bg]
    bg_s = s_known[np.arange(n)[:, None], bg_idx, :]  # [N, n_bg, K]
    z_bg = float(config.logit_scale) * np.mean(bg_s, axis=1)  # [N, K]
    z_bg_centered = z_bg - np.mean(z_bg, axis=-1, keepdims=True)

    # 6. Global-Local Spatial Causal TDE fusion
    scale = float(config.logit_scale)
    a_loc = float(config.alpha_loc)
    z_global_k = scale * cos_global[:, known_idx]
    z_local_k = scale * patch_score_known
    z_known = (1.0 - a_loc) * z_global_k + a_loc * z_local_k - float(config.beta_bg) * z_bg_centered

    a_oth = float(config.other_alpha_loc)
    z_other = scale * ((1.0 - a_oth) * cos_global[:, other_idx] + a_oth * patch_score_other)

    cos_local = np.zeros_like(cos_global)
    cos_local[:, known_idx] = patch_score_known
    cos_local[:, other_idx] = patch_score_other
    return {
        "z_known": z_known.astype(np.float64),
        "z_other": z_other.astype(np.float64),
        "cos_global": cos_global.astype(np.float32),
        "cos_local": cos_local.astype(np.float32),
    }
