"""C70: single-pass in-flight causal-log-lift visual pruning (L_prune in {2, 7, 14}, B=512).

Moves from 2-pass pre-prefill probing (capped at 43-45.8% across C64-C69) to single-pass
in-flight pruning inside Qwen2.5-VL-7B: run full-resolution tokens through layers 0..L_prune,
prune visual tokens to B=512 preserving exact 3D mRoPE position embeddings, and run layers
L_prune+1..27 on only 512 visual tokens.

At each depth L in {2, 7, 14}, compares:
  - fastv_raw_L{L}:  standard FastV (top-512 tokens by raw last-token attention)
  - causal_tok_L{L}: token-level log(a_q + eps) - log(a_blind + eps) top-512
  - causal_fg_L{L}:  grid-level causal log-lift NMS(4) top-8 + core=256 + 8x32 fg_priority
"""
import numpy as np

from research.visual_memory import c64_design, c66_design, c67_design

SEED = 70
BUDGET = 512
CORE_BUDGET = 256
KEYFRAMES = 8
PER_KEYFRAME = 32
LOG_EPS = c67_design.LOG_EPS
PRUNE_LAYERS = (2, 7, 14)
BLIND_PROMPT = c67_design.BLIND_PROMPT

CAUSAL_ARMS = tuple(
    arm for layer in PRUNE_LAYERS for arm in (f"causal_tok_L{layer}", f"causal_fg_L{layer}")
)
ARMS = (
    "full",
    "stc_512",
    *(
        arm
        for layer in PRUNE_LAYERS
        for arm in (f"fastv_raw_L{layer}", f"causal_tok_L{layer}", f"causal_fg_L{layer}")
    ),
)

credit = c64_design.credit
select_top_k_nms = c66_design.select_top_k_nms
log_grid_attention = c67_design.log_grid_attention


def select_inflight_indices(
    q_tok_attn: np.ndarray,
    b_tok_attn: np.ndarray,
    core_256: np.ndarray,
    fg_priority: np.ndarray,
    width: int,
    budget: int = BUDGET,
) -> tuple[dict[str, np.ndarray], list[int]]:
    """Return pruned visual indices for fastv_raw, causal_tok, and causal_fg at one layer."""
    expected_n = 256 * width
    q_arr = np.asarray(q_tok_attn, dtype=np.float64)
    b_arr = np.asarray(b_tok_attn, dtype=np.float64)
    if q_arr.shape != (expected_n,) or b_arr.shape != (expected_n,):
        raise ValueError(f"Expected attention shape ({expected_n},), got {q_arr.shape} and {b_arr.shape}")
    if not np.isfinite(q_arr).all() or not np.isfinite(b_arr).all():
        raise ValueError("Non-finite token attention")
    if float(q_arr.min()) < -1e-12 or float(b_arr.min()) < -1e-12:
        raise ValueError("Negative token attention")

    q_pos = np.maximum(q_arr, 0.0)
    b_pos = np.maximum(b_arr, 0.0)

    # 1. FastV baseline: raw last-token attention top-B
    fastv_idx = np.sort(np.argsort(-q_pos, kind="stable")[:budget]).astype(np.int64)

    # 2. Token-level causal log-lift: log(a_q + eps) - log(a_blind + eps) top-B
    delta_tok = np.log(q_pos + LOG_EPS) - np.log(b_pos + LOG_EPS)
    causal_tok_idx = np.sort(np.argsort(-delta_tok, kind="stable")[:budget]).astype(np.int64)

    # 3. Structured grid-level causal log-lift + core=256 + 8x32 fg_priority
    q_grid = q_pos.reshape(256, width).sum(axis=1)
    b_grid = b_pos.reshape(256, width).sum(axis=1)
    delta_grid = log_grid_attention(q_grid, eps=LOG_EPS) - log_grid_attention(b_grid, eps=LOG_EPS)
    keys = select_top_k_nms(delta_grid, k=KEYFRAMES, min_sep=4)
    causal_fg_idx = c64_design.pack_budget(
        keys, np.asarray(core_256, dtype=np.int64), width, np.asarray(fg_priority, dtype=float), PER_KEYFRAME
    ).astype(np.int64, copy=False)

    out = {
        "fastv_raw": fastv_idx,
        "causal_tok": causal_tok_idx,
        "causal_fg": causal_fg_idx,
    }
    for name, idx in out.items():
        if (
            len(idx) != budget
            or not np.all(np.diff(idx) > 0)
            or int(idx[0]) < 0
            or int(idx[-1]) >= expected_n
        ):
            raise ValueError(f"Invalid pruned indices for {name}")
    return out, keys
