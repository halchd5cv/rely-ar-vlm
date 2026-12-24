"""C68: unblurred sparse-foreground cross-attention log-ratio (alpha=1.0) + fg_priority (B=512).

Combines the three levers verified in C67:
  1. Unblurred native visual tokens instead of mean-pooled tokens (eliminates early-sink collapse);
  2. Pure log-ratio causal TDE (alpha=1.00) to remove the residual tail recency bias seen at alpha=0.65;
  3. Intra-frame foreground novelty repacking (fg_priority) instead of mean-cosine priority.
"""
import numpy as np

from research.visual_memory import c64_design, c66_design, c67_design

SEED = 68
BUDGET = 512
CORE_BUDGET = 256
KEYFRAMES = 8
PER_KEYFRAME = 32
ALPHA_65 = 0.65
ALPHA_10 = 1.0
LOG_EPS = c67_design.LOG_EPS
ATTN_LAYERS = c67_design.ATTN_LAYERS
BLIND_PROMPT = c67_design.BLIND_PROMPT

PRACTICAL_ARMS = (
    "attn_fg512_tde65_fg_512",
    "attn_fg512_tde10_512",
    "attn_fg512_tde10_fg_512",
    "attn_stc512_tde10_fg_512",
    "attn_fg1024_tde10_fg_512",
)
ARMS = (
    "full",
    "uniform_512",
    "stc_512",
    *PRACTICAL_ARMS,
    "attn_full_tde65_512",
    "attn_full_tde10_512",
    "attn_full_tde10_fg_512",
)

credit = c64_design.credit
select_top_k_nms = c66_design.select_top_k_nms
log_grid_attention = c67_design.log_grid_attention


def select_per_grid_topk(fg_priority: np.ndarray, width: int, k_per_grid: int) -> np.ndarray:
    """Select top k_per_grid unblurred native tokens per temporal grid (strictly sorted)."""
    if k_per_grid <= 0 or k_per_grid > width:
        raise ValueError(f"Invalid k_per_grid={k_per_grid} for width={width}")
    prio = np.asarray(fg_priority, dtype=np.float64)
    if prio.shape != (256 * width,):
        raise ValueError(f"Expected length {256 * width}, got {prio.shape}")
    grid_prio = prio.reshape(256, width)
    top_local = np.argsort(-grid_prio, axis=1, kind="stable")[:, :k_per_grid]
    offsets = (np.arange(256, dtype=np.int64) * width)[:, None]
    idx = np.sort((offsets + top_local.astype(np.int64)).ravel())
    expected = 256 * k_per_grid
    if (
        len(idx) != expected
        or not np.all(np.diff(idx) > 0)
        or int(idx[0]) < 0
        or int(idx[-1]) >= 256 * width
    ):
        raise ValueError(f"Invalid per-grid top-k indices for k={k_per_grid}")
    return idx


def masks_from_salience(
    plan: dict,
    qid: str,
) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Build all 11 C68 masks at B=512 (core=256 + 8x32) from precomputed salience vectors."""
    priority = np.asarray(plan["priority"], dtype=float)
    fg_priority = np.asarray(plan["fg_priority"], dtype=float)
    if priority.shape != fg_priority.shape:
        raise ValueError(f"priority shape mismatch: {priority.shape} vs {fg_priority.shape}")
    width = len(priority) // 256
    core = np.asarray(plan["core_256"], dtype=np.int64)
    stc_512 = np.asarray(plan["stc_512"], dtype=np.int64)
    stc_present = np.unique(stc_512 // width)

    def _log_delta(probe: str, alpha: float) -> np.ndarray:
        lq = log_grid_attention(plan["salience"][probe][qid])
        lb = log_grid_attention(plan["salience"][probe]["blind"])
        return lq - float(alpha) * lb

    fg512_k65 = select_top_k_nms(_log_delta("fg512_attn", ALPHA_65), k=KEYFRAMES, min_sep=4)
    fg512_k10 = select_top_k_nms(_log_delta("fg512_attn", ALPHA_10), k=KEYFRAMES, min_sep=4)
    stc512_k10 = select_top_k_nms(
        _log_delta("stc512_attn", ALPHA_10), k=KEYFRAMES, min_sep=4, candidates=stc_present
    )
    fg1024_k10 = select_top_k_nms(_log_delta("fg1024_attn", ALPHA_10), k=KEYFRAMES, min_sep=4)
    full_k65 = select_top_k_nms(_log_delta("full_attn", ALPHA_65), k=KEYFRAMES, min_sep=4)
    full_k10 = select_top_k_nms(_log_delta("full_attn", ALPHA_10), k=KEYFRAMES, min_sep=4)

    keys = {
        "attn_fg512_tde65_fg_512": fg512_k65,
        "attn_fg512_tde10_512": fg512_k10,
        "attn_fg512_tde10_fg_512": list(fg512_k10),
        "attn_stc512_tde10_fg_512": stc512_k10,
        "attn_fg1024_tde10_fg_512": fg1024_k10,
        "attn_full_tde65_512": full_k65,
        "attn_full_tde10_512": full_k10,
        "attn_full_tde10_fg_512": list(full_k10),
    }

    result = {
        "full": np.arange(len(priority), dtype=np.int64),
        "uniform_512": np.asarray(plan["uniform_512"], dtype=np.int64),
        "stc_512": stc_512,
    }
    for name, klist in keys.items():
        if len(klist) != KEYFRAMES or len(set(klist)) != KEYFRAMES:
            raise ValueError(f"Expected {KEYFRAMES} unique keyframes for {name}, got {klist}")
        prio = fg_priority if name.endswith("_fg_512") else priority
        result[name] = c64_design.pack_budget(klist, core, width, prio, PER_KEYFRAME).astype(
            np.int64, copy=False
        )

    for name, idx in result.items():
        expected = len(priority) if name == "full" else BUDGET
        if (
            len(idx) != expected
            or not np.all(np.diff(idx) > 0)
            or int(idx[0]) < 0
            or int(idx[-1]) >= len(priority)
        ):
            raise ValueError(f"Invalid mask for {name}")
    return result, keys
