"""C69: SigLIP full-frame retrieval + causal TDE + hybrid c2f cross-attention + fg_priority (B=512).

Breaks the probe-density vs latency tradeoff discovered in C68 by introducing a full-frame
external vision-language retriever (SigLIP-SO400M, zero spatial dropping, zero causal recency
bias), paired with NMS(4) and fg_priority repacking, plus a bounded-1024 hybrid 2-stage
coarse-to-fine re-ranker using Qwen2.5-VL mid-late cross-attention (layers 14..23).
"""
import numpy as np

from research.visual_memory import c64_design, c66_design, c67_design

SEED = 69
BUDGET = 512
CORE_BUDGET = 256
KEYFRAMES = 8
PER_KEYFRAME = 32
ALPHA_65 = 0.65
ALPHA_10 = 1.0
SHORTLIST_K = 32
C2F_PER_GRID = 32
LOG_EPS = c67_design.LOG_EPS
ATTN_LAYERS = c67_design.ATTN_LAYERS
BLIND_PROMPT = c67_design.BLIND_PROMPT

PRACTICAL_ARMS = (
    "siglip_raw_mean_512",
    "siglip_raw_fg_512",
    "siglip_tde65_fg_512",
    "siglip_tde10_fg_512",
    "siglip_c2f_attn_fg_512",
)
ARMS = (
    "full",
    "uniform_512",
    "stc_512",
    *PRACTICAL_ARMS,
    "attn_full_tde65_fg_512",
    "attn_full_tde10_fg_512",
)

credit = c64_design.credit
select_top_k_nms = c66_design.select_top_k_nms
log_grid_attention = c67_design.log_grid_attention


def pack_shortlist_tokens(
    shortlist: list[int],
    width: int,
    priority: np.ndarray,
    per_grid: int = C2F_PER_GRID,
) -> np.ndarray:
    """Pack top per_grid raw tokens from each shortlisted temporal grid (strictly sorted)."""
    if per_grid <= 0 or per_grid > width:
        raise ValueError(f"Invalid per_grid={per_grid} for width={width}")
    prio = np.asarray(priority, dtype=np.float64)
    if prio.shape != (256 * width,):
        raise ValueError(f"Expected length {256 * width}, got {prio.shape}")
    if not shortlist or len(set(shortlist)) != len(shortlist):
        raise ValueError("Shortlist must be non-empty with unique grid indices")
    pieces = []
    for t in shortlist:
        start = int(t) * width
        grid_idx = np.arange(start, start + width, dtype=np.int64)
        top = np.argsort(-prio[grid_idx], kind="stable")[:per_grid]
        pieces.append(grid_idx[top])
    packed = np.sort(np.concatenate(pieces))
    expected = len(shortlist) * per_grid
    if (
        len(packed) != expected
        or not np.all(np.diff(packed) > 0)
        or int(packed[0]) < 0
        or int(packed[-1]) >= len(prio)
    ):
        raise ValueError("Invalid pack_shortlist_tokens indices")
    return packed


def masks_from_salience(
    plan: dict,
    qid: str,
    c2f_keys: list[int],
) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Build all 10 C69 masks at B=512 (core=256 + 8x32) from precomputed salience vectors."""
    priority = np.asarray(plan["priority"], dtype=float)
    fg_priority = np.asarray(plan["fg_priority"], dtype=float)
    if priority.shape != fg_priority.shape:
        raise ValueError(f"priority shape mismatch: {priority.shape} vs {fg_priority.shape}")
    width = len(priority) // 256
    core = np.asarray(plan["core_256"], dtype=np.int64)

    sig_q = np.asarray(plan["salience"]["siglip"][qid], dtype=np.float64)
    sig_b = np.asarray(plan["salience"]["siglip"]["blind"], dtype=np.float64)
    if sig_q.shape != (256,) or sig_b.shape != (256,):
        raise ValueError("Expected length-256 SigLIP scores")

    sig_raw_k = select_top_k_nms(sig_q, k=KEYFRAMES, min_sep=4)
    sig_tde65_k = select_top_k_nms(sig_q - ALPHA_65 * sig_b, k=KEYFRAMES, min_sep=4)
    sig_tde10_k = select_top_k_nms(sig_q - ALPHA_10 * sig_b, k=KEYFRAMES, min_sep=4)

    lq_full = log_grid_attention(plan["salience"]["full_attn"][qid])
    lb_full = log_grid_attention(plan["salience"]["full_attn"]["blind"])
    full_k65 = select_top_k_nms(lq_full - ALPHA_65 * lb_full, k=KEYFRAMES, min_sep=4)
    full_k10 = select_top_k_nms(lq_full - ALPHA_10 * lb_full, k=KEYFRAMES, min_sep=4)

    keys = {
        "siglip_raw_mean_512": sig_raw_k,
        "siglip_raw_fg_512": list(sig_raw_k),
        "siglip_tde65_fg_512": sig_tde65_k,
        "siglip_tde10_fg_512": sig_tde10_k,
        "siglip_c2f_attn_fg_512": list(map(int, c2f_keys)),
        "attn_full_tde65_fg_512": full_k65,
        "attn_full_tde10_fg_512": full_k10,
    }

    result = {
        "full": np.arange(len(priority), dtype=np.int64),
        "uniform_512": np.asarray(plan["uniform_512"], dtype=np.int64),
        "stc_512": np.asarray(plan["stc_512"], dtype=np.int64),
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
