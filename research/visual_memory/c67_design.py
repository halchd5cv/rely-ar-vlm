"""C67: mid-late cross-attention log-lift localization and foreground repacking (B=512).

Replaces last-hidden-state cosine similarity (falsified in C66 by full_probe_512=43.97%
with 21.0% temporal boundary bias) with exact post-mRoPE query-to-vision attention mass
averaged across mid-late decoder layers 14..23, deconfounded in log space:

    Delta(g) = log(A_q(g) + eps) - alpha * log(A_blind(g) + eps)

and adds a controlled 1-factor ablation on intra-frame token selection (fg_priority vs
mean-cosine priority) under the winning C65 layout (core=256 + 8x32 = 512).
"""
import numpy as np

from research.visual_memory import c39_links, c44_design, c64_design, c66_design

SEED = 67
BUDGET = 512
CORE_BUDGET = 256
KEYFRAMES = 8
PER_KEYFRAME = 32
ALPHA = 0.65
ALPHA_FULL = 1.0
LOG_EPS = 1e-8
ATTN_LAYERS = tuple(range(14, 24))
BLIND_PROMPT = "Identify the people and events in this video."

PRACTICAL_ARMS = (
    "attn_p256_raw_512",
    "attn_p256_tde_512",
    "attn_p256_tde_nms_512",
    "attn_p256_tde_fg_512",
    "attn_p256_tde10_512",
)
ARMS = (
    "full",
    "uniform_512",
    "stc_512",
    "pooled256_cos_512",
    *PRACTICAL_ARMS,
    "attn_full_tde_512",
)

credit = c64_design.credit
select_top_k_nms = c66_design.select_top_k_nms


def log_grid_attention(grid_mass: np.ndarray, eps: float = LOG_EPS) -> np.ndarray:
    """Convert non-negative length-256 attention masses to log space to cancel sink scales."""
    arr = np.asarray(grid_mass, dtype=np.float64)
    if arr.shape != (256,):
        raise ValueError(f"Expected length-256 attention vector, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite attention mass")
    if float(arr.min()) < -1e-12:
        raise ValueError(f"Negative attention mass: min={float(arr.min())}")
    return np.log(np.maximum(arr, 0.0) + float(eps))


def masks_from_salience(
    plan: dict,
    qid: str,
) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Build all 10 C67 masks at B=512 (core=256 + 8x32) from precomputed salience vectors."""
    sim = np.asarray(plan["sim"], dtype=float)
    priority = np.asarray(plan["priority"], dtype=float)
    fg_priority = np.asarray(plan["fg_priority"], dtype=float)
    if priority.shape != fg_priority.shape:
        raise ValueError(f"priority shape mismatch: {priority.shape} vs {fg_priority.shape}")
    width = len(priority) // 256
    core = np.asarray(plan["core_256"], dtype=np.int64)
    reps = c39_links.medoids(sim)

    def _medoid_top_k(scores: np.ndarray) -> list[int]:
        return list(map(int, reps[np.argsort(-scores[reps], kind="stable")[:KEYFRAMES]]))

    # Exact parity with C66 pooled256_512 baseline (last_hidden cosine + TDE alpha=0.65)
    s_p256_cos = c44_design.deconfound_salience(
        plan["salience"]["pooled256_cos"][qid],
        plan["salience"]["pooled256_cos"]["blind"],
        alpha=ALPHA,
    )

    # Mid-late layer post-mRoPE cross-attention in log space
    log_q_p256 = log_grid_attention(plan["salience"]["pooled256_attn"][qid])
    log_b_p256 = log_grid_attention(plan["salience"]["pooled256_attn"]["blind"])
    s_p256_attn_tde = c44_design.deconfound_salience(log_q_p256, log_b_p256, alpha=ALPHA)
    s_p256_attn_tde10 = c44_design.deconfound_salience(log_q_p256, log_b_p256, alpha=ALPHA_FULL)

    log_q_full = log_grid_attention(plan["salience"]["full_attn"][qid])
    log_b_full = log_grid_attention(plan["salience"]["full_attn"]["blind"])
    s_full_attn_tde = c44_design.deconfound_salience(log_q_full, log_b_full, alpha=ALPHA)

    med_p256_tde = _medoid_top_k(s_p256_attn_tde)
    keys = {
        "pooled256_cos_512": _medoid_top_k(s_p256_cos),
        "attn_p256_raw_512": _medoid_top_k(log_q_p256),
        "attn_p256_tde_512": med_p256_tde,
        "attn_p256_tde_nms_512": select_top_k_nms(s_p256_attn_tde, k=KEYFRAMES, min_sep=4),
        "attn_p256_tde_fg_512": list(med_p256_tde),
        "attn_p256_tde10_512": _medoid_top_k(s_p256_attn_tde10),
        "attn_full_tde_512": select_top_k_nms(s_full_attn_tde, k=KEYFRAMES, min_sep=4),
    }

    result = {
        "full": np.arange(len(priority), dtype=np.int64),
        "uniform_512": np.asarray(plan["uniform_512"], dtype=np.int64),
        "stc_512": np.asarray(plan["stc_512"], dtype=np.int64),
    }
    for name, klist in keys.items():
        if len(klist) != KEYFRAMES or len(set(klist)) != KEYFRAMES:
            raise ValueError(f"Expected {KEYFRAMES} unique keyframes for {name}, got {klist}")
        prio = fg_priority if name == "attn_p256_tde_fg_512" else priority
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
