"""C66: full-spatial-coverage pooled-grid and coarse-to-fine 512-token probes.

Replaces the sparse stc_512 salience probe (which drops 96.7% of each frame
before reading the question) with compact pooled-grid probes covering all 256
temporal grids, plus a bounded-512 2-stage coarse-to-fine probe and the
full_probe_512 ceiling, while keeping the winning C65 packing (core=256, 8x32).
"""
import numpy as np

from research.visual_memory import c39_links, c44_design, c64_design

SEED = 66
BUDGET = 512
CORE_BUDGET = 256
KEYFRAMES = 8
PER_KEYFRAME = 32
ALPHA = 0.65
FG_TOP_M = 16
BLIND_PROMPT = "Identify the people and events in this video."

PRACTICAL_ARMS = (
    "pooled256_512",
    "pooled512_fg_512",
    "pooled512_fg_nms_512",
    "c2f_512",
)
ARMS = (
    "full",
    "uniform_512",
    "stc_512",
    "stc_probe_512",
    *PRACTICAL_ARMS,
    "full_probe_512",
)

credit = c64_design.credit


def select_top_k_nms(
    scores: np.ndarray,
    k: int,
    min_sep: int = 4,
    candidates: np.ndarray | None = None,
) -> list[int]:
    """Greedily pick top-k grids separated by at least min_sep, with fallback fill."""
    s = np.asarray(scores, dtype=float)
    cands = np.arange(len(s), dtype=int) if candidates is None else np.asarray(candidates, dtype=int)
    ranked = [int(t) for t in cands[np.argsort(-s[cands], kind="stable")]]
    chosen: list[int] = []
    for t in ranked:
        if all(abs(t - c) >= min_sep for c in chosen):
            chosen.append(t)
            if len(chosen) == k:
                return chosen
    chosen_set = set(chosen)
    for t in ranked:
        if t not in chosen_set:
            chosen.append(t)
            chosen_set.add(t)
            if len(chosen) == k:
                return chosen
    raise ValueError(f"Insufficient candidates ({len(ranked)}) to select k={k}")


def build_pooled_tokens(
    feats_np: np.ndarray,
    fg_priority: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 256 mean-pooled and 512 [mean, top-M foreground mean] pooled tokens.

    Args:
        feats_np: Unnormalized native visual token embeddings of shape (256, width, D).
        fg_priority: Flat foreground novelty priority of shape (256 * width,).
    Returns:
        (idx_256, mean_256, idx_512, dual_512)
    """
    x = np.asarray(feats_np, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] != 256 or x.shape[1] < 50:
        raise ValueError(f"Expected (256, width>=50, D), got {x.shape}")
    width, dim = x.shape[1], x.shape[2]
    nu = np.asarray(fg_priority, dtype=np.float32).reshape(256, width)

    mean_256 = x.mean(axis=1)  # (256, D)
    idx_256 = np.arange(256, dtype=np.int64) * width + (width // 2)

    m = min(FG_TOP_M, width)
    top_idx = np.argsort(-nu, axis=1, kind="stable")[:, :m]
    fg_tokens = np.take_along_axis(x, top_idx[:, :, None], axis=1)
    fg_mean = fg_tokens.mean(axis=1)  # (256, D)

    dual_512 = np.empty((512, dim), dtype=np.float32)
    dual_512[0::2] = mean_256
    dual_512[1::2] = fg_mean

    base = np.arange(256, dtype=np.int64) * width
    idx_512 = np.empty(512, dtype=np.int64)
    idx_512[0::2] = base + (width // 3)
    idx_512[1::2] = base + ((2 * width) // 3)

    if not np.isfinite(mean_256).all() or not np.isfinite(dual_512).all():
        raise ValueError("Non-finite pooled embeddings")
    if not np.all(np.diff(idx_256) > 0) or not np.all(np.diff(idx_512) > 0):
        raise ValueError("Pooled token indices must be strictly increasing")
    return idx_256, mean_256, idx_512, dual_512


def stage2_pack(
    shortlist: list[int],
    width: int,
    priority: np.ndarray,
    per_grid: int = 16,
) -> np.ndarray:
    """Pack top per_grid raw tokens from each shortlisted grid (sorted ascending)."""
    prio = np.asarray(priority, dtype=float)
    pieces = []
    for t in shortlist:
        start = int(t) * width
        grid_idx = np.arange(start, start + width, dtype=np.int64)
        top = np.argsort(-prio[grid_idx], kind="stable")[:per_grid]
        pieces.append(grid_idx[top])
    packed = np.sort(np.concatenate(pieces))
    if not np.all(np.diff(packed) > 0) or int(packed[0]) < 0 or int(packed[-1]) >= len(prio):
        raise ValueError("Invalid stage2_pack indices")
    return packed


def masks_from_salience(
    plan: dict,
    qid: str,
    c2f_keys: list[int],
) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Build all 9 C66 masks at B=512 (core=256 + 8x32) from precomputed salience vectors."""
    sim = np.asarray(plan["sim"], dtype=float)
    priority = np.asarray(plan["priority"], dtype=float)
    width = len(priority) // 256
    core = np.asarray(plan["core_256"], dtype=np.int64)
    reps = c39_links.medoids(sim)

    def tde(probe: str) -> np.ndarray:
        return c44_design.deconfound_salience(
            plan["salience"][probe][qid],
            plan["salience"][probe]["blind"],
            alpha=ALPHA,
        )

    s_stc = tde("stc_probe")
    s_p256 = tde("pooled256")
    s_p512 = tde("pooled512_fg")
    s_full = tde("full_probe")

    keys = {
        "stc_probe_512": list(map(int, reps[np.argsort(-s_stc[reps], kind="stable")[:KEYFRAMES]])),
        "pooled256_512": list(map(int, reps[np.argsort(-s_p256[reps], kind="stable")[:KEYFRAMES]])),
        "pooled512_fg_512": list(map(int, reps[np.argsort(-s_p512[reps], kind="stable")[:KEYFRAMES]])),
        "pooled512_fg_nms_512": select_top_k_nms(s_p512, k=KEYFRAMES, min_sep=4),
        "c2f_512": list(map(int, c2f_keys)),
        "full_probe_512": select_top_k_nms(s_full, k=KEYFRAMES, min_sep=4),
    }

    result = {
        "full": np.arange(len(priority), dtype=np.int64),
        "uniform_512": np.asarray(plan["uniform_512"], dtype=np.int64),
        "stc_512": np.asarray(plan["stc_512"], dtype=np.int64),
    }
    for name, klist in keys.items():
        if len(klist) != KEYFRAMES or len(set(klist)) != KEYFRAMES:
            raise ValueError(f"Expected {KEYFRAMES} unique keyframes for {name}, got {klist}")
        result[name] = c64_design.pack_budget(klist, core, width, priority, PER_KEYFRAME).astype(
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
