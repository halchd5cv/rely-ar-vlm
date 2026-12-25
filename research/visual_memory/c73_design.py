"""C73: query-agnostic KV memory compression and phase-aware layer allocation at B=512 eq."""
from __future__ import annotations

import numpy as np

from research.visual_memory import c64_design, c71_design

SEED = 73
BUDGET = 512
NUM_LAYERS = 28
TOTAL_LAYER_BUDGET = NUM_LAYERS * BUDGET  # 14,336 visual layer-tokens
NUM_GRIDS = 256

# Exact 28-layer prior from eval_videomemcomp.STATIC_RATIOS_7B.
STATIC_RATIOS_7B: tuple[float, ...] = (
    8.95, 7.5, 7.0, 7.01, 6.41, 6.11, 5.80, 5.53, 4.90, 4.29, 3.74, 3.60, 3.52, 3.16,
    3.04, 2.98, 2.86, 2.74, 2.58, 2.35, 2.12, 1.74, 1.5, 1.23, 1.03, 0.85, 0.71, 0.39,
)

ARMS: tuple[str, ...] = (
    "full",
    "stc_512",
    "full_kv",
    "stc_512_kv",
    "uniform_512_kv",
    "kv_blind_B0",
    "kv_uni_rand_512",
    "kv_uni_stc_512",
    "kv_uni_attn_512",
    "kv_uni_grid_512",
    "kv_pyramid_grid_512",
    "kv_trunc16_grid_512",
    "kv_inflight16_grid_512",
    "kv_band_grid_512",
)

BOUNDED_KV_ARMS: tuple[str, ...] = (
    "stc_512_kv",
    "uniform_512_kv",
    "kv_uni_rand_512",
    "kv_uni_stc_512",
    "kv_uni_attn_512",
    "kv_uni_grid_512",
    "kv_pyramid_grid_512",
    "kv_trunc16_grid_512",
    "kv_inflight16_grid_512",
    "kv_band_grid_512",
)

HOLM_VS_STC_KV_ARMS: tuple[str, ...] = tuple(a for a in BOUNDED_KV_ARMS if a != "stc_512_kv")

HOLM_VS_UNI_GRID_ARMS: tuple[str, ...] = (
    "kv_pyramid_grid_512",
    "kv_trunc16_grid_512",
    "kv_inflight16_grid_512",
    "kv_band_grid_512",
)

credit = c64_design.credit


def _allocate_proportional(weights: np.ndarray, target: int, cap: int) -> list[int]:
    """Allocate integer budgets summing to min(target, positive_weight_count * cap)."""
    w = np.maximum(0.0, np.asarray(weights, dtype=np.float64))
    n = len(w)
    if n == 0 or target <= 0 or cap <= 0:
        return [0] * n
    pos_mask = w > 0
    max_possible = int(pos_mask.sum()) * cap
    goal = min(int(target), max_possible)
    if goal == 0:
        return [0] * n
    if goal == max_possible:
        return [cap if bool(pos_mask[i]) else 0 for i in range(n)]

    w_norm = w / float(w.sum())
    alloc = w_norm * float(goal)
    for _ in range(n):
        over = alloc > cap
        if not np.any(over):
            break
        excess = float(np.sum(alloc[over] - cap))
        alloc = np.minimum(alloc, float(cap))
        if excess <= 1e-12:
            break
        under = pos_mask & (~over) & (alloc < cap)
        if not np.any(under):
            break
        uw = w_norm[under]
        alloc[under] = np.minimum(float(cap), alloc[under] + (uw / float(uw.sum())) * excess)

    floored = np.minimum(np.floor(alloc).astype(np.int64), cap)
    floored[~pos_mask] = 0
    rem = int(goal - int(floored.sum()))
    if rem > 0:
        frac = alloc - floored.astype(np.float64)
        frac[(~pos_mask) | (floored >= cap)] = -1.0
        for idx in np.argsort(-frac, kind="stable"):
            if rem <= 0:
                break
            if pos_mask[idx] and floored[idx] < cap:
                floored[idx] += 1
                rem -= 1
    return [int(x) for x in floored.tolist()]


def layer_budgets(
    schedule: str,
    num_layers: int = NUM_LAYERS,
    base_budget: int = BUDGET,
    n_vis: int = 15200,
) -> list[int]:
    """Return exact per-layer visual KV token budgets for a named allocation schedule."""
    if num_layers <= 0 or base_budget < 0 or n_vis < 0:
        raise ValueError(f"Invalid args: num_layers={num_layers}, base_budget={base_budget}, n_vis={n_vis}")

    if schedule == "blind_B0":
        budgets = [0] * num_layers
        expected = 0
    elif schedule == "uniform":
        b = min(int(base_budget), int(n_vis))
        budgets = [b] * num_layers
        expected = b * num_layers
    elif schedule == "pyramid":
        if num_layers == len(STATIC_RATIOS_7B):
            weights = np.asarray(STATIC_RATIOS_7B, dtype=np.float64)
        else:
            x_old = np.linspace(0.0, 1.0, len(STATIC_RATIOS_7B), dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, num_layers, dtype=np.float64)
            weights = np.interp(x_new, x_old, np.asarray(STATIC_RATIOS_7B, dtype=np.float64))
        expected = min(num_layers * base_budget, num_layers * n_vis)
        budgets = _allocate_proportional(weights, expected, n_vis)
    elif schedule in ("trunc16", "inflight16"):
        k = min(num_layers, 17)
        expected = min(num_layers * base_budget, k * n_vis)
        q, r = divmod(expected, k)
        budgets = [q] * (k - r) + [q + 1] * r + [0] * (num_layers - k)
    elif schedule == "band":
        if num_layers == 28 and base_budget == 512 and n_vis >= 1472:
            budgets = [256] * 10 + [1472] * 8 + [0] * 10
            expected = 14336
        else:
            lo = int(round(num_layers * 10.0 / 28.0))
            hi = int(round(num_layers * 18.0 / 28.0))
            weights = np.zeros(num_layers, dtype=np.float64)
            weights[:lo] = 1.0
            weights[lo:hi] = 5.75
            expected = min(num_layers * base_budget, hi * n_vis)
            budgets = _allocate_proportional(weights, expected, n_vis)
    else:
        raise ValueError(f"Unknown schedule: {schedule!r}")

    if len(budgets) != num_layers or sum(budgets) != expected:
        raise ValueError(f"Budget check failed for {schedule}: sum={sum(budgets)}, expected={expected}")
    if any(b < 0 or b > n_vis for b in budgets):
        raise ValueError(f"Out-of-range budget for {schedule}: {budgets}")
    return budgets


def _validate_scores(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"Expected non-empty 1D scores, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite saliency scores")
    if float(arr.min()) < -1e-12:
        raise ValueError(f"Negative saliency score: {float(arr.min())}")
    return np.maximum(arr, 0.0)


def select_random_indices(n_vis: int, budget: int, key: str, seed: int = SEED) -> np.ndarray:
    """Return sorted deterministic random visual token indices of length budget."""
    if budget < 0 or budget > n_vis:
        raise ValueError(f"Invalid budget={budget} for n_vis={n_vis}")
    if budget == 0:
        return np.empty(0, dtype=np.int64)
    if budget == n_vis:
        return np.arange(n_vis, dtype=np.int64)
    return c71_design.deterministic_random_indices(n_vis, budget=budget, key=key, seed=seed)


def select_global_topk(scores: np.ndarray, budget: int) -> np.ndarray:
    """Return sorted unique top-budget indices by global descending saliency."""
    arr = _validate_scores(scores)
    n_vis = len(arr)
    if budget < 0 or budget > n_vis:
        raise ValueError(f"Invalid budget={budget} for n_vis={n_vis}")
    if budget == 0:
        return np.empty(0, dtype=np.int64)
    if budget == n_vis:
        return np.arange(n_vis, dtype=np.int64)
    out = np.sort(np.argsort(-arr, kind="stable")[:budget]).astype(np.int64)
    if len(out) != budget or not np.all(np.diff(out) > 0):
        raise ValueError("Invalid global top-k indices")
    return out


def select_grid_balanced(scores: np.ndarray, budget: int, num_grids: int = NUM_GRIDS) -> np.ndarray:
    """Select exactly budget sorted visual indices balanced across temporal grids.

    - budget == 0: empty int64 array.
    - budget >= n_vis: all indices [0, n_vis).
    - 0 < budget < num_grids: split grids into budget temporal bins, pick max-score token per bin.
    - num_grids <= budget < n_vis: take top q=budget//num_grids tokens per grid, then assign
      remaining r=budget%num_grids slots to the grids with the highest rank-q score.
    """
    arr = _validate_scores(scores)
    n_vis = len(arr)
    if budget < 0:
        raise ValueError(f"Negative budget={budget}")
    if budget == 0:
        return np.empty(0, dtype=np.int64)
    if budget >= n_vis:
        return np.arange(n_vis, dtype=np.int64)
    if num_grids <= 0 or n_vis % num_grids != 0:
        raise ValueError(f"n_vis={n_vis} not divisible by num_grids={num_grids}")

    width = n_vis // num_grids
    if budget < num_grids:
        bins = np.array_split(np.arange(num_grids, dtype=np.int64), budget)
        picks = []
        for g_idx in bins:
            flat_idx = (g_idx[:, None] * width + np.arange(width, dtype=np.int64)[None, :]).ravel()
            best_pos = int(np.argsort(-arr[flat_idx], kind="mergesort")[0])
            picks.append(int(flat_idx[best_pos]))
        out = np.sort(np.asarray(picks, dtype=np.int64))
    else:
        q, r = divmod(budget, num_grids)
        mat = arr.reshape(num_grids, width)
        order = np.argsort(-mat, axis=1, kind="mergesort")
        grid_offsets = (np.arange(num_grids, dtype=np.int64) * width)[:, None]
        parts = [(grid_offsets + order[:, :q]).ravel()]
        if r > 0:
            cand_local = order[:, q]
            cand_scores = mat[np.arange(num_grids), cand_local]
            top_grids = np.argsort(-cand_scores, kind="mergesort")[:r]
            parts.append(top_grids.astype(np.int64) * width + cand_local[top_grids].astype(np.int64))
        out = np.sort(np.concatenate(parts).astype(np.int64))

    if len(out) != budget or not np.all(np.diff(out) > 0) or int(out[0]) < 0 or int(out[-1]) >= n_vis:
        raise ValueError(f"Invalid grid-balanced indices: len={len(out)}, expected={budget}")
    return out
