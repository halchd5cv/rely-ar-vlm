"""C75: 7-group x 4-layer dual-track equal-budget visual KV layer sensitivity scan.

Directly measures which layer groups are most sensitive to losing visual KV under a fixed
total budget of 14,336 layer-tokens (28.00 MiB), without pre-assuming an L10-17 boundary:
  - Track A (att128, PRIMARY, gap-free): lower one 4-layer group 512 -> 128 and redistribute
    the freed 1,536 tokens evenly to the other 24 layers (exact 576 tokens each, zero remainder,
    all 28 layers remain strictly non-zero / contiguous).
  - Track B (drop0, KNOCKOUT): lower one 4-layer group 512 -> 0 and redistribute the freed
    2,048 tokens to the other 24 layers (16 x 597 + 8 x 598, symmetric +1 placement).

Cross-track consistency (Spearman rho across 7 groups) separates genuine layer sensitivity
from zero-KV discontinuity ("gap") artifacts.
"""
from __future__ import annotations

import numpy as np

from research.visual_memory import c73_design, c74_design

SEED = 75
BUDGET = 512
NUM_LAYERS = 28
TOTAL_LAYER_BUDGET = NUM_LAYERS * BUDGET  # 14,336 visual layer-tokens
NUM_GRIDS = 256
NUM_GROUPS = 7
GROUP_SIZE = 4

LAYER_GROUPS: tuple[tuple[int, ...], ...] = tuple(
    tuple(range(g * GROUP_SIZE, (g + 1) * GROUP_SIZE)) for g in range(NUM_GROUPS)
)
GROUP_LABELS: tuple[str, ...] = tuple(
    f"L{grp[0]}-{grp[-1]}" for grp in LAYER_GROUPS
)

ANCHOR_ARMS: tuple[str, ...] = ("full_kv", "kv_uni28_grid_512")
ATT128_ARMS: tuple[str, ...] = tuple(f"kv_att128_g{g}_512" for g in range(NUM_GROUPS))
DROP0_ARMS: tuple[str, ...] = tuple(f"kv_drop0_g{g}_512" for g in range(NUM_GROUPS))
ARMS: tuple[str, ...] = ANCHOR_ARMS + ATT128_ARMS + DROP0_ARMS  # 16 total
BOUNDED_KV_ARMS: tuple[str, ...] = tuple(a for a in ARMS if a != "full_kv")  # 15 total

C74_OVERLAP_MAP: dict[str, str] = {
    "full_kv": "full_kv",
    "kv_uni28_grid_512": "kv_uni28_grid_512",
}
C73_OVERLAP_MAP: dict[str, str] = {
    "full_kv": "full_kv",
    "kv_uni28_grid_512": "kv_uni_grid_512",
}

# Symmetric +1 remainder placement among the 24 remaining layers for drop0: 16*597 + 8*598 = 14,336.
DROP0_PLUS1_POSITIONS: tuple[int, ...] = (0, 3, 6, 9, 12, 15, 18, 21)

# Pre-registered zone definitions (group indices).
SHALLOW_ZONE = (0, 1)    # L0-7
MID_L8_15_ZONE = (2, 3)  # L8-15
MID_L12_19_ZONE = (3, 4) # L12-19
DEEP_ZONE = (5, 6)       # L20-27


def _zone_arms(prefix: str, groups: tuple[int, ...]) -> tuple[str, ...]:
    return tuple(f"{prefix}_g{g}_512" for g in groups)


# Primary zone contrast family (Holm-Bonferroni adjusted across m=4; negative delta = middle more sensitive).
PRIMARY_ZONE_CONTRASTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("Z1_att128_L8_15_vs_L0_7", _zone_arms("kv_att128", MID_L8_15_ZONE), _zone_arms("kv_att128", SHALLOW_ZONE)),
    ("Z2_att128_L8_15_vs_L20_27", _zone_arms("kv_att128", MID_L8_15_ZONE), _zone_arms("kv_att128", DEEP_ZONE)),
    ("Z3_drop0_L8_15_vs_L0_7", _zone_arms("kv_drop0", MID_L8_15_ZONE), _zone_arms("kv_drop0", SHALLOW_ZONE)),
    ("Z4_drop0_L8_15_vs_L20_27", _zone_arms("kv_drop0", MID_L8_15_ZONE), _zone_arms("kv_drop0", DEEP_ZONE)),
)

# Secondary zone contrast family (L12-19 window, separately Holm-adjusted across m=4).
SECONDARY_ZONE_CONTRASTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("S1_att128_L12_19_vs_L0_7", _zone_arms("kv_att128", MID_L12_19_ZONE), _zone_arms("kv_att128", SHALLOW_ZONE)),
    ("S2_att128_L12_19_vs_L20_27", _zone_arms("kv_att128", MID_L12_19_ZONE), _zone_arms("kv_att128", DEEP_ZONE)),
    ("S3_drop0_L12_19_vs_L0_7", _zone_arms("kv_drop0", MID_L12_19_ZONE), _zone_arms("kv_drop0", SHALLOW_ZONE)),
    ("S4_drop0_L12_19_vs_L20_27", _zone_arms("kv_drop0", MID_L12_19_ZONE), _zone_arms("kv_drop0", DEEP_ZONE)),
)

# Reused primitives from C73/C74 (zero duplication).
credit = c73_design.credit
select_grid_balanced = c73_design.select_grid_balanced
exact_or_mc_sign_flip_p = c74_design.exact_or_mc_sign_flip_p
holm_adjust = c74_design.holm_adjust
paired_video_comparison = c74_design.paired_video_comparison


def _parse_group_schedule(name: str) -> tuple[str, int] | None:
    for prefix, track in (
        ("kv_att128_g", "att128"),
        ("att128_g", "att128"),
        ("kv_drop0_g", "drop0"),
        ("drop0_g", "drop0"),
    ):
        if name.startswith(prefix):
            rest = name[len(prefix) :]
            if rest.endswith("_512"):
                rest = rest[:-4]
            if rest.isdigit():
                g = int(rest)
                if 0 <= g < NUM_GROUPS:
                    return track, g
    return None


def layer_budgets(
    arm_or_schedule: str,
    num_layers: int = NUM_LAYERS,
    base_budget: int = BUDGET,
    n_vis: int = 15200,
) -> list[int]:
    """Return exact per-layer visual KV token budgets for a C75 arm or schedule name."""
    if num_layers <= 0 or base_budget < 0 or n_vis < 0:
        raise ValueError(f"Invalid args: num_layers={num_layers}, base_budget={base_budget}, n_vis={n_vis}")

    if arm_or_schedule in ("full", "full_kv"):
        return [int(n_vis)] * num_layers
    if arm_or_schedule in ("uni28", "kv_uni28_grid_512"):
        return c74_design.layer_budgets("uni28", num_layers=num_layers, base_budget=base_budget, n_vis=n_vis)

    parsed = _parse_group_schedule(arm_or_schedule)
    if parsed is None:
        raise ValueError(f"Unknown C75 arm/schedule: {arm_or_schedule!r}")
    track, g = parsed

    if num_layers != NUM_LAYERS or base_budget != BUDGET or n_vis < 598:
        raise ValueError(
            f"C75 group schedule {arm_or_schedule!r} requires num_layers=28, base_budget=512, n_vis>=598 "
            f"(got num_layers={num_layers}, base_budget={base_budget}, n_vis={n_vis})"
        )

    target_layers = set(LAYER_GROUPS[g])
    remaining = [l_idx for l_idx in range(num_layers) if l_idx not in target_layers]
    if track == "att128":
        budgets = [128 if i in target_layers else 576 for i in range(num_layers)]
    else:  # drop0
        plus1_layers = {remaining[pos] for pos in DROP0_PLUS1_POSITIONS}
        budgets = []
        for i in range(num_layers):
            if i in target_layers:
                budgets.append(0)
            elif i in plus1_layers:
                budgets.append(598)
            else:
                budgets.append(597)

    if len(budgets) != num_layers or sum(budgets) != TOTAL_LAYER_BUDGET:
        raise ValueError(
            f"Budget invariant failed for {arm_or_schedule}: len={len(budgets)}, sum={sum(budgets)}"
        )
    if any(b < 0 or b > n_vis for b in budgets):
        raise ValueError(f"Out-of-range budget for {arm_or_schedule}: {budgets}")
    return budgets


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute 1-indexed average ranks (ties receive the mean of their spanned positions)."""
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_rank_corr(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> float | None:
    """Pure NumPy Spearman rank correlation with average tie handling; None if zero variance."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) < 2:
        raise ValueError(f"Expected equal-length 1D vectors (len>=2), got {a.shape} and {b.shape}")
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    da = ra - ra.mean()
    db = rb - rb.mean()
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denom <= 1e-12:
        return None
    return float(np.clip(np.sum(da * db) / denom, -1.0, 1.0))


def paired_zone_contrast(
    zone_a_arms: tuple[str, ...],
    zone_b_arms: tuple[str, ...],
    videos: list[str],
    by_video_arm: dict,
    by_video_margin_arm: dict,
    seed: int = SEED,
) -> dict:
    """Paired video-level contrast between the mean of zone_a_arms and the mean of zone_b_arms."""
    n_v = len(videos)
    if n_v == 0:
        raise ValueError("Cannot compute zone contrast on zero videos")

    vid_deltas = np.empty(n_v, dtype=np.float64)
    margin_deltas = np.empty(n_v, dtype=np.float64)
    per_video_deltas = []
    for i, v in enumerate(videos):
        mean_a = float(np.mean([float(np.mean(by_video_arm[(v, a)])) for a in zone_a_arms]))
        mean_b = float(np.mean([float(np.mean(by_video_arm[(v, b)])) for b in zone_b_arms]))
        d_v = mean_a - mean_b
        vid_deltas[i] = d_v

        ma = float(np.mean([float(np.mean(by_video_margin_arm[(v, a)])) for a in zone_a_arms]))
        mb = float(np.mean([float(np.mean(by_video_margin_arm[(v, b)])) for b in zone_b_arms]))
        dm_v = ma - mb
        margin_deltas[i] = dm_v

        per_video_deltas.append(
            dict(
                video_id=v,
                mean_a=mean_a,
                mean_b=mean_b,
                delta_tie=float(d_v),
                delta_margin=float(dm_v),
            )
        )
    per_video_deltas.sort(key=lambda r: (-abs(r["delta_tie"]), r["video_id"]))

    obs = float(vid_deltas.mean())
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_v, size=(c74_design.BOOTSTRAP_DRAWS, n_v))
    boot = vid_deltas[boot_idx].mean(axis=1)
    ci95 = [float(x) for x in np.percentile(boot, [2.5, 97.5]).tolist()]

    p_val, p_method, n_nz = exact_or_mc_sign_flip_p(vid_deltas, seed=seed)
    if n_v > 1:
        total_sum = float(vid_deltas.sum())
        lovo = (total_sum - vid_deltas) / float(n_v - 1)
        lovo_min = float(lovo.min())
        lovo_max = float(lovo.max())
    else:
        lovo_min = None
        lovo_max = None

    return dict(
        zone_a_arms=list(zone_a_arms),
        zone_b_arms=list(zone_b_arms),
        n_videos=n_v,
        n_nonzero_videos=int(n_nz),
        delta=obs,
        ci95=ci95,
        p_sign_flip=float(p_val),
        p_method=p_method,
        wins=int((vid_deltas > 1e-12).sum()),
        ties=int((np.abs(vid_deltas) <= 1e-12).sum()),
        losses=int((vid_deltas < -1e-12).sum()),
        mean_delta_margin=float(margin_deltas.mean()),
        leave_one_video_out_min_delta=lovo_min,
        leave_one_video_out_max_delta=lovo_max,
        per_video_deltas=per_video_deltas,
    )
