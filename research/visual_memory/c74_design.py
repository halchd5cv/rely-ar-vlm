"""C74: equal-budget, equal-cutoff visual KV layer allocation mechanism verification.

Isolates three factors confounded in C73 (total visual KV budget = 14,336 layer-tokens = 28 MiB):
  - H1 (cutoff + redistribution): kv_uni18_grid_512 vs kv_uni28_grid_512
  - H2 (non-uniformity at L17 cutoff): kv_late18_grid_512 vs kv_uni18_grid_512
  - H3 (band position specificity): kv_late18_grid_512 vs kv_early18_grid_512 & kv_mid18_grid_512

Plus one pre-registered diagnostic arm OUTSIDE the primary Holm family (m=4):
  - kv_post18_grid_512: shifts the 8 thick (1472) layers past L17 (L18..25), keeping the exact
    multiset {1472: 8, 256: 10, 0: 10} to test against a monotonic "deeper is always better" effect.
"""
from __future__ import annotations

import numpy as np

from research.visual_memory import c73_design

SEED = 74
BUDGET = 512
NUM_LAYERS = 28
TOTAL_LAYER_BUDGET = NUM_LAYERS * BUDGET  # 14,336 visual layer-tokens
NUM_GRIDS = 256

EXACT_SIGN_FLIP_MAX_NNZ = 20
MC_SIGN_FLIP_DRAWS = 100_000
BOOTSTRAP_DRAWS = 10_000

CORE_ARMS: tuple[str, ...] = (
    "full_kv",
    "kv_uni28_grid_512",
    "kv_uni18_grid_512",
    "kv_early18_grid_512",
    "kv_mid18_grid_512",
    "kv_late18_grid_512",
    "kv_trunc16_grid_512",
)

DIAGNOSTIC_ARMS: tuple[str, ...] = ("kv_post18_grid_512",)

ARMS: tuple[str, ...] = CORE_ARMS + DIAGNOSTIC_ARMS

BOUNDED_KV_ARMS: tuple[str, ...] = tuple(a for a in ARMS if a != "full_kv")

EQUAL_CUTOFF_18_ARMS: tuple[str, ...] = (
    "kv_uni18_grid_512",
    "kv_early18_grid_512",
    "kv_mid18_grid_512",
    "kv_late18_grid_512",
)

ISO_MULTISET_ARMS: tuple[str, ...] = (
    "kv_early18_grid_512",
    "kv_mid18_grid_512",
    "kv_late18_grid_512",
    "kv_post18_grid_512",
)

ARM_SCHEDULE: dict[str, str] = {
    "full_kv": "full",
    "kv_uni28_grid_512": "uni28",
    "kv_uni18_grid_512": "uni18",
    "kv_early18_grid_512": "early18",
    "kv_mid18_grid_512": "mid18",
    "kv_late18_grid_512": "late18",
    "kv_trunc16_grid_512": "trunc16",
    "kv_post18_grid_512": "post18",
}

C73_OVERLAP_MAP: dict[str, str] = {
    "full_kv": "full_kv",
    "kv_uni28_grid_512": "kv_uni_grid_512",
    "kv_late18_grid_512": "kv_band_grid_512",
    "kv_trunc16_grid_512": "kv_trunc16_grid_512",
}

# Confirmatory primary hypothesis family (Holm-Bonferroni adjusted across m=4).
PRIMARY_HYPOTHESIS_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("H1_cutoff_redistribution", "kv_uni18_grid_512", "kv_uni28_grid_512"),
    ("H2_nonuniform_at_L17", "kv_late18_grid_512", "kv_uni18_grid_512"),
    ("H3a_late_vs_early", "kv_late18_grid_512", "kv_early18_grid_512"),
    ("H3b_late_vs_middle", "kv_late18_grid_512", "kv_mid18_grid_512"),
)

# Secondary diagnostic comparisons (separately Holm-adjusted across m=7).
SECONDARY_DIAGNOSTIC_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("D1_late_vs_post18", "kv_late18_grid_512", "kv_post18_grid_512"),
    ("D2_late_vs_trunc16", "kv_late18_grid_512", "kv_trunc16_grid_512"),
    ("D3_uni18_vs_trunc16", "kv_uni18_grid_512", "kv_trunc16_grid_512"),
    ("D4_total_late_vs_uni28", "kv_late18_grid_512", "kv_uni28_grid_512"),
    ("D5_mid_vs_early", "kv_mid18_grid_512", "kv_early18_grid_512"),
    ("D6_mid_vs_uni18", "kv_mid18_grid_512", "kv_uni18_grid_512"),
    ("D7_early_vs_uni18", "kv_early18_grid_512", "kv_uni18_grid_512"),
)

credit = c73_design.credit
select_grid_balanced = c73_design.select_grid_balanced


def layer_budgets(
    schedule: str,
    num_layers: int = NUM_LAYERS,
    base_budget: int = BUDGET,
    n_vis: int = 15200,
) -> list[int]:
    """Return exact per-layer visual KV token budgets for a C74 allocation schedule.

    For the standard Qwen2.5-VL-7B geometry (num_layers=28, base_budget=512, n_vis>=1472):
      - full:    [n_vis] * 28
      - uni28:   [512] * 28                              (sum=14,336, C73 kv_uni_grid_512)
      - uni18:   [796] * 10 + [797] * 8 + [0] * 10       (sum=14,336, +1 in L10..17 conservative vs H2)
      - early18: [1472] * 8 + [256] * 10 + [0] * 10      (sum=14,336, thick L0..7)
      - mid18:   [256] * 5 + [1472] * 8 + [256] * 5 + [0] * 10  (sum=14,336, thick L5..12)
      - late18:  [256] * 10 + [1472] * 8 + [0] * 10      (sum=14,336, thick L10..17, C73 band-pass)
      - trunc16: [843] * 12 + [844] * 5 + [0] * 11       (sum=14,336, C73 kv_trunc16_grid_512)
      - post18:  [256] * 10 + [0] * 8 + [1472] * 8 + [0] * 2    (sum=14,336, thick L18..25)
    """
    if num_layers <= 0 or base_budget < 0 or n_vis < 0:
        raise ValueError(f"Invalid args: num_layers={num_layers}, base_budget={base_budget}, n_vis={n_vis}")

    if schedule == "full":
        budgets = [int(n_vis)] * num_layers
        expected = int(n_vis) * num_layers
    elif schedule == "uni28":
        return c73_design.layer_budgets("uniform", num_layers=num_layers, base_budget=base_budget, n_vis=n_vis)
    elif schedule == "late18":
        return c73_design.layer_budgets("band", num_layers=num_layers, base_budget=base_budget, n_vis=n_vis)
    elif schedule == "trunc16":
        return c73_design.layer_budgets("trunc16", num_layers=num_layers, base_budget=base_budget, n_vis=n_vis)
    elif schedule == "uni18":
        k = min(num_layers, 18)
        expected = min(num_layers * int(base_budget), k * int(n_vis))
        q, r = divmod(expected, k)
        # Same remainder convention as C73 trunc16: +1 goes to the last r active layers (L10..17),
        # which is conservative against H2 (late18 > uni18) by +8 tokens (0.056%).
        budgets = [q] * (k - r) + [q + 1] * r + [0] * (num_layers - k)
    elif schedule in ("early18", "mid18", "post18"):
        if num_layers == 28 and base_budget == 512 and n_vis >= 1472:
            if schedule == "early18":
                budgets = [1472] * 8 + [256] * 10 + [0] * 10
            elif schedule == "mid18":
                budgets = [256] * 5 + [1472] * 8 + [256] * 5 + [0] * 10
            else:  # post18
                budgets = [256] * 10 + [0] * 8 + [1472] * 8 + [0] * 2
            expected = 14336
        else:
            raise ValueError(
                f"Schedule {schedule!r} is strictly defined for num_layers=28, base_budget=512, n_vis>=1472 "
                f"(got num_layers={num_layers}, base_budget={base_budget}, n_vis={n_vis})"
            )
    else:
        raise ValueError(f"Unknown C74 schedule: {schedule!r}")

    if len(budgets) != num_layers or sum(budgets) != expected:
        raise ValueError(f"Budget check failed for {schedule}: sum={sum(budgets)}, expected={expected}")
    if any(b < 0 or b > n_vis for b in budgets):
        raise ValueError(f"Out-of-range budget for {schedule}: {budgets}")
    return budgets


def schedule_metadata(
    schedule: str,
    num_layers: int = NUM_LAYERS,
    base_budget: int = BUDGET,
    n_vis: int = 15200,
) -> dict:
    """Return structural metadata verifying cutoff, active layers, sum, and budget multiset."""
    budgets = layer_budgets(schedule, num_layers=num_layers, base_budget=base_budget, n_vis=n_vis)
    active = [i for i, b in enumerate(budgets) if b > 0]
    return dict(
        schedule=schedule,
        budgets=budgets,
        total_tokens=int(sum(budgets)),
        active_layers=len(active),
        cutoff_layer=max(active) if active else -1,
        sorted_multiset=sorted(budgets),
    )


def exact_or_mc_sign_flip_p(
    deltas: np.ndarray | list[float],
    exact_max_nnz: int = EXACT_SIGN_FLIP_MAX_NNZ,
    mc_draws: int = MC_SIGN_FLIP_DRAWS,
    seed: int = SEED,
) -> tuple[float, str, int]:
    """Two-sided paired sign-flip permutation p-value over non-zero video deltas.

    For m = |{i : |d_i| > 1e-12}|:
      - m == 0: returns (1.0, "exact", 0).
      - m <= exact_max_nnz: exact enumeration over half-space (fix s_0 = +1 by sign symmetry,
        evaluating 2^(m-1) configurations in chunks of 65,536).
        p = #{s in {+1} x {-1,+1}^(m-1) : |s^T d| >= |1^T d| - 1e-12} / 2^(m-1).
      - m > exact_max_nnz: Monte Carlo sign-flip with Phipson-Smyth +1 correction:
        p = (ge + 1) / (mc_draws + 1).
    """
    d = np.asarray(deltas, dtype=np.float64)
    if d.ndim != 1:
        raise ValueError(f"Expected 1D deltas, got shape {d.shape}")
    nz = d[np.abs(d) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0, "exact", 0

    obs = abs(float(nz.sum()))
    if m <= exact_max_nnz:
        if m == 1:
            return 1.0, "exact", 1
        n_half = 1 << (m - 1)
        rest = nz[1:]
        bit_shifts = np.arange(m - 1, dtype=np.uint32)[None, :]
        chunk = 1 << 16
        ge = 0
        for start in range(0, n_half, chunk):
            end = min(start + chunk, n_half)
            idx = np.arange(start, end, dtype=np.uint32)[:, None]
            signs = np.where(((idx >> bit_shifts) & 1) == 1, 1.0, -1.0)
            sums = nz[0] + signs @ rest
            ge += int(np.sum(np.abs(sums) >= obs - 1e-12))
        return float(ge / n_half), "exact", m

    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(mc_draws, m))
    sums = signs @ nz
    ge = int(np.sum(np.abs(sums) >= obs - 1e-12))
    return float((ge + 1) / (mc_draws + 1)), f"mc_{mc_draws}", m


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(ordered):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[key] = float(running_max)
    return adjusted


def paired_video_comparison(
    arm: str,
    ref: str,
    videos: list[str],
    by_video_arm: dict,
    q_tie: dict,
    q_strict: dict,
    margins_by_q: dict,
    seed: int = SEED,
) -> dict:
    """Video-clustered paired bootstrap 95% CI, exact/MC sign-flip test, and outlier diagnostics."""
    n_v = len(videos)
    if n_v == 0:
        raise ValueError("Cannot run paired comparison on zero videos")

    vid_deltas = np.empty(n_v, dtype=np.float64)
    per_video_deltas = []
    for i, v in enumerate(videos):
        mean_a = float(np.mean(by_video_arm[(v, arm)]))
        mean_b = float(np.mean(by_video_arm[(v, ref)]))
        delta_v = mean_a - mean_b
        vid_deltas[i] = delta_v

        v_qks = [qk for qk in q_tie[arm] if qk[0] == v]
        m_diffs = [
            float(a - b)
            for qk in v_qks
            for a, b in zip(margins_by_q[arm][qk], margins_by_q[ref][qk])
        ]
        per_video_deltas.append(
            dict(
                video_id=v,
                mean_a=mean_a,
                mean_b=mean_b,
                delta_tie=float(delta_v),
                delta_margin=float(np.mean(m_diffs)) if m_diffs else 0.0,
            )
        )
    per_video_deltas.sort(key=lambda r: (-abs(r["delta_tie"]), r["video_id"]))

    obs = float(vid_deltas.mean())
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_v, size=(BOOTSTRAP_DRAWS, n_v))
    boot = vid_deltas[boot_idx].mean(axis=1)
    ci95 = [float(x) for x in np.percentile(boot, [2.5, 97.5]).tolist()]

    p_val, p_method, n_nz = exact_or_mc_sign_flip_p(vid_deltas, seed=seed)

    # Outlier / single-video driver sensitivity
    if n_v > 1:
        total_sum = float(vid_deltas.sum())
        lovo = (total_sum - vid_deltas) / float(n_v - 1)
        lovo_min = float(lovo.min())
        lovo_max = float(lovo.max())
    else:
        lovo_min = None
        lovo_max = None

    pos_sorted = sorted((float(x) for x in vid_deltas if x > 1e-12), reverse=True)
    net_sum = float(vid_deltas.sum())
    top2_share = float(sum(pos_sorted[:2]) / net_sum) if obs > 1e-12 and pos_sorted else None

    # Question-level breakdown
    q_wins = q_ties = q_losses = 0
    margin_diffs_all: list[float] = []
    per_question_changes = []
    for qk in sorted(q_tie[arm].keys()):
        vid, qid = qk
        tie_a = float(np.mean(q_tie[arm][qk]))
        tie_b = float(np.mean(q_tie[ref][qk]))
        d_tie_q = tie_a - tie_b
        strict_a = float(np.mean(q_strict[arm][qk]))
        strict_b = float(np.mean(q_strict[ref][qk]))
        d_strict_q = strict_a - strict_b
        m_diffs_q = [float(a - b) for a, b in zip(margins_by_q[arm][qk], margins_by_q[ref][qk])]
        margin_diffs_all.extend(m_diffs_q)
        if d_tie_q > 1e-12:
            q_wins += 1
        elif d_tie_q < -1e-12:
            q_losses += 1
        else:
            q_ties += 1
        if abs(d_tie_q) > 1e-12 or abs(d_strict_q) > 1e-12:
            per_question_changes.append(
                dict(
                    video_id=vid,
                    question_id=qid,
                    tie_a=tie_a,
                    tie_b=tie_b,
                    delta_tie=float(d_tie_q),
                    strict_a=strict_a,
                    strict_b=strict_b,
                    delta_strict=float(d_strict_q),
                    delta_margin=float(np.mean(m_diffs_q)) if m_diffs_q else 0.0,
                )
            )
    per_question_changes.sort(key=lambda r: (-abs(r["delta_tie"]), r["video_id"], r["question_id"]))

    return dict(
        arm=arm,
        ref=ref,
        n_videos=n_v,
        n_nonzero_videos=int(n_nz),
        delta=obs,
        ci95=ci95,
        p_sign_flip=float(p_val),
        p_method=p_method,
        wins=int((vid_deltas > 1e-12).sum()),
        ties=int((np.abs(vid_deltas) <= 1e-12).sum()),
        losses=int((vid_deltas < -1e-12).sum()),
        question_wins=q_wins,
        question_ties=q_ties,
        question_losses=q_losses,
        mean_delta_margin=float(np.mean(margin_diffs_all)) if margin_diffs_all else 0.0,
        max_single_video_pos_delta=float(max(0.0, float(vid_deltas.max()))),
        max_single_video_neg_delta=float(min(0.0, float(vid_deltas.min()))),
        leave_one_video_out_min_delta=lovo_min,
        leave_one_video_out_max_delta=lovo_max,
        top2_positive_videos_share=top2_share,
        per_video_deltas=per_video_deltas,
        per_question_changes=per_question_changes,
    )
