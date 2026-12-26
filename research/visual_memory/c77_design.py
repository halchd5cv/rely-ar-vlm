"""C77: pre-registered algorithm-gain and joint-reduction gate on LongVideoBench (N=180).

Reuses the frozen C76 LongVideoBench pure-visual no-subtitle 180-video manifest (zero extra
downloads; Video-MME unseen ~75 long videos remain strictly sealed) under a 12-arm dual-track
protocol:
  - Anchors (2):       full_kv, kv_uni28_grid_512 (28 MiB, zero-drift anchors vs C76)
  - L0 Baselines (3):  stc_512_kv (28 MiB), uniform_512_kv (28 MiB), stc_256_kv (14 MiB)
  - Track B (4):       Joint reduction & true in-flight L15 write early-exit (non-inferiority gate):
                         kv_cut16_grid_512            (16 MiB, full28 slice, C76 additivity)
                         kv_inflight16_grid_512       (16 MiB, wrapper tail, -42.9% KV)
                         kv_inflight16_slim_grid_512  (12 MiB, L0-7=256 + L8-15=512, -57.1% KV)
                         kv_inflight16_flip_grid_512  (12 MiB, L0-7=512 + L8-15=256, falsifier)
  - Track A (3):       Iso-budget (28 MiB) layer reallocation superiority gate:
                         kv_inflight16_uni_grid_512   (L0-15=896, L16-27=0)
                         kv_inflight16_band_grid_512  (L0-7=256, L8-15=1536, L16-27=0)
                         kv_late18_grid_512           (L0-9=256, L10-17=1472, L18-27=0)

Every non-zero layer in all 12 arms has budget >= 256, enforcing exact 256/256 temporal-grid
coverage across every active layer with zero bin merging.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from research.visual_memory import c76_design

SEED = 77
BUDGET = 512
NUM_LAYERS = 28
TOTAL_EQUAL_BUDGET = NUM_LAYERS * BUDGET  # 14,336 visual layer-tokens (28.00 MiB BF16)
NUM_GRIDS = 256
NON_INFERIORITY_MARGIN = 0.015  # 1.50 pp on video_equal_tie_fraction

ALL_LETTERS = c76_design.ALL_LETTERS
BOOTSTRAP_DRAWS = c76_design.BOOTSTRAP_DRAWS

ANCHOR_ARMS: tuple[str, ...] = ("full_kv", "kv_uni28_grid_512")
L0_ARMS: tuple[str, ...] = ("stc_512_kv", "uniform_512_kv", "stc_256_kv")
TRACK_B_ARMS: tuple[str, ...] = (
    "kv_cut16_grid_512",
    "kv_inflight16_grid_512",
    "kv_inflight16_slim_grid_512",
    "kv_inflight16_flip_grid_512",
)
TRACK_A_ARMS: tuple[str, ...] = (
    "kv_inflight16_uni_grid_512",
    "kv_inflight16_band_grid_512",
    "kv_late18_grid_512",
)
ARMS: tuple[str, ...] = ANCHOR_ARMS + L0_ARMS + TRACK_B_ARMS + TRACK_A_ARMS  # 12 total
POST_WRITE_ARMS: tuple[str, ...] = ("kv_uni28_grid_512",) + TRACK_B_ARMS + TRACK_A_ARMS  # 8 sliced/early-exit
BOUNDED_ARMS: tuple[str, ...] = tuple(a for a in ARMS if a != "full_kv")  # 11 bounded KV arms
INFLIGHT16_ARMS: tuple[str, ...] = (
    "kv_inflight16_grid_512",
    "kv_inflight16_slim_grid_512",
    "kv_inflight16_flip_grid_512",
    "kv_inflight16_uni_grid_512",
    "kv_inflight16_band_grid_512",
)
C76_OVERLAP_ARMS: tuple[str, ...] = ("full_kv", "kv_uni28_grid_512")
SLIM_FLIP_PAIR: tuple[str, str] = ("kv_inflight16_slim_grid_512", "kv_inflight16_flip_grid_512")

# Per-arm L0 selection metadata: (method, token_cap_per_layer)
L0_SPECS: dict[str, tuple[str, int]] = {
    "stc_512_kv": ("stc_gaussian", 512),
    "uniform_512_kv": ("uniform", 512),
    "stc_256_kv": ("stc_gaussian", 256),
}

# Pre-registered gate and comparison specifications: (label, arm, ref)
NON_INFERIORITY_SPECS: tuple[tuple[str, str, str], ...] = (
    ("G1a_inflight16_vs_uni28", "kv_inflight16_grid_512", "kv_uni28_grid_512"),
    ("G1b_slim12_vs_uni28", "kv_inflight16_slim_grid_512", "kv_uni28_grid_512"),
    ("G1_cut16_vs_uni28", "kv_cut16_grid_512", "kv_uni28_grid_512"),
)

# Family F1 (m=3, Holm): iso-budget 28 MiB reallocation superiority vs kv_uni28_grid_512.
F1_EQUAL_BUDGET_VS_UNI28: tuple[tuple[str, str, str], ...] = (
    ("F1a_late18_vs_uni28", "kv_late18_grid_512", "kv_uni28_grid_512"),
    ("F1b_inflight16_uni_vs_uni28", "kv_inflight16_uni_grid_512", "kv_uni28_grid_512"),
    ("F1c_inflight16_band_vs_uni28", "kv_inflight16_band_grid_512", "kv_uni28_grid_512"),
)

# Family F2 (m=4, Holm): query-agnostic KV memory vs L0 STC pre-compression.
F2_KV_VS_L0_STC: tuple[tuple[str, str, str], ...] = (
    ("F2a_uni28_vs_stc512", "kv_uni28_grid_512", "stc_512_kv"),
    ("F2b_late18_vs_stc512", "kv_late18_grid_512", "stc_512_kv"),
    ("F2c_inflight16_16m_vs_stc512_28m", "kv_inflight16_grid_512", "stc_512_kv"),
    ("F2d_slim12_12m_vs_stc256_14m", "kv_inflight16_slim_grid_512", "stc_256_kv"),
)

# Secondary F2 (m=4, Holm): additional comparisons vs L0 Uniform / higher-budget L0 STC.
F2_SECONDARY_VS_L0: tuple[tuple[str, str, str], ...] = (
    ("S2a_uni28_vs_uni512", "kv_uni28_grid_512", "uniform_512_kv"),
    ("S2b_inflight16_16m_vs_uni512_28m", "kv_inflight16_grid_512", "uniform_512_kv"),
    ("S2c_slim12_12m_vs_stc512_28m", "kv_inflight16_slim_grid_512", "stc_512_kv"),
    ("S2d_slim12_12m_vs_uni512_28m", "kv_inflight16_slim_grid_512", "uniform_512_kv"),
)

# Family F3 (m=5, Holm): mechanistic diagnostics (early-exit parity, band vs uni, flip falsifier, saturation).
F3_MECHANISTIC_DIAGNOSTICS: tuple[tuple[str, str, str], ...] = (
    ("D1_inflight16_vs_cut16", "kv_inflight16_grid_512", "kv_cut16_grid_512"),
    ("D2_band16_vs_uni16", "kv_inflight16_band_grid_512", "kv_inflight16_uni_grid_512"),
    ("D3_slim12_vs_flip12", "kv_inflight16_slim_grid_512", "kv_inflight16_flip_grid_512"),
    ("D4_uni16_28m_vs_inflight16_16m", "kv_inflight16_uni_grid_512", "kv_inflight16_grid_512"),
    ("D5_slim12_vs_inflight16_16m", "kv_inflight16_slim_grid_512", "kv_inflight16_grid_512"),
)

# Reused primitives (zero duplication).
build_mcqa_prompt_k = c76_design.build_mcqa_prompt_k
build_cyclic_option_permutations_k = c76_design.build_cyclic_option_permutations_k
credit_k = c76_design.credit_k
margin_k = c76_design.margin_k
temporal_grid_coverage = c76_design.temporal_grid_coverage
paired_video_arm_comparison = c76_design.paired_video_arm_comparison
exact_or_mc_sign_flip_p = c76_design.exact_or_mc_sign_flip_p
holm_adjust = c76_design.holm_adjust
select_grid_balanced = c76_design.select_grid_balanced
_paired_summary_from_vectors = c76_design._paired_summary_from_vectors


def layer_budgets(arm: str, num_layers: int = NUM_LAYERS, n_vis: int = 15360) -> list[int]:
    """Return exact per-layer visual KV token budgets for any C77 arm."""
    if num_layers != NUM_LAYERS or n_vis < 1536:
        raise ValueError(f"C77 requires num_layers={NUM_LAYERS}, n_vis>=1536 (got {num_layers}, {n_vis})")

    if arm == "full_kv":
        budgets = [int(n_vis)] * num_layers
    elif arm in ("kv_uni28_grid_512", "stc_512_kv", "uniform_512_kv"):
        budgets = [512] * num_layers
    elif arm == "stc_256_kv":
        budgets = [256] * num_layers
    elif arm in ("kv_cut16_grid_512", "kv_inflight16_grid_512"):
        budgets = [512] * 16 + [0] * 12
    elif arm == "kv_inflight16_slim_grid_512":
        budgets = [256] * 8 + [512] * 8 + [0] * 12
    elif arm == "kv_inflight16_flip_grid_512":
        budgets = [512] * 8 + [256] * 8 + [0] * 12
    elif arm == "kv_inflight16_uni_grid_512":
        budgets = [896] * 16 + [0] * 12
    elif arm == "kv_inflight16_band_grid_512":
        budgets = [256] * 8 + [1536] * 8 + [0] * 12
    elif arm == "kv_late18_grid_512":
        budgets = [256] * 10 + [1472] * 8 + [0] * 10
    else:
        raise ValueError(f"Unknown C77 arm: {arm!r}")

    if any(b < 0 or b > n_vis for b in budgets):
        raise ValueError(f"Out-of-range budget for {arm}: {budgets}")
    if any(0 < b < NUM_GRIDS for b in budgets):
        raise ValueError(f"Sub-grid active budget forbidden in C77 for {arm}: {budgets}")
    return budgets


def expected_total_visual_tokens(arm: str, num_layers: int = NUM_LAYERS, n_vis: int = 15360) -> int:
    return int(sum(layer_budgets(arm, num_layers=num_layers, n_vis=n_vis)))


def cutoff_layer(arm: str, num_layers: int = NUM_LAYERS, n_vis: int = 15360) -> int:
    budgets = layer_budgets(arm, num_layers=num_layers, n_vis=n_vis)
    active = [i for i, b in enumerate(budgets) if b > 0]
    return int(max(active)) if active else -1


def verify_active_temporal_grid_coverage(
    per_layer_idx: Sequence[np.ndarray],
    budgets: Sequence[int],
    n_vis: int,
    arm: str,
    num_grids: int = NUM_GRIDS,
) -> list[int]:
    """Assert 256/256 grid coverage for every layer with budget >= num_grids and 0 for budget == 0."""
    if len(per_layer_idx) != len(budgets):
        raise ValueError(f"Layer count mismatch in {arm}: {len(per_layer_idx)} != {len(budgets)}")
    covered: list[int] = []
    for l_idx, (idx, b) in enumerate(zip(per_layer_idx, budgets)):
        cov = temporal_grid_coverage(idx, n_vis, num_grids=num_grids)
        if b == 0 and cov != 0:
            raise ValueError(f"Zero-budget layer L{l_idx} of {arm} has non-zero coverage={cov}")
        if b >= num_grids and cov != num_grids:
            raise ValueError(
                f"Active layer L{l_idx} of {arm} (budget={b}) violated full grid coverage: {cov} != {num_grids}"
            )
        covered.append(cov)
    return covered


def evaluate_non_inferiority(comp: Mapping, margin: float = NON_INFERIORITY_MARGIN) -> dict:
    """Strict non-inferiority gate: 95% CI lower bound AND LOO min both strictly > -margin."""
    ci_lo = float(comp["ci95"][0])
    lovo_min = comp.get("leave_one_video_out_min_delta")
    lovo_ok = lovo_min is not None and float(lovo_min) > -float(margin)
    passed = bool(ci_lo > -float(margin) and lovo_ok)
    return dict(
        margin=float(margin),
        delta=float(comp["delta"]),
        ci95_low=ci_lo,
        leave_one_video_out_min_delta=None if lovo_min is None else float(lovo_min),
        passed=passed,
    )


def _positive_holm_sig(comp: Mapping, holm_key: str) -> bool:
    lovo_min = comp.get("leave_one_video_out_min_delta")
    return bool(
        float(comp["delta"]) > 0.0
        and float(comp["ci95"][0]) > 0.0
        and float(comp[holm_key]) < 0.05
        and (lovo_min is not None and float(lovo_min) > 0.0)
    )


def compute_c76_additivity_diagnostics(
    videos: list[str],
    c77_video_tie: Mapping[tuple[str, str], float],
    c77_video_margin: Mapping[tuple[str, str], float],
    c76_video_tie: Mapping[tuple[str, str], float],
    c76_video_margin: Mapping[tuple[str, str], float],
    *,
    seed: int = SEED,
) -> dict:
    """Test whether joint layer reductions exhibit super-additive collapse vs C76 single-group sums.

    Interaction term I_v = Delta_v(joint) - sum_g Delta_v(C76 single group g):
      - Negative I_v means joint reduction drops MORE than the sum of individual group drops.
      - Because C76 single-group drop0 redistributed +85/+86 tokens to remaining layers while
        cut16/slim12 do NOT redistribute, this is a conservative lower-bound interaction test.
    """
    missing_v = [v for v in videos if (v, "kv_uni28_grid_512") not in c76_video_tie]
    if missing_v:
        raise ValueError(f"C76 archive missing {len(missing_v)} video(s), e.g. {missing_v[:3]}")

    def _interaction(joint_arm: str, c76_sum_arms: tuple[str, ...], note: str) -> dict:
        joint_t = np.array(
            [float(c77_video_tie[(v, joint_arm)]) - float(c77_video_tie[(v, "kv_uni28_grid_512")]) for v in videos],
            dtype=np.float64,
        )
        sum_t = np.array(
            [
                sum(float(c76_video_tie[(v, a)]) - float(c76_video_tie[(v, "kv_uni28_grid_512")]) for a in c76_sum_arms)
                for v in videos
            ],
            dtype=np.float64,
        )
        joint_m = np.array(
            [float(c77_video_margin[(v, joint_arm)]) - float(c77_video_margin[(v, "kv_uni28_grid_512")]) for v in videos],
            dtype=np.float64,
        )
        sum_m = np.array(
            [
                sum(
                    float(c76_video_margin[(v, a)]) - float(c76_video_margin[(v, "kv_uni28_grid_512")])
                    for a in c76_sum_arms
                )
                for v in videos
            ],
            dtype=np.float64,
        )
        res = _paired_summary_from_vectors(videos, joint_t, sum_t, joint_m, sum_m, seed=seed)
        res["joint_arm"] = joint_arm
        res["c76_single_group_arms"] = list(c76_sum_arms)
        res["mean_joint_delta_vs_uni28"] = float(joint_t.mean())
        res["mean_sum_single_group_deltas_vs_uni28"] = float(sum_t.mean())
        res["interaction_delta"] = float(res["delta"])
        res["super_additive_collapse_warning"] = bool(
            res["delta"] < 0.0 and res["ci95"][1] < 0.0 and res["p_sign_flip"] < 0.05
        )
        res["note"] = note
        return res

    deep = _interaction(
        "kv_cut16_grid_512",
        ("kv_drop0_g4_512", "kv_drop0_g5_512", "kv_drop0_g6_512"),
        "Conservative lower-bound check: C76 single-group drop0 redistributed freed tokens (+85/+86) to other layers; cut16 drops L16-27 without redistribution.",
    )
    slim = _interaction(
        "kv_inflight16_slim_grid_512",
        (
            "kv_att256_g0_512",
            "kv_att256_g1_512",
            "kv_drop0_g4_512",
            "kv_drop0_g5_512",
            "kv_drop0_g6_512",
        ),
        "Conservative lower-bound check: compares slim12 (12 MiB, wrapper tail L16-27) against sum of C76 att256(G0,G1) + drop0(G4,G5,G6).",
    )
    return dict(
        deep_joint_G4_G5_G6=deep,
        slim_joint_G0_G1_G4_G5_G6=slim,
        any_super_additive_collapse_warning=bool(
            deep["super_additive_collapse_warning"] or slim["super_additive_collapse_warning"]
        ),
    )


def evaluate_decision_route(
    *,
    is_smoke: bool,
    gate1_non_inferiority: Mapping,
    f1_equal_budget_vs_uni28: Mapping,
    f2_kv_vs_l0_stc: Mapping,
) -> dict:
    """Apply the pre-registered 3-branch C77 decision gate."""
    if is_smoke:
        return dict(
            is_smoke=True,
            confirmatory_allowed=False,
            f1_any_confirmed=False,
            f2_any_confirmed=False,
            f2_inflight16_or_slim_beats_stc=False,
            g1a_inflight16_non_inferior=False,
            g1b_slim12_non_inferior=False,
            route="smoke_only",
            next_action="Smoke test only; confirmatory gates disabled.",
        )

    f1_wins = [k for k, c in f1_equal_budget_vs_uni28.items() if _positive_holm_sig(c, "holm_p_f1")]
    f2_wins = [k for k, c in f2_kv_vs_l0_stc.items() if _positive_holm_sig(c, "holm_p_f2")]
    g1a_ok = bool(gate1_non_inferiority["G1a_inflight16_vs_uni28"]["non_inferiority"]["passed"])
    g1b_ok = bool(gate1_non_inferiority["G1b_slim12_vs_uni28"]["non_inferiority"]["passed"])
    f2_saved_wins = [k for k in ("F2c_inflight16_16m_vs_stc512_28m", "F2d_slim12_12m_vs_stc256_14m") if k in f2_wins]

    if f1_wins and f2_wins:
        route = "accuracy_and_efficiency_win"
        next_action = (
            "Proceed to cross-model validation with winning iso-budget allocation and joint early-exit schedule."
        )
    elif (g1a_ok or g1b_ok) and f2_saved_wins:
        route = "pareto_savings_saturation_win"
        next_action = (
            "Iso-budget reallocation did not beat uni28 (saturation), but joint early-exit KV reduction is "
            "strictly non-inferior to 28 MiB uni28 AND beats L0 STC. Pivot narrative to Pareto KV/write savings "
            "(+ optional cross-model check / lower-budget scan)."
        )
    elif (g1a_ok or g1b_ok) and not f2_saved_wins:
        route = "pareto_savings_only_unbeaten_l0"
        next_action = (
            "Joint early-exit is non-inferior to 28 MiB uni28, but failed to beat L0 STC on LongVideoBench. "
            "Investigate write-stage vs L0 selection trade-off before advancing."
        )
    else:
        route = "stop_static_layer_pruning"
        next_action = (
            "Neither iso-budget reallocation nor joint early-exit passed gates. Stop static layer-pruning "
            "pursuit and report negative results honestly."
        )

    return dict(
        is_smoke=False,
        confirmatory_allowed=True,
        f1_confirmed_keys=f1_wins,
        f2_confirmed_keys=f2_wins,
        f2_saved_confirmed_keys=f2_saved_wins,
        f1_any_confirmed=bool(f1_wins),
        f2_any_confirmed=bool(f2_wins),
        f2_inflight16_or_slim_beats_stc=bool(f2_saved_wins),
        g1a_inflight16_non_inferior=g1a_ok,
        g1b_slim12_non_inferior=g1b_ok,
        route=route,
        next_action=next_action,
    )
