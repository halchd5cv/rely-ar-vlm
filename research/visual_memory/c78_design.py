"""C78: Uniform-512 + Slim12 Pareto gate and standalone end-to-end benchmark on LongVideoBench (N=180).

Tests whether applying C77's validated joint layer reduction (L16-27 early-exit + L0-7 halved)
directly on top of ultra-cheap L0 Uniform-512 matches or dominates both:
  - 28 MiB Uniform-512 (strongest simple baseline from C77: 51.00%, 58.7 ms LM write)
  - 12/14 MiB uniform baselines (uniform_220_kv, u512_uni28_12m, uniform_256_kv)
  - 12 MiB full-prefix-saliency original Slim12 (kv_inflight16_slim_grid_512)

And strictly isolates:
  - Early-exit alone (u512_inflight16)
  - Halving L0-7 zero-attention stride-2 (u512_slim12_uni) vs 512-tok lightweight attn (u512_slim12_attn)
  - Sensitive-layer protection falsifier (u512_flip12_uni: exact same 12 MiB multiset & L15 cutoff)
  - Full-prefix saliency necessity (kv_inflight16_slim_grid_512, standalone O(1) layer-evict write)
"""
from __future__ import annotations

import random
from typing import Mapping, Sequence

import numpy as np

from research.visual_memory import c76_design, c77_design

SEED = 78
BUDGET = 512
NUM_LAYERS = 28
NUM_GRIDS = 256
NON_INFERIORITY_MARGIN = 0.015  # 1.50 pp on video_equal_tie_fraction
E2E_BENCH_VIDEOS = 4
E2E_BENCH_ROUNDS = 3

ALL_LETTERS = c76_design.ALL_LETTERS
BOOTSTRAP_DRAWS = c76_design.BOOTSTRAP_DRAWS

# Symmetric +1 placement for exact 12.00 MiB (6,144 = 16*219 + 12*220) 28-layer uniform eviction.
UNI28_12M_PLUS1_LAYERS: tuple[int, ...] = (0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27)

ARMS: tuple[str, ...] = (
    "uniform_512_kv",
    "uniform_256_kv",
    "uniform_220_kv",
    "u512_uni28_12m",
    "u512_inflight16",
    "u512_slim12_uni",
    "u512_slim12_attn",
    "u512_flip12_uni",
    "kv_inflight16_slim_grid_512",
)
L0_DIRECT_ARMS: tuple[str, ...] = ("uniform_512_kv", "uniform_256_kv", "uniform_220_kv")
U512_INFLIGHT16_ARMS: tuple[str, ...] = (
    "u512_inflight16",
    "u512_slim12_uni",
    "u512_slim12_attn",
    "u512_flip12_uni",
)
E2E_BENCH_ARMS: tuple[str, ...] = ARMS + ("full_kv",)
C77_OVERLAP_ARMS: tuple[str, ...] = ("uniform_512_kv", "kv_inflight16_slim_grid_512")
SLIM_FLIP_PAIR: tuple[str, str] = ("u512_slim12_uni", "u512_flip12_uni")

# Pre-registered gate and comparison families: (label, arm, ref)
NON_INFERIORITY_SPECS: tuple[tuple[str, str, str], ...] = (
    ("G1a_u512_inflight16_vs_u512", "u512_inflight16", "uniform_512_kv"),
    ("G1b_u512_slim12_uni_vs_u512", "u512_slim12_uni", "uniform_512_kv"),
    ("G1c_u512_slim12_attn_vs_u512", "u512_slim12_attn", "uniform_512_kv"),
)

# Family F1 (m=4, Holm): same-budget 12 MiB / lower-budget 14 MiB superiority vs uniform controls.
F1_MATCHED_BUDGET_VS_UNIFORM: tuple[tuple[str, str, str], ...] = (
    ("F1a_slim12_uni_vs_u220", "u512_slim12_uni", "uniform_220_kv"),
    ("F1b_slim12_uni_vs_uni28_12m", "u512_slim12_uni", "u512_uni28_12m"),
    ("F1c_slim12_uni_vs_u256", "u512_slim12_uni", "uniform_256_kv"),
    ("F1d_slim12_attn_vs_uni28_12m", "u512_slim12_attn", "u512_uni28_12m"),
)

# Family F2 (m=4, Holm): mechanistic ablations & saliency necessity.
F2_MECHANISTIC_ABLATIONS: tuple[tuple[str, str, str], ...] = (
    ("M1_slim12_uni_vs_flip12_uni", "u512_slim12_uni", "u512_flip12_uni"),
    ("M2_slim12_uni_vs_orig_slim12", "u512_slim12_uni", "kv_inflight16_slim_grid_512"),
    ("M3_slim12_attn_vs_slim12_uni", "u512_slim12_attn", "u512_slim12_uni"),
    ("M4_slim12_uni_vs_u512_inflight16", "u512_slim12_uni", "u512_inflight16"),
)

# Reused primitives (zero duplication).
build_mcqa_prompt_k = c76_design.build_mcqa_prompt_k
build_cyclic_option_permutations_k = c76_design.build_cyclic_option_permutations_k
credit_k = c76_design.credit_k
margin_k = c76_design.margin_k
temporal_grid_coverage = c76_design.temporal_grid_coverage
paired_video_arm_comparison = c76_design.paired_video_arm_comparison
holm_adjust = c76_design.holm_adjust
select_grid_balanced = c76_design.select_grid_balanced
evaluate_non_inferiority = c77_design.evaluate_non_inferiority
_positive_holm_sig = c77_design._positive_holm_sig


def layer_budgets(arm: str, num_layers: int = NUM_LAYERS, n_vis: int = 15360) -> list[int]:
    """Return exact per-layer visual KV token budgets for any C78 arm (or full_kv for E2E bench)."""
    if num_layers != NUM_LAYERS or n_vis < 512:
        raise ValueError(f"C78 requires num_layers={NUM_LAYERS}, n_vis>=512 (got {num_layers}, {n_vis})")

    if arm == "full_kv":
        budgets = [int(n_vis)] * num_layers
    elif arm == "uniform_512_kv":
        budgets = [512] * num_layers
    elif arm == "uniform_256_kv":
        budgets = [256] * num_layers
    elif arm == "uniform_220_kv":
        budgets = [220] * num_layers
    elif arm == "u512_uni28_12m":
        plus1 = set(UNI28_12M_PLUS1_LAYERS)
        budgets = [220 if i in plus1 else 219 for i in range(num_layers)]
    elif arm == "u512_inflight16":
        budgets = [512] * 16 + [0] * 12
    elif arm in ("u512_slim12_uni", "u512_slim12_attn", "kv_inflight16_slim_grid_512"):
        budgets = [256] * 8 + [512] * 8 + [0] * 12
    elif arm == "u512_flip12_uni":
        budgets = [512] * 8 + [256] * 8 + [0] * 12
    else:
        raise ValueError(f"Unknown C78 arm: {arm!r}")

    if any(b < 0 or b > n_vis for b in budgets):
        raise ValueError(f"Out-of-range budget for {arm}: {budgets}")
    return budgets


def expected_total_visual_tokens(arm: str, num_layers: int = NUM_LAYERS, n_vis: int = 15360) -> int:
    return int(sum(layer_budgets(arm, num_layers=num_layers, n_vis=n_vis)))


def cutoff_layer(arm: str, num_layers: int = NUM_LAYERS, n_vis: int = 15360) -> int:
    budgets = layer_budgets(arm, num_layers=num_layers, n_vis=n_vis)
    active = [i for i, b in enumerate(budgets) if b > 0]
    return int(max(active)) if active else -1


def expected_per_layer_grid_coverage(
    arm: str,
    num_layers: int = NUM_LAYERS,
    n_vis: int = 15360,
    num_grids: int = NUM_GRIDS,
) -> list[int]:
    """Expected distinct temporal grids covered per layer for uniform/grid-balanced C78 arms."""
    budgets = layer_budgets(arm, num_layers=num_layers, n_vis=n_vis)
    return [0 if b == 0 else (num_grids if b >= num_grids else b) for b in budgets]


def verify_temporal_grid_coverage(
    per_layer_global_idx: Sequence[np.ndarray],
    budgets: Sequence[int],
    n_vis: int,
    arm: str,
    num_grids: int = NUM_GRIDS,
) -> list[int]:
    """Assert exact temporal-grid coverage over global visual token indices."""
    if len(per_layer_global_idx) != len(budgets):
        raise ValueError(f"Layer count mismatch in {arm}: {len(per_layer_global_idx)} != {len(budgets)}")
    covered: list[int] = []
    for l_idx, (idx, b) in enumerate(zip(per_layer_global_idx, budgets)):
        cov = temporal_grid_coverage(idx, n_vis, num_grids=num_grids)
        exp = 0 if b == 0 else (num_grids if b >= num_grids else int(b))
        if cov != exp:
            raise ValueError(
                f"Grid coverage mismatch at L{l_idx} of {arm} (budget={b}): got {cov}, expected {exp}"
            )
        covered.append(cov)
    return covered


def select_e2e_bench_videos(
    targets_meta: Mapping[str, int],
    n_videos: int = E2E_BENCH_VIDEOS,
    seed: int = SEED,
) -> list[str]:
    """Deterministically pick a duration_group-stratified subset for standalone E2E benchmarking."""
    if n_videos <= 0:
        return []
    strata: dict[int, list[str]] = {}
    for vid, dg in sorted(targets_meta.items()):
        strata.setdefault(int(dg), []).append(str(vid))
    dgs = sorted(strata.keys())
    for dg in dgs:
        random.Random(f"{seed}:e2e:dg={dg}").shuffle(strata[dg])

    picked: list[str] = []
    round_idx = 0
    while len(picked) < n_videos:
        added = False
        for dg in dgs:
            if round_idx < len(strata[dg]) and len(picked) < n_videos:
                picked.append(strata[dg][round_idx])
                added = True
        if not added:
            break
        round_idx += 1
    return sorted(picked)


def evaluate_decision_route(
    *,
    is_smoke: bool,
    gate1_non_inferiority: Mapping,
    f1_matched_budget_vs_uniform: Mapping,
    f2_mechanistic_ablations: Mapping,
) -> dict:
    """Apply the pre-registered 4-route C78 decision gate."""
    if is_smoke:
        return dict(
            is_smoke=True,
            confirmatory_allowed=False,
            g1a_inflight16_non_inferior=False,
            g1b_slim12_uni_non_inferior=False,
            g1c_slim12_attn_non_inferior=False,
            f1_confirmed_keys=[],
            m1_sensitive_layer_confirmed=False,
            m2_orig_slim12_significantly_better=False,
            m3_light_attn_confirmed=False,
            route="smoke_only",
            next_action="Smoke test only; confirmatory gates disabled.",
        )

    g1a = bool(gate1_non_inferiority["G1a_u512_inflight16_vs_u512"]["non_inferiority"]["passed"])
    g1b = bool(gate1_non_inferiority["G1b_u512_slim12_uni_vs_u512"]["non_inferiority"]["passed"])
    g1c = bool(gate1_non_inferiority["G1c_u512_slim12_attn_vs_u512"]["non_inferiority"]["passed"])
    f1_wins = [k for k, c in f1_matched_budget_vs_uniform.items() if _positive_holm_sig(c, "holm_p_f1")]
    m1_ok = _positive_holm_sig(f2_mechanistic_ablations["M1_slim12_uni_vs_flip12_uni"], "holm_p_f2")
    m3_ok = _positive_holm_sig(f2_mechanistic_ablations["M3_slim12_attn_vs_slim12_uni"], "holm_p_f2")

    # M2 is delta(u512_slim12_uni - orig_slim12); negative CI upper bound & holm < 0.05 means orig_slim12 wins.
    m2 = f2_mechanistic_ablations["M2_slim12_uni_vs_orig_slim12"]
    m2_lovo_max = m2.get("leave_one_video_out_max_delta")
    orig_wins = bool(
        float(m2["delta"]) < 0.0
        and float(m2["ci95"][1]) < 0.0
        and float(m2["holm_p_f2"]) < 0.05
        and (m2_lovo_max is not None and float(m2_lovo_max) < 0.0)
    )

    if (g1b or g1c) and not orig_wins and (f1_wins or m1_ok):
        route = "u512_slim12_pareto_dominant"
        next_action = (
            "Uniform-512 + Slim12 achieves strict non-inferiority vs 28 MiB Uniform-512 with 57.1% KV reduction, "
            "no need for full-prefix saliency, and outperforms matched uniform/flip controls. "
            "Freeze for cross-model and sealed Video-MME confirmation."
        )
    elif (g1b or g1c) and not orig_wins:
        route = "u512_slim12_non_inferior_no_budget_win"
        next_action = (
            "Uniform-512 + Slim12 is non-inferior to 28 MiB Uniform-512 without full-prefix saliency, "
            "but did not beat matched 12 MiB uniform/flip controls after Holm correction. "
            "Check E2E speed/VRAM trade-off before deciding whether to advance."
        )
    elif g1a and not orig_wins:
        route = "u512_early_exit_savings_only"
        next_action = (
            "L15 early-exit on Uniform-512 (16 MiB) is non-inferior to 28 MiB Uniform-512, "
            "while halving L0-7 to 12 MiB lost accuracy. Keep 16 MiB early-exit as minimal Pareto point."
        )
    elif orig_wins:
        route = "orig_slim12_saliency_needed"
        next_action = (
            "Full-prefix <|vision_end|> saliency significantly outperforms zero-attention Uniform-512 + Slim12. "
            "Retain original Slim12 as the accuracy-preserving 12 MiB compression policy."
        )
    else:
        route = "stop_l0_slim12"
        next_action = (
            "Neither early-exit nor Slim12 on Uniform-512 passed non-inferiority vs Uniform-512, "
            "and original Slim12 did not significantly win. Stop static layer pruning and pivot to "
            "algorithmic blind-write memory (e.g., latent readout / posterior KL distillation)."
        )

    return dict(
        is_smoke=False,
        confirmatory_allowed=True,
        g1a_inflight16_non_inferior=g1a,
        g1b_slim12_uni_non_inferior=g1b,
        g1c_slim12_attn_non_inferior=g1c,
        f1_confirmed_keys=f1_wins,
        m1_sensitive_layer_confirmed=m1_ok,
        m2_orig_slim12_significantly_better=orig_wins,
        m3_light_attn_confirmed=m3_ok,
        route=route,
        next_action=next_action,
    )
