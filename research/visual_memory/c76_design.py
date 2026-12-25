"""C76: cross-dataset validation of layer-wise visual KV sensitivity on LongVideoBench.

Freezes the exact 23-arm protocol under a fixed total visual KV budget of 14,336 layer-tokens
(28.00 MiB BF16 KV on Qwen2.5-VL-7B-Instruct, 28 layers):
  - Anchors (2):       full_kv, kv_uni28_grid_512 (28 x 512)
  - Track A (att256):  7 arms, target 4 layers = 256 (all 256 temporal grids covered >= 1 token),
                       remaining 24 layers = 16 x 555 + 8 x 554 (554 at symmetric positions)
  - Track B (att128):  7 arms, target 4 layers = 128, remaining 24 layers = 576 (exact C75)
  - Track C (drop0):   7 arms, target 4 layers = 0,   remaining 24 layers = 16 x 597 + 8 x 598
                       (598 at symmetric positions, exact C75)

Provides variable-K MCQA helpers (K in 2..5), temporal-grid coverage checks, video-equal paired
inference (cluster bootstrap 95% CI, exact/MC sign-flip, Holm-Bonferroni), stability/outlier
diagnostics, cross-track/cross-dataset Spearman CIs, and C75-based statistical power analysis.
"""
from __future__ import annotations

import json
import math
import re
import tarfile
from pathlib import Path
from typing import Sequence

import numpy as np

from research.visual_memory import c73_design, c74_design, c75_design

SEED = 76
BUDGET = 512
NUM_LAYERS = 28
TOTAL_LAYER_BUDGET = NUM_LAYERS * BUDGET  # 14,336 visual layer-tokens
NUM_GRIDS = 256
NUM_GROUPS = 7
GROUP_SIZE = 4

ALL_LETTERS = "ABCDE"
TARGET_VIDEOS = 180
LONG_DURATION_GROUPS: tuple[int, ...] = (600, 3600)
FRAME_SIZE: tuple[int, int] = (280, 168)  # (width, height) -> exact grid [256, 12, 20], n_vis=15,360

BOOTSTRAP_DRAWS = 10_000
EXACT_SIGN_FLIP_MAX_NNZ = c74_design.EXACT_SIGN_FLIP_MAX_NNZ
MC_SIGN_FLIP_DRAWS = c74_design.MC_SIGN_FLIP_DRAWS

LAYER_GROUPS: tuple[tuple[int, ...], ...] = c75_design.LAYER_GROUPS
GROUP_LABELS: tuple[str, ...] = c75_design.GROUP_LABELS

# Symmetric remainder placements among the 24 non-target layers (zero outcome tuning):
#   - att256: 4 * 256 + 16 * 555 + 8 * 554 = 1,024 + 8,880 + 4,432 = 14,336
#   - drop0:  4 * 0   + 16 * 597 + 8 * 598 = 0     + 9,552 + 4,784 = 14,336
ATT256_MINUS1_POSITIONS: tuple[int, ...] = (0, 3, 6, 9, 12, 15, 18, 21)
DROP0_PLUS1_POSITIONS: tuple[int, ...] = c75_design.DROP0_PLUS1_POSITIONS

ANCHOR_ARMS: tuple[str, ...] = ("full_kv", "kv_uni28_grid_512")
ATT256_ARMS: tuple[str, ...] = tuple(f"kv_att256_g{g}_512" for g in range(NUM_GROUPS))
ATT128_ARMS: tuple[str, ...] = c75_design.ATT128_ARMS
DROP0_ARMS: tuple[str, ...] = c75_design.DROP0_ARMS
ARMS: tuple[str, ...] = ANCHOR_ARMS + ATT256_ARMS + ATT128_ARMS + DROP0_ARMS  # 23 total
BOUNDED_KV_ARMS: tuple[str, ...] = tuple(a for a in ARMS if a != "full_kv")  # 22 total
FULL_COVERAGE_ARMS: tuple[str, ...] = ("kv_uni28_grid_512",) + ATT256_ARMS  # 8 arms, 256/256 grids

TRACK_ARMS: dict[str, tuple[str, ...]] = {
    "att256": ATT256_ARMS,
    "att128": ATT128_ARMS,
    "drop0": DROP0_ARMS,
}

# Pre-registered zone definitions (group indices).
SHALLOW_ZONE = (0, 1)     # L0-7
G3_ZONE = (3,)            # L12-15
MID_L8_15_ZONE = (2, 3)   # L8-15
MID_L12_19_ZONE = (3, 4)  # L12-19
DEEP_ZONE = (5, 6)        # L20-27


def _zone_arms(track: str, groups: tuple[int, ...]) -> tuple[str, ...]:
    return tuple(f"kv_{track}_g{g}_512" for g in groups)


# Tier 1: Primary confirmatory family (m=2, Holm-Bonferroni, gap-free coverage-preserving att256).
# Negative delta means G3 (L12-15) is MORE sensitive (larger drop when reduced) than shallow/deep.
PRIMARY_CONFIRMATORY_CONTRASTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("P1_att256_G3_vs_L0_7", _zone_arms("att256", G3_ZONE), _zone_arms("att256", SHALLOW_ZONE)),
    ("P2_att256_G3_vs_L20_27", _zone_arms("att256", G3_ZONE), _zone_arms("att256", DEEP_ZONE)),
)

# Tier 2: Secondary cross-dataset replication families (each separately Holm-adjusted).
SECONDARY_ATT256_ZONE_CONTRASTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("A1_att256_L8_15_vs_L0_7", _zone_arms("att256", MID_L8_15_ZONE), _zone_arms("att256", SHALLOW_ZONE)),
    ("A2_att256_L8_15_vs_L20_27", _zone_arms("att256", MID_L8_15_ZONE), _zone_arms("att256", DEEP_ZONE)),
)

SECONDARY_C75_ZONE_CONTRASTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    c75_design.PRIMARY_ZONE_CONTRASTS
)

SECONDARY_C75_G3_CONTRASTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("R1_att128_G3_vs_L0_7", _zone_arms("att128", G3_ZONE), _zone_arms("att128", SHALLOW_ZONE)),
    ("R2_att128_G3_vs_L20_27", _zone_arms("att128", G3_ZONE), _zone_arms("att128", DEEP_ZONE)),
    ("R3_drop0_G3_vs_L0_7", _zone_arms("drop0", G3_ZONE), _zone_arms("drop0", SHALLOW_ZONE)),
    ("R4_drop0_G3_vs_L20_27", _zone_arms("drop0", G3_ZONE), _zone_arms("drop0", DEEP_ZONE)),
)

SECONDARY_L12_19_CONTRASTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("S0a_att256_L12_19_vs_L0_7", _zone_arms("att256", MID_L12_19_ZONE), _zone_arms("att256", SHALLOW_ZONE)),
    ("S0b_att256_L12_19_vs_L20_27", _zone_arms("att256", MID_L12_19_ZONE), _zone_arms("att256", DEEP_ZONE)),
    ("S1_att128_L12_19_vs_L0_7", _zone_arms("att128", MID_L12_19_ZONE), _zone_arms("att128", SHALLOW_ZONE)),
    ("S2_att128_L12_19_vs_L20_27", _zone_arms("att128", MID_L12_19_ZONE), _zone_arms("att128", DEEP_ZONE)),
    ("S3_drop0_L12_19_vs_L0_7", _zone_arms("drop0", MID_L12_19_ZONE), _zone_arms("drop0", SHALLOW_ZONE)),
    ("S4_drop0_L12_19_vs_L20_27", _zone_arms("drop0", MID_L12_19_ZONE), _zone_arms("drop0", DEEP_ZONE)),
)

# Reused primitives (zero duplication).
select_grid_balanced = c73_design.select_grid_balanced
exact_or_mc_sign_flip_p = c74_design.exact_or_mc_sign_flip_p
holm_adjust = c74_design.holm_adjust
spearman_rank_corr = c75_design.spearman_rank_corr

_OPT_PREFIX_RE = re.compile(r"^\s*[A-E][\.\:\)]\s*")


def _parse_group_schedule(name: str) -> tuple[str, int] | None:
    for prefix, track in (
        ("kv_att256_g", "att256"),
        ("att256_g", "att256"),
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
    n_vis: int = 15360,
) -> list[int]:
    """Return exact per-layer visual KV token budgets for any C76 arm or schedule name."""
    if num_layers <= 0 or base_budget < 0 or n_vis < 0:
        raise ValueError(f"Invalid args: num_layers={num_layers}, base_budget={base_budget}, n_vis={n_vis}")

    if arm_or_schedule in ("full", "full_kv"):
        return [int(n_vis)] * num_layers
    if arm_or_schedule in ("uni28", "kv_uni28_grid_512"):
        return c75_design.layer_budgets("uni28", num_layers=num_layers, base_budget=base_budget, n_vis=n_vis)

    parsed = _parse_group_schedule(arm_or_schedule)
    if parsed is None:
        raise ValueError(f"Unknown C76 arm/schedule: {arm_or_schedule!r}")
    track, g = parsed

    if track in ("att128", "drop0"):
        return c75_design.layer_budgets(arm_or_schedule, num_layers=num_layers, base_budget=base_budget, n_vis=n_vis)

    # Track A: att256 (coverage-preserving: 4*256 + 16*555 + 8*554 = 14,336)
    if num_layers != NUM_LAYERS or base_budget != BUDGET or n_vis < 555:
        raise ValueError(
            f"C76 att256 schedule {arm_or_schedule!r} requires num_layers=28, base_budget=512, n_vis>=555 "
            f"(got num_layers={num_layers}, base_budget={base_budget}, n_vis={n_vis})"
        )
    target_layers = set(LAYER_GROUPS[g])
    remaining = [l_idx for l_idx in range(num_layers) if l_idx not in target_layers]
    minus1_layers = {remaining[pos] for pos in ATT256_MINUS1_POSITIONS}
    budgets = []
    for i in range(num_layers):
        if i in target_layers:
            budgets.append(256)
        elif i in minus1_layers:
            budgets.append(554)
        else:
            budgets.append(555)

    if len(budgets) != num_layers or sum(budgets) != TOTAL_LAYER_BUDGET:
        raise ValueError(f"Budget invariant failed for {arm_or_schedule}: len={len(budgets)}, sum={sum(budgets)}")
    if any(b < 0 or b > n_vis for b in budgets):
        raise ValueError(f"Out-of-range budget for {arm_or_schedule}: {budgets}")
    return budgets


def expected_multiset(track: str) -> list[int]:
    """Return sorted expected per-layer token count multiset for a bounded track."""
    if track == "att256":
        return sorted([256] * 4 + [554] * 8 + [555] * 16)
    if track == "att128":
        return sorted([128] * 4 + [576] * 24)
    if track == "drop0":
        return sorted([0] * 4 + [597] * 16 + [598] * 8)
    raise ValueError(f"Unknown track: {track!r}")


def temporal_grid_coverage(idx: np.ndarray, n_vis: int, num_grids: int = NUM_GRIDS) -> int:
    """Count distinct temporal grids containing at least one selected visual token."""
    if num_grids <= 0 or n_vis <= 0 or n_vis % num_grids != 0:
        raise ValueError(f"n_vis={n_vis} not divisible by num_grids={num_grids}")
    arr = np.asarray(idx, dtype=np.int64)
    if arr.size == 0:
        return 0
    if int(arr.min()) < 0 or int(arr.max()) >= n_vis:
        raise ValueError(f"Index out of bounds [0, {n_vis}): min={int(arr.min())}, max={int(arr.max())}")
    width = n_vis // num_grids
    return int(np.unique(arr // width).size)


def verify_temporal_grid_coverage(
    per_layer_idx: Sequence[np.ndarray],
    n_vis: int,
    arm: str,
    num_grids: int = NUM_GRIDS,
) -> list[int]:
    """Return per-layer covered grid counts and assert 256/256 coverage for FULL_COVERAGE_ARMS."""
    covered = [temporal_grid_coverage(idx, n_vis, num_grids=num_grids) for idx in per_layer_idx]
    if arm in FULL_COVERAGE_ARMS and any(c != num_grids for c in covered):
        raise ValueError(
            f"Temporal coverage invariant violated for {arm}: min={min(covered)}, expected={num_grids}, counts={covered}"
        )
    return covered


def strip_option_prefix(text: str) -> str:
    return _OPT_PREFIX_RE.sub("", str(text).strip())


def format_letters_prose(letters: str) -> str:
    if len(letters) == 2:
        return f"{letters[0]} or {letters[1]}"
    return ", ".join(letters[:-1]) + f", or {letters[-1]}"


def build_mcqa_prompt_k(question: str, options: Sequence[str]) -> str:
    """Format a K-option (2 <= K <= 5) MCQA prompt matching cloud_vlm.build_mcqa_prompt when K=4."""
    k = len(options)
    if not 2 <= k <= len(ALL_LETTERS):
        raise ValueError(f"Expected 2..{len(ALL_LETTERS)} options, got {k}")
    letters = ALL_LETTERS[:k]
    formatted: list[str] = []
    for idx, opt in enumerate(options):
        text = str(opt).strip()
        if not text:
            raise ValueError(f"Empty option text at index {idx}")
        letter = letters[idx]
        if len(text) >= 2 and text[0].upper() == letter and text[1] in (".", ":", ")"):
            formatted.append(text)
        else:
            formatted.append(f"{letter}. {text}")
    opts_block = "\n".join(formatted)
    return (
        "Watch the video frames carefully and answer the multiple-choice question.\n"
        f"Question: {question.strip()}\n"
        f"{opts_block}\n"
        f"Respond with ONLY the single option letter ({format_letters_prose(letters)})."
    )


def build_cyclic_option_permutations_k(
    options: Sequence[str],
    answer_idx: int,
) -> list[dict]:
    """Build K cyclic option rotations (0..K-1), updating labels and ground-truth index."""
    k = len(options)
    if not 2 <= k <= len(ALL_LETTERS):
        raise ValueError(f"Expected 2..{len(ALL_LETTERS)} options, got {k}")
    if not isinstance(answer_idx, (int, np.integer)) or isinstance(answer_idx, bool) or not 0 <= int(answer_idx) < k:
        raise ValueError(f"Invalid answer_idx={answer_idx!r} for {k} options")
    ans_i = int(answer_idx)
    letters = ALL_LETTERS[:k]
    bare = [strip_option_prefix(o) for o in options]
    if any(not b for b in bare):
        raise ValueError("Empty option text after stripping label prefix")

    perms: list[dict] = []
    for shift in range(k):
        # Position i receives old option (i - shift) % k; old ans_i moves to (ans_i + shift) % k.
        new_opts = [f"{letters[i]}. {bare[(i - shift) % k]}" for i in range(k)]
        new_ans_idx = (ans_i + shift) % k
        perms.append(
            dict(
                shift=shift,
                num_options=k,
                letters=letters,
                options=new_opts,
                answer_idx=new_ans_idx,
                answer=letters[new_ans_idx],
            )
        )
    return perms


def credit_k(logits: Sequence[float] | np.ndarray, gt: int) -> tuple[float, int, int]:
    """Return (tie_fraction, strict_correct, argmax_correct) for K-way (2 <= K <= 5) logits."""
    v = np.asarray(logits, dtype=np.float64)
    if v.ndim != 1 or not 2 <= len(v) <= len(ALL_LETTERS) or not np.isfinite(v).all():
        raise ValueError(f"Invalid K-way logits: shape={v.shape}")
    if not 0 <= int(gt) < len(v):
        raise ValueError(f"Invalid gt={gt} for K={len(v)}")
    top = v == v.max()
    tie_fraction = float(top[gt]) / int(top.sum())
    strict = int(bool(top[gt]) and int(top.sum()) == 1)
    argmax = int(int(v.argmax()) == gt)
    return tie_fraction, strict, argmax


def margin_k(logits: Sequence[float] | np.ndarray, gt: int) -> float:
    """Return logit[gt] - max_{j != gt} logit[j] for K-way logits."""
    v = np.asarray(logits, dtype=np.float64)
    if v.ndim != 1 or not 2 <= len(v) <= len(ALL_LETTERS) or not np.isfinite(v).all():
        raise ValueError(f"Invalid K-way logits: shape={v.shape}")
    if not 0 <= int(gt) < len(v):
        raise ValueError(f"Invalid gt={gt} for K={len(v)}")
    return float(v[gt] - np.delete(v, int(gt)).max())


def _outlier_diagnostics(vid_deltas: np.ndarray, videos: Sequence[str], obs: float) -> dict:
    n_v = len(videos)
    if n_v > 1:
        total = float(vid_deltas.sum())
        lovo = (total - vid_deltas) / float(n_v - 1)
        lovo_min = float(lovo.min())
        lovo_max = float(lovo.max())
    else:
        lovo_min = None
        lovo_max = None

    # Drop the 2 videos with the largest |delta_v| to test influence concentration.
    order_abs = np.argsort(-np.abs(vid_deltas), kind="mergesort")
    if n_v > 2:
        keep_mask = np.ones(n_v, dtype=bool)
        keep_mask[order_abs[:2]] = False
        leave_top2_delta = float(vid_deltas[keep_mask].mean())
        top2_removed = [str(videos[int(i)]) for i in order_abs[:2]]
    else:
        leave_top2_delta = None
        top2_removed = []

    top5_influential = [
        dict(video_id=str(videos[int(i)]), delta=float(vid_deltas[int(i)]))
        for i in order_abs[: min(5, n_v)]
    ]

    if obs < -1e-12:
        neg_sorted = sorted((float(x) for x in vid_deltas if x < -1e-12))
        top2_share = float(sum(neg_sorted[:2]) / float(vid_deltas.sum())) if neg_sorted else None
    elif obs > 1e-12:
        pos_sorted = sorted((float(x) for x in vid_deltas if x > 1e-12), reverse=True)
        top2_share = float(sum(pos_sorted[:2]) / float(vid_deltas.sum())) if pos_sorted else None
    else:
        top2_share = None

    return dict(
        leave_one_video_out_min_delta=lovo_min,
        leave_one_video_out_max_delta=lovo_max,
        leave_top2_abs_videos_out_delta=leave_top2_delta,
        top2_abs_videos_removed=top2_removed,
        top2_same_sign_share=top2_share,
        top5_influential_videos=top5_influential,
    )


def _paired_summary_from_vectors(
    videos: list[str],
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    margin_a: np.ndarray,
    margin_b: np.ndarray,
    seed: int = SEED,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    n_v = len(videos)
    if n_v == 0:
        raise ValueError("Cannot compute paired contrast on zero videos")
    vid_deltas = vec_a - vec_b
    m_deltas = margin_a - margin_b
    obs = float(vid_deltas.mean())

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_v, size=(draws, n_v))
    boot = vid_deltas[boot_idx].mean(axis=1)
    ci95 = [float(x) for x in np.percentile(boot, [2.5, 97.5]).tolist()]

    p_val, p_method, n_nz = exact_or_mc_sign_flip_p(vid_deltas, seed=seed)
    out = dict(
        n_videos=n_v,
        n_nonzero_videos=int(n_nz),
        delta=obs,
        sd_videos=float(vid_deltas.std(ddof=1)) if n_v > 1 else 0.0,
        ci95=ci95,
        p_sign_flip=float(p_val),
        p_method=p_method,
        wins=int((vid_deltas > 1e-12).sum()),
        ties=int((np.abs(vid_deltas) <= 1e-12).sum()),
        losses=int((vid_deltas < -1e-12).sum()),
        mean_delta_margin=float(m_deltas.mean()),
    )
    out.update(_outlier_diagnostics(vid_deltas, videos, obs))
    return out


def paired_video_arm_comparison(
    arm: str,
    ref: str,
    videos: list[str],
    video_tie: dict[tuple[str, str], float],
    video_margin: dict[tuple[str, str], float],
    q_tie: dict[str, dict[tuple[str, str], float]],
    q_strict: dict[str, dict[tuple[str, str], float]],
    q_margin: dict[str, dict[tuple[str, str], float]],
    seed: int = SEED,
    include_per_video: bool = True,
) -> dict:
    """Video-equal paired comparison between two arms (matches video-equal mean difference)."""
    vec_a = np.array([float(video_tie[(v, arm)]) for v in videos], dtype=np.float64)
    vec_b = np.array([float(video_tie[(v, ref)]) for v in videos], dtype=np.float64)
    ma = np.array([float(video_margin[(v, arm)]) for v in videos], dtype=np.float64)
    mb = np.array([float(video_margin[(v, ref)]) for v in videos], dtype=np.float64)

    res = _paired_summary_from_vectors(videos, vec_a, vec_b, ma, mb, seed=seed)
    res["arm"] = arm
    res["ref"] = ref

    q_wins = q_ties = q_losses = 0
    q_deltas: list[float] = []
    for qk in sorted(q_tie[arm].keys()):
        d_q = float(q_tie[arm][qk] - q_tie[ref][qk])
        q_deltas.append(d_q)
        if d_q > 1e-12:
            q_wins += 1
        elif d_q < -1e-12:
            q_losses += 1
        else:
            q_ties += 1
    res.update(
        question_wins=q_wins,
        question_ties=q_ties,
        question_losses=q_losses,
        question_level_delta=float(np.mean(q_deltas)) if q_deltas else 0.0,
    )
    if include_per_video:
        pvd = [
            dict(
                video_id=v,
                tie_a=float(vec_a[i]),
                tie_b=float(vec_b[i]),
                delta_tie=float(vec_a[i] - vec_b[i]),
                delta_margin=float(ma[i] - mb[i]),
            )
            for i, v in enumerate(videos)
        ]
        pvd.sort(key=lambda r: (-abs(r["delta_tie"]), r["video_id"]))
        res["per_video_deltas"] = pvd
    return res


def paired_zone_contrast(
    zone_a_arms: tuple[str, ...],
    zone_b_arms: tuple[str, ...],
    videos: list[str],
    video_tie: dict[tuple[str, str], float],
    video_margin: dict[tuple[str, str], float],
    seed: int = SEED,
) -> dict:
    """Video-equal paired contrast between mean(zone_a_arms) and mean(zone_b_arms)."""
    vec_a = np.array([float(np.mean([video_tie[(v, a)] for a in zone_a_arms])) for v in videos], dtype=np.float64)
    vec_b = np.array([float(np.mean([video_tie[(v, b)] for b in zone_b_arms])) for v in videos], dtype=np.float64)
    ma = np.array([float(np.mean([video_margin[(v, a)] for a in zone_a_arms])) for v in videos], dtype=np.float64)
    mb = np.array([float(np.mean([video_margin[(v, b)] for b in zone_b_arms])) for v in videos], dtype=np.float64)
    res = _paired_summary_from_vectors(videos, vec_a, vec_b, ma, mb, seed=seed)
    res["zone_a_arms"] = list(zone_a_arms)
    res["zone_b_arms"] = list(zone_b_arms)
    return res


def bootstrap_most_sensitive_group_stability(
    videos: list[str],
    video_tie: dict[tuple[str, str], float],
    video_margin: dict[tuple[str, str], float],
    track_arms: Sequence[str],
    ref_arm: str = "kv_uni28_grid_512",
    seed: int = SEED,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Video-cluster bootstrap frequency with which each layer group is the most sensitive."""
    n_v = len(videos)
    n_g = len(track_arms)
    if n_v == 0 or n_g != NUM_GROUPS:
        raise ValueError(f"Expected non-empty videos and {NUM_GROUPS} track arms, got {n_v}, {n_g}")

    mat_tie = np.array(
        [[float(video_tie[(v, a)] - video_tie[(v, ref_arm)]) for a in track_arms] for v in videos],
        dtype=np.float64,
    )
    mat_margin = np.array(
        [[float(video_margin[(v, a)] - video_margin[(v, ref_arm)]) for a in track_arms] for v in videos],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_v, size=(draws, n_v))

    def _argmin_stats(mat: np.ndarray) -> dict:
        boot_means = mat[idx].mean(axis=1)  # (draws, 7)
        winners = np.argmin(boot_means, axis=1)
        freqs = [float(np.mean(winners == g)) for g in range(n_g)]
        obs_means = mat.mean(axis=0)
        obs_argmin = int(np.argmin(obs_means))
        return dict(
            group_labels=list(GROUP_LABELS),
            observed_most_sensitive_group=GROUP_LABELS[obs_argmin],
            observed_deltas=[float(x) for x in obs_means.tolist()],
            bootstrap_most_sensitive_freq=freqs,
            p_g3_most_sensitive=freqs[3],
            p_g2_or_g3_most_sensitive=float(freqs[2] + freqs[3]),
        )

    return dict(
        n_videos=n_v,
        draws=draws,
        tie=_argmin_stats(mat_tie),
        margin=_argmin_stats(mat_margin),
    )


def bootstrap_spearman_ci(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    *,
    independent: bool = False,
    seed: int = SEED,
    draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Compute Spearman rho on column means of (N, G) matrices with bootstrap 95% CI.

    - independent=False: paired video-cluster resampling (cross-track comparison on same videos).
    - independent=True:  independent resampling of both matrices (cross-dataset C76 vs C75).
    """
    a = np.asarray(mat_a, dtype=np.float64)
    b = np.asarray(mat_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"Expected 2D matrices with matching columns, got {a.shape} and {b.shape}")
    if not independent and a.shape[0] != b.shape[0]:
        raise ValueError(f"Paired bootstrap requires equal row counts, got {a.shape[0]} and {b.shape[0]}")

    obs = spearman_rank_corr(a.mean(axis=0), b.mean(axis=0))
    rng = np.random.default_rng(seed)
    n_a, n_b = a.shape[0], b.shape[0]
    rhos: list[float] = []
    idx_a = rng.integers(0, n_a, size=(draws, n_a))
    idx_b = rng.integers(0, n_b, size=(draws, n_b)) if independent else idx_a
    # Compute mean profiles in vectorized chunks for speed
    chunk = 1000
    for start in range(0, draws, chunk):
        end = min(start + chunk, draws)
        ma = a[idx_a[start:end]].mean(axis=1)
        mb = b[idx_b[start:end]].mean(axis=1)
        for row_a, row_b in zip(ma, mb):
            r = spearman_rank_corr(row_a, row_b)
            if r is not None:
                rhos.append(r)

    if rhos:
        ci95 = [float(x) for x in np.percentile(rhos, [2.5, 97.5]).tolist()]
        p_pos = float(np.mean(np.asarray(rhos) > 0.0))
    else:
        ci95 = [None, None]
        p_pos = None
    return dict(
        rho=obs,
        ci95=ci95,
        p_boot_gt_zero=p_pos,
        valid_draws=len(rhos),
        total_draws=draws,
        independent_resample=bool(independent),
    )


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _inv_norm(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_power_normal(n: int, delta: float, sd: float, alpha_two_sided: float) -> float:
    """Two-sided paired-difference power under normal approximation."""
    if n <= 0 or sd <= 0.0 or not 0.0 < alpha_two_sided < 1.0:
        raise ValueError(f"Invalid power args: n={n}, sd={sd}, alpha={alpha_two_sided}")
    z_crit = _inv_norm(1.0 - alpha_two_sided / 2.0)
    ncp = abs(delta) / (sd / math.sqrt(float(n)))
    return float((1.0 - _norm_cdf(z_crit - ncp)) + _norm_cdf(-z_crit - ncp))


def required_n_for_power(target_power: float, delta: float, sd: float, alpha_two_sided: float) -> int | None:
    """Minimum integer N reaching target_power (up to 5,000)."""
    for n in range(10, 5001):
        if paired_power_normal(n, delta, sd, alpha_two_sided) >= target_power:
            return n
    return None


def compute_c75_power_analysis(
    c75_archive: Path | None = None,
    *,
    q_per_video_target: float = 2.447,
    alpha_family: float = 0.05,
    family_size: int = 2,
) -> dict:
    """Compute reproducible statistical power table from the archived C75 dev32 results."""
    if c75_archive is None:
        c75_archive = (
            Path(__file__).resolve().parents[2]
            / "research/results/baselines_2026/c75_kv_layer_sensitivity_bb5f7dc3a03e.tar.gz"
        )
    if not c75_archive.is_file():
        raise FileNotFoundError(f"C75 archive not found: {c75_archive}")

    cases = []
    with tarfile.open(c75_archive, "r:gz") as tf:
        for name in sorted(tf.getnames()):
            if "/case_" in name and name.endswith(".json"):
                member = tf.extractfile(name)
                if member is not None:
                    cases.append(json.loads(member.read()))
    if len(cases) != 32:
        raise ValueError(f"Expected 32 C75 cases, found {len(cases)}")

    videos = sorted(c["video"] for c in cases)
    vid_arm: dict[tuple[str, str], float] = {}
    for c in cases:
        v = c["video"]
        buckets: dict[str, list[float]] = {}
        for r in c["rows"]:
            buckets.setdefault(r["arm"], []).append(float(r["tie_fraction"]))
        for a, vals in buckets.items():
            vid_arm[(v, a)] = float(np.mean(vals))

    drop2 = {"5LU_XY0z2ZY", "7tLtu3QT2OI"}
    v30 = [v for v in videos if v not in drop2]
    q_adj = math.sqrt(3.0 / float(q_per_video_target))
    alpha_eff = float(alpha_family) / float(family_size)

    specs = [
        (
            "att128_G3_vs_L0_7",
            lambda v: vid_arm[(v, "kv_att128_g3_512")]
            - 0.5 * (vid_arm[(v, "kv_att128_g0_512")] + vid_arm[(v, "kv_att128_g1_512")]),
            (0.025, 0.030, 0.035),
        ),
        (
            "att128_G3_vs_L20_27",
            lambda v: vid_arm[(v, "kv_att128_g3_512")]
            - 0.5 * (vid_arm[(v, "kv_att128_g5_512")] + vid_arm[(v, "kv_att128_g6_512")]),
            (0.025, 0.030, 0.035),
        ),
        (
            "att128_L8_15_vs_L0_7",
            lambda v: 0.5 * (vid_arm[(v, "kv_att128_g2_512")] + vid_arm[(v, "kv_att128_g3_512")])
            - 0.5 * (vid_arm[(v, "kv_att128_g0_512")] + vid_arm[(v, "kv_att128_g1_512")]),
            (0.015, 0.020, 0.025),
        ),
        (
            "att128_L8_15_vs_L20_27",
            lambda v: 0.5 * (vid_arm[(v, "kv_att128_g2_512")] + vid_arm[(v, "kv_att128_g3_512")])
            - 0.5 * (vid_arm[(v, "kv_att128_g5_512")] + vid_arm[(v, "kv_att128_g6_512")]),
            (0.015, 0.020, 0.025),
        ),
    ]

    results = {}
    for label, fn, mdes in specs:
        a32 = np.array([fn(v) for v in videos], dtype=np.float64)
        a30 = np.array([fn(v) for v in v30], dtype=np.float64)
        sd32 = float(a32.std(ddof=1))
        sd30 = float(a30.std(ddof=1))
        sd32_adj = sd32 * q_adj
        grid = {}
        for mde in mdes:
            grid[f"{mde*100:.1f}pp"] = dict(
                n80_raw=required_n_for_power(0.80, mde, sd32, alpha_eff),
                n80_q_adj=required_n_for_power(0.80, mde, sd32_adj, alpha_eff),
                power_at_n={
                    str(n): dict(
                        raw=round(paired_power_normal(n, mde, sd32, alpha_eff), 4),
                        q_adj=round(paired_power_normal(n, mde, sd32_adj, alpha_eff), 4),
                    )
                    for n in (100, 140, 160, 180, 200)
                },
            )
        results[label] = dict(
            obs_mean_32=float(a32.mean()),
            obs_mean_drop2_30=float(a30.mean()),
            sd_32=sd32,
            sd_32_q_adj=sd32_adj,
            sd_drop2_30=sd30,
            mde_table=grid,
        )

    return dict(
        c75_archive=str(c75_archive),
        n_c75_videos=len(videos),
        q_per_video_c75=3.0,
        q_per_video_target=float(q_per_video_target),
        q_variance_inflation=float(q_adj),
        alpha_family=float(alpha_family),
        family_size=int(family_size),
        alpha_effective_bonferroni=float(alpha_eff),
        recommended_n_videos=TARGET_VIDEOS,
        contrasts=results,
    )
