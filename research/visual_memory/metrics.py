"""Three-dimensional Pareto, AUABC, and cluster-grouped statistical metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest


def estimate_prefill_flops_reduction(original_tokens: int, kept_tokens: int) -> float:
    """Estimates theoretical attention prefill FLOPs reduction (1 - (K / N)^2).

    Self-attention scales quadratically with context length during prefill;
    for linear/FFN layers the saving is linear ``1 - K / N``. Reporting
    quadratic attention reduction cleanly captures prefill acceleration.
    """
    if original_tokens <= 0:
        return 0.0
    ratio = min(max(float(kept_tokens) / float(original_tokens), 0.0), 1.0)
    return float(1.0 - ratio * ratio)


def compute_auabc(budgets: Sequence[float], accuracies: Sequence[float]) -> float:
    """Computes normalized Area Under Accuracy-Budget Curve (AUABC).

    Args:
        budgets: Budget fractions in ``(0, 1]`` (e.g. ``[0.1, 0.2, 0.3, 0.5]``).
        accuracies: Corresponding accuracy / success rates in ``[0, 1]``.

    Returns:
        Normalized trapezoidal integral over ``[min(budgets), max(budgets)]``.
    """
    b = np.asarray(budgets, dtype=np.float64)
    a = np.asarray(accuracies, dtype=np.float64)
    if b.size == 0 or b.size != a.size:
        raise ValueError("budgets and accuracies must be non-empty and equal length")
    order = np.argsort(b)
    b = b[order]
    a = a[order]
    if b.size == 1:
        return float(a[0])
    span = float(b[-1] - b[0])
    if span <= 0.0:
        return float(np.mean(a))
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    area = float(trapz_fn(a, b))
    return float(area / span)


def compute_pareto_summary(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Annotates method records with Pareto frontier optimality.

    A method ``A`` dominates ``B`` across ``(accuracy, compression_ratio, speedup)``
    iff ``A >= B`` on all three metrics and ``A > B`` on at least one.
    """
    enriched = [dict(r) for r in records]
    n = len(enriched)
    for i in range(n):
        acc_i = float(enriched[i]["accuracy"])
        comp_i = float(enriched[i]["compression_ratio"])
        spd_i = float(enriched[i].get("speedup", 1.0))
        dominated = False
        for j in range(n):
            if i == j:
                continue
            acc_j = float(enriched[j]["accuracy"])
            comp_j = float(enriched[j]["compression_ratio"])
            spd_j = float(enriched[j].get("speedup", 1.0))
            ge_all = acc_j >= acc_i and comp_j >= comp_i and spd_j >= spd_i
            gt_one = acc_j > acc_i or comp_j > comp_i or spd_j > spd_i
            if ge_all and gt_one:
                dominated = True
                break
        enriched[i]["is_pareto_optimal"] = not dominated
    return enriched


def grouped_paired_bootstrap(
    group_ids: Sequence[Any],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Trajectory/video-grouped paired bootstrap for zero-leakage CI estimation.

    Resamples independent clusters (e.g. trajectories or videos) with replacement
    so multiple tasks sharing the same visual source never inflate significance.
    Computes paired difference ``delta = scores_a - scores_b``.
    """
    g = np.asarray(group_ids)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if not (g.shape == a.shape == b.shape):
        raise ValueError("group_ids, scores_a, and scores_b must have identical shapes")
    if g.size == 0:
        raise ValueError("inputs must be non-empty")

    unique_groups = np.unique(g)
    group_deltas = np.array(
        [np.mean(a[g == gid] - b[g == gid]) for gid in unique_groups],
        dtype=np.float64,
    )
    observed_delta = float(np.mean(a - b))

    rng = np.random.default_rng(seed)
    m = unique_groups.size
    boot_indices = rng.integers(0, m, size=(n_boot, m))
    boot_deltas = np.mean(group_deltas[boot_indices], axis=1)
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value against null delta == 0.
    p_pos = float(np.mean(boot_deltas >= 0.0))
    p_neg = float(np.mean(boot_deltas <= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "n_items": float(g.size),
        "n_groups": float(m),
        "mean_delta": observed_delta,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_two_sided),
    }


def exact_mcnemar_pvalue(
    correct_a: Sequence[bool | int],
    correct_b: Sequence[bool | int],
) -> dict[str, float]:
    """Exact two-sided McNemar test on paired binary correctness outcomes."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("correct_a and correct_b must have identical shapes")
    n10 = int(np.sum(a & (~b)))  # A right, B wrong
    n01 = int(np.sum((~a) & b))  # A wrong, B right
    discordant = n10 + n01
    if discordant == 0:
        pval = 1.0
    else:
        pval = float(binomtest(min(n10, n01), discordant, 0.5, alternative="two-sided").pvalue)
    return {
        "n10_a_only": float(n10),
        "n01_b_only": float(n01),
        "discordant": float(discordant),
        "p_value": pval,
    }
