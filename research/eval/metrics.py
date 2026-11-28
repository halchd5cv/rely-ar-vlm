"""Open-set recognition and calibration metrics for 衣来 rely.

All functions take plain arrays and return floats, so every number in a report
can be recomputed from the raw predictions.jsonl without running a model.

Notation (N samples, K known classes):
    y_i   ground truth: a known class or UNKNOWN
    ŷ_i   decision: a known class or UNKNOWN (= rejected)
    c_i   confidence in [0, 1] that the top-1 known class is correct
    s_i   knownness score; larger means "more likely a supported product"
"""
from math import comb

import numpy as np

UNKNOWN = "other"


def macro_f1(y_true, y_pred, classes):
    """Known-class Macro-F1 under open-set decisions.

        F1_k = 2·TP_k / (2·TP_k + FP_k + FN_k),   Macro-F1 = mean_k F1_k

    An unknown image accepted as k is an FP of k; a k image that is rejected or
    mislabelled is an FN of k. So false acceptance, false rejection and
    confusion all lower the score, and correct rejections cannot inflate it.
    Classes with no support and no predictions (0/0) are left out of the mean.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for k in classes:
        tp = np.sum((y_pred == k) & (y_true == k))
        fp = np.sum((y_pred == k) & (y_true != k))
        fn = np.sum((y_pred != k) & (y_true == k))
        if 2 * tp + fp + fn:
            scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else float("nan")


def auroc(known, unknown):
    """Probability that a known sample outranks an unknown one (ties count ½).

        AUROC = P(s⁺ > s⁻) + ½·P(s⁺ = s⁻)   (Mann–Whitney U / (n⁺·n⁻))

    Threshold-free: 1.0 means some threshold separates the two sets perfectly,
    0.5 means the score carries no information about knownness.
    """
    known, unknown = np.asarray(known, float), np.asarray(unknown, float)
    if not len(known) or not len(unknown):
        return float("nan")
    diff = known[:, None] - unknown[None, :]
    return float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0))


def fpr_at_tpr(known, unknown, tpr=0.95):
    """Fraction of unknowns accepted at the threshold that keeps `tpr` of knowns.

    τ is the ⌈tpr·n⁺⌉-th largest known score; FPR = mean(s⁻ ≥ τ).
    """
    known = np.sort(np.asarray(known, float))[::-1]
    if not len(known) or not len(unknown):
        return float("nan")
    tau = known[int(np.ceil(tpr * len(known))) - 1]
    return float(np.mean(np.asarray(unknown, float) >= tau))


def ece(confidence, correct, bins=15):
    """Expected Calibration Error with equal-width bins (lo, hi].

        ECE = Σ_b (|B_b| / N) · |acc(B_b) − conf(B_b)|

    0 means "80 % confident" really is right 80 % of the time. Needs hundreds
    of samples per evaluation to be stable; on tiny sets it is mostly noise.
    """
    c, y = np.asarray(confidence, float), np.asarray(correct, float)
    if not len(c):
        return float("nan")
    index = np.clip(np.ceil(c * bins).astype(int) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        members = index == b
        if members.any():
            total += members.mean() * abs(y[members].mean() - c[members].mean())
    return float(total)


def aurc(confidence, correct):
    """Area under the risk–coverage curve (Geifman & El-Yaniv, 2017).

    Accept samples in order of decreasing confidence. After accepting k of N,
        risk(k) = (#errors among the k) / k,   AURC = (1/N) Σ_k risk(k).
    Lower is better. Unknown images can never be "correct", so including them
    measures how well confidence keeps both confusions and unknowns at the back.
    Ties keep input order (stable sort).
    """
    c, y = np.asarray(confidence, float), np.asarray(correct, float)
    if not len(c):
        return float("nan")
    errors = 1 - y[np.argsort(-c, kind="stable")]
    return float(np.mean(np.cumsum(errors) / np.arange(1, len(c) + 1)))


def mcnemar(correct_a, correct_b):
    """Exact two-sided McNemar test for two systems on the same samples.

    b = #(A right, B wrong), c = #(A wrong, B right). Under H0 (equal accuracy)
    b ~ Binomial(b + c, ½), so p = min(1, 2·P(X ≤ min(b, c))).
    Returns (b, c, p).
    """
    a, z = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b, c = int(np.sum(a & ~z)), int(np.sum(~a & z))
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return b, c, float(min(1.0, p))


def bootstrap_ci(metric, *arrays, n_boot=2000, alpha=0.05, seed=0, groups=None):
    """Percentile bootstrap (1 − alpha) interval of metric(*arrays).

    Resamples whole samples with replacement, keeping arrays aligned.
    Resamples on which the metric is undefined (nan) are ignored.
    """
    arrays = [np.asarray(a) for a in arrays]
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = []
    if groups is not None:
        if len(groups) != n:
            raise ValueError("One source group per sample is required")
        _, index = np.unique(groups, return_inverse=True)
        blocks = [np.flatnonzero(index == j) for j in range(index.max()+1)]
    for _ in range(n_boot):
        if groups is None:
            i = rng.integers(0, n, n)
        else:
            i = np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
        stats.append(metric(*(a[i] for a in arrays)))
    stats = np.asarray(stats, float)
    if np.all(np.isnan(stats)):
        return float("nan"), float("nan")
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
