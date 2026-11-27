"""Open-Set Generalized Logit Adjustment (GLA) Calibrator and Risk-Sensitive Rejection.

Formulation (adapted from GLA, CVPR 2024, to open-set VLM calibration):
    z_GLA,k(x) = z_TDE,k(x) / T - gamma * log(pi_zs,k) + b_k,   k in {1..K}
    p(y = k | x) = softmax(z_GLA(x))_k
    c(x) = max_k p(y = k | x)

Open-set Knownness Score:
    E_known(x) = logsumexp_k(z_GLA,k(x))
    s(x) = w_msp * c(x) + w_energy * sigmoid((E_known(x) - z_other(x) / T) / energy_temp)
Reject as UNKNOWN ('other') if s(x) < tau_ood or (p_(1) - p_(2)) < min_margin.

Leakage-free evaluation protocols:
    1. Fixed-Default (Zero-Fit): fixed parameters, pi_zs uniform or estimated on external/unlabeled ref.
    2. 5-Fold Stratified Out-of-Fold CV: pi_zs (unlabeled 4/5 marginal) and thresholds fitted strictly
       on 4/5 folds and evaluated only on the held-out 1/5 fold.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "research" / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from metrics import UNKNOWN, ece, fpr_at_tpr, macro_f1


@dataclass(frozen=True)
class GLAConfig:
    temperature: float = 1.35
    gamma: float = 0.65
    w_msp: float = 0.60
    energy_temp: float = 1.50
    tau_ood: float = 0.48
    min_margin: float = 0.025


def softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def logsumexp(logits):
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True)), axis=-1)


def sigmoid(x):
    x = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def estimate_unsupervised_prior(z_known, base_temp=1.0, eps=1e-4):
    """Estimate foundation model marginal prior pi_zs from unlabeled logits."""
    probs = softmax(np.asarray(z_known, dtype=np.float64) / base_temp)
    marginal = np.mean(probs, axis=0)
    marginal = np.clip(marginal, eps, None)
    return marginal / np.sum(marginal)


def apply_gla(z_known, prior=None, temperature=1.35, gamma=0.65, bias=None):
    """Apply temperature scaling and GLA prior debiasing to known-class logits."""
    z = np.asarray(z_known, dtype=np.float64) / max(float(temperature), 1e-6)
    if prior is not None and gamma != 0.0:
        p = np.clip(np.asarray(prior, dtype=np.float64), 1e-6, None)
        p = p / np.sum(p)
        z = z - float(gamma) * np.log(p)[None, :]
    if bias is not None:
        z = z + np.asarray(bias, dtype=np.float64)[None, :]
    probs = softmax(z)
    return z, probs


def compute_knownness(z_gla, z_other, probs, config=GLAConfig()):
    """Compute open-set knownness score s(x) in [0, 1] combining MSP and Energy contrast."""
    msp = np.max(probs, axis=-1)
    e_known = logsumexp(z_gla)
    z_oth = np.asarray(z_other, dtype=np.float64) / max(float(config.temperature), 1e-6)
    energy_prob = sigmoid((e_known - z_oth) / max(float(config.energy_temp), 1e-6))
    w_msp = float(config.w_msp)
    return w_msp * msp + (1.0 - w_msp) * energy_prob


def predict_open_set(z_known, z_other, classes, prior=None, config=GLAConfig(), bias=None):
    """Run calibrated GLA + open-set rejection and return decisions, probs, knownness."""
    z_gla, probs = apply_gla(z_known, prior=prior, temperature=config.temperature, gamma=config.gamma, bias=bias)
    knownness = compute_knownness(z_gla, z_other, probs, config=config)

    sorted_probs = np.sort(probs, axis=-1)
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    top_idx = np.argmax(probs, axis=-1)
    classes_arr = np.asarray(classes)

    reject = (knownness < config.tau_ood) | (margin < config.min_margin)
    decisions = np.where(reject, UNKNOWN, classes_arr[top_idx])
    return decisions, probs, knownness, z_gla


def fit_gla_fold(z_known_tr, z_other_tr, labels_tr, classes, max_ood_far=0.06):
    """Fit GLA hyperparameters strictly on one training fold (never touching held-out fold)."""
    prior = estimate_unsupervised_prior(z_known_tr, base_temp=1.0)
    labels_arr = np.asarray(labels_tr)
    is_known = labels_arr != UNKNOWN

    best_score = -1e9
    best_cfg = GLAConfig()

    # Stage 1: Fit (temperature, gamma) for calibration & closed-set accuracy + OOD separation
    best_cal = (1.35, 0.65)
    best_cal_obj = -1e9
    for temp in (1.0, 1.25, 1.5, 1.8, 2.2):
        for gamma in (0.0, 0.35, 0.65, 0.90):
            z_gla, probs = apply_gla(z_known_tr, prior=prior, temperature=temp, gamma=gamma)
            top1 = np.asarray(classes)[np.argmax(probs, axis=-1)]
            msp = np.max(probs, axis=-1)
            known_acc = float(np.mean(top1[is_known] == labels_arr[is_known]))
            known_ece = ece(msp[is_known], top1[is_known] == labels_arr[is_known], bins=10)
            # Balance closed-set accuracy and ECE calibration
            obj = known_acc - 0.5 * known_ece
            if obj > best_cal_obj:
                best_cal_obj = obj
                best_cal = (temp, gamma)

    temp, gamma = best_cal
    # Stage 2: Fit open-set rejection parameters under OOD FAR constraint
    for w_msp in (0.4, 0.6, 0.8):
        for min_margin in (0.01, 0.025, 0.05):
            probe_cfg = GLAConfig(temperature=temp, gamma=gamma, w_msp=w_msp, tau_ood=0.0, min_margin=min_margin)
            _, probs, knownness, _ = predict_open_set(z_known_tr, z_other_tr, classes, prior=prior, config=probe_cfg)
            # Candidate thresholds from quantiles of known & unknown knownness
            cand_taus = np.quantile(knownness, np.linspace(0.15, 0.85, 29))
            for tau in cand_taus:
                cfg = GLAConfig(
                    temperature=temp, gamma=gamma, w_msp=w_msp, tau_ood=float(tau), min_margin=min_margin
                )
                dec, _, _, _ = predict_open_set(z_known_tr, z_other_tr, classes, prior=prior, config=cfg)
                far = float(np.mean(dec[~is_known] != UNKNOWN)) if (~is_known).any() else 0.0
                if far > max_ood_far:
                    continue
                f1 = macro_f1(labels_arr, dec, classes)
                if f1 > best_score:
                    best_score = f1
                    best_cfg = cfg

    # Fallback if no threshold met max_ood_far
    if best_score < 0:
        best_cfg = GLAConfig(temperature=temp, gamma=gamma, w_msp=0.6, tau_ood=float(np.median(knownness)), min_margin=0.025)

    return prior, best_cfg


def cross_validate_gla(z_known, z_other, labels, domains, classes, n_splits=5, seed=42, max_ood_far=0.06):
    """Run leak-free Stratified K-Fold Out-of-Fold GLA calibration."""
    n = len(labels)
    strata = [f"{l}|{d}" for l, d in zip(labels, domains)]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_decisions = np.empty(n, dtype=object)
    oof_probs = np.zeros((n, len(classes)), dtype=np.float64)
    oof_knownness = np.zeros(n, dtype=np.float64)
    oof_z_gla = np.zeros((n, len(classes)), dtype=np.float64)
    fold_configs = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n), strata)):
        prior, cfg = fit_gla_fold(
            z_known[tr_idx], z_other[tr_idx], np.asarray(labels)[tr_idx], classes, max_ood_far=max_ood_far
        )
        dec, probs, kn, zg = predict_open_set(z_known[va_idx], z_other[va_idx], classes, prior=prior, config=cfg)
        oof_decisions[va_idx] = dec
        oof_probs[va_idx] = probs
        oof_knownness[va_idx] = kn
        oof_z_gla[va_idx] = zg
        fold_configs.append({"fold": fold_idx, "config": cfg.__dict__, "prior": [round(float(x), 5) for x in prior]})

    return {
        "decisions": oof_decisions,
        "probs": oof_probs,
        "knownness": oof_knownness,
        "z_gla": oof_z_gla,
        "fold_configs": fold_configs,
    }
