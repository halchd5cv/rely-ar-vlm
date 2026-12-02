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
from scipy.stats import beta as beta_dist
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


def fit_gla_fold(z_known_tr, z_other_tr, labels_tr, classes, max_ood_far=0.06, *, fit_prior=True):
    """Fit GLA hyperparameters strictly on one training fold (never touching held-out fold)."""
    labels_arr = np.asarray(labels_tr)
    is_known = labels_arr != UNKNOWN
    if not (is_known.any() and (~is_known).any()) or not 0 <= max_ood_far <= 1:
        raise ValueError("Fold FAR calibration requires known and unknown samples and a target in [0, 1]")
    prior = estimate_unsupervised_prior(z_known_tr, base_temp=1.0) if fit_prior else None

    best_score = -1e9
    best_cfg = GLAConfig()

    # Stage 1: Fit (temperature, gamma) for calibration & closed-set accuracy + OOD separation
    best_cal = (1.35, 0.65)
    best_cal_obj = -1e9
    for temp in (1.0, 1.25, 1.5, 1.8, 2.2):
        for gamma in ((0.0, 0.35, 0.65, 0.90) if fit_prior else (0.0,)):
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

    # The grid can omit the entire feasible tail. Keep successful grid fits unchanged.
    if best_score < 0:
        probe = GLAConfig(temperature=temp, gamma=gamma, w_msp=0.6, tau_ood=0.0, min_margin=0.025)
        decisions, _, scores, _ = predict_open_set(z_known_tr, z_other_tr, classes, prior=prior, config=probe)
        eligible = np.sort(scores[(~is_known) & (decisions != UNKNOWN)])[::-1]
        allowed = int(np.floor(max_ood_far * (~is_known).sum()))
        # The gate accepts equality. Exclude the whole tie at the (allowed+1)-th unknown.
        tau = float(np.nextafter(eligible[allowed], np.inf)) if allowed < len(eligible) else 0.0
        best_cfg = GLAConfig(temperature=temp, gamma=gamma, w_msp=probe.w_msp,
                             tau_ood=tau, min_margin=probe.min_margin)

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


def rcps_binomial_ucb(false_accepts, n_unknown, delta=0.05):
    """Exact Clopper-Pearson / Bates et al. (JACM 2021) RCPS upper confidence bound.

    For k false accepts out of n_unknown calibration OOD samples:
        R_hat^+(k; n, delta) = sup { p in [0, 1] : P(Binomial(n, p) <= k) >= delta }
                             = Beta^{-1}(1 - delta; k + 1, n - k)
    Guarantees population FAR <= alpha with probability at least 1 - delta when R_hat^+ <= alpha.
    """
    n = int(n_unknown)
    k = int(false_accepts)
    if n <= 0 or not 0 <= k <= n or not 0 < delta < 1:
        raise ValueError("Expected n > 0, 0 <= k <= n and 0 < delta < 1")
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - float(delta), k + 1, n - k))


def fit_source_gla_calibrator(
    z_known_ens,
    z_other_ens,
    labels,
    classes,
    domains=None,
    z_known_zs=None,
    z_other_zs=None,
    max_ood_far=0.06,
    rcps_delta=0.05,
    default_temperature=1.35,
):
    """Fit fixed service GLA-Ens calibration parameters strictly on source training features.

    Designed for zero-leakage deployment export into `causal_gla_adapter.npz` (matching
    `ProductClassifier._gla_ens_predict`, where `prior_src` and `prior_zs` are already
    applied inside GLA-Ens so post-hoc `gamma = 0.0`):
    1. Domain-aware temperature guard: fits temperature T on source known samples only when
       multi-domain 'context' known samples exist; on single-domain clean studio catalogs
       (where in-sample accuracy > 95% causes T -> 1.0 overconfidence under domain shift),
       preserves `default_temperature` (1.35).
    2. Finite-sample OOD risk control (RCPS, Bates et al. 2021): selects `(w_msp, tau_ood,
       min_margin)` maximizing source known Macro-F1 subject to
           rcps_binomial_ucb(k_ood, N_ood, delta=rcps_delta) <= max_ood_far.
       When unadapted zero-shot logits `(z_known_zs, z_other_zs)` are provided, `k_ood` counts
       the union of false accepts across `z_ens` and `z_zs` on source OOD samples, as a
       selection heuristic. Certify a frozen rule only on independent OOD samples.
    """
    zk = np.asarray(z_known_ens, dtype=np.float64)
    zo = np.asarray(z_other_ens, dtype=np.float64)
    labels_arr = np.asarray(labels)
    is_known = labels_arr != UNKNOWN
    n_unk = int(np.sum(~is_known))

    if not n_unk or not is_known.any():
        raise ValueError("Source calibration requires both known and unknown examples")

    has_context_known = (
        domains is not None
        and bool(np.any((np.asarray(domains) == "context") & is_known))
    )
    if has_context_known:
        best_temp, best_cal_obj = float(default_temperature), -1e9
        for cand_t in (1.0, 1.25, 1.35, 1.5, 1.8, 2.2):
            _, probs = apply_gla(zk, prior=None, temperature=cand_t, gamma=0.0)
            top1 = np.asarray(classes)[np.argmax(probs, axis=-1)]
            msp = np.max(probs, axis=-1)
            acc = float(np.mean(top1[is_known] == labels_arr[is_known]))
            kece = ece(msp[is_known], top1[is_known] == labels_arr[is_known], bins=15)
            obj = acc - 0.5 * kece
            if obj > best_cal_obj:
                best_cal_obj, best_temp = obj, cand_t
        temp = best_temp
    else:
        temp = float(default_temperature)

    use_zs_envelope = z_known_zs is not None and z_other_zs is not None and (~is_known).any()
    zk_zs_ood = np.asarray(z_known_zs, dtype=np.float64)[~is_known] if use_zs_envelope else None
    zo_zs_ood = np.asarray(z_other_zs, dtype=np.float64)[~is_known] if use_zs_envelope else None

    best_f1 = -1e9
    best_cfg = None
    best_diag = {}

    for w_msp in (0.4, 0.6, 0.8):
        for min_margin in (0.01, 0.025, 0.05):
            probe = GLAConfig(temperature=temp, gamma=0.0, w_msp=w_msp, tau_ood=0.0, min_margin=min_margin)
            _, _, kn_ens, _ = predict_open_set(zk, zo, classes, prior=None, config=probe)
            kn_pool = kn_ens
            if use_zs_envelope:
                _, _, kn_zs_ood, _ = predict_open_set(zk_zs_ood, zo_zs_ood, classes, prior=None, config=probe)
                kn_pool = np.concatenate([kn_ens, kn_zs_ood])
            cand_taus = np.unique(np.quantile(kn_pool, np.linspace(0.15, 0.90, 151)))
            for tau in cand_taus:
                cfg = GLAConfig(
                    temperature=temp, gamma=0.0, w_msp=w_msp, tau_ood=float(tau), min_margin=min_margin
                )
                dec_ens, _, _, _ = predict_open_set(zk, zo, classes, prior=None, config=cfg)
                fa_ens = dec_ens[~is_known] != UNKNOWN if n_unk else np.zeros(0, dtype=bool)
                if use_zs_envelope:
                    dec_zs_ood, _, _, _ = predict_open_set(zk_zs_ood, zo_zs_ood, classes, prior=None, config=cfg)
                    fa_zs = dec_zs_ood != UNKNOWN
                    k_bound = int(np.sum(fa_ens | fa_zs))
                else:
                    fa_zs = fa_ens
                    k_bound = int(np.sum(fa_ens))
                ucb = rcps_binomial_ucb(k_bound, n_unk, delta=rcps_delta)
                if ucb > max_ood_far:
                    continue
                f1 = macro_f1(labels_arr, dec_ens, classes)
                if f1 > best_f1:
                    best_f1 = f1
                    best_cfg = cfg
                    best_diag = {
                        "certified": False,  # the same data selected the parameters
                        "source_macro_f1": round(float(f1), 6),
                        "source_far_ens": round(float(np.mean(fa_ens)), 6) if n_unk else 0.0,
                        "source_far_zs": round(float(np.mean(fa_zs)), 6) if n_unk else 0.0,
                        "source_false_accepts_union": k_bound,
                        "n_source_unknown": n_unk,
                        "rcps_delta": float(rcps_delta),
                        "rcps_ucb_far": round(float(ucb), 6),
                        "max_ood_far": float(max_ood_far),
                        "used_zs_ood_envelope": bool(use_zs_envelope),
                        "has_context_known": bool(has_context_known),
                    }

    if best_cfg is None:
        probe = GLAConfig(temperature=temp, gamma=0.0, w_msp=0.6, tau_ood=0.0, min_margin=0.025)
        _, _, kn_ens, _ = predict_open_set(zk, zo, classes, prior=None, config=probe)
        tau_fb = float(np.quantile(kn_ens[~is_known], 1.0 - max_ood_far)) if n_unk else 0.65
        best_cfg = GLAConfig(temperature=temp, gamma=0.0, w_msp=0.6, tau_ood=tau_fb, min_margin=0.025)
        best_diag = {"certified": False, "fallback": True, "n_source_unknown": n_unk, "max_ood_far": float(max_ood_far)}

    return best_cfg, best_diag
