"""Fair same-protocol external SOTA baselines on rely-diag-v1 (FP32 PyTorch).

Evaluates standard open-set VLM & lightweight adaptation baselines under the exact same
backbone, training split, test manifest, and `report.py` metrics:
  1. zeroshot_mcm    : Zero-shot CLIP + Maximum Concept Matching (Ming et al., NeurIPS 2022)
  2. zeroshot_energy : Zero-shot CLIP + Free Energy OOD rejection (Liu et al., NeurIPS 2020)
  3. linear_probe_gla: Frozen visual features + GLA-debiased Linear Probe
  4. tip_adapter     : Training-free visual cache adapter (Zhang et al., ECCV 2022)
  5. tip_adapter_f   : Fine-tuned Tip-Adapter-F (Zhang et al., ECCV 2022)

Usage (AutoDL GPU):
    python research/eval/eval_external_baselines.py \
        --train-cache /root/autodl-tmp/runs/causal-gla-v2-b32/train_features.pt \
        --backbone /root/autodl-tmp/hf_cache/clip-vit-base-patch32 \
        --manifest research/data/manifests/rely-diag-v1.csv \
        --data-root /root/autodl-tmp/datasets \
        --out-root /root/autodl-tmp/runs/external-baselines-b32
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))
sys.path.insert(0, str(ROOT / "research" / "methods"))

from eval_adapter import CATEGORIES, KNOWN, KNOWN_IDX, OTHER_IDX, extract_test_embeddings_torch, group_max_cos
from gla_calibrator import cross_validate_gla, softmax
from metrics import UNKNOWN, macro_f1
from report import evaluate, render_markdown
from run_baseline import git_commit, sha256
from sklearn.model_selection import StratifiedKFold


def _save_run(out_dir, rows, data_root, decisions, cos_all, probs, knownness, lat_ms, meta):
    records = []
    for i, r in enumerate(rows):
        p = ROOT / r["path"]
        if not p.exists():
            p = Path(data_root) / r["path"]
        digest = sha256(p)
        if digest != r["sha256"]:
            raise ValueError(f"Image differs from manifest: {r['id']}")
        records.append({
            "id": r["id"], "path": r["path"], "sha256": digest,
            "label": r["label"], "sub_label": r.get("sub_label", r["label"]), "domain": r["domain"],
            "decision": str(decisions[i]),
            "cos": {c: round(float(v), 6) for c, v in zip(CATEGORIES, cos_all[i])},
            "probs": {c: round(float(v), 6) for c, v in zip(KNOWN, probs[i])},
            "knownness": round(float(knownness[i]), 6),
            "latency_ms": round(float(lat_ms[i]), 2),
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics, eval_rows = evaluate(records)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(out_dir.name, metrics, eval_rows), encoding="utf-8")

    op, tf, bd = metrics["operating_point"], metrics["threshold_free"], metrics["bias_diagnosis"]
    near_fpr = metrics["by_domain"].get("near-ood", {}).get("fpr_at_95tpr_vs_all_known", float("nan"))
    print(
        f"[{out_dir.name}] Macro-F1={op['known_macro_f1']:.4f} | "
        f"Clean->Ctx={metrics['by_domain']['clean']['known_macro_f1']:.4f}->"
        f"{metrics['by_domain']['context']['known_macro_f1']:.4f} "
        f"(drop={bd.get('macro_f1_drop_clean_to_context', 0):.4f}) | "
        f"FAR={op['unknown_false_accept_rate']:.4f} | NearFPR95={near_fpr:.4f} | "
        f"ECE={tf['ece_known_msp_15bins']:.4f}",
        flush=True,
    )
    return metrics


def _oof_threshold_eval(z_known, score_fn, labels, domains, max_ood_far=0.06, temp=1.0, seed=42):
    """5-fold stratified OOF threshold selection under OOD FAR <= max_ood_far."""
    n = len(labels)
    labels_arr = np.asarray(labels)
    strata = [f"{l}|{d}" for l, d in zip(labels, domains)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = softmax(z_known / max(temp, 1e-6))
    scores = score_fn(z_known, probs)
    top_idx = np.argmax(probs, axis=-1)
    classes_arr = np.asarray(KNOWN)

    decisions = np.empty(n, dtype=object)
    for tr_idx, va_idx in skf.split(np.zeros(n), strata):
        tr_lbl = labels_arr[tr_idx]
        tr_sc = scores[tr_idx]
        is_unk = tr_lbl == UNKNOWN
        best_tau, best_f1 = float(np.nextafter(tr_sc.max(), np.inf)), -1e9
        for tau in np.quantile(tr_sc, np.linspace(0.10, 0.90, 81)):
            dec = np.where(tr_sc < tau, UNKNOWN, classes_arr[top_idx[tr_idx]])
            far = float(np.mean(dec[is_unk] != UNKNOWN)) if is_unk.any() else 0.0
            if far > max_ood_far:
                continue
            f1 = macro_f1(tr_lbl, dec, KNOWN)
            if f1 > best_f1:
                best_f1, best_tau = f1, float(tau)
        decisions[va_idx] = np.where(scores[va_idx] < best_tau, UNKNOWN, classes_arr[top_idx[va_idx]])
    # Normalize knownness to [0, 1] for threshold-free AUROC / FPR@95 reporting
    s_min, s_max = float(np.min(scores)), float(np.max(scores))
    kn_norm = (scores - s_min) / max(s_max - s_min, 1e-8)
    return decisions, probs, kn_norm


def run_linear_probe_gla(tr_emb, tr_y, tr_known, te_emb, device, seed=42, epochs=60):
    """Frozen visual features + GLA-adjusted Linear Probe (PyTorch)."""
    torch.manual_seed(seed)
    x_tr = torch.as_tensor(tr_emb[tr_known], dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(tr_y[tr_known], dtype=torch.long, device=device)
    counts = np.bincount(tr_y[tr_known], minlength=len(KNOWN)).astype(np.float64)
    prior = np.clip(counts / max(counts.sum(), 1.0), 1e-4, None)
    prior = prior / prior.sum()
    log_prior = torch.tensor(np.log(prior), dtype=torch.float32, device=device)

    head = nn.Linear(x_tr.shape[-1], len(KNOWN)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-2)
    for _ in range(epochs):
        opt.zero_grad()
        logits = head(x_tr) + 0.8 * log_prior.unsqueeze(0)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        z_te = head(torch.as_tensor(te_emb, dtype=torch.float32, device=device)).cpu().numpy()
    return z_te


def run_tip_adapter(tr_emb, tr_y, tr_known, te_emb, cos_zs_te, device, finetune=False, alpha=1.0, beta=5.5, seed=42, train_zs=None):
    """Tip-Adapter / Tip-Adapter-F (Zhang et al., ECCV 2022)."""
    torch.manual_seed(seed)
    keys = torch.as_tensor(tr_emb[tr_known], dtype=torch.float32, device=device)  # [M, D]
    vals = F.one_hot(torch.as_tensor(tr_y[tr_known], dtype=torch.long, device=device), num_classes=len(KNOWN)).float()
    z_zs_k = 100.0 * cos_zs_te[:, KNOWN_IDX]

    if not finetune:
        x_te = torch.as_tensor(te_emb, dtype=torch.float32, device=device)
        aff = torch.exp(-beta * (1.0 - x_te @ keys.T))
        cache_logits = (aff @ vals).cpu().numpy()
        return z_zs_k + alpha * cache_logits

    adapter = nn.Linear(keys.shape[1], keys.shape[0], bias=False).to(device)
    with torch.no_grad():
        adapter.weight.copy_(keys)
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-2)
    x_tr = keys
    clip_train_logits = torch.as_tensor(train_zs[tr_known], dtype=torch.float32, device=device)
    y_tr = torch.as_tensor(tr_y[tr_known], dtype=torch.long, device=device)
    for _ in range(25):
        opt.zero_grad()
        aff = torch.exp(-beta * (1.0 - adapter(x_tr)))
        logits = clip_train_logits + alpha * (aff @ vals)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        x_te = torch.as_tensor(te_emb, dtype=torch.float32, device=device)
        aff_te = torch.exp(-beta * (1.0 - adapter(x_te)))
        cache_logits = (aff_te @ vals).cpu().numpy()
    return z_zs_k + alpha * cache_logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cache", type=Path, required=True, help="train_features.pt matching --backbone")
    parser.add_argument("--backbone", required=True, help="HF model path or repo id")
    parser.add_argument("--manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", "/root/autodl-tmp/datasets")))
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--max-ood-far", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.train_cache, map_location="cpu", weights_only=False)
    tr_emb = payload["e_full"].numpy().astype(np.float32)
    tr_y = payload["targets"].numpy().astype(np.int64)
    tr_known = payload["is_known"].numpy().astype(bool)

    rows, te_emb, text_embeds, lat_ms = extract_test_embeddings_torch(args.manifest, args.data_root, args.backbone)
    if not np.allclose(payload["text_embeds"].numpy(), text_embeds, atol=1e-4, rtol=1e-4):
        raise ValueError("Training cache text encoder/prompts disagree with evaluation backbone")
    cos_zs = group_max_cos(te_emb, text_embeds)
    z_zs_k = 100.0 * cos_zs[:, KNOWN_IDX]
    z_zs_o = 100.0 * cos_zs[:, OTHER_IDX]
    labels = [r["label"] for r in rows]
    domains = [r["domain"] for r in rows]

    base_meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "backbone": args.backbone,
        "train_cache": str(args.train_cache),
        "train_cache_sha256": sha256(args.train_cache),
        "manifest_sha256": sha256(args.manifest),
        "command": sys.argv,
        "manifest": str(args.manifest),
        "seed": args.seed,
        "python": platform.python_version(),
        "torch": torch.__version__,
    }

    # 1. MCM (NeurIPS 2022): temperature-scaled MSP
    dec, probs, kn = _oof_threshold_eval(
        z_zs_k, lambda z, p: np.max(p, axis=-1), labels, domains, max_ood_far=args.max_ood_far, temp=1.5, seed=args.seed
    )
    _save_run(args.out_root / "zeroshot-mcm-oof5", rows, args.data_root, dec, cos_zs, probs, kn, lat_ms,
              {**base_meta, "method": "zeroshot_mcm"})

    # 2. Energy-based OOD (NeurIPS 2020): logsumexp(z_known / T)
    dec, probs, kn = _oof_threshold_eval(
        z_zs_k,
        lambda z, p: np.log(np.sum(np.exp(z / 1.5 - np.max(z / 1.5, axis=-1, keepdims=True)), axis=-1)) + np.max(z / 1.5, axis=-1),
        labels, domains, max_ood_far=args.max_ood_far, temp=1.5, seed=args.seed,
    )
    _save_run(args.out_root / "zeroshot-energy-oof5", rows, args.data_root, dec, cos_zs, probs, kn, lat_ms,
              {**base_meta, "method": "zeroshot_energy"})

    # 3. Linear Probe + GLA
    z_lp = run_linear_probe_gla(tr_emb, tr_y, tr_known, te_emb, device, seed=args.seed)
    # The probe and frozen CLIP do not share a logit scale. Reject on the probe's own MSP.
    dec, probs, kn = _oof_threshold_eval(
        z_lp, lambda z, p: p.max(axis=1), labels, domains, args.max_ood_far, seed=args.seed
    )
    _save_run(args.out_root / "linear-probe-msp-oof5", rows, args.data_root,
              dec, cos_zs, probs, kn, lat_ms, {**base_meta, "method": "linear_probe_msp"})

    # 4. Tip-Adapter (training-free)
    z_tip = run_tip_adapter(tr_emb, tr_y, tr_known, te_emb, cos_zs, device, finetune=False, seed=args.seed)
    oof_tip = cross_validate_gla(z_tip, z_zs_o, labels, domains, KNOWN, n_splits=5, seed=args.seed, max_ood_far=args.max_ood_far)
    _save_run(args.out_root / "tip-adapter-oof5", rows, args.data_root,
              oof_tip["decisions"], cos_zs, oof_tip["probs"], oof_tip["knownness"], lat_ms,
              {**base_meta, "method": "tip_adapter"})

    # 5. Tip-Adapter-F (fine-tuned)
    z_tipf = run_tip_adapter(tr_emb, tr_y, tr_known, te_emb, cos_zs, device, finetune=True, seed=args.seed,
                              train_zs=100.0 * group_max_cos(tr_emb, text_embeds)[:, KNOWN_IDX])
    oof_tipf = cross_validate_gla(z_tipf, z_zs_o, labels, domains, KNOWN, n_splits=5, seed=args.seed, max_ood_far=args.max_ood_far)
    _save_run(args.out_root / "tip-adapter-f-oof5", rows, args.data_root,
              oof_tipf["decisions"], cos_zs, oof_tipf["probs"], oof_tipf["knownness"], lat_ms,
              {**base_meta, "method": "tip_adapter_f"})


if __name__ == "__main__":
    main()
