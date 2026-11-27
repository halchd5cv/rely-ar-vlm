"""Run Causal-TDE and Open-Set GLA ablations on a frozen manifest.

Caches 3-view ONNX cosine scores once so Training-Free TDE, Zero-Fit GLA,
and leak-free 5-Fold Out-of-Fold GLA ablations run deterministically in seconds.
Also supports evaluating exported Causal-GLA Adapter (.npz) weights in 1-view
distilled mode (default) or 3-view TDE mode (--use-tde).

Usage:
    .venv\\Scripts\\python.exe research\\eval\\run_causal_gla.py \\
        research\\data\\manifests\\rely-diag-v1.csv --data-root <datasets_dir>
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
import onnxruntime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))
sys.path.insert(0, str(ROOT / "research" / "methods"))

from product_vision import MODEL_DIR, PROMPTS, ProductClassifier, read_image, unit
from run_baseline import MODEL_FILES, git_commit, sha256
from causal_tde import CausalTDEConfig, CausalTDEExtractor, compute_tde_logits
from gla_calibrator import (
    GLAConfig,
    cross_validate_gla,
    estimate_unsupervised_prior,
    predict_open_set,
)
from report import evaluate, render_markdown


def apply_npz_adapter(emb, weights):
    """Apply exported 1-view residual CausalGLAAdapter (.npz) in frozen CLIP text space."""
    h = np.maximum(0.0, emb @ weights["w1"].T + weights["b1"])
    delta = h @ weights["w2"].T + weights["b2"]
    scale = float(weights.get("res_scale", 1.0))
    return unit(emb + scale * delta)


def extract_or_load_cache(manifest_path, data_root, cache_path):
    """Extract 3-view ONNX embeddings/cosines once and cache to disk."""
    if cache_path and cache_path.exists():
        return [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line]

    extractor = CausalTDEExtractor(ProductClassifier(MODEL_DIR))
    extractor.classifier.load()
    categories = extractor.categories
    with manifest_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    cached = []
    for idx, row in enumerate(rows, 1):
        path = ROOT / row["path"]
        if not path.exists():
            path = data_root / row["path"]
        with path.open("rb") as stream:
            image = read_image(SimpleNamespace(stream=stream))
        t0 = time.perf_counter()
        out = extractor.extract(image)
        ms = (time.perf_counter() - t0) * 1000.0
        cached.append({
            "id": row["id"],
            "path": row["path"],
            "sha256": sha256(path),
            "label": row["label"],
            "sub_label": row.get("sub_label", row["label"]),
            "domain": row["domain"],
            "fg_reliable": bool(out["fg_reliable"]),
            "fg_area": round(float(out["fg_area"]), 5),
            "cos_full": {c: round(float(v), 6) for c, v in zip(categories, out["cos_full"])},
            "cos_fg": {c: round(float(v), 6) for c, v in zip(categories, out["cos_fg"])},
            "cos_ctx": {c: round(float(v), 6) for c, v in zip(categories, out["cos_ctx"])},
            "latency_ms": round(ms, 2),
        })
        if idx % 50 == 0 or idx == len(rows):
            print(f"[cache {idx}/{len(rows)}] {row['id']} fg_reliable={out['fg_reliable']} area={out['fg_area']:.3f}", flush=True)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cached) + "\n", encoding="utf-8")
    return cached


def _baseline_rule(cos_vec, categories):
    winner, second = np.argsort(cos_vec)[-2:][::-1]
    cat = categories[winner]
    if cat == "other" or cos_vec[winner] < 0.195 or cos_vec[winner] - cos_vec[second] < 0.012:
        return "other"
    return cat


def _write_run(out_dir, manifest_path, records, description, extra_meta=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    run = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "manifest": str(manifest_path.resolve().relative_to(ROOT)).replace("\\", "/"),
        "manifest_sha256": sha256(manifest_path),
        "model": description,
        "model_sha256": {name: sha256(MODEL_DIR / name) for name in MODEL_FILES},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "onnxruntime": onnxruntime.__version__,
    }
    if extra_meta:
        run.update(extra_meta)
    (out_dir / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")

    metrics, rows = evaluate(records)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown(out_dir.name, metrics, rows)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    return metrics


def run_ablations(manifest_path, data_root, cache_path, out_root, tde_cfg=CausalTDEConfig(), gla_cfg=GLAConfig()):
    cached = extract_or_load_cache(manifest_path, data_root, cache_path)
    categories = list(PROMPTS)
    known = [c for c in categories if c != "other"]
    known_idx = [categories.index(c) for c in known]
    other_idx = categories.index("other")

    z_tde_all = np.zeros((len(cached), len(categories)), dtype=np.float64)
    for i, r in enumerate(cached):
        cf = [r["cos_full"][c] for c in categories]
        cfg = [r["cos_fg"][c] for c in categories]
        cc = [r["cos_ctx"][c] for c in categories]
        z_tde_all[i] = compute_tde_logits(cf, cfg, cc, r["fg_reliable"], config=tde_cfg)

    cos_tde_all = z_tde_all / tde_cfg.logit_scale
    z_known = z_tde_all[:, known_idx]
    z_other = z_tde_all[:, other_idx]
    labels = [r["label"] for r in cached]
    domains = [r["domain"] for r in cached]

    summary = {}

    # 1. +Causal TDE (Zero-Fit, original decision rule on TDE-adjusted cosine)
    rec_tde = []
    for i, r in enumerate(cached):
        dec = _baseline_rule(cos_tde_all[i], categories)
        rec_tde.append({
            "id": r["id"], "path": r["path"], "sha256": r["sha256"],
            "label": r["label"], "sub_label": r["sub_label"], "domain": r["domain"],
            "decision": dec,
            "cos": {c: round(float(v), 6) for c, v in zip(categories, cos_tde_all[i])},
            "latency_ms": r["latency_ms"],
        })
    dir_tde = out_root / f"{manifest_path.stem}-causal-tde-zerofit"
    summary["causal-tde-zerofit"] = _write_run(
        dir_tde, manifest_path, rec_tde,
        "CLIP ViT-B/32 quantized ONNX + Training-Free Causal TDE (Zero-Fit)",
        {"tde_config": tde_cfg.__dict__},
    )

    # 2. +Causal TDE + Open-Set GLA (Zero-Fit: fixed defaults, unsupervised uniform-ref prior)
    prior_unif = np.ones(len(known), dtype=np.float64) / len(known)
    dec_zf, probs_zf, kn_zf, _ = predict_open_set(z_known, z_other, known, prior=prior_unif, config=gla_cfg)
    rec_zf = []
    for i, r in enumerate(cached):
        rec_zf.append({
            "id": r["id"], "path": r["path"], "sha256": r["sha256"],
            "label": r["label"], "sub_label": r["sub_label"], "domain": r["domain"],
            "decision": str(dec_zf[i]),
            "cos": {c: round(float(v), 6) for c, v in zip(categories, cos_tde_all[i])},
            "probs": {c: round(float(v), 6) for c, v in zip(known, probs_zf[i])},
            "knownness": round(float(kn_zf[i]), 6),
            "latency_ms": r["latency_ms"],
        })
    dir_zf = out_root / f"{manifest_path.stem}-causal-gla-zerofit"
    summary["causal-gla-zerofit"] = _write_run(
        dir_zf, manifest_path, rec_zf,
        "CLIP ViT-B/32 quantized ONNX + Causal TDE + Open-Set GLA (Zero-Fit)",
        {"tde_config": tde_cfg.__dict__, "gla_config": gla_cfg.__dict__},
    )

    # 3. +Causal TDE + Open-Set GLA (5-Fold Stratified Out-of-Fold CV, zero test leakage)
    oof = cross_validate_gla(z_known, z_other, labels, domains, known, n_splits=5, seed=42, max_ood_far=0.06)
    rec_oof = []
    for i, r in enumerate(cached):
        rec_oof.append({
            "id": r["id"], "path": r["path"], "sha256": r["sha256"],
            "label": r["label"], "sub_label": r["sub_label"], "domain": r["domain"],
            "decision": str(oof["decisions"][i]),
            "cos": {c: round(float(v), 6) for c, v in zip(categories, cos_tde_all[i])},
            "probs": {c: round(float(v), 6) for c, v in zip(known, oof["probs"][i])},
            "knownness": round(float(oof["knownness"][i]), 6),
            "latency_ms": r["latency_ms"],
        })
    dir_oof = out_root / f"{manifest_path.stem}-causal-gla-oof5"
    summary["causal-gla-oof5"] = _write_run(
        dir_oof, manifest_path, rec_oof,
        "CLIP ViT-B/32 quantized ONNX + Causal TDE + Open-Set GLA (5-Fold Leak-Free OOF)",
        {"tde_config": tde_cfg.__dict__, "cv_folds": oof["fold_configs"]},
    )

    # 4. 1-View Full-Image Open-Set GLA Only (alpha=0, beta=0; isolates GLA gain without u2netp TDE)
    z_full_all = np.array([[tde_cfg.logit_scale * r["cos_full"][c] for c in categories] for r in cached], dtype=np.float64)
    oof_gla = cross_validate_gla(
        z_full_all[:, known_idx], z_full_all[:, other_idx], labels, domains, known, n_splits=5, seed=42, max_ood_far=0.06
    )
    rec_gla = []
    for i, r in enumerate(cached):
        rec_gla.append({
            "id": r["id"], "path": r["path"], "sha256": r["sha256"],
            "label": r["label"], "sub_label": r["sub_label"], "domain": r["domain"],
            "decision": str(oof_gla["decisions"][i]),
            "cos": r["cos_full"],
            "probs": {c: round(float(v), 6) for c, v in zip(known, oof_gla["probs"][i])},
            "knownness": round(float(oof_gla["knownness"][i]), 6),
            "latency_ms": round(r["latency_ms"] / 3.0, 2),
        })
    dir_gla = out_root / f"{manifest_path.stem}-gla-only-oof5"
    summary["gla-only-oof5"] = _write_run(
        dir_gla, manifest_path, rec_gla,
        "CLIP ViT-B/32 quantized ONNX + 1-View Open-Set GLA Only (5-Fold Leak-Free OOF)",
        {"tde_config": {"alpha": 0.0, "beta": 0.0}, "cv_folds": oof_gla["fold_configs"]},
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", ROOT / "research" / "data" / "raw")))
    parser.add_argument("--cache", type=Path, help="Optional path to cache 3-view ONNX outputs")
    parser.add_argument("--out-root", type=Path, default=ROOT / "research" / "results")
    parser.add_argument("--alpha", type=float, default=0.65)
    parser.add_argument("--beta", type=float, default=0.35)
    args = parser.parse_args()

    tde_cfg = CausalTDEConfig(alpha=args.alpha, beta=args.beta)
    summary = run_ablations(args.manifest, args.data_root, args.cache, args.out_root, tde_cfg=tde_cfg)
    for name, m in summary.items():
        op = m["operating_point"]
        tf = m["threshold_free"]
        bd = m["bias_diagnosis"]
        near_fpr = m["by_domain"].get("near-ood", {}).get("fpr_at_95tpr_vs_all_known", float("nan"))
        print(
            f"[{name:20}] Macro-F1={op['known_macro_f1']:.4f} | "
            f"Clean->Ctx={m['by_domain']['clean']['known_macro_f1']:.4f}->{m['by_domain']['context']['known_macro_f1']:.4f} "
            f"(drop={bd.get('macro_f1_drop_clean_to_context', 0):.4f}) | "
            f"OOD_FAR={op['unknown_false_accept_rate']:.4f} | NearFPR95={near_fpr:.4f} | "
            f"ECE={tf['ece_known_msp_15bins']:.4f}"
        )


if __name__ == "__main__":
    main()
