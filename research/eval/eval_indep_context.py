"""Verified-disjoint one-shot evaluation of pre-frozen models on an independent Context test set.

No thresholds, temperatures, or priors are fitted on the independent test set.
Evaluates 5 completely frozen ViT-B/16 configurations under the exact same manifest:
  1. fp32-zeroshot-native             : Production fixed-threshold CLIP zero-shot
  2. global-source-fixed              : Global-only Adapter + source-fitted fixed rule
  3. patch-local-source-fixed         : Training-free ClearCLIP Top-K Patch + source-fitted fixed rule
  4. patch-adapter-global-source-fixed: Global Adapter + raw ClearCLIP Patch + source-fitted fixed rule
  5. joint-source-fixed               : Global + 196-Patch Joint Adapter + source-fitted fixed rule

Saves per-image predictions, metrics, direct paired tests (plain & by-source cluster bootstrap),
and packages everything into `rely-ctx-indep-results.tar.gz`.

Usage (AutoDL GPU):
    python research/eval/eval_indep_context.py
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "research" / "eval"),
    str(ROOT / "research" / "methods"),
    str(ROOT / "research" / "data"),
]

from context_identity import load_source_groups, verify_required_disjoint
from compare import compare_runs
from gla_calibrator import GLAConfig, predict_open_set
from inference_contract import resolve_lambda_zs
from patch_causal import PatchCausalConfig, compute_patch_causal_logits, zero_shot_control_logits
from run_v2_cloud import original_input


DEFAULT_DISJOINT_MANIFESTS = [
    ROOT / "research/data/manifests/rely-diag-v1.csv",
    ROOT / "research/data/manifests/rely-diag-v2.csv",
    ROOT / "research/data/manifests/rely-train-hf-v1.csv",
    ROOT / "research/data/manifests/rely-train-dual-v2.csv",
]


def source_cache_for_adapter(adapter, storage, override=None):
    """A calibrated frozen adapter has no dependency on training features."""
    with np.load(adapter, allow_pickle=False) as weights:
        if all(k in weights for k in ("temperature", "w_msp", "tau_ood", "min_margin", "energy_temp")):
            return None
    return original_input(storage, "tip-adapter-f-oof5", "train_cache", override)


def main():
    import torch
    from run_baseline import git_commit, sha256
    from eval_adapter import apply_adapter_np
    from eval_patch_causal import CATEGORIES, KNOWN, KNOWN_IDX, OTHER_IDX, OFFSETS, _save_run, extract_cls_and_patches

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "research/data/manifests/rely-ctx-indep-final.csv")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--train-cache", type=Path, default=None)
    parser.add_argument("--backbone", type=Path, default=None)
    parser.add_argument("--training-manifest", type=Path, action="append", default=None)
    parser.add_argument("--source-groups", type=Path, default=ROOT / "research/results/rely-ctx-indep-audit/source-groups.csv")
    parser.add_argument("--alpha-loc", type=float, default=0.45)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--lambda-zs", type=float, help="Override the ensemble weight stored in the adapter")
    parser.add_argument("--component-controls", action="store_true",
                        help="Also replay raw CLS/local logits with the same fixed rule and prior off/on")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Activate the AutoDL GPU environment before running this command")

    runs = args.storage
    adapter = original_input(runs, "fp32-patch-adapter-both-oof5", "adapter", args.adapter)
    backbone = args.backbone or (args.storage / "hf_cache/clip-vit-base-patch16")
    data_root = args.data_root or Path(os.getenv("RELY_DATA_ROOT", args.storage / "datasets"))

    # Verify exact and normalized-source disjointness against diagnostics and training data.
    with args.manifest.open(encoding="utf-8", newline="") as f:
        rows_check = list(csv.DictReader(f))
    source_groups = load_source_groups(rows_check, args.source_groups)
    disjoint_manifests = list(DEFAULT_DISJOINT_MANIFESTS[:2])
    disjoint_manifests.extend(args.training_manifest or DEFAULT_DISJOINT_MANIFESTS[2:])
    verify_required_disjoint(rows_check, disjoint_manifests)
    for r in rows_check:
        img = data_root / r["path"]
        if not img.is_file() or hashlib.sha256(img.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Missing or mismatched image: {img}")

    out_root = Path(tempfile.mkdtemp(prefix="rely-ctx-indep-" + datetime.now().strftime("%Y%m%d-"), dir=args.storage))
    cache = source_cache_for_adapter(adapter, runs, args.train_cache)
    if cache is not None:
        calibrated = out_root / "source-calibrated.npz"
        subprocess.run([
            sys.executable, str(ROOT / "research/train/calibrate_adapter_npz.py"),
            "--adapter", str(adapter), "--train-features", str(cache), "--out", str(calibrated),
            *(["--lambda-zs", str(args.lambda_zs)] if args.lambda_zs is not None else []),
        ], check=True)
        adapter = calibrated

    with np.load(adapter) as data:
        w = {k: data[k] for k in data.files}

    rows, cls_embs, patch_embs, text_embeds, conf_embeds, lat_ms = extract_cls_and_patches(
        args.manifest, data_root, str(backbone)
    )
    lam_zs = resolve_lambda_zs(w, args.lambda_zs)
    base_meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "backbone": str(backbone),
        "n_patches": int(patch_embs.shape[1]),
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "source_groups_sha256": sha256(args.source_groups),
        "adapter": str(adapter),
        "adapter_sha256": sha256(adapter),
        "lambda_zs": lam_zs,
        "adapter_lambda_zs": float(w["lambda_zs"]) if "lambda_zs" in w else None,
        "command": sys.argv,
        "protocol": "independent_frozen_one_shot",
        "disjoint_manifests": [
            {"path": str(path), "sha256": sha256(path)} for path in disjoint_manifests
        ],
        "python": platform.python_version(),
        "torch": torch.__version__,
    }

    # 1. Native FP32 zero-shot baseline
    res_global = compute_patch_causal_logits(
        cls_embs, patch_embs, text_embeds, conf_embeds, OFFSETS, KNOWN_IDX, OTHER_IDX,
        config=PatchCausalConfig(alpha_loc=0.0, beta_conf=0.0, beta_bg=0.0, other_alpha_loc=0.0),
    )
    cos_global = res_global["cos_global"]
    native_dec = []
    for row_cos in cos_global:
        order = np.argsort(row_cos)[-2:][::-1]
        win, sec = int(order[0]), int(order[1])
        cat = CATEGORIES[win]
        native_dec.append("other" if (cat == "other" or row_cos[win] < 0.195 or (row_cos[win] - row_cos[sec]) < 0.012) else cat)
    native_dir = out_root / "fp32-zeroshot-native"
    _save_run(native_dir, rows, data_root, native_dec, cos_global, None, None, lat_ms,
              {**base_meta, "method": "fp32_zeroshot_native"})

    # Prepare frozen GLA-Ens & ClearCLIP logits
    scale_ft = float(w.get("logit_scale", 100.0))
    gamma_src_infer = float(w.get("gamma_src_infer", w.get("gamma_src", 0.8)))
    gamma_zs = float(w.get("gamma_zs", 0.5))
    a_loc = float(args.alpha_loc)

    cls_ft = apply_adapter_np(cls_embs, w)
    cos_zs_g = np.maximum.reduceat(cls_embs @ text_embeds.T, OFFSETS[:-1], axis=-1)
    cos_ft_g = np.maximum.reduceat(cls_ft @ text_embeds.T, OFFSETS[:-1], axis=-1)
    z_ft_k = scale_ft * cos_ft_g[:, KNOWN_IDX]
    z_zs_k = 100.0 * cos_zs_g[:, KNOWN_IDX]
    if "prior_src" in w and gamma_src_infer != 0.0:
        z_ft_k = z_ft_k - gamma_src_infer * np.log(np.clip(w["prior_src"], 1e-6, None))[None, :]
    if "prior_zs" in w and gamma_zs != 0.0:
        z_zs_k = z_zs_k - gamma_zs * np.log(np.clip(w["prior_zs"], 1e-6, None))[None, :]
    z_g_ens_k = (z_ft_k + lam_zs * z_zs_k) / (1.0 + lam_zs)
    z_g_ens_o = (scale_ft * cos_ft_g[:, OTHER_IDX] + lam_zs * 100.0 * cos_zs_g[:, OTHER_IDX]) / (1.0 + lam_zs)

    res_loc = compute_patch_causal_logits(
        cls_embs, patch_embs, text_embeds, conf_embeds, OFFSETS, KNOWN_IDX, OTHER_IDX,
        config=PatchCausalConfig(alpha_loc=a_loc, beta_conf=0.0, beta_bg=0.0, top_k=args.top_k, other_alpha_loc=a_loc),
    )
    z_loc_k = res_loc["z_known"]
    z_loc_o = res_loc["z_other"]
    if "prior_zs" in w and gamma_zs != 0.0:
        z_loc_k = z_loc_k - gamma_zs * np.log(np.clip(w["prior_zs"], 1e-6, None))[None, :]

    z_jg_k = (1.0 - a_loc) * z_g_ens_k + a_loc * (100.0 * res_loc["cos_local"][:, KNOWN_IDX])
    z_jg_o = (1.0 - a_loc) * z_g_ens_o + a_loc * (100.0 * res_loc["cos_local"][:, OTHER_IDX])

    n_img, n_pat, d_emb = patch_embs.shape
    patch_ft = apply_adapter_np(patch_embs.reshape(n_img * n_pat, d_emb), w).reshape(n_img, n_pat, d_emb)
    res_loc_ft = compute_patch_causal_logits(
        cls_ft, patch_ft, text_embeds, conf_embeds, OFFSETS, KNOWN_IDX, OTHER_IDX,
        config=PatchCausalConfig(alpha_loc=1.0, beta_conf=0.0, beta_bg=0.0, top_k=args.top_k, logit_scale=scale_ft, other_alpha_loc=1.0),
    )
    z_loc_ens_k = (res_loc_ft["z_known"] + lam_zs * (100.0 * res_loc["cos_local"][:, KNOWN_IDX])) / (1.0 + lam_zs)
    z_loc_ens_o = (res_loc_ft["z_other"] + lam_zs * (100.0 * res_loc["cos_local"][:, OTHER_IDX])) / (1.0 + lam_zs)
    z_both_k = (1.0 - a_loc) * z_g_ens_k + a_loc * z_loc_ens_k
    z_both_o = (1.0 - a_loc) * z_g_ens_o + a_loc * z_loc_ens_o

    cfg = GLAConfig(gamma=0.0, **{k: float(w[k]) for k in ("temperature", "w_msp", "tau_ood", "min_margin", "energy_temp")})
    dirs = {}
    for name, zk, zo in (
        ("global-source-fixed", z_g_ens_k, z_g_ens_o),
        ("patch-local-source-fixed", z_loc_k, z_loc_o),
        ("patch-adapter-global-source-fixed", z_jg_k, z_jg_o),
        ("joint-source-fixed", z_both_k, z_both_o),
    ):
        dec, prob, kn, _ = predict_open_set(zk, zo, KNOWN, config=cfg)
        d = out_root / name
        _save_run(d, rows, data_root, dec, cos_global, prob, kn, lat_ms,
                  {**base_meta, "method": name, "source_fixed": cfg.__dict__}, logits=(zk, zo))
        dirs[name] = d

    if args.component_controls:
        for name, zk, zo in zero_shot_control_logits(res_global, res_loc, w):
            dec, prob, kn, _ = predict_open_set(zk, zo, KNOWN, config=cfg)
            _save_run(out_root / name, rows, data_root, dec, cos_global, prob, kn, lat_ms,
                      {**base_meta, "method": name, "protocol": "fixed_rule_component_diagnostic",
                       "source_fixed": cfg.__dict__, "alpha_loc": a_loc if name.startswith("zs-local") else 0.0,
                       "top_k": args.top_k, "gamma_zs": gamma_zs if name.endswith("source-prior") else 0.0},
                      logits=(zk, zo))


    for ref_name, ref_dir in (
        ("native", native_dir),
        ("global", dirs["global-source-fixed"]),
        ("patch-local", dirs["patch-local-source-fixed"]),
        ("patch-adapter-global", dirs["patch-adapter-global-source-fixed"]),
    ):
        for cand_name in ("patch-local-source-fixed", "joint-source-fixed"):
            if ref_dir == dirs[cand_name]:
                continue
            p_plain = compare_runs(ref_dir, dirs[cand_name])
            p_grp = compare_runs(ref_dir, dirs[cand_name], source_groups=source_groups)
            (out_root / f"paired_{cand_name}_vs_{ref_name}.json").write_text(json.dumps(p_plain, indent=2))
            (out_root / f"paired_{cand_name}_vs_{ref_name}_by_source.json").write_text(json.dumps(p_grp, indent=2))
            print(
                f"[Indep Paired {cand_name} vs {ref_name}] "
                f"ΔF1={p_plain['delta_macro_f1']['delta']:+.4f} CI95={p_plain['delta_macro_f1']['ci95']} "
                f"(by_source={p_grp['delta_macro_f1']['ci95']}) | "
                f"McNemar {p_plain['mcnemar_overall']['base_only_right']}v{p_plain['mcnemar_overall']['cand_only_right']} "
                f"p={p_plain['mcnemar_overall']['p_value']:.4f}",
                flush=True,
            )

    archive = out_root / "rely-ctx-indep-results.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for item in sorted(out_root.iterdir()):
            if item.name != archive.name:
                tf.add(item, arcname=item.name)
        tf.add(args.manifest, arcname=args.manifest.name)
    print(f"RESULT_ARCHIVE={archive}", flush=True)


if __name__ == "__main__":
    main()
