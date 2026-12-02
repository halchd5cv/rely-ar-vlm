"""Evaluate Patch-Level Spatial Causal Debiasing (PatchCausal-GLA) on rely-diag-v1 (FP32).

Single-pass extraction of ClearCLIP spatial patch tokens + global CLS embeddings,
followed by a controlled 4-step ablation ladder on the exact same backbone & manifest:
  1. fp32-zeroshot-native  : Production threshold zero-shot baseline on this exact FP32 backbone
  2. fp32-global-gla-oof5  : Global CLS + Open-Set GLA (5-fold OOF)
  3. fp32-patch-local-oof5 : Global + Top-K local patches without confounder removal
  4. fp32-patch-causal-oof5: Full PatchCausal-GLA (de-confounded Top-K + counterfactual bg TDE + GLA)

Usage (AutoDL GPU):
    python research/eval/eval_patch_causal.py \
        --backbone /root/autodl-tmp/hf_cache/clip-vit-base-patch16 \
        --manifest research/data/manifests/rely-diag-v1.csv \
        --data-root /root/autodl-tmp/datasets \
        --out-root /root/autodl-tmp/runs/patch-causal-b16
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
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))
sys.path.insert(0, str(ROOT / "research" / "methods"))

from compare import compare_runs
from eval_adapter import apply_adapter_np
from gla_calibrator import GLAConfig, cross_validate_gla, predict_open_set, softmax
from inference_contract import resolve_lambda_zs
from patch_causal import (
    PATCH_CONFOUNDER_PROMPTS,
    PatchCausalConfig,
    compute_patch_causal_logits,
    extract_clearclip_patch_features,
    zero_shot_control_logits,
)
from product_vision import PROMPTS, opaque_image, read_image
from report import evaluate, render_markdown
from run_baseline import git_commit, sha256

CATEGORIES = list(PROMPTS)
KNOWN = [c for c in CATEGORIES if c != "other"]
KNOWN_IDX = [CATEGORIES.index(c) for c in KNOWN]
OTHER_IDX = CATEGORIES.index("other")
OFFSETS = np.cumsum([0] + [len(items) for items in PROMPTS.values()])


def _as_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    return pooled if pooled is not None else out[0]


def extract_cls_and_patches(manifest_path, data_root, backbone_name, *, image_loader=None):
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(backbone_name)
    model = AutoModel.from_pretrained(backbone_name).to(device).eval()

    prompts = ["a photo of " + item for items in PROMPTS.values() for item in items]
    with torch.no_grad():
        t_out = _as_tensor(model.get_text_features(**proc(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)))
        text_embeds = torch.nn.functional.normalize(t_out.float(), dim=-1).cpu().numpy().astype(np.float32)

        c_out = _as_tensor(
            model.get_text_features(**proc(text=PATCH_CONFOUNDER_PROMPTS, return_tensors="pt", padding=True, truncation=True).to(device))
        )
        conf_embeds = torch.nn.functional.normalize(c_out.float(), dim=-1).cpu().numpy().astype(np.float32)

    with Path(manifest_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    cls_list, patch_list, lat_ms = [], [], []
    with torch.no_grad():
        for row in rows:
            p = ROOT / row["path"]
            if not p.exists():
                p = Path(data_root) / row["path"]
            if image_loader is None:
                with p.open("rb") as stream:
                    rgb = opaque_image(read_image(SimpleNamespace(stream=stream)))
            else:
                rgb = image_loader(p)
            t0 = time.perf_counter()
            vis_in = proc(images=rgb, return_tensors="pt").to(device)
            cls_e, patch_e = extract_clearclip_patch_features(model, vis_in["pixel_values"])
            cls_list.append(cls_e.cpu().numpy()[0])
            patch_list.append(patch_e.cpu().numpy()[0])
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    return (
        rows,
        np.asarray(cls_list, dtype=np.float32),
        np.asarray(patch_list, dtype=np.float32),
        text_embeds,
        conf_embeds,
        lat_ms,
    )


def _save_run(out_dir, rows, data_root, decisions, cos_all, probs, knownness, lat_ms, meta, *, logits=None, folds=None):
    records = []
    for i, r in enumerate(rows):
        p = ROOT / r["path"]
        if not p.exists():
            p = Path(data_root) / r["path"]
        rec = {
            "id": r["id"], "path": r["path"], "sha256": sha256(p),
            "label": r["label"], "sub_label": r.get("sub_label", r["label"]), "domain": r["domain"],
            "decision": str(decisions[i]),
            "cos": {c: round(float(v), 6) for c, v in zip(CATEGORIES, cos_all[i])},
            "latency_ms": round(float(lat_ms[i]), 2),
        }
        if logits is not None:
            rec["z_known"] = dict(zip(KNOWN, logits[0][i].tolist()))
            rec["z_other"] = float(logits[1][i])
        if probs is not None:
            rec["probs"] = {c: round(float(v), 6) for c, v in zip(KNOWN, probs[i])}
        if knownness is not None:
            rec["knownness"] = round(float(knownness[i]), 6)
        if rec["sha256"] != r["sha256"]:
            raise ValueError(f"Image differs from manifest: {r['id']}")
        records.append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    if folds is not None:
        meta["cv_folds"] = folds
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics, eval_rows = evaluate(records)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(out_dir.name, metrics, eval_rows), encoding="utf-8")

    op, tf, bd = metrics["operating_point"], metrics["threshold_free"], metrics["bias_diagnosis"]
    near_fpr = metrics["by_domain"].get("near-ood", {}).get("fpr_at_95tpr_vs_all_known", float("nan"))
    clean_f1 = metrics["by_domain"].get("clean", {}).get("known_macro_f1", float("nan"))
    ctx_f1 = metrics["by_domain"].get("context", {}).get("known_macro_f1", float("nan"))
    ear_f1 = metrics["by_class"].get("earrings", {}).get("f1", float("nan"))
    print(
        f"[{out_dir.name}] Macro-F1={op['known_macro_f1']:.4f} | "
        f"Clean->Ctx={clean_f1:.4f}->"
        f"{ctx_f1:.4f} "
        f"(drop={bd.get('macro_f1_drop_clean_to_context', 0):.4f}) | "
        f"Earrings={ear_f1:.4f} | FAR={op['unknown_false_accept_rate']:.4f} | "
        f"NearFPR95={near_fpr:.4f} | ECE={tf['ece_known_msp_15bins']:.4f}",
        flush=True,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", "/root/autodl-tmp/datasets")))
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--component-controls", action="store_true",
                        help="Also save the frozen raw CLS / local by prior off / on controls (requires --adapter)")
    parser.add_argument("--alpha-loc", type=float, default=0.45)
    parser.add_argument("--other-alpha-loc", type=float, default=None,
                        help="Local blend weight for 'other' prompt (default: symmetric = --alpha-loc)")
    parser.add_argument("--beta-conf", type=float, default=0.15)
    parser.add_argument("--beta-bg", type=float, default=0.10)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--adapter", type=Path, default=None,
                        help="Optional trained Causal-GLA Adapter (.npz) to fuse with ClearCLIP local patches")
    parser.add_argument("--lambda-zs", type=float, default=None,
                        help="GLA-Ens zero-shot blend weight when --adapter is provided")
    parser.add_argument("--max-ood-far", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.component_controls and args.adapter is None:
        parser.error("--component-controls requires the frozen source calibration in --adapter")
    if args.adapter is not None and not args.adapter.is_file():
        parser.error(f"Adapter does not exist: {args.adapter}")
    rows, cls_embs, patch_embs, text_embeds, conf_embeds, lat_ms = extract_cls_and_patches(
        args.manifest, args.data_root, args.backbone
    )
    labels = [r["label"] for r in rows]
    domains = [r["domain"] for r in rows]
    n_patches = int(patch_embs.shape[1])

    base_meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "backbone": args.backbone,
        "n_patches": n_patches,
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "adapter_sha256": sha256(args.adapter) if args.adapter else None,
        "command": sys.argv,
        "latency_scope": "image processing and feature extraction only",
        "seed": args.seed,
        "python": platform.python_version(),
        "torch": torch.__version__,
    }

    # 1. Native FP32 zero-shot baseline (exact product_vision.py decision rules)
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
        if cat == "other" or row_cos[win] < 0.195 or (row_cos[win] - row_cos[sec]) < 0.012:
            native_dec.append("other")
        else:
            native_dec.append(cat)
    base_dir = args.out_root / "fp32-zeroshot-native"
    _save_run(base_dir, rows, args.data_root, native_dec, cos_global, None, None, lat_ms,
              {**base_meta, "method": "fp32_zeroshot_native"})

    # 2. Global CLS + Open-Set GLA (OOF5)
    oof_g = cross_validate_gla(
        res_global["z_known"], res_global["z_other"], labels, domains, KNOWN,
        n_splits=5, seed=args.seed, max_ood_far=args.max_ood_far,
    )
    _save_run(args.out_root / "fp32-global-gla-oof5", rows, args.data_root,
              oof_g["decisions"], cos_global, oof_g["probs"], oof_g["knownness"], lat_ms,
              {**base_meta, "method": "fp32_global_gla_oof5"}, logits=(res_global["z_known"], res_global["z_other"]), folds=oof_g["fold_configs"])

    other_alpha = float(args.alpha_loc if args.other_alpha_loc is None else args.other_alpha_loc)

    # 3. Ablation: Global + Top-K Local Patches (NO confounder suppression, NO bg subtraction)
    cfg_loc = PatchCausalConfig(
        alpha_loc=args.alpha_loc, beta_conf=0.0, beta_bg=0.0, top_k=args.top_k, other_alpha_loc=other_alpha
    )
    res_loc = compute_patch_causal_logits(
        cls_embs, patch_embs, text_embeds, conf_embeds, OFFSETS, KNOWN_IDX, OTHER_IDX, config=cfg_loc
    )
    oof_loc = cross_validate_gla(
        res_loc["z_known"], res_loc["z_other"], labels, domains, KNOWN,
        n_splits=5, seed=args.seed, max_ood_far=args.max_ood_far,
    )
    loc_dir = args.out_root / "fp32-patch-local-oof5"
    _save_run(loc_dir, rows, args.data_root,
              oof_loc["decisions"], cos_global, oof_loc["probs"], oof_loc["knownness"], lat_ms,
              {**base_meta, "method": "fp32_patch_local_oof5", "config": cfg_loc.__dict__}, logits=(res_loc["z_known"], res_loc["z_other"]), folds=oof_loc["fold_configs"])

    # 4. Full PatchCausal-GLA (de-confounded Top-K + counterfactual bg TDE + Open-Set GLA)
    cfg_full = PatchCausalConfig(
        alpha_loc=args.alpha_loc, beta_conf=args.beta_conf, beta_bg=args.beta_bg, top_k=args.top_k, other_alpha_loc=other_alpha
    )
    res_full = compute_patch_causal_logits(
        cls_embs, patch_embs, text_embeds, conf_embeds, OFFSETS, KNOWN_IDX, OTHER_IDX, config=cfg_full
    )
    oof_full = cross_validate_gla(
        res_full["z_known"], res_full["z_other"], labels, domains, KNOWN,
        n_splits=5, seed=args.seed, max_ood_far=args.max_ood_far,
    )
    full_dir = args.out_root / "fp32-patch-causal-oof5"
    _save_run(full_dir, rows, args.data_root,
              oof_full["decisions"], cos_global, oof_full["probs"], oof_full["knownness"], lat_ms,
              {**base_meta, "method": "fp32_patch_causal_oof5", "config": cfg_full.__dict__}, logits=(res_full["z_known"], res_full["z_other"]), folds=oof_full["fold_configs"])

    # Paired statistical tests vs native FP32 zero-shot
    compare_targets = [("patch-local", loc_dir), ("patch-causal", full_dir)]

    # 5. Optional: Joint Trained Causal-GLA Adapter + ClearCLIP Top-K Local Patches
    if args.adapter is not None:
        with np.load(args.adapter) as data:
            w = {k: data[k] for k in data.files}
        scale_ft = float(w.get("logit_scale", 100.0))
        gamma_src_infer = float(w.get("gamma_src_infer", w.get("gamma_src", 0.8)))
        gamma_zs = float(w.get("gamma_zs", 0.5))
        lam_zs = resolve_lambda_zs(w, args.lambda_zs)
        base_meta.update(lambda_zs=lam_zs, adapter_lambda_zs=float(w["lambda_zs"]) if "lambda_zs" in w else None)

        def _gla_ens_global(emb_raw, emb_ft):
            cos_zs_g = np.maximum.reduceat(emb_raw @ text_embeds.T, OFFSETS[:-1], axis=-1)
            cos_ft_g = np.maximum.reduceat(emb_ft @ text_embeds.T, OFFSETS[:-1], axis=-1)
            z_ft_k = scale_ft * cos_ft_g[:, KNOWN_IDX]
            z_zs_k = 100.0 * cos_zs_g[:, KNOWN_IDX]
            if "prior_src" in w and gamma_src_infer != 0.0:
                z_ft_k = z_ft_k - gamma_src_infer * np.log(np.clip(w["prior_src"], 1e-6, None))[None, :]
            if "prior_zs" in w and gamma_zs != 0.0:
                z_zs_k = z_zs_k - gamma_zs * np.log(np.clip(w["prior_zs"], 1e-6, None))[None, :]
            z_k = (z_ft_k + lam_zs * z_zs_k) / (1.0 + lam_zs)
            z_o = (scale_ft * cos_ft_g[:, OTHER_IDX] + lam_zs * 100.0 * cos_zs_g[:, OTHER_IDX]) / (1.0 + lam_zs)
            return z_k, z_o

        cls_ft = apply_adapter_np(cls_embs, w)
        z_g_ens_k, z_g_ens_o = _gla_ens_global(cls_embs, cls_ft)

        # 5.0 Pure global-only Adapter (no local patches, alpha_loc=0.0) under OOF5
        oof_go = cross_validate_gla(
            z_g_ens_k, z_g_ens_o, labels, domains, KNOWN,
            n_splits=5, seed=args.seed, max_ood_far=args.max_ood_far,
        )
        go_dir = args.out_root / "fp32-global-adapter-only-oof5"
        _save_run(go_dir, rows, args.data_root,
                  oof_go["decisions"], cos_global, oof_go["probs"], oof_go["knownness"], lat_ms,
                  {**base_meta, "method": "fp32_global_adapter_only_oof5", "adapter": str(args.adapter),
                   "alpha_loc": 0.0, "other_alpha_loc": 0.0, "lambda_zs": lam_zs},
                  logits=(z_g_ens_k, z_g_ens_o), folds=oof_go["fold_configs"])
        compare_targets.append(("global-adapter-only", go_dir))

        # 5a. Adapter on global branch + ClearCLIP zero-shot Top-K local patches
        a_loc = float(args.alpha_loc)
        z_joint_k = (1.0 - a_loc) * z_g_ens_k + a_loc * (100.0 * res_loc["cos_local"][:, KNOWN_IDX])
        z_joint_o = (1.0 - other_alpha) * z_g_ens_o + other_alpha * (100.0 * res_loc["cos_local"][:, OTHER_IDX])
        oof_jg = cross_validate_gla(
            z_joint_k, z_joint_o, labels, domains, KNOWN,
            n_splits=5, seed=args.seed, max_ood_far=args.max_ood_far,
        )
        jg_dir = args.out_root / "fp32-patch-adapter-global-oof5"
        _save_run(jg_dir, rows, args.data_root,
                  oof_jg["decisions"], cos_global, oof_jg["probs"], oof_jg["knownness"], lat_ms,
                  {**base_meta, "method": "fp32_patch_adapter_global_oof5", "adapter": str(args.adapter),
                   "alpha_loc": a_loc, "other_alpha_loc": other_alpha, "lambda_zs": lam_zs}, logits=(z_joint_k, z_joint_o), folds=oof_jg["fold_configs"])
        compare_targets.append(("patch-adapter-global", jg_dir))

        # 5b. Adapter applied to BOTH global CLS and every spatial ClearCLIP patch
        n_img, n_pat, d_emb = patch_embs.shape
        patch_ft = apply_adapter_np(patch_embs.reshape(n_img * n_pat, d_emb), w).reshape(n_img, n_pat, d_emb)
        res_loc_ft = compute_patch_causal_logits(
            cls_ft, patch_ft, text_embeds, conf_embeds, OFFSETS, KNOWN_IDX, OTHER_IDX,
            config=PatchCausalConfig(
                alpha_loc=1.0, beta_conf=0.0, beta_bg=0.0, top_k=args.top_k,
                logit_scale=scale_ft, other_alpha_loc=1.0,
            ),
        )
        z_loc_ens_k = (res_loc_ft["z_known"] + lam_zs * (100.0 * res_loc["cos_local"][:, KNOWN_IDX])) / (1.0 + lam_zs)
        z_loc_ens_o = (res_loc_ft["z_other"] + lam_zs * (100.0 * res_loc["cos_local"][:, OTHER_IDX])) / (1.0 + lam_zs)
        z_both_k = (1.0 - a_loc) * z_g_ens_k + a_loc * z_loc_ens_k
        z_both_o = (1.0 - other_alpha) * z_g_ens_o + other_alpha * z_loc_ens_o
        oof_jb = cross_validate_gla(
            z_both_k, z_both_o, labels, domains, KNOWN,
            n_splits=5, seed=args.seed, max_ood_far=args.max_ood_far,
        )
        jb_dir = args.out_root / "fp32-patch-adapter-both-oof5"
        _save_run(jb_dir, rows, args.data_root,
                  oof_jb["decisions"], cos_global, oof_jb["probs"], oof_jb["knownness"], lat_ms,
                  {**base_meta, "method": "fp32_patch_adapter_both_oof5", "adapter": str(args.adapter),
                   "alpha_loc": a_loc, "other_alpha_loc": other_alpha, "lambda_zs": lam_zs}, logits=(z_both_k, z_both_o), folds=oof_jb["fold_configs"])
        compare_targets.append(("patch-adapter-both", jb_dir))
        # Creator metadata is a proxy for shared sources, not an item identity.
        source_groups = {}
        for row in rows:
            artist = " ".join(row.get("artist", "").casefold().split())
            source_groups[row["id"]] = artist if artist and "unknown" not in artist else row["id"]
        for name, reference in (("local", loc_dir), ("global-adapter", jg_dir), ("global-only", go_dir)):
            paired = compare_runs(reference, jb_dir)
            (args.out_root / f"paired_joint_vs_{name}.json").write_text(json.dumps(paired, indent=2))
            grouped = compare_runs(reference, jb_dir, source_groups=source_groups)
            (args.out_root / f"paired_joint_vs_{name}_by_artist.json").write_text(json.dumps(grouped, indent=2))

        # Keep the global adapter's source-fitted rule frozen for both branches.
        # Its calibration is transferred to patch logits, not refitted on target labels.
        cfg = GLAConfig(gamma=0.0, **{k: float(w[k]) for k in
                        ("temperature", "w_msp", "tau_ood", "min_margin", "energy_temp")})
        for name, zk, zo in (("global", z_g_ens_k, z_g_ens_o), ("joint", z_both_k, z_both_o)):
            dec, prob, kn, _ = predict_open_set(zk, zo, KNOWN, config=cfg)
            _save_run(args.out_root / f"{name}-source-fixed", rows, args.data_root, dec,
                      cos_global, prob, kn, lat_ms, {**base_meta, "method": name, "source_fixed": cfg.__dict__})
        if args.component_controls:
            for name, zk, zo in zero_shot_control_logits(res_global, res_loc, w):
                dec, prob, kn, _ = predict_open_set(zk, zo, KNOWN, config=cfg)
                _save_run(args.out_root / name, rows, args.data_root, dec, cos_global, prob, kn, lat_ms,
                          {**base_meta, "method": name, "protocol": "fixed_rule_component_diagnostic",
                           "source_fixed": cfg.__dict__, "alpha_loc": a_loc if name.startswith("zs-local") else 0.0,
                           "other_alpha_loc": other_alpha if name.startswith("zs-local") else 0.0,
                           "top_k": args.top_k, "gamma_zs": gamma_zs if name.endswith("source-prior") else 0.0},
                          logits=(zk, zo))

    for tag, cand_dir in compare_targets:
        paired = compare_runs(base_dir, cand_dir)
        (args.out_root / f"paired_{tag}_vs_native.json").write_text(
            json.dumps(paired, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[Paired {tag} vs Native FP32] ΔMacro-F1={paired['delta_macro_f1']['delta']:+.4f} "
            f"CI95={paired['delta_macro_f1']['ci95']} | "
            f"ΔContext-F1={paired['delta_context_macro_f1']['delta']:+.4f} "
            f"CI95={paired['delta_context_macro_f1']['ci95']} | "
            f"ΔECE={paired['delta_known_ece']['delta']:+.4f} | "
            f"McNemar p={paired['mcnemar_overall']['p_value']:.4f} "
            f"(Context p={paired['mcnemar_context']['p_value']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
