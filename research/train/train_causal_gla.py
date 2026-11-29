"""Cloud GPU training script for Causal-GLA Adapter (Single-GPU 24GB & Accelerate DDP).

Supports:
- Frozen CLIP ViT-B/32 (default, matches local ONNX) or larger backbones (ViT-B/16, SigLIP)
- 1-view causal distillation (product default, <2ms extra CPU latency)
- Full GLA-Ens (CVPR 2024): (z_ft - gamma_src * log pi_src) + lambda_zs * (z_zs - gamma_zs * log pi_zs)
- Lightweight .npz export for local ONNX ProductClassifier

Usage (AutoDL RTX 6000D / single 24GB GPU):
    python research/train/train_causal_gla.py \
        --train-manifest research/data/manifests/rely-train-v1.csv \
        --data-root /root/autodl-tmp/datasets \
        --out-dir /root/autodl-tmp/runs/causal-gla-b32

Multi-GPU DDP:
    accelerate launch research/train/train_causal_gla.py ...
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "train"))
sys.path.insert(0, str(ROOT / "research" / "methods"))
sys.path.insert(0, str(ROOT / "research" / "eval"))

from dataset import KNOWN_CLASSES, CachedThreeViewDataset, extract_backbone_features, extract_onnx_features
from gla_calibrator import fit_source_gla_calibrator
from losses import SCENE_CONFOUNDER_PROMPTS, causal_gla_total_loss, lg_cci_loss
from model import CausalGLAAdapter, load_vlm_backbone
from inference_contract import resolve_inference_gamma, check_feature_contract
from product_vision import PROMPTS
from run_baseline import git_commit, sha256
from research.train.split import grouped_validation_ids, unique_calibration_ids


def build_accelerator(mixed_precision="bf16"):
    try:
        from accelerate import Accelerator
        return Accelerator(mixed_precision=mixed_precision)
    except ImportError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", "/root/autodl-tmp/datasets")))
    parser.add_argument("--backbone", default="openai/clip-vit-base-patch32")
    parser.add_argument("--feature-backend", choices=("torch", "onnx"), default="torch",
                        help="Feature extractor: 'torch' (FP32 HF CLIP) or 'onnx' (production INT8 ONNX QAAT)")
    parser.add_argument("--feature-cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "research" / "results" / "trained-causal-gla")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--gamma-src", type=float, default=0.8)
    parser.add_argument("--gamma-src-infer", type=float, default=None,
                        help="Inference-time gamma_src (default: same as --gamma-src; set 0.0 in v2 to avoid double debiasing)")
    parser.add_argument("--gamma-zs", type=float, default=0.5)
    parser.add_argument("--lambda-zs", type=float, default=1.0)
    parser.add_argument("--lambda-inv", type=float, default=1.0)
    parser.add_argument("--lambda-cf", type=float, default=0.25)
    parser.add_argument("--lambda-ood", type=float, default=0.10)
    parser.add_argument("--ood-mode", choices=("abs", "relative"), default="abs",
                        help="OOD energy loss: 'abs' (v1) or 'relative' (v2 scale-invariant vs other)")
    parser.add_argument("--m-rel-id", type=float, default=0.04, help="Relative energy margin for known samples")
    parser.add_argument("--m-rel-ood", type=float, default=-0.01, help="Relative energy margin for OOD samples")
    parser.add_argument("--lambda-anchor", type=float, default=0.0,
                        help="Zero-shot semantic anchor regularizer weight (v2 recommended: 0.5)")
    parser.add_argument("--val-ratio", type=float, default=0.0,
                        help="Optional stratified holdout ratio (e.g. 0.2) for leakage-free val calibration")
    parser.add_argument("--lambda-cci", type=float, default=0.0, help="Language-Guided Counterfactual Context Intervention weight")
    parser.add_argument("--cci-eta-max", type=float, default=0.35, help="Max mixing ratio of scene confounder on CLIP hypersphere")
    parser.add_argument("--ccc-views", type=int, default=0, help="Counterfactual Context Compositing views per known image")
    parser.add_argument("--max-ood-far", type=float, default=0.06, help="Target upper bound for source-fitted service OOD FAR")
    parser.add_argument("--rcps-delta", type=float, default=0.05, help="Binomial RCPS confidence level delta for service threshold")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gamma_src_infer = resolve_inference_gamma(args.gamma_src, args.gamma_src_infer)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    accel = build_accelerator("bf16" if torch.cuda.is_available() else "no")
    device = accel.device if accel is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = accel.is_main_process if accel is not None else True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.feature_cache or (args.out_dir / "train_features.pt")
    cache_hit = cache_path.exists()
    if accel is not None:
        accel.wait_for_everyone()

    with args.train_manifest.open(encoding="utf-8", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    from collect_train import verify_disjoint
    verify_disjoint(source_rows, args.test_manifest)
    source_ids = [row["id"] for row in source_rows]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Duplicate source IDs in training manifest")
    held_out = set()
    if args.val_ratio:
        held_out = grouped_validation_ids(source_rows, args.val_ratio, args.seed)
    cache_spec = dict(manifest=sha256(args.train_manifest), backbone=args.backbone,
                      backend=args.feature_backend, prompts=list(PROMPTS.items()), ccc=args.ccc_views,
                      augmentation_seed=args.seed if args.ccc_views else None,
                      excluded_from_augmentation=sorted(held_out) if args.ccc_views else [])
    if cache_hit:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        if is_main:
            if args.feature_backend == "onnx":
                payload = extract_onnx_features(
                    args.train_manifest, args.data_root, test_manifest=args.test_manifest
                )
            else:
                backbone, processor = load_vlm_backbone(args.backbone, device=device)
                payload = extract_backbone_features(
                    args.train_manifest,
                    args.data_root,
                    backbone,
                    processor,
                    device=device,
                    test_manifest=args.test_manifest,
                    ccc_views=args.ccc_views,
                    seed=args.seed, held_out_ids=held_out,
                )
                del backbone
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            payload["cache_spec"] = cache_spec
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
            try:
                torch.save(payload, temporary)
                temporary.replace(cache_path)
            finally:
                temporary.unlink(missing_ok=True)
        if accel is not None:
            accel.wait_for_everyone()
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)

    if payload.get("cache_spec") != cache_spec:
        raise ValueError(f"Unverified or mismatched feature cache; use a fresh path instead of: {cache_path}")
    if "feature_contract" not in payload:
        check_feature_contract({}, {})  # Historical caches cannot supply verified preprocessing metadata.
    dataset = CachedThreeViewDataset(payload)
    targets_all_np = payload["targets"].numpy()
    is_known_all_np = payload["is_known"].numpy().astype(bool)
    domains_all = payload.get("domains") or ["default"] * len(targets_all_np)
    if held_out:
        from torch.utils.data import Subset
        calibration_ids = unique_calibration_ids(source_rows, held_out)
        cal_idx = np.array([i for i, key in enumerate(payload["sample_ids"]) if key in calibration_ids])
        tr_idx = np.array([i for i, key in enumerate(payload["sample_ids"]) if key.split("#ccc")[0] not in held_out])
        train_dataset = Subset(dataset, tr_idx.tolist())
    else:
        tr_idx = np.arange(len(targets_all_np))
        cal_idx = np.arange(len(targets_all_np))
        train_dataset = dataset
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    text_embeds = payload["text_embeds"].to(device)
    offsets = payload["prompt_offsets"]
    known_dim = len(KNOWN_CLASSES)
    other_idx = list(PROMPTS).index("other")

    scene_embeds = None
    if args.lambda_cci > 0.0:
        from dataset import _as_tensor
        bb, proc = load_vlm_backbone(args.backbone, device=device)
        with torch.no_grad():
            s_in = proc(text=SCENE_CONFOUNDER_PROMPTS, return_tensors="pt", padding=True, truncation=True).to(device)
            s_out = _as_tensor(bb.get_text_features(**s_in))
            scene_embeds = torch.nn.functional.normalize(s_out.float(), dim=-1).to(device)
        del bb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Estimate source class prior pi_src (on train split only) and zero-shot marginal prior pi_zs
    tr_known_mask = is_known_all_np[tr_idx]
    known_targets = targets_all_np[tr_idx][tr_known_mask]
    counts = np.bincount(known_targets, minlength=known_dim).astype(np.float64)
    prior_src = np.clip(counts / max(counts.sum(), 1.0), 1e-4, None)
    prior_src = prior_src / prior_src.sum()
    log_prior_src = torch.tensor(np.log(prior_src), dtype=torch.float32, device=device)

    with torch.no_grad():
        zs_sims = payload["e_full"][tr_idx].to(device) @ text_embeds.T
        zs_known = torch.stack([zs_sims[:, s:e].max(dim=-1).values for s, e in zip(offsets[:-1], offsets[1:])], dim=-1)[:, :known_dim]
        prior_zs = torch.softmax(100.0 * zs_known, dim=-1).mean(dim=0).cpu().numpy()
        prior_zs = np.clip(prior_zs, 1e-4, None)
        prior_zs = prior_zs / prior_zs.sum()

    embed_dim = payload["e_full"].shape[-1]
    adapter = CausalGLAAdapter(embed_dim=embed_dim, hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    class TrainingObjective(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.adapter = model

        def forward(self, e_full, e_fg, e_ctx, y, known_flag):
            raw_model = self.adapter
            z_fg_all, h_fg = raw_model.category_logits(e_fg, text_embeds, offsets)
            z_full_all, h_full = raw_model.category_logits(e_full, text_embeds, offsets)
            z_ctx_all, _ = raw_model.category_logits(e_ctx, text_embeds, offsets)

            loss, parts = causal_gla_total_loss(
                z_fg_all[:, :known_dim],
                z_full_all[:, :known_dim],
                z_ctx_all[:, :known_dim],
                h_fg,
                h_full,
                y,
                known_flag,
                log_prior_src=log_prior_src,
                gamma_src=args.gamma_src,
                lambda_inv=args.lambda_inv,
                lambda_cf=args.lambda_cf,
                lambda_ood=args.lambda_ood,
                ood_mode=args.ood_mode,
                logits_other_full=z_full_all[:, other_idx],
                m_rel_id=args.m_rel_id,
                m_rel_ood=args.m_rel_ood,
                emb_zs_full=e_full,
                lambda_anchor=args.lambda_anchor,
            )
            l_cci_val = 0.0
            if args.lambda_cci > 0.0 and scene_embeds is not None and known_flag.any():
                l_cci = lg_cci_loss(
                    raw_model,
                    e_fg[known_flag],
                    y[known_flag],
                    scene_embeds,
                    text_embeds,
                    offsets,
                    known_dim,
                    eta_max=args.cci_eta_max,
                )
                loss = loss + float(args.lambda_cci) * l_cci
                l_cci_val = float(l_cci.detach().item())
            parts["cci"] = l_cci_val
            parts["total"] = float(loss.detach().item())
            # An OOD-only shard can have no active loss during an ablation.
            return loss + 0.0 * z_full_all.sum(), parts

    objective = TrainingObjective(adapter)
    if accel is not None:
        objective, optimizer, loader, scheduler = accel.prepare(objective, optimizer, loader, scheduler)

    history = []
    for epoch in range(1, args.epochs + 1):
        adapter.train()
        totals = {"total": 0.0, "gla": 0.0, "inv": 0.0, "cf": 0.0, "ood": 0.0, "anchor": 0.0, "cci": 0.0}
        steps = 0
        for e_full, e_fg, e_ctx, y, known_flag in loader:
            e_full, e_fg, e_ctx = e_full.to(device), e_fg.to(device), e_ctx.to(device)
            y, known_flag = y.to(device), known_flag.to(device)

            loss, parts = objective(e_full, e_fg, e_ctx, y, known_flag)
            optimizer.zero_grad()
            if accel is not None:
                accel.backward(loss)
            else:
                loss.backward()
            optimizer.step()

            for k in totals:
                totals[k] += parts[k]
            steps += 1
        scheduler.step()
        if accel is not None:
            sums = accel.reduce(torch.tensor([*totals.values(), steps], device=device), reduction="sum").tolist()
            totals, steps = dict(zip(totals, sums[:-1])), sums[-1]
        avg = {k: round(v / max(steps, 1), 5) for k, v in totals.items()}
        history.append({"epoch": epoch, **avg})
        if is_main and (epoch == 1 or epoch % 10 == 0 or epoch == args.epochs):
            print(f"[epoch {epoch:02d}/{args.epochs}] " + " ".join(f"{k}={v:.4f}" for k, v in avg.items()), flush=True)

    if is_main:
        raw_model = adapter
        raw_model.eval()
        with torch.no_grad():
            e_cal = payload["e_full"][cal_idx].to(device)
            z_ft_all, _ = raw_model.category_logits(e_cal, text_embeds, offsets)
            zs_sims_all = e_cal @ text_embeds.T
            zs_groups = torch.stack(
                [zs_sims_all[:, s:e].max(dim=-1).values for s, e in zip(offsets[:-1], offsets[1:])], dim=-1
            )
            z_zs_all = 100.0 * zs_groups
            z_ft_k = z_ft_all[:, :known_dim].cpu().numpy()
            if gamma_src_infer != 0.0:
                z_ft_k = z_ft_k - gamma_src_infer * np.log(np.clip(prior_src, 1e-6, None))[None, :]
            z_zs_k = z_zs_all[:, :known_dim].cpu().numpy()
            if float(args.gamma_zs) != 0.0:
                z_zs_k = z_zs_k - float(args.gamma_zs) * np.log(np.clip(prior_zs, 1e-6, None))[None, :]
            lam = float(args.lambda_zs)
            z_known_ens = (z_ft_k + lam * z_zs_k) / (1.0 + lam)
            z_other_ens = (z_ft_all[:, other_idx].cpu().numpy() + lam * z_zs_all[:, other_idx].cpu().numpy()) / (1.0 + lam)
            z_other_zs = z_zs_all[:, other_idx].cpu().numpy()

        targets_np = targets_all_np
        is_known_np = is_known_all_np
        cal_targets = targets_np[cal_idx]
        cal_known = is_known_np[cal_idx]
        cal_domains = [domains_all[i] for i in cal_idx]
        labels_np = np.array([KNOWN_CLASSES[t] if k else "other" for t, k in zip(cal_targets, cal_known)])
        cal_cfg, cal_diag = fit_source_gla_calibrator(
            z_known_ens,
            z_other_ens,
            labels_np,
            KNOWN_CLASSES,
            domains=cal_domains,
            z_known_zs=z_zs_k,
            z_other_zs=z_other_zs,
            max_ood_far=args.max_ood_far,
            rcps_delta=args.rcps_delta,
        )
        cal_dict = {
            "temperature": round(float(cal_cfg.temperature), 6),
            "w_msp": round(float(cal_cfg.w_msp), 6),
            "energy_temp": round(float(cal_cfg.energy_temp), 6),
            "tau_ood": round(float(cal_cfg.tau_ood), 6),
            "min_margin": round(float(cal_cfg.min_margin), 6),
        }

        npz_path = raw_model.export_npz(
            args.out_dir / "causal_gla_adapter.npz",
            prior_src=prior_src,
            prior_zs=prior_zs,
            gamma_src=args.gamma_src,
            gamma_src_infer=gamma_src_infer,
            gamma_zs=args.gamma_zs,
            lambda_zs=args.lambda_zs,
            calibration=cal_dict,
            feature_contract=payload.get("feature_contract"),
        )
        pt_path = args.out_dir / "causal_gla_adapter.pt"
        hist_path = args.out_dir / "train_history.json"
        torch.save(raw_model.state_dict(), pt_path)
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        sample_ids = payload.get("sample_ids")
        if sample_ids is None and args.train_manifest.exists():
            with args.train_manifest.open(encoding="utf-8", newline="") as f:
                manifest_ids = [r["id"] for r in csv.DictReader(f)]
            if len(manifest_ids) == len(targets_np):
                sample_ids = manifest_ids
        sample_ids_sha = (
            hashlib.sha256("\n".join(sample_ids).encode("utf-8")).hexdigest() if sample_ids else None
        )
        run_meta = {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "command": sys.argv,
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "train_manifest": str(args.train_manifest),
            "train_manifest_sha256": sha256(args.train_manifest) if args.train_manifest.exists() else payload.get("manifest_sha256"),
            "test_manifest": str(args.test_manifest),
            "test_manifest_sha256": sha256(args.test_manifest) if args.test_manifest.exists() else None,
            "feature_cache": str(cache_path),
            "feature_cache_hit": bool(cache_hit),
            "feature_cache_sha256": sha256(cache_path) if cache_path.exists() else None,
            "n_samples": int(len(targets_np)),
            "n_known": int(np.sum(is_known_np)),
            "n_unknown": int(np.sum(~is_known_np)),
            "sample_ids": sample_ids,
            "sample_ids_sha256": sample_ids_sha,
            "held_out_ids": sorted(held_out),
            "fitted_service_calibration": cal_dict,
            "gamma_src_infer_resolved": gamma_src_infer,
            "feature_contract": payload.get("feature_contract"),
            "calibration_diagnostics": cal_diag,
            "output_sha256": {
                "causal_gla_adapter.npz": sha256(npz_path),
                "causal_gla_adapter.pt": sha256(pt_path),
                "train_history.json": sha256(hist_path),
            },
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": str(device),
        }
        (args.out_dir / "run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Exported calibrated adapter to {npz_path} ({npz_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
