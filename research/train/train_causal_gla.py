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
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "train"))

from dataset import KNOWN_CLASSES, CachedThreeViewDataset, extract_backbone_features, extract_onnx_features
from losses import SCENE_CONFOUNDER_PROMPTS, causal_gla_total_loss, lg_cci_loss
from model import CausalGLAAdapter, load_vlm_backbone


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
    parser.add_argument("--gamma-zs", type=float, default=0.5)
    parser.add_argument("--lambda-zs", type=float, default=1.0)
    parser.add_argument("--lambda-inv", type=float, default=1.0)
    parser.add_argument("--lambda-cf", type=float, default=0.25)
    parser.add_argument("--lambda-ood", type=float, default=0.10)
    parser.add_argument("--lambda-cci", type=float, default=0.0, help="Language-Guided Counterfactual Context Intervention weight")
    parser.add_argument("--cci-eta-max", type=float, default=0.35, help="Max mixing ratio of scene confounder on CLIP hypersphere")
    parser.add_argument("--ccc-views", type=int, default=0, help="Counterfactual Context Compositing views per known image")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    accel = build_accelerator("bf16" if torch.cuda.is_available() else "no")
    device = accel.device if accel is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = accel.is_main_process if accel is not None else True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.feature_cache or (args.out_dir / "train_features.pt")

    if cache_path.exists():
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
                    seed=args.seed,
                )
                del backbone
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            torch.save(payload, cache_path)
        if accel is not None:
            accel.wait_for_everyone()
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)

    dataset = CachedThreeViewDataset(payload)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    text_embeds = payload["text_embeds"].to(device)
    offsets = payload["prompt_offsets"]
    known_dim = len(KNOWN_CLASSES)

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

    # Estimate source class prior pi_src and zero-shot marginal prior pi_zs
    known_targets = payload["targets"][payload["is_known"]].numpy()
    counts = np.bincount(known_targets, minlength=known_dim).astype(np.float64)
    prior_src = np.clip(counts / max(counts.sum(), 1.0), 1e-4, None)
    prior_src = prior_src / prior_src.sum()
    log_prior_src = torch.tensor(np.log(prior_src), dtype=torch.float32, device=device)

    with torch.no_grad():
        zs_sims = payload["e_full"].to(device) @ text_embeds.T
        zs_known = torch.stack([zs_sims[:, s:e].max(dim=-1).values for s, e in zip(offsets[:-1], offsets[1:])], dim=-1)[:, :known_dim]
        prior_zs = torch.softmax(100.0 * zs_known, dim=-1).mean(dim=0).cpu().numpy()
        prior_zs = np.clip(prior_zs, 1e-4, None)
        prior_zs = prior_zs / prior_zs.sum()

    embed_dim = payload["e_full"].shape[-1]
    adapter = CausalGLAAdapter(embed_dim=embed_dim, hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    if accel is not None:
        adapter, optimizer, loader, scheduler = accel.prepare(adapter, optimizer, loader, scheduler)

    history = []
    for epoch in range(1, args.epochs + 1):
        adapter.train()
        totals = {"total": 0.0, "gla": 0.0, "inv": 0.0, "cf": 0.0, "ood": 0.0, "cci": 0.0}
        steps = 0
        for e_full, e_fg, e_ctx, y, known_flag in loader:
            e_full, e_fg, e_ctx = e_full.to(device), e_fg.to(device), e_ctx.to(device)
            y, known_flag = y.to(device), known_flag.to(device)

            raw_model = accel.unwrap_model(adapter) if accel is not None else adapter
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
        avg = {k: round(v / max(steps, 1), 5) for k, v in totals.items()}
        history.append({"epoch": epoch, **avg})
        if is_main and (epoch == 1 or epoch % 10 == 0 or epoch == args.epochs):
            print(f"[epoch {epoch:02d}/{args.epochs}] " + " ".join(f"{k}={v:.4f}" for k, v in avg.items()), flush=True)

    if is_main:
        raw_model = accel.unwrap_model(adapter) if accel is not None else adapter
        npz_path = raw_model.export_npz(
            args.out_dir / "causal_gla_adapter.npz",
            prior_src=prior_src,
            prior_zs=prior_zs,
            gamma_src=args.gamma_src,
            gamma_zs=args.gamma_zs,
            lambda_zs=args.lambda_zs,
        )
        torch.save(raw_model.state_dict(), args.out_dir / "causal_gla_adapter.pt")
        (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Exported lightweight adapter to {npz_path} ({npz_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
