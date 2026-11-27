"""Evaluate an exported Causal-GLA Adapter (.npz) on a frozen test manifest.

Supports:
- 1-view causal distillation (product default, <2ms extra CPU overhead)
- Full GLA-Ens (CVPR 2024):
      z_ens = (z_ft - gamma_src * log pi_src) + lambda_zs * (z_zs - gamma_zs * log pi_zs)
- Works with either PyTorch FP32 backbone (on GPU) or local INT8 ONNX (on CPU).

Usage (AutoDL GPU):
    python research/eval/eval_adapter.py \
      --adapter /root/autodl-tmp/runs/causal-gla-b32/causal_gla_adapter.npz \
      --backbone /root/autodl-tmp/hf_cache/clip-vit-base-patch32 \
      --manifest research/data/manifests/rely-diag-v1.csv \
      --data-root /root/autodl-tmp/datasets \
      --out research/results/rely-diag-v1-trained-causal-gla-1view
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))
sys.path.insert(0, str(ROOT / "research" / "methods"))

from product_vision import MODEL_DIR, PROMPTS, ProductClassifier, opaque_image, read_image, unit
from gla_calibrator import GLAConfig, cross_validate_gla, predict_open_set
from report import evaluate, render_markdown
from run_baseline import git_commit, sha256

CATEGORIES = list(PROMPTS)
KNOWN = [c for c in CATEGORIES if c != "other"]
KNOWN_IDX = [CATEGORIES.index(c) for c in KNOWN]
OTHER_IDX = CATEGORIES.index("other")
OFFSETS = np.cumsum([0] + [len(items) for items in PROMPTS.values()])


def apply_adapter_np(emb, w):
    h = np.maximum(0.0, emb @ w["w1"].T + w["b1"])
    delta = h @ w["w2"].T + w["b2"]
    scale = float(w.get("res_scale", 1.0))
    return unit(emb + scale * delta)


def extract_test_embeddings_torch(manifest_path, data_root, backbone_name):
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(backbone_name)
    model = AutoModel.from_pretrained(backbone_name).to(device).eval()

    prompts = ["a photo of " + item for items in PROMPTS.values() for item in items]
    with torch.no_grad():
        t_out = model.get_text_features(**proc(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device))
        t_emb = t_out if isinstance(t_out, torch.Tensor) else t_out.pooler_output
        text_embeds = torch.nn.functional.normalize(t_emb.float(), dim=-1).cpu().numpy()

    with Path(manifest_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    embs, lat_ms = [], []
    with torch.no_grad():
        for row in rows:
            p = ROOT / row["path"]
            if not p.exists():
                p = Path(data_root) / row["path"]
            with p.open("rb") as stream:
                rgb = opaque_image(read_image(SimpleNamespace(stream=stream)))
            t0 = time.perf_counter()
            v_out = model.get_image_features(**proc(images=rgb, return_tensors="pt").to(device))
            v_emb = v_out if isinstance(v_out, torch.Tensor) else v_out.pooler_output
            embs.append(torch.nn.functional.normalize(v_emb.float(), dim=-1).cpu().numpy()[0])
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return rows, np.asarray(embs, dtype=np.float32), text_embeds.astype(np.float32), lat_ms


def extract_test_embeddings_onnx(manifest_path, data_root, fp32_onnx_dir=None):
    if fp32_onnx_dir is not None:
        clf = ProductClassifier(fp32_onnx_dir, mode="causal_adapter", preprocess="crop")
        clf.load()
        with Path(manifest_path).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        embs, lat_ms = [], []
        for row in rows:
            p = ROOT / row["path"]
            if not p.exists():
                p = Path(data_root) / row["path"]
            with p.open("rb") as stream:
                img = read_image(SimpleNamespace(stream=stream))
            t0 = time.perf_counter()
            embs.append(clf._encode_image(img)[0])
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        return rows, np.asarray(embs, dtype=np.float32), clf.text.astype(np.float32), lat_ms

    from causal_tde import CausalTDEExtractor

    ext = CausalTDEExtractor(ProductClassifier(MODEL_DIR))
    ext.classifier.load()
    with Path(manifest_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    embs, lat_ms = [], []
    for row in rows:
        p = ROOT / row["path"]
        if not p.exists():
            p = Path(data_root) / row["path"]
        with p.open("rb") as stream:
            rgb = opaque_image(read_image(SimpleNamespace(stream=stream)))
        t0 = time.perf_counter()
        embs.append(ext.encode_embedding(rgb))
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    return rows, np.asarray(embs, dtype=np.float32), ext.classifier.text.astype(np.float32), lat_ms


def group_max_cos(embs, text_embeds):
    sims = embs @ text_embeds.T
    return np.maximum.reduceat(sims, OFFSETS[:-1], axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", "/root/autodl-tmp/datasets")))
    parser.add_argument("--backbone", default=None, help="HF path for PyTorch FP32 eval; omit to use local ONNX")
    parser.add_argument("--fp32-onnx-dir", type=Path, default=None, help="Directory with vision_model_fp32.onnx + text_embeds_fp32.npy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lambda-zs", type=float, default=None, help="Override GLA-Ens zero-shot blend weight")
    parser.add_argument("--max-ood-far", type=float, default=0.06)
    args = parser.parse_args()

    with np.load(args.adapter) as data:
        w = {k: data[k] for k in data.files}

    if args.backbone:
        rows, embs, text_embeds, lat_ms = extract_test_embeddings_torch(args.manifest, args.data_root, args.backbone)
        backend = f"PyTorch FP32 ({args.backbone})"
    elif args.fp32_onnx_dir:
        rows, embs, text_embeds, lat_ms = extract_test_embeddings_onnx(args.manifest, args.data_root, fp32_onnx_dir=args.fp32_onnx_dir)
        backend = f"Local FP32 Slim ONNX ({args.fp32_onnx_dir})"
    else:
        rows, embs, text_embeds, lat_ms = extract_test_embeddings_onnx(args.manifest, args.data_root)
        backend = "Local INT8 ONNX (vision_model_quantized.onnx)"

    t_adapt0 = time.perf_counter()
    adapted_embs = apply_adapter_np(embs, w)
    adapt_ms = (time.perf_counter() - t_adapt0) * 1000.0 / max(len(embs), 1)

    cos_zs = group_max_cos(embs, text_embeds)
    cos_ft = group_max_cos(adapted_embs, text_embeds)
    scale = float(w.get("logit_scale", 100.0))

    # GLA-Ens (CVPR 2024): (z_ft - gamma_src * log pi_src) + lambda_zs * (z_zs - gamma_zs * log pi_zs)
    gamma_src = float(w.get("gamma_src", 0.5))
    gamma_zs = float(w.get("gamma_zs", 0.5))
    lam_zs = float(args.lambda_zs if args.lambda_zs is not None else w.get("lambda_zs", 0.5))

    z_ft_k = scale * cos_ft[:, KNOWN_IDX]
    z_zs_k = 100.0 * cos_zs[:, KNOWN_IDX]
    if "prior_src" in w:
        z_ft_k = z_ft_k - gamma_src * np.log(np.clip(w["prior_src"], 1e-6, None))[None, :]
    if "prior_zs" in w:
        z_zs_k = z_zs_k - gamma_zs * np.log(np.clip(w["prior_zs"], 1e-6, None))[None, :]

    z_known = (z_ft_k + lam_zs * z_zs_k) / (1.0 + lam_zs)
    z_other = (scale * cos_ft[:, OTHER_IDX] + lam_zs * 100.0 * cos_zs[:, OTHER_IDX]) / (1.0 + lam_zs)

    labels = [r["label"] for r in rows]
    domains = [r["domain"] for r in rows]
    oof = cross_validate_gla(z_known, z_other, labels, domains, KNOWN, n_splits=5, seed=42, max_ood_far=args.max_ood_far)

    records = []
    for i, r in enumerate(rows):
        p = ROOT / r["path"]
        if not p.exists():
            p = args.data_root / r["path"]
        records.append({
            "id": r["id"], "path": r["path"], "sha256": sha256(p),
            "label": r["label"], "sub_label": r.get("sub_label", r["label"]), "domain": r["domain"],
            "decision": str(oof["decisions"][i]),
            "cos": {c: round(float(v), 6) for c, v in zip(CATEGORIES, cos_ft[i])},
            "probs": {c: round(float(v), 6) for c, v in zip(KNOWN, oof["probs"][i])},
            "knownness": round(float(oof["knownness"][i]), 6),
            "latency_ms": round(lat_ms[i] + adapt_ms, 2),
        })

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    run_meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "backend": backend,
        "adapter": str(args.adapter),
        "lambda_zs": lam_zs,
        "adapter_overhead_ms": round(adapt_ms, 4),
    }
    (args.out / "run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics, eval_rows = evaluate(records)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown(args.out.name, metrics, eval_rows)
    (args.out / "report.md").write_text(md, encoding="utf-8")

    op, tf, bd = metrics["operating_point"], metrics["threshold_free"], metrics["bias_diagnosis"]
    near_fpr = metrics["by_domain"].get("near-ood", {}).get("fpr_at_95tpr_vs_all_known", float("nan"))
    print(
        f"[{args.out.name}] Macro-F1={op['known_macro_f1']:.4f} | "
        f"Clean->Ctx={metrics['by_domain']['clean']['known_macro_f1']:.4f}->"
        f"{metrics['by_domain']['context']['known_macro_f1']:.4f} (drop={bd.get('macro_f1_drop_clean_to_context', 0):.4f}) | "
        f"OOD_FAR={op['unknown_false_accept_rate']:.4f} | NearFPR95={near_fpr:.4f} | "
        f"ECE={tf['ece_known_msp_15bins']:.4f} | adapt_overhead={adapt_ms:.3f}ms"
    )


if __name__ == "__main__":
    main()
