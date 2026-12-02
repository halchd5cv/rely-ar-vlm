"""Fit and embed fixed service calibration parameters into an exported Causal-GLA Adapter (.npz).

Fits (temperature, w_msp, energy_temp, tau_ood, min_margin) strictly on cross-source training
features (`train_features.pt`) using a binomial upper-bound selection heuristic and the union of zero-shot and ensemble
false accepts. Exported parameters define a fixed service operating point; formal FAR assessment
requires fresh independent OOD samples (research/eval/certify_far.py).

Works both with PyTorch installed (`torch.load`) and on pure-CPU environments without PyTorch
via a restricted Torch-ZIP tensor deserializer (no arbitrary pickle execution).

Usage:
    .venv\\Scripts\\python.exe research\\train\\calibrate_adapter_npz.py \\
        --adapter D:\\download\\causal_gla_adapter.npz \\
        --train-features D:\\download\\train_features.pt \\
        --out research\\results\\trained-causal-gla\\causal_gla_adapter.npz
"""
import argparse
import collections
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import pickle
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "methods"))
sys.path.insert(0, str(ROOT / "research" / "eval"))

from gla_calibrator import fit_source_gla_calibrator
from inference_contract import resolve_lambda_zs
from product_vision import PROMPTS, unit
from run_baseline import git_commit, sha256

CATEGORIES = list(PROMPTS)
KNOWN = [c for c in CATEGORIES if c != "other"]
KNOWN_IDX = [CATEGORIES.index(c) for c in KNOWN]
OTHER_IDX = CATEGORIES.index("other")


def load_feature_cache_numpy(pt_path):
    """Load `train_features.pt` into NumPy arrays without requiring PyTorch."""
    pt_path = Path(pt_path)
    try:
        import torch
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)
        return {k: (v.detach().cpu().numpy() if hasattr(v, "detach") else v) for k, v in raw.items()}
    except ImportError:
        pass

    dtype_map = {
        "FloatStorage": np.float32,
        "DoubleStorage": np.float64,
        "LongStorage": np.int64,
        "IntStorage": np.int32,
        "BoolStorage": np.bool_,
    }

    class _StorageRef:
        def __init__(self, name):
            self.name = name

    with zipfile.ZipFile(pt_path, "r") as zf:
        pkl_members = [n for n in zf.namelist() if n.endswith("data.pkl")]
        if not pkl_members:
            raise ValueError(f"{pt_path} is not a valid PyTorch ZIP archive (missing data.pkl)")
        prefix = pkl_members[0][: -len("data.pkl")]
        storages = {}

        class _RestrictedUnpickler(pickle.Unpickler):
            def persistent_load(self, pid):
                _, cls, key, _, _ = pid[0], pid[1], pid[2], pid[3], pid[4]
                if key not in storages:
                    buf = zf.read(f"{prefix}data/{key}")
                    storages[key] = np.frombuffer(buf, dtype=dtype_map[cls.name]).copy()
                return storages[key]

            def find_class(self, mod, name):
                if mod == "torch" and name in dtype_map:
                    return _StorageRef(name)
                if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                    return lambda st, off, sz, stride, rg, hk: st[off : off + int(np.prod(sz))].reshape(sz)
                if mod == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                raise RuntimeError(f"Blocked unpickling of {mod}.{name}")

        return _RestrictedUnpickler(io.BytesIO(zf.read(pkl_members[0]))).load()


def calibrate_adapter_dict(w, payload, lambda_zs=None, max_ood_far=0.06, rcps_delta=0.05):
    """Fit fixed service calibration parameters from training features and return updated dict + report."""
    e_full = np.asarray(payload["e_full"], dtype=np.float32)
    text_embeds = np.asarray(payload["text_embeds"], dtype=np.float32)
    offsets = np.asarray(payload["prompt_offsets"], dtype=np.int64)
    targets = np.asarray(payload["targets"], dtype=np.int64)
    is_known = np.asarray(payload["is_known"], dtype=bool)
    domains = payload.get("domains")

    cos_zs = np.maximum.reduceat(e_full @ text_embeds.T, offsets[:-1], axis=1)
    h = np.maximum(0.0, e_full @ w["w1"].T + w["b1"])
    e_ft = unit(e_full + float(w.get("res_scale", 1.0)) * (h @ w["w2"].T + w["b2"]))
    cos_ft = np.maximum.reduceat(e_ft @ text_embeds.T, offsets[:-1], axis=1)

    scale = float(w.get("logit_scale", 100.0))
    gamma_src_infer = float(w.get("gamma_src_infer", w.get("gamma_src", 0.8)))
    gamma_zs = float(w.get("gamma_zs", 0.5))
    lam = resolve_lambda_zs(w, lambda_zs)

    z_ft_k = scale * cos_ft[:, KNOWN_IDX]
    z_zs_k = 100.0 * cos_zs[:, KNOWN_IDX]
    if "prior_src" in w and gamma_src_infer != 0.0:
        z_ft_k = z_ft_k - gamma_src_infer * np.log(np.clip(w["prior_src"], 1e-6, None))[None, :]
    if "prior_zs" in w and gamma_zs != 0.0:
        z_zs_k = z_zs_k - gamma_zs * np.log(np.clip(w["prior_zs"], 1e-6, None))[None, :]

    z_known_ens = (z_ft_k + lam * z_zs_k) / (1.0 + lam)
    z_other_ens = (scale * cos_ft[:, OTHER_IDX] + lam * 100.0 * cos_zs[:, OTHER_IDX]) / (1.0 + lam)
    z_other_zs = 100.0 * cos_zs[:, OTHER_IDX]
    labels = np.array([KNOWN[t] if k else "other" for t, k in zip(targets, is_known)])

    cfg, diag = fit_source_gla_calibrator(
        z_known_ens,
        z_other_ens,
        labels,
        KNOWN,
        domains=domains,
        z_known_zs=z_zs_k,
        z_other_zs=z_other_zs,
        max_ood_far=max_ood_far,
        rcps_delta=rcps_delta,
    )

    updated = dict(w)
    updated["lambda_zs"] = np.array(lam, dtype=np.float32)
    for key in ("temperature", "w_msp", "energy_temp", "tau_ood", "min_margin"):
        updated[key] = np.array(float(getattr(cfg, key)), dtype=np.float32)
    return updated, cfg, diag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True, help="Input trained adapter .npz")
    parser.add_argument("--train-features", type=Path, required=True, help="Cross-source train_features.pt")
    parser.add_argument("--out", type=Path, required=True, help="Output calibrated adapter .npz")
    parser.add_argument("--lambda-zs", type=float, help="Override the ensemble weight stored in the input adapter")
    parser.add_argument("--max-ood-far", type=float, default=0.06)
    parser.add_argument("--rcps-delta", type=float, default=0.05)
    parser.add_argument("--meta-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    in_sha = sha256(args.adapter)
    feat_sha = sha256(args.train_features)
    with np.load(args.adapter) as data:
        w = {k: data[k].copy() for k in data.files}
    payload = load_feature_cache_numpy(args.train_features)

    updated, cfg, diag = calibrate_adapter_dict(
        w, payload, lambda_zs=args.lambda_zs, max_ood_far=args.max_ood_far, rcps_delta=args.rcps_delta
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **updated)
    out_sha = sha256(args.out)

    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "input_adapter": str(args.adapter),
        "input_adapter_sha256": in_sha,
        "train_features": str(args.train_features),
        "train_features_sha256": feat_sha,
        "n_train_samples": int(len(payload["targets"])),
        "n_train_known": int(np.sum(payload["is_known"])),
        "n_train_unknown": int(np.sum(~np.asarray(payload["is_known"], dtype=bool))),
        "output_adapter": str(args.out),
        "output_adapter_sha256": out_sha,
        "lambda_zs": float(updated["lambda_zs"]),
        "calibration": {
            "temperature": round(float(cfg.temperature), 6),
            "w_msp": round(float(cfg.w_msp), 6),
            "energy_temp": round(float(cfg.energy_temp), 6),
            "tau_ood": round(float(cfg.tau_ood), 6),
            "min_margin": round(float(cfg.min_margin), 6),
        },
        "diagnostics": diag,
    }
    meta_path = args.meta_out or (args.out.parent / "calibration_fit.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
