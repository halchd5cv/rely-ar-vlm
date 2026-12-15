"""C9 Step 3 (Cloud GPU): External Multimodal Retriever (SigLIP/CLIP) on C3.

Tests whether a dedicated vision-language alignment retriever (outside frozen
Qwen2.5-VL internal features) can distinguish fixing vs. harming 500-slot
replacements on C3's precomputed 16,896 logits without re-running Qwen2.5-VL QA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from research.visual_memory import a1_oracle_headroom as a1
from research.visual_memory import c1_query_retrieval as c1
from research.visual_memory import c3_conditional_recovery as c3
from research.visual_memory.eval_position_controls import LETTERS, base, load_dev32


def aggregate_frame_sims_to_segments(
    frame_sims: np.ndarray,
    num_segments: int = 16,
) -> dict[str, np.ndarray]:
    """Aggregate ``(Q, F)`` frame-level cosine similarities into ``(Q, num_segments)``."""
    arr = np.asarray(frame_sims, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[1] % num_segments != 0:
        raise ValueError(f"Expected (Q, F) with F divisible by {num_segments}, got {arr.shape}")
    q, f = arr.shape
    reshaped = arr.reshape(q, num_segments, f // num_segments)
    return {
        "mean_pool": reshaped.mean(axis=2),
        "max_pool": reshaped.max(axis=2),
    }


def _topk_tie_weights(scores: np.ndarray, k: int = 4) -> np.ndarray:
    """Compute uniform tie-split weights summing to ``k`` for 1D ``scores``."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or k <= 0 or k > len(arr):
        raise ValueError(f"Invalid scores shape {arr.shape} or k={k}")
    cutoff = np.sort(arr)[-k]
    above = arr > cutoff
    equal = arr == cutoff
    w = np.zeros_like(arr, dtype=np.float64)
    w[above] = 1.0
    rem = float(k - int(above.sum()))
    if rem > 0.0 and np.any(equal):
        w[equal] = rem / float(equal.sum())
    return w


def tie_split_top4_recall(pred_scores: np.ndarray, gt_scores: np.ndarray, k: int = 4) -> float:
    """Expected Top-k overlap under independent uniform tie-breaking on both sides."""
    wp = _topk_tie_weights(pred_scores, k=k)
    wg = _topk_tie_weights(gt_scores, k=k)
    return float(np.sum(wp * wg) / float(k))


def evaluate_scores_against_c3(
    scores_by_vid: dict[str, np.ndarray],
    c3_dir: Path,
    *,
    seed: int = 55,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Evaluate ``{video_id: (3, 16)}`` segment scores on C3 held-out shifts [1, 2, 3]."""
    per_vid: dict[str, list[float]] = {
        "retriever": [],
        "uniform": [],
        "cand": [],
        "swap_mean": [],
        "random_mean": [],
        "segment_mean": [],
    }
    recalls: list[float] = []
    fix_total = 0.0
    harm_total = 0.0

    for v_idx in range(1, 33):
        with np.load(c3_dir / f"video_{v_idx:02d}.npz") as z:
            vid = str(z["video_id"])
            if vid not in scores_by_vid:
                raise ValueError(f"Missing scores for video {vid}")
            sc = np.asarray(scores_by_vid[vid], dtype=np.float64)
            if sc.shape != (3, 16) or not np.isfinite(sc).all():
                raise ValueError(f"Invalid score shape/values for {vid}: {sc.shape}")

            logits = z["logits"]
            answers = [str(a) for a in z["answers"]]
            labels = np.array([LETTERS.index(a) for a in answers])
            gt = (labels[:, None] + np.arange(4)) % 4
            correct = logits.argmax(-1) == gt[:, :, None]
            held = correct[:, 1:, :]  # (3, 3, 22)
            pool = held[:, :, :16].mean(axis=1)  # (3, 16)

            z0 = logits[:, 0].astype(float)
            mask = labels[:, None, None] == np.arange(4)
            margin = np.where(mask, z0, -np.inf).max(-1) - np.where(mask, -np.inf, z0).max(-1)
            utility = margin[:, :16] - margin[:, [c3.ARMS.index("uniform")]]

            top = sc == sc.max(axis=1, keepdims=True)
            w_ret = top.astype(np.float64) / top.sum(axis=1, keepdims=True)
            ret_held = (held[:, :, :16] * w_ret[:, None, :]).sum(axis=2)  # (3, 3)
            u_held = held[:, :, c3.ARMS.index("uniform")]  # (3, 3)

            fix_total += float(np.sum(np.where(u_held == 0, ret_held, 0.0)))
            harm_total += float(np.sum(np.where(u_held == 1, 1.0 - ret_held, 0.0)))

            swap1 = c3.chosen(np.roll(sc, -1, axis=0), pool)
            swap2 = c3.chosen(np.roll(sc, -2, axis=0), pool)

            per_vid["retriever"].append(float(ret_held.mean()))
            per_vid["uniform"].append(float(u_held.mean()))
            per_vid["cand"].append(float(held[:, :, c3.ARMS.index("cand")].mean()))
            per_vid["swap_mean"].append(float(((swap1 + swap2) / 2.0).mean()))
            per_vid["random_mean"].append(float(held[:, :, 16:19].mean()))
            per_vid["segment_mean"].append(float(pool.mean()))

            for qi in range(3):
                recalls.append(tie_split_top4_recall(sc[qi], utility[qi], k=4))

    draws = np.random.default_rng(seed).integers(32, size=(n_boot, 32))
    means = {k: np.array(v, dtype=np.float64) for k, v in per_vid.items()}
    contrasts: dict[str, Any] = {}
    for ctrl in ("uniform", "cand", "swap_mean", "random_mean", "segment_mean"):
        diff = (means["retriever"] - means[ctrl]) * 100.0
        contrasts[f"retriever_minus_{ctrl}"] = {
            "delta_pp": float(diff.mean()),
            "ci95_pp": np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            "positive": int((diff > 1e-10).sum()),
            "negative": int((diff < -1e-10).sum()),
        }

    return {
        "videos": 32,
        "evaluation_shifts": [1, 2, 3],
        "accuracy": {k: float(v.mean()) for k, v in means.items()},
        "contrasts": contrasts,
        "fix_vs_uniform": float(fix_total),
        "harm_vs_uniform": float(harm_total),
        "net_flips_vs_uniform": float(fix_total - harm_total),
        "top4_recall_tie_split_vs_c3_utility": float(np.mean(recalls)),
    }


def _to_feature_tensor(out: Any) -> Any:
    import torch

    if isinstance(out, torch.Tensor):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    if isinstance(out, (tuple, list)) and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unsupported feature output type: {type(out)}")


def extract_scores(
    manifest: Path,
    model_name: str,
    out_dir: Path,
    *,
    num_segments: int = 16,
    frames_per_seg: int = 8,
    batch_size: int = 32,
) -> dict[str, dict[str, np.ndarray]]:
    """Encode dev32 sampled frames + questions with SigLIP/CLIP and save segment scores."""
    import torch
    import torch.nn.functional as F
    import transformers
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != a1.DEV32_MANIFEST_SHA256:
        raise ValueError("Wrong manifest")
    groups = load_dev32(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, dtype=dtype).to(device).eval()

    total_sampled = num_segments * frames_per_seg
    sample_idx = np.linspace(0, 511, num=total_sampled, dtype=np.int64)

    modes = ("mean_raw", "max_raw", "mean_causal", "max_causal")
    scores_by_mode: dict[str, dict[str, np.ndarray]] = {m: {} for m in modes}

    t0 = time.perf_counter()
    with torch.inference_mode():
        for v_i, vid in enumerate(sorted(groups), 1):
            items = groups[vid]
            frame_paths = [items[0]["frame_paths"][idx] for idx in sample_idx]

            img_feats_list = []
            for start in range(0, len(frame_paths), batch_size):
                imgs = [Image.open(p).convert("RGB") for p in frame_paths[start : start + batch_size]]
                inp = processor(images=imgs, return_tensors="pt").to(device)
                feats = _to_feature_tensor(model.get_image_features(**inp)).float()
                img_feats_list.append(F.normalize(feats, dim=-1))
            img_feats = torch.cat(img_feats_list, dim=0)  # (F, D)

            texts = [it["question"] for it in items] + [c1.NEUTRAL_QUERY]
            limit = model.config.text_config.max_position_embeddings
            txt_inp = processor(text=texts, padding="max_length", max_length=limit,
                                truncation=True, return_tensors="pt").to(device)
            if txt_inp["input_ids"].shape != (4, limit):
                raise ValueError("Expected fixed-length question and neutral prompts")
            txt_feats = F.normalize(_to_feature_tensor(model.get_text_features(**txt_inp)).float(), dim=-1)  # (4, D)

            sims = (txt_feats @ img_feats.T).cpu().numpy()  # (4, F)
            agg = aggregate_frame_sims_to_segments(sims, num_segments=num_segments)

            scores_by_mode["mean_raw"][vid] = agg["mean_pool"][:3]
            scores_by_mode["max_raw"][vid] = agg["max_pool"][:3]
            scores_by_mode["mean_causal"][vid] = agg["mean_pool"][:3] - agg["mean_pool"][3:4]
            scores_by_mode["max_causal"][vid] = agg["max_pool"][:3] - agg["max_pool"][3:4]

            if v_i % 8 == 0 or v_i == len(groups):
                print(f"[{v_i}/{len(groups)}] {vid} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    payload: dict[str, Any] = {}
    for mode, vdict in scores_by_mode.items():
        for vid, arr in vdict.items():
            payload[f"{mode}__{vid}"] = arr
    np.savez_compressed(out_dir / "scores.npz", **payload)
    meta = dict(
        stage="c9_external_retriever",
        commit=base._git_head_short(base.REPO_ROOT),
        model_name=model_name,
        manifest_sha256=digest,
        question_ids={v: [q["question_id"] for q in items] for v, items in groups.items()},
        gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        torch=str(torch.__version__), transformers=transformers.__version__,
        padding="max_length", max_length=limit, revision=getattr(model.config, "_commit_hash", None),
        num_segments=num_segments,
        frames_per_seg=frames_per_seg,
        modes=list(modes),
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return scores_by_mode


def main() -> None:
    parser = argparse.ArgumentParser(description="External SigLIP/CLIP retriever evaluated against C3 logits.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", default="google/siglip-so400m-patch14-384")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frames-per-seg", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--c3-orig-dir", type=Path, default=None)
    parser.add_argument("--c3-t33-dir", type=Path, default=None)
    args = parser.parse_args()

    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != a1.DEV32_MANIFEST_SHA256:
        raise ValueError("Requires locked dev32 512f manifest")

    scores_by_mode = extract_scores(
        args.manifest,
        args.model_name,
        args.out_dir,
        frames_per_seg=args.frames_per_seg,
        batch_size=args.batch_size,
    )

    c3_eval: dict[str, Any] = {}
    for setting, c3_dir in (("orig", args.c3_orig_dir), ("T33", args.c3_t33_dir)):
        if c3_dir is not None and c3_dir.exists():
            c3_eval[setting] = {
                mode: evaluate_scores_against_c3(vdict, c3_dir)
                for mode, vdict in scores_by_mode.items()
            }
    if c3_eval:
        (args.out_dir / "c3_eval.json").write_text(json.dumps(c3_eval, indent=2), encoding="utf8")
        print(json.dumps(c3_eval, indent=2))


if __name__ == "__main__":
    main()
