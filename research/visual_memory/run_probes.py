"""Probe 1 (StreamingZeroProbe @ 128f) and Probe 2 (Calibrated Frame Re-sampling).

Implements the two decisive Go/No-Go probes on existing videos (zero new holdout
videos consumed) to choose between Paper Story A+ (streaming online memory) and
Paper Story C+ (confidence-calibrated adaptive re-sampling):

  - Probe 1 (``--probe 1``): Compares strict-causal bounded-buffer
    ``StreamingZeroProbe`` (O(budget) state, zero future lookahead, zero text)
    against ``UniformTemporalPruner`` and layer-2 ``FastV`` under aggressive
    compression budgets (e.g., 12.5% and 25% on 128-frame long videos).
  - Probe 2 (``--probe 2``): Evaluates single-pass accuracy and wall-clock time
    across a frame-count ladder (e.g., 16, 32, 48, 64, 128 frames), then tests
    whether entropy-gated re-sampling (16f/32f -> 128f) beats matched-cost
    single-pass Uniform (48f/64f) and matched-K random re-sampling.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import (  # noqa: E402
    _compute_rope_position_ids,
    _extract_shallow_layer_probe,
    _infer_visual_timestamps_checked,
    _measure_kv_cache_bytes,
    _run_layers_from_probe,
    _sanitize_json_value,
    _unwrap_visual_features,
    build_keep_mask_from_visual_indices,
    build_mcqa_prompt,
)
from research.visual_memory.compressor import MemoryTokenBatch, UniformTemporalPruner  # noqa: E402
from research.visual_memory.metrics import exact_mcnemar_pvalue, grouped_paired_bootstrap  # noqa: E402
from research.visual_memory.prepare_videomme import _resize_long_edge, validate_manifest_items  # noqa: E402
from research.visual_memory.run_path0_diagnostics import _load_qwen_model, _score_option_logits  # noqa: E402


def _evict_streaming_buffer_np(
    buf_indices: np.ndarray,
    buf_units: np.ndarray,
    buf_scores: np.ndarray,
    buf_frames: np.ndarray,
    budget: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evicts excess buffer items while protecting each frame's top-1 anchor."""
    # Sort descending by score, then descending by frame recency, then ascending by index.
    rank = np.lexsort((buf_indices, -buf_frames, -buf_scores))
    seen_frames: set[int] = set()
    anchors: list[int] = []
    rest: list[int] = []
    for pos in rank:
        fid = int(buf_frames[pos])
        if fid not in seen_frames:
            seen_frames.add(fid)
            anchors.append(int(pos))
        else:
            rest.append(int(pos))
    keep_pos = np.array((anchors + rest)[:budget], dtype=np.int64)
    keep_pos = keep_pos[np.argsort(buf_indices[keep_pos])]
    return buf_indices[keep_pos], buf_units[keep_pos], buf_scores[keep_pos], buf_frames[keep_pos]


def _select_streaming_zero_probe_torch(
    vis_tensor: Any,
    timestamps: Any,
    budget: int,
    decay: float = 0.98,
) -> np.ndarray:
    """GPU-native strict-causal streaming selector matching `select_streaming_zero_probe`."""
    import torch

    n = int(vis_tensor.shape[0])
    if n == 0 or budget <= 0:
        return np.empty(0, dtype=np.int64)
    if budget >= n:
        return np.arange(n, dtype=np.int64)

    device = vis_tensor.device
    vis_f = vis_tensor.float()
    unit = vis_f / torch.clamp(torch.linalg.norm(vis_f, dim=1, keepdim=True), min=1e-8)
    ts_np = np.asarray(timestamps, dtype=np.float32)
    unique_ts = np.unique(ts_np)
    ts_t = torch.as_tensor(ts_np, device=device, dtype=torch.float32)

    running_sum = torch.zeros(vis_f.shape[1], device=device, dtype=torch.float64)
    prev_unit: Any = None

    buf_indices = torch.empty(0, device=device, dtype=torch.long)
    buf_units = torch.empty((0, vis_f.shape[1]), device=device, dtype=torch.float32)
    buf_scores = torch.empty(0, device=device, dtype=torch.float32)
    buf_frames = torch.empty(0, device=device, dtype=torch.long)

    for frame_id, t_val in enumerate(unique_ts):
        cur_idx = torch.nonzero(ts_t == float(t_val), as_tuple=False).squeeze(1)
        cur_unit = unit[cur_idx]
        m = int(cur_idx.numel())

        # 1. Causal running mean distinctiveness
        running_sum = running_sum + torch.sum(cur_unit.double(), dim=0)
        mu_norm = torch.clamp(torch.linalg.norm(running_sum), min=1e-8)
        mu_hat = (running_sum / mu_norm).float()
        distinct = torch.clamp(0.5 * (1.0 - torch.matmul(cur_unit, mu_hat)), 0.0, 1.0)

        # 2. Causal inter-frame motion (0.0 on frame 0 so frame 0 gets no fake motion boost)
        if prev_unit is None:
            motion = torch.zeros(m, device=device, dtype=torch.float32)
        elif m == int(prev_unit.shape[0]):
            cos_sim = torch.clamp(torch.sum(cur_unit * prev_unit, dim=1), -1.0, 1.0)
            motion = torch.clamp(0.5 * (1.0 - cos_sim), 0.0, 1.0)
        else:
            prev_mean = torch.mean(prev_unit, dim=0)
            prev_mean = prev_mean / torch.clamp(torch.linalg.norm(prev_mean), min=1e-8)
            cos_sim = torch.clamp(torch.matmul(cur_unit, prev_mean), -1.0, 1.0)
            motion = torch.clamp(0.5 * (1.0 - cos_sim), 0.0, 1.0)

        # 3. Causal bounded-buffer + causal intra-frame novelty
        within_sim = torch.matmul(cur_unit, cur_unit.transpose(0, 1))
        causal_mask = torch.tril(torch.ones((m, m), device=device, dtype=torch.bool), diagonal=-1)
        within_masked = torch.where(causal_mask, within_sim, torch.full_like(within_sim, -1.0))
        has_within = torch.any(causal_mask, dim=1)
        max_sim = torch.zeros(m, device=device, dtype=torch.float32)
        if torch.any(has_within):
            max_sim[has_within] = torch.clamp(torch.max(within_masked[has_within], dim=1).values, min=0.0)
        if buf_units.shape[0] > 0:
            buf_sim = torch.clamp(torch.max(torch.matmul(cur_unit, buf_units.transpose(0, 1)), dim=1).values, min=0.0)
            max_sim = torch.maximum(max_sim, buf_sim)
            novelty = 1.0 - torch.clamp(max_sim, 0.0, 1.0)
        else:
            novelty = torch.where(
                ~has_within,
                torch.full((m,), 0.5, device=device, dtype=torch.float32),
                1.0 - torch.clamp(max_sim, 0.0, 1.0),
            )

        scores = 0.45 * novelty + 0.30 * motion + 0.25 * distinct
        if buf_scores.numel() > 0:
            buf_scores = buf_scores * float(decay)

        cur_frames = torch.full((m,), frame_id, device=device, dtype=torch.long)
        buf_indices = torch.cat([buf_indices, cur_idx], dim=0)
        buf_units = torch.cat([buf_units, cur_unit], dim=0)
        buf_scores = torch.cat([buf_scores, scores], dim=0)
        buf_frames = torch.cat([buf_frames, cur_frames], dim=0)

        if int(buf_indices.numel()) > budget:
            # Transfer tiny O(budget) metadata to sort deterministically with per-frame top-1 floor
            b_idx_np = buf_indices.cpu().numpy()
            b_scr_np = buf_scores.cpu().numpy()
            b_frm_np = buf_frames.cpu().numpy()
            rank = np.lexsort((b_idx_np, -b_frm_np, -b_scr_np))
            seen_frames: set[int] = set()
            anchors: list[int] = []
            rest: list[int] = []
            for pos in rank:
                fid = int(b_frm_np[pos])
                if fid not in seen_frames:
                    seen_frames.add(fid)
                    anchors.append(int(pos))
                else:
                    rest.append(int(pos))
            keep_pos = np.array((anchors + rest)[:budget], dtype=np.int64)
            keep_pos = keep_pos[np.argsort(b_idx_np[keep_pos])]
            keep_t = torch.as_tensor(keep_pos, device=device, dtype=torch.long)
            buf_indices = buf_indices[keep_t]
            buf_units = buf_units[keep_t]
            buf_scores = buf_scores[keep_t]
            buf_frames = buf_frames[keep_t]

        prev_unit = cur_unit

    return np.sort(buf_indices.detach().cpu().numpy().astype(np.int64))


def select_streaming_zero_probe(
    vis_tokens: Any,
    timestamps: Sequence[float] | np.ndarray,
    budget: int,
    decay: float = 0.98,
) -> np.ndarray:
    """Strict-causal streaming visual token selector with an O(budget) buffer.

    Accepts either a GPU/CPU ``torch.Tensor`` or a ``np.ndarray``. Fixes early-frame
    domination via neutral frame-0 priors (``motion=0.0``, first-token ``novelty=0.5``),
    causal intra-frame duplicate suppression, per-frame exponential score decay,
    and a strict-causal per-frame top-1 anchor floor in the bounded buffer.
    """
    if hasattr(vis_tokens, "detach") and hasattr(vis_tokens, "device"):
        return _select_streaming_zero_probe_torch(vis_tokens, timestamps, budget=budget, decay=decay)

    tokens = np.asarray(vis_tokens, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=np.float32)
    n = int(tokens.shape[0])
    if n == 0 or budget <= 0:
        return np.empty(0, dtype=np.int64)
    if budget >= n:
        return np.arange(n, dtype=np.int64)

    norms = np.linalg.norm(tokens, axis=1, keepdims=True)
    unit = tokens / np.maximum(norms, 1e-8)

    unique_ts = np.unique(ts)
    running_sum = np.zeros(tokens.shape[1], dtype=np.float64)
    prev_unit: np.ndarray | None = None

    buf_indices = np.empty(0, dtype=np.int64)
    buf_units = np.empty((0, tokens.shape[1]), dtype=np.float32)
    buf_scores = np.empty(0, dtype=np.float32)
    buf_frames = np.empty(0, dtype=np.int64)

    for frame_id, t_val in enumerate(unique_ts):
        cur_idx = np.flatnonzero(ts == t_val).astype(np.int64)
        cur_unit = unit[cur_idx]
        m = cur_idx.size

        # 1. Causal running mean distinctiveness
        running_sum += np.sum(cur_unit, axis=0, dtype=np.float64)
        mu_norm = max(float(np.linalg.norm(running_sum)), 1e-8)
        mu_hat = (running_sum / mu_norm).astype(np.float32)
        distinct = np.clip(0.5 * (1.0 - (cur_unit @ mu_hat)), 0.0, 1.0).astype(np.float32)

        # 2. Causal inter-frame motion (0.0 on frame 0)
        if prev_unit is None:
            motion = np.zeros(m, dtype=np.float32)
        elif cur_unit.shape[0] == prev_unit.shape[0]:
            cos_sim = np.sum(cur_unit * prev_unit, axis=1)
            motion = np.clip(0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0)), 0.0, 1.0).astype(np.float32)
        else:
            prev_mean = np.mean(prev_unit, axis=0)
            prev_mean /= max(float(np.linalg.norm(prev_mean)), 1e-8)
            cos_sim = cur_unit @ prev_mean
            motion = np.clip(0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0)), 0.0, 1.0).astype(np.float32)

        # 3. Causal bounded-buffer + causal intra-frame novelty
        within_sim = cur_unit @ cur_unit.T
        causal_mask = np.tril(np.ones((m, m), dtype=bool), k=-1)
        within_masked = np.where(causal_mask, within_sim, -1.0)
        has_within = np.any(causal_mask, axis=1)
        max_sim = np.zeros(m, dtype=np.float32)
        if np.any(has_within):
            max_sim[has_within] = np.clip(np.max(within_masked[has_within], axis=1), 0.0, 1.0)
        if buf_units.shape[0] > 0:
            buf_sim = np.clip(np.max(cur_unit @ buf_units.T, axis=1), 0.0, 1.0)
            max_sim = np.maximum(max_sim, buf_sim)
            novelty = (1.0 - np.clip(max_sim, 0.0, 1.0)).astype(np.float32)
        else:
            novelty = np.where(
                ~has_within,
                0.5,
                1.0 - np.clip(max_sim, 0.0, 1.0),
            ).astype(np.float32)

        scores = (0.45 * novelty + 0.30 * motion + 0.25 * distinct).astype(np.float32)
        if buf_scores.size > 0:
            buf_scores = (buf_scores * float(decay)).astype(np.float32)

        cur_frames = np.full(m, frame_id, dtype=np.int64)
        buf_indices = np.concatenate([buf_indices, cur_idx], axis=0)
        buf_units = np.concatenate([buf_units, cur_unit], axis=0)
        buf_scores = np.concatenate([buf_scores, scores], axis=0)
        buf_frames = np.concatenate([buf_frames, cur_frames], axis=0)

        if buf_indices.size > budget:
            buf_indices, buf_units, buf_scores, buf_frames = _evict_streaming_buffer_np(
                buf_indices, buf_units, buf_scores, buf_frames, budget=budget
            )

        prev_unit = cur_unit

    return np.sort(buf_indices.astype(np.int64))


def _paired_probe_rows(groups):
    """Index complete prediction groups, failing before a comparison loses questions."""
    indexed = {}
    reference = None
    for group, rows in groups.items():
        by_key = {}
        for row in rows:
            key = (row["video_id"], row["question_id"])
            if not all(isinstance(v, str) and v.strip() for v in key) or key in by_key:
                raise ValueError(f"{group}: invalid or duplicate question key {key}")
            answer, pred = row.get("answer"), row.get("pred")
            if answer not in ("A", "B", "C", "D") or pred not in ("A", "B", "C", "D", "INVALID"):
                raise ValueError(f"{group}: invalid answer or prediction at {key}")
            if row.get("correct") != int(answer == pred):
                raise ValueError(f"{group}: incorrect stored score at {key}")
            by_key[key] = row
        if not by_key:
            raise ValueError(f"Missing predictions for {group}")
        if reference is None:
            reference = by_key
        elif by_key.keys() != reference.keys():
            raise ValueError(f"{group}: mismatched question keys {sorted(by_key.keys() ^ reference.keys())[:5]}")
        else:
            for key, row in by_key.items():
                if row["answer"] != reference[key]["answer"]:
                    raise ValueError(f"{group}: conflicting answer at {key}")
        indexed[group] = by_key
    if not indexed:
        raise ValueError("No prediction groups")
    return indexed


def summarize_probe1_results(
    records: Sequence[dict[str, Any]],
    *,
    budgets: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregates Probe 1 predictions by budget and computes paired stats vs baselines."""
    methods = ("UniformTemporalPruner", "StreamingZeroProbe", "FastV")
    groups = {(float(b), method): [] for b in budgets for method in methods}
    for row in records:
        group = (float(row["budget_ratio"]), row["method"])
        if group not in groups:
            raise ValueError(f"Unexpected budget/method {group}")
        groups[group].append(row)
    by_budget_method = _paired_probe_rows(groups)
    per_budget_rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    for b in budgets:
        for m in methods:
            mp = by_budget_method[(float(b), m)]
            vals = list(mp.values())
            per_budget_rows.append(
                {
                    "budget_ratio": float(b),
                    "method": m,
                    "num_questions": len(vals),
                    "correct": int(sum(int(r["correct"]) for r in vals)),
                    "accuracy": float(np.mean([r["correct"] for r in vals])),
                    "mean_wall_ms": float(np.mean([r["wall_ms"] for r in vals])),
                    "mean_kept_tokens": float(np.mean([r["kept_visual_tokens"] for r in vals])),
                    "mean_kv_mib": float(np.mean([r["kv_mib"] for r in vals])),
                    "fastv_fallback_count": sum(r["fastv_attn_fallback"] for r in vals)
                    if m == "FastV" and all("fastv_attn_fallback" in r for r in vals) else None,
                }
            )

        ours_map = by_budget_method[(float(b), "StreamingZeroProbe")]
        sorted_keys = sorted(ours_map.keys())
        group_ids = [k[0] for k in sorted_keys]
        ours_scores = [float(ours_map[k]["correct"]) for k in sorted_keys]

        for base_m in ("UniformTemporalPruner", "FastV"):
            base_map = by_budget_method[(float(b), base_m)]
            base_scores = [float(base_map[k]["correct"]) for k in sorted_keys]
            bs = grouped_paired_bootstrap(group_ids, ours_scores, base_scores, n_boot=n_boot, seed=seed)
            mc = exact_mcnemar_pvalue([x > 0.5 for x in ours_scores], [x > 0.5 for x in base_scores])
            comparisons.append(
                {
                    "budget_ratio": float(b),
                    "comparison": f"StreamingZeroProbe_vs_{base_m}",
                    "ours_correct": int(sum(x > 0.5 for x in ours_scores)),
                    "baseline_correct": int(sum(x > 0.5 for x in base_scores)),
                    "bootstrap": bs,
                    "mcnemar": mc,
                }
            )

    md = [
        "# Probe 1: High-Frame Strict-Causal StreamingZeroProbe vs Uniform & FastV",
        "",
        "| Budget | Method | Correct / Total | Acc | Mean Post-ViT (ms) | Kept Vis. Tokens | KV (MiB) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in per_budget_rows:
        md.append(
            f"| {r['budget_ratio']:.1%} | `{r['method']}` | {r['correct']} / {r['num_questions']} | "
            f"{r['accuracy']:.3f} | {r['mean_wall_ms']:.2f} | {r['mean_kept_tokens']:.1f} | {r['mean_kv_mib']:.2f} |"
        )
    if comparisons:
        md.extend(
            [
                "",
                "## Paired Comparisons (`StreamingZeroProbe` vs Baselines)",
                "",
                "| Budget | Comparison | Mean ΔAcc | 95% Bootstrap CI | Perm. p | McNemar (`n10/n01`, p) |",
                "|---:|---|---:|---|---:|---:|",
            ]
        )
        for c in comparisons:
            bs = c["bootstrap"]
            mc = c["mcnemar"]
            md.append(
                f"| {c['budget_ratio']:.1%} | `{c['comparison']}` | {bs['mean_delta']:+.3f} | "
                f"[{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}] | {bs['p_value']:.4f} | "
                f"{int(mc['n10_a_only'])} / {int(mc['n01_b_only'])}, p={mc['p_value']:.4f} |"
            )

    return {
        "task": "probe1",
        "per_budget": per_budget_rows,
        "comparisons": comparisons,
        "markdown": "\n".join(md) + "\n",
    }


def run_probe1(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    budget_grid: Sequence[float] = (0.125, 0.25),
    max_samples: int | None = None,
    dtype_name: str = "bfloat16",
    probe_layer: int = 2,
    attn_implementation: str | None = None,
) -> dict[str, Any]:
    """Runs Probe 1 on a high-frame manifest comparing Uniform, StreamingZeroProbe, and FastV."""
    import inspect
    import torch
    from PIL import Image

    if not budget_grid or len(set(budget_grid)) != len(budget_grid) or any(not np.isfinite(x) or not 0 < x <= 1 for x in budget_grid):
        raise ValueError(f"Invalid budget_grid: {budget_grid}")
    raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        items = items[: int(max_samples)]

    processor, model, submods, option_token_ids, image_token_id, spatial_merge_size = _load_qwen_model(
        model_name, dtype_name, attn_implementation
    )
    torch_dtype = next(model.parameters()).dtype
    try:
        lm_fwd_params = inspect.signature(submods["language_model"].forward).parameters
        cache_kwarg_name = "cache" if "cache" in lm_fwd_params else "past_key_values"
    except (TypeError, ValueError):
        cache_kwarg_name = "past_key_values"

    uniform_pruner = UniformTemporalPruner()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "probe1_predictions.jsonl"
    all_records: list[dict[str, Any]] = []

    with pred_path.open("w", encoding="utf-8") as pred_f, torch.inference_mode():
        for q_idx, item in enumerate(items):
            pil_frames = [Image.open(p).convert("RGB") for p in item["frame_paths"]]
            prompt_text = build_mcqa_prompt(item["question"], item["options"])
            content = [{"type": "image", "image": img} for img in pil_frames]
            content.append({"type": "text", "text": prompt_text})
            chat_text = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
            inputs = processor(text=[chat_text], images=pil_frames, padding=True, return_tensors="pt").to(model.device)
            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]
            pixel_values = inputs["pixel_values"].to(dtype=torch_dtype)
            image_grid_thw = inputs.get("image_grid_thw")

            inputs_embeds = submods["embed_tokens"](input_ids).clone()
            visual_mask_t = input_ids[0] == int(image_token_id)
            vis_out = (
                model.get_image_features(pixel_values, image_grid_thw)
                if hasattr(model, "get_image_features")
                else submods["visual"](pixel_values, grid_thw=image_grid_thw)
            )
            vis_feats = _unwrap_visual_features(vis_out).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            inputs_embeds[0, visual_mask_t] = vis_feats
            position_ids = _compute_rope_position_ids(
                submods["get_rope_index"],
                input_ids=input_ids,
                attention_mask=attention_mask,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
                visual_mask=visual_mask_t,
            )

            visual_mask_np = visual_mask_t.detach().cpu().numpy()
            num_vis = int(vis_feats.shape[0])
            grid_np = image_grid_thw.detach().cpu().numpy() if image_grid_thw is not None else None
            timestamps_np, fallback = _infer_visual_timestamps_checked(num_vis, grid_np, spatial_merge_size)
            if fallback:
                raise ValueError(f"Frame grid does not match visual tokens at {item['question_id']}")
            dummy_batch = MemoryTokenBatch(
                tokens=np.zeros((num_vis, 1), dtype=np.float32),
                timestamps=timestamps_np,
                attention_scores=np.ones(num_vis, dtype=np.float32),
            )

            vis_pos = np.flatnonzero(visual_mask_np)
            last_vis = int(vis_pos[-1]) if vis_pos.size > 0 else 0
            text_tail_mask = torch.zeros_like(visual_mask_t)
            text_tail_mask[last_vis + 1 :] = True

            # Precompute FastV probe once per question (shared across budgets, like StreamingZeroProbe)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_fv0 = time.perf_counter()
            probe_hidden, query_attn_np = _extract_shallow_layer_probe(
                submods["language_model"],
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                visual_mask_t=visual_mask_t,
                text_tail_mask=text_tail_mask,
                probe_layer=probe_layer,
            )
            fastv_fallback = False
            if query_attn_np is None:
                fastv_fallback = True
                aligned_vis = probe_hidden[0, visual_mask_t].float()
                vis_u = aligned_vis / torch.clamp(torch.linalg.norm(aligned_vis, dim=1, keepdim=True), min=1e-8)
                q_t = probe_hidden[0, text_tail_mask].mean(dim=0).float()
                q_u = q_t / torch.clamp(torch.linalg.norm(q_t), min=1e-8)
                query_attn_np = torch.matmul(vis_u, q_u).detach().cpu().numpy().astype(np.float32)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            fastv_probe_ms = (time.perf_counter() - t_fv0) * 1000.0

            ans = str(item["answer"]).strip().upper()

            for b in budget_grid:
                budget = max(1, int(round(num_vis * float(b))))

                # 1) UniformTemporalPruner
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                u_res = uniform_pruner.compress(dummy_batch, budget=budget)
                u_mask = build_keep_mask_from_visual_indices(visual_mask_np, u_res.kept_indices)
                u_t = torch.from_numpy(u_mask).to(device=inputs_embeds.device)
                u_pos = position_ids[:, :, u_t] if position_ids.ndim == 3 else position_ids[:, u_t]
                u_out = submods["language_model"](
                    inputs_embeds=inputs_embeds[:, u_t, :],
                    attention_mask=attention_mask[:, u_t],
                    position_ids=u_pos,
                    use_cache=True,
                )
                u_logits = submods["lm_head"](u_out.last_hidden_state[:, -1:, :])[0, 0]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                u_ms = (time.perf_counter() - t0) * 1000.0
                u_pred, _, _, u_inv = _score_option_logits(u_logits, option_token_ids)
                u_kv_bytes, _ = _measure_kv_cache_bytes(getattr(u_out, "past_key_values", None) or getattr(u_out, "cache", None))
                rec_u = {
                    "video_id": item["video_id"],
                    "question_id": item["question_id"],
                    "duration": item["duration"],
                    "method": "UniformTemporalPruner",
                    "budget_ratio": float(b),
                    "answer": ans,
                    "pred": u_pred,
                    "correct": int(not u_inv and u_pred == ans),
                    "wall_ms": u_ms,
                    "original_visual_tokens": num_vis,
                    "kept_visual_tokens": int(u_res.kept_indices.size),
                    "kv_mib": float(u_kv_bytes / (1024.0 * 1024.0)),
                }
                all_records.append(rec_u)
                pred_f.write(json.dumps(_sanitize_json_value(rec_u), ensure_ascii=False, allow_nan=False) + "\n")

                # 2) StreamingZeroProbe (GPU-native strict causal bounded buffer)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                s_idx = select_streaming_zero_probe(vis_feats, timestamps_np, budget=budget)
                s_mask = build_keep_mask_from_visual_indices(visual_mask_np, s_idx)
                s_t = torch.from_numpy(s_mask).to(device=inputs_embeds.device)
                s_pos = position_ids[:, :, s_t] if position_ids.ndim == 3 else position_ids[:, s_t]
                s_out = submods["language_model"](
                    inputs_embeds=inputs_embeds[:, s_t, :],
                    attention_mask=attention_mask[:, s_t],
                    position_ids=s_pos,
                    use_cache=True,
                )
                s_logits = submods["lm_head"](s_out.last_hidden_state[:, -1:, :])[0, 0]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                s_ms = (time.perf_counter() - t0) * 1000.0
                s_pred, _, _, s_inv = _score_option_logits(s_logits, option_token_ids)
                s_kv_bytes, _ = _measure_kv_cache_bytes(getattr(s_out, "past_key_values", None) or getattr(s_out, "cache", None))
                rec_s = {
                    "video_id": item["video_id"],
                    "question_id": item["question_id"],
                    "duration": item["duration"],
                    "method": "StreamingZeroProbe",
                    "budget_ratio": float(b),
                    "answer": ans,
                    "pred": s_pred,
                    "correct": int(not s_inv and s_pred == ans),
                    "wall_ms": s_ms,
                    "original_visual_tokens": num_vis,
                    "kept_visual_tokens": int(s_idx.size),
                    "kv_mib": float(s_kv_bytes / (1024.0 * 1024.0)),
                }
                all_records.append(rec_s)
                pred_f.write(json.dumps(_sanitize_json_value(rec_s), ensure_ascii=False, allow_nan=False) + "\n")

                # 3) FastV (layer-2 GQA text-to-visual attention top-K in-flight pruning)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                fv_idx = np.sort(np.argsort(-query_attn_np, kind="stable")[:budget].astype(np.int64))
                fv_mask = build_keep_mask_from_visual_indices(visual_mask_np, fv_idx)
                fv_t = torch.from_numpy(fv_mask).to(device=inputs_embeds.device)
                fv_pos = position_ids[:, :, fv_t] if position_ids.ndim == 3 else position_ids[:, fv_t]
                fv_len = int(fv_t.sum().item())
                fv_logits, fv_kv = _run_layers_from_probe(
                    submods["language_model"],
                    submods["lm_head"],
                    probe_hidden[:, fv_t, :],
                    fv_pos,
                    probe_layer + 1,
                    past_key_values=None,
                    cache_position=torch.arange(0, fv_len, device=inputs_embeds.device, dtype=torch.long),
                    use_cache=True,
                    cache_kwarg_name=cache_kwarg_name,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                fv_ms = fastv_probe_ms + (time.perf_counter() - t0) * 1000.0
                fv_pred, _, _, fv_inv = _score_option_logits(fv_logits, option_token_ids)
                fv_kv_bytes, _ = _measure_kv_cache_bytes(fv_kv)
                rec_fv = {
                    "video_id": item["video_id"],
                    "question_id": item["question_id"],
                    "duration": item["duration"],
                    "method": "FastV",
                    "budget_ratio": float(b),
                    "answer": ans,
                    "pred": fv_pred,
                    "correct": int(not fv_inv and fv_pred == ans),
                    "wall_ms": fv_ms,
                    "fastv_attn_fallback": fastv_fallback,
                    "original_visual_tokens": num_vis,
                    "kept_visual_tokens": int(fv_idx.size),
                    "kv_mib": float(fv_kv_bytes / (1024.0 * 1024.0)),
                }
                all_records.append(rec_fv)
                pred_f.write(json.dumps(_sanitize_json_value(rec_fv), ensure_ascii=False, allow_nan=False) + "\n")

            del inputs, pixel_values, vis_feats, inputs_embeds, probe_hidden
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (q_idx + 1) % 5 == 0 or q_idx + 1 == len(items):
                print(f"[probe1] Processed {q_idx + 1}/{len(items)} questions")

    summary = summarize_probe1_results(all_records, budgets=budget_grid)
    summary.update({"model": model_name, "dtype": dtype_name, "num_questions": len(items), "probe_layer": probe_layer})
    (out_dir / "probe1_summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    (out_dir / "PROBE1.md").write_text(summary["markdown"], encoding="utf-8")
    return summary


def summarize_probe2_adaptive(
    records_by_frames: dict[int, list[dict[str, Any]]],
    *,
    thresholds: Sequence[float] = (0.70, 0.78, 0.85, 0.90),
    pairs: Sequence[tuple[int, int]] = ((16, 128), (32, 128), (16, 64)),
    ref_frames: Sequence[int] = (32, 48, 64),
    n_seeds: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Computes single-pass frame ladder and adaptive entropy-gated re-sampling stats."""
    frame_counts = sorted(records_by_frames.keys())
    maps = _paired_probe_rows(records_by_frames)
    common_keys = sorted(next(iter(maps.values())))
    group_ids = [k[0] for k in common_keys]
    n_q = len(common_keys)

    single_pass = []
    for f in frame_counts:
        rows = [maps[f][k] for k in common_keys]
        single_pass.append(
            {
                "num_frames": f,
                "num_questions": n_q,
                "correct": int(sum(int(r["correct"]) for r in rows)),
                "accuracy": float(np.mean([r["correct"] for r in rows])),
                "mean_wall_ms": float(np.mean([r["wall_ms"] for r in rows])),
            }
        )

    adaptive_rows = []
    for low_f, high_f in pairs:
        if low_f not in maps or high_f not in maps:
            continue
        low_map = maps[low_f]
        high_map = maps[high_f]
        low_scores = np.array([int(low_map[k]["correct"]) for k in common_keys], dtype=np.int64)
        high_scores = np.array([int(high_map[k]["correct"]) for k in common_keys], dtype=np.int64)
        low_ms = np.array([float(low_map[k]["wall_ms"]) for k in common_keys], dtype=np.float64)
        high_ms = np.array([float(high_map[k]["wall_ms"]) for k in common_keys], dtype=np.float64)
        ents = np.array([float(low_map[k]["vlm_entropy"]) for k in common_keys], dtype=np.float64)

        for thr in thresholds:
            trig = ents >= float(thr)
            k_trig = int(np.sum(trig))
            gate_scores = np.where(trig, high_scores, low_scores)
            gate_wall = low_ms + np.where(trig, high_ms, 0.0)
            avg_frames = float(low_f + (k_trig / n_q) * high_f)
            w2r = int(np.sum(trig & (low_scores == 0) & (high_scores == 1)))
            r2w = int(np.sum(trig & (low_scores == 1) & (high_scores == 0)))

            rand_accs = []
            for s_idx in range(int(n_seeds)):
                rng = np.random.default_rng(int(seed) + s_idx)
                chosen = np.zeros(n_q, dtype=bool)
                if k_trig > 0:
                    chosen[rng.choice(n_q, size=k_trig, replace=False)] = True
                rand_accs.append(float(np.mean(np.where(chosen, high_scores, low_scores))))

            vs_refs: dict[str, Any] = {}
            for rf in ref_frames:
                if rf not in maps:
                    continue
                ref_scores = [float(maps[rf][k]["correct"]) for k in common_keys]
                ref_ms = float(np.mean([float(maps[rf][k]["wall_ms"]) for k in common_keys]))
                bs = grouped_paired_bootstrap(group_ids, gate_scores.tolist(), ref_scores, seed=seed)
                mc = exact_mcnemar_pvalue([bool(x) for x in gate_scores], [x > 0.5 for x in ref_scores])
                vs_refs[f"{rf}f"] = {
                    "ref_acc": float(np.mean(ref_scores)),
                    "ref_wall_ms": ref_ms,
                    "wall_diff_ms": float(np.mean(gate_wall) - ref_ms),
                    "bootstrap": bs,
                    "mcnemar": mc,
                }

            adaptive_rows.append(
                {
                    "pair": f"{low_f}->{high_f}",
                    "low_frames": low_f,
                    "high_frames": high_f,
                    "threshold": float(thr),
                    "triggered": k_trig,
                    "trigger_rate": float(k_trig / n_q),
                    "avg_frames": avg_frames,
                    "mean_wall_ms": float(np.mean(gate_wall)),
                    "correct": int(np.sum(gate_scores)),
                    "accuracy": float(np.mean(gate_scores)),
                    "wrong_to_right": w2r,
                    "right_to_wrong": r2w,
                    "net_gain_vs_low": w2r - r2w,
                    "matched_k_rand_mean_acc": float(np.mean(rand_accs)),
                    "matched_k_rand_std_acc": float(np.std(rand_accs)),
                    "vs_single_pass": vs_refs,
                }
            )

    md = [
        "# Probe 2: Confidence-Calibrated Frame Re-sampling vs Single-Pass Uniform",
        "",
        "## 1. Single-Pass Uniform Frame Ladder",
        "",
        "| Frames | Correct / Total | Acc | Mean Cold Wall-Clock (ms) |",
        "|---:|---:|---:|---:|",
    ]
    for s in single_pass:
        md.append(f"| {s['num_frames']} | {s['correct']} / {s['num_questions']} | {s['accuracy']:.3f} | {s['mean_wall_ms']:.2f} |")

    md.extend(
        [
            "",
            "## 2. Adaptive Entropy-Gated Re-sampling (`low_f -> high_f`)",
            "",
            "| Route | Thr | Trig | Avg Frames | Avg Wall (ms) | Gate Acc | Rand Mean±Std | W->R / R->W | vs Single-Pass Ref |",
            "|---|---:|---:|---:|---:|---:|---|---:|---|",
        ]
    )
    for a in adaptive_rows:
        ref_parts = []
        for rname, rval in a["vs_single_pass"].items():
            bs = rval["bootstrap"]
            ref_parts.append(f"{rname}: {bs['mean_delta']:+.3f} (p={bs['p_value']:.3f}, Δt={rval['wall_diff_ms']:+.0f}ms)")
        md.append(
            f"| `{a['pair']}` | {a['threshold']:.2f} | {a['triggered']}/{n_q} | {a['avg_frames']:.1f} | "
            f"{a['mean_wall_ms']:.1f} | {a['accuracy']:.3f} | "
            f"{a['matched_k_rand_mean_acc']:.3f}±{a['matched_k_rand_std_acc']:.3f} | "
            f"{a['wrong_to_right']} / {a['right_to_wrong']} | " + ("; ".join(ref_parts) or "-") + " |"
        )

    return {
        "task": "probe2",
        "num_questions": n_q,
        "num_videos": len(set(group_ids)),
        "single_pass": single_pass,
        "adaptive": adaptive_rows,
        "markdown": "\n".join(md) + "\n",
    }


def run_probe2(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    frame_grid: Sequence[int] = (16, 32, 48, 64, 128),
    max_samples: int | None = None,
    dtype_name: str = "bfloat16",
    attn_implementation: str | None = None,
) -> dict[str, Any]:
    """Runs Probe 2 across `frame_grid` and computes adaptive re-sampling tables."""
    import torch
    from PIL import Image

    if not frame_grid or len(set(frame_grid)) != len(frame_grid) or any(x < 1 for x in frame_grid):
        raise ValueError(f"Invalid frame_grid: {frame_grid}")
    raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        items = items[: int(max_samples)]

    processor, model, _, option_token_ids, _, _ = _load_qwen_model(model_name, dtype_name, attn_implementation)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "probe2_predictions.jsonl"
    records_by_frames: dict[int, list[dict[str, Any]]] = {int(f): [] for f in frame_grid}

    with pred_path.open("w", encoding="utf-8") as pred_f, torch.inference_mode():
        for f_cnt in frame_grid:
            f_int = int(f_cnt)
            for q_idx, item in enumerate(items):
                paths = item["frame_paths"]
                if f_int > len(paths):
                    raise ValueError(f"{item['question_id']}: requested {f_int} frames, found {len(paths)}")
                if f_int == len(paths):
                    sub_paths = paths
                else:
                    idx = np.linspace(0, len(paths) - 1, f_int, dtype=int)
                    sub_paths = [paths[int(i)] for i in idx]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pil_frames = [Image.open(p).convert("RGB") for p in sub_paths]
                prompt_text = build_mcqa_prompt(item["question"], item["options"])
                content = [{"type": "image", "image": img} for img in pil_frames]
                content.append({"type": "text", "text": prompt_text})
                chat_text = processor.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
                inputs = processor(text=[chat_text], images=pil_frames, padding=True, return_tensors="pt").to(model.device)
                out = model(**inputs, use_cache=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t0) * 1000.0

                pred, ent, _, is_inv = _score_option_logits(out.logits[0, -1], option_token_ids)
                ans = str(item["answer"]).strip().upper()
                rec = {
                    "num_frames": f_int,
                    "video_id": item["video_id"],
                    "question_id": item["question_id"],
                    "duration": item["duration"],
                    "answer": ans,
                    "pred": pred,
                    "correct": int(not is_inv and pred == ans),
                    "vlm_entropy": ent,
                    "wall_ms": wall_ms,
                }
                records_by_frames[f_int].append(rec)
                pred_f.write(json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
                del out, inputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if (q_idx + 1) % 10 == 0 or q_idx + 1 == len(items):
                    print(f"[probe2@{f_int}f] Processed {q_idx + 1}/{len(items)} questions")

    summary = summarize_probe2_adaptive(records_by_frames)
    summary.update({"model": model_name, "dtype": dtype_name, "frame_grid": [int(f) for f in frame_grid]})
    (out_dir / "probe2_summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    (out_dir / "PROBE2.md").write_text(summary["markdown"], encoding="utf-8")
    return summary


def summarize_probe2_resolution(
    records_by_res: dict[int, list[dict[str, Any]]],
    *,
    thresholds: Sequence[float] = (0.70, 0.78, 0.85, 0.90),
    low_res: int = 280,
    high_res: int = 560,
    ref_res: Sequence[int] = (392, 560),
    n_seeds: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Computes single-pass resolution ladder and adaptive low->high resolution escalation stats."""
    res_list = sorted(records_by_res.keys())
    maps = _paired_probe_rows(records_by_res)
    common_keys = sorted(next(iter(maps.values())))
    group_ids = [k[0] for k in common_keys]
    n_q = len(common_keys)

    single_pass = []
    for r in res_list:
        rows = [maps[r][k] for k in common_keys]
        single_pass.append(
            {
                "frame_size": r,
                "num_questions": n_q,
                "correct": int(sum(int(rec["correct"]) for rec in rows)),
                "accuracy": float(np.mean([rec["correct"] for rec in rows])),
                "mean_wall_ms": float(np.mean([rec["wall_ms"] for rec in rows])),
                "mean_visual_tokens": float(np.mean([rec.get("visual_tokens", 0) for rec in rows])),
            }
        )

    if low_res not in maps or high_res not in maps:
        raise ValueError(f"Expected both low_res={low_res} and high_res={high_res} in records_by_res")
    low_map = maps[low_res]
    high_map = maps[high_res]
    low_scores = np.array([int(low_map[k]["correct"]) for k in common_keys], dtype=np.int64)
    high_scores = np.array([int(high_map[k]["correct"]) for k in common_keys], dtype=np.int64)
    low_ms = np.array([float(low_map[k]["wall_ms"]) for k in common_keys], dtype=np.float64)
    high_ms = np.array([float(high_map[k]["wall_ms"]) for k in common_keys], dtype=np.float64)
    low_tok = np.array([float(low_map[k].get("visual_tokens", 0)) for k in common_keys], dtype=np.float64)
    high_tok = np.array([float(high_map[k].get("visual_tokens", 0)) for k in common_keys], dtype=np.float64)
    ents = np.array([float(low_map[k]["vlm_entropy"]) for k in common_keys], dtype=np.float64)

    adaptive_rows = []
    for thr in thresholds:
        trig = ents >= float(thr)
        k_trig = int(np.sum(trig))
        gate_scores = np.where(trig, high_scores, low_scores)
        gate_wall = low_ms + np.where(trig, high_ms, 0.0)
        gate_tok = low_tok + np.where(trig, high_tok, 0.0)
        w2r = int(np.sum(trig & (low_scores == 0) & (high_scores == 1)))
        r2w = int(np.sum(trig & (low_scores == 1) & (high_scores == 0)))

        rand_accs = []
        for s_idx in range(int(n_seeds)):
            rng = np.random.default_rng(int(seed) + s_idx)
            chosen = np.zeros(n_q, dtype=bool)
            if k_trig > 0:
                chosen[rng.choice(n_q, size=k_trig, replace=False)] = True
            rand_accs.append(float(np.mean(np.where(chosen, high_scores, low_scores))))

        vs_refs: dict[str, Any] = {}
        for rr in ref_res:
            if rr not in maps:
                continue
            ref_scores = [float(maps[rr][k]["correct"]) for k in common_keys]
            ref_ms = float(np.mean([float(maps[rr][k]["wall_ms"]) for k in common_keys]))
            bs = grouped_paired_bootstrap(group_ids, gate_scores.tolist(), ref_scores, seed=seed)
            mc = exact_mcnemar_pvalue([bool(x) for x in gate_scores], [x > 0.5 for x in ref_scores])
            vs_refs[f"{rr}px"] = {
                "ref_acc": float(np.mean(ref_scores)),
                "ref_wall_ms": ref_ms,
                "wall_diff_ms": float(np.mean(gate_wall) - ref_ms),
                "bootstrap": bs,
                "mcnemar": mc,
            }

        adaptive_rows.append(
            {
                "route": f"{low_res}px->{high_res}px",
                "low_res": low_res,
                "high_res": high_res,
                "threshold": float(thr),
                "triggered": k_trig,
                "trigger_rate": float(k_trig / n_q),
                "mean_wall_ms": float(np.mean(gate_wall)),
                "mean_total_vis_tokens": float(np.mean(gate_tok)),
                "correct": int(np.sum(gate_scores)),
                "accuracy": float(np.mean(gate_scores)),
                "wrong_to_right": w2r,
                "right_to_wrong": r2w,
                "net_gain_vs_low": w2r - r2w,
                "matched_k_rand_mean_acc": float(np.mean(rand_accs)),
                "matched_k_rand_std_acc": float(np.std(rand_accs)),
                "vs_single_pass": vs_refs,
            }
        )

    md = [
        "# Probe 2 (Resolution): Confidence-Calibrated Resolution Escalation vs Single-Pass",
        "",
        "## 1. Single-Pass Resolution Ladder",
        "",
        "| Long-Edge (px) | Correct / Total | Acc | Mean Cold Wall-Clock (ms) | Mean Vis. Tokens |",
        "|---:|---:|---:|---:|---:|",
    ]
    for s in single_pass:
        md.append(
            f"| {s['frame_size']} | {s['correct']} / {s['num_questions']} | {s['accuracy']:.3f} | "
            f"{s['mean_wall_ms']:.2f} | {s['mean_visual_tokens']:.1f} |"
        )
    md.extend(
        [
            "",
            f"## 2. Adaptive Entropy-Gated Escalation (`{low_res}px -> {high_res}px`)",
            "",
            "| Route | Thr | Trig | Avg Wall (ms) | Avg Vis. Tok | Gate Acc | Rand Mean±Std | W->R / R->W | vs Single-Pass Ref |",
            "|---|---:|---:|---:|---:|---:|---|---:|---|",
        ]
    )
    for a in adaptive_rows:
        ref_parts = []
        for rname, rval in a["vs_single_pass"].items():
            bs = rval["bootstrap"]
            ref_parts.append(f"{rname}: {bs['mean_delta']:+.3f} (p={bs['p_value']:.3f}, Δt={rval['wall_diff_ms']:+.0f}ms)")
        md.append(
            f"| `{a['route']}` | {a['threshold']:.2f} | {a['triggered']}/{n_q} | {a['mean_wall_ms']:.1f} | "
            f"{a['mean_total_vis_tokens']:.0f} | {a['accuracy']:.3f} | "
            f"{a['matched_k_rand_mean_acc']:.3f}±{a['matched_k_rand_std_acc']:.3f} | "
            f"{a['wrong_to_right']} / {a['right_to_wrong']} | " + ("; ".join(ref_parts) or "-") + " |"
        )

    return {
        "task": "probe2_resolution",
        "num_questions": n_q,
        "num_videos": len(set(group_ids)),
        "single_pass": single_pass,
        "adaptive": adaptive_rows,
        "markdown": "\n".join(md) + "\n",
    }


def run_probe2_resolution(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    res_grid: Sequence[int] = (280, 392, 560),
    num_frames: int = 32,
    low_manifest_path: Path | None = None,
    max_samples: int | None = None,
    dtype_name: str = "bfloat16",
    attn_implementation: str | None = None,
) -> dict[str, Any]:
    """Runs Probe 2 across `res_grid` (e.g. 280/392/560px) at fixed `num_frames`."""
    import torch
    from PIL import Image

    res_sorted = sorted(int(r) for r in res_grid)
    if num_frames < 1 or len(res_sorted) < 2 or len(set(res_sorted)) != len(res_sorted) or min(res_sorted) < 16:
        raise ValueError(f"Expected >= 2 valid resolutions in res_grid, got {res_grid}")

    raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        items = items[: int(max_samples)]

    low_paths_by_key: dict[tuple[str, str], list[str]] = {}
    if low_manifest_path is not None:
        low_raw = [json.loads(l) for l in low_manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        low_items = validate_manifest_items(low_raw, require_frames=True)
        low_paths_by_key = {(it["video_id"], it["question_id"]): it["frame_paths"] for it in low_items}
        for item in items:
            key = (item["video_id"], item["question_id"])
            if key not in low_paths_by_key:
                raise ValueError(f"Low-resolution manifest missing {key}")
        low_answers = {(r["video_id"], r["question_id"]): r["answer"] for r in low_items}
        if any(low_answers[(r["video_id"], r["question_id"])] != r["answer"] for r in items):
            raise ValueError("Low-resolution manifest has conflicting answers")


    processor, model, _, option_token_ids, image_token_id, _ = _load_qwen_model(
        model_name, dtype_name, attn_implementation
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "probe2_res_predictions.jsonl"
    records_by_res: dict[int, list[dict[str, Any]]] = {r: [] for r in res_sorted}

    with pred_path.open("w", encoding="utf-8") as pred_f, torch.inference_mode():
        for res in res_sorted:
            for q_idx, item in enumerate(items):
                key = (item["video_id"], item["question_id"])
                use_pre_low = res == res_sorted[0] and key in low_paths_by_key
                paths = low_paths_by_key[key] if use_pre_low else item["frame_paths"]
                if num_frames > len(paths):
                    raise ValueError(f"{key}: requested {num_frames} frames, found {len(paths)}")
                if num_frames == len(paths):
                    sub_paths = paths
                else:
                    idx = np.linspace(0, len(paths) - 1, num_frames, dtype=int)
                    sub_paths = [paths[int(i)] for i in idx]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pil_frames = [
                    Image.open(p).convert("RGB") if use_pre_low else _resize_long_edge(Image.open(p).convert("RGB"), res)
                    for p in sub_paths
                ]
                if any(max(img.size) != res for img in pil_frames):
                    raise ValueError(f"{key}: input frames do not reach the requested {res}px long edge")
                prompt_text = build_mcqa_prompt(item["question"], item["options"])
                content = [{"type": "image", "image": img} for img in pil_frames]
                content.append({"type": "text", "text": prompt_text})
                chat_text = processor.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
                inputs = processor(text=[chat_text], images=pil_frames, padding=True, return_tensors="pt").to(model.device)
                vis_tokens = int((inputs["input_ids"][0] == int(image_token_id)).sum().item())
                out = model(**inputs, use_cache=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t0) * 1000.0

                pred, ent, _, is_inv = _score_option_logits(out.logits[0, -1], option_token_ids)
                ans = str(item["answer"]).strip().upper()
                rec = {
                    "frame_size": res,
                    "num_frames": len(sub_paths),
                    "visual_tokens": vis_tokens,
                    "video_id": item["video_id"],
                    "question_id": item["question_id"],
                    "duration": item["duration"],
                    "answer": ans,
                    "pred": pred,
                    "correct": int(not is_inv and pred == ans),
                    "vlm_entropy": ent,
                    "wall_ms": wall_ms,
                }
                records_by_res[res].append(rec)
                pred_f.write(json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
                del out, inputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if (q_idx + 1) % 10 == 0 or q_idx + 1 == len(items):
                    print(f"[probe2@{res}px] Processed {q_idx + 1}/{len(items)} questions")

    summary = summarize_probe2_resolution(
        records_by_res,
        low_res=res_sorted[0],
        high_res=res_sorted[-1],
        ref_res=res_sorted,
    )
    summary.update({"model": model_name, "dtype": dtype_name, "res_grid": res_sorted, "num_frames": num_frames})
    (out_dir / "probe2_res_summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    (out_dir / "PROBE2_RES.md").write_text(summary["markdown"], encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Probe 1 (StreamingZeroProbe) and Probe 2 (Adaptive Escalation)")
    parser.add_argument("--probe", choices=["1", "2", "all"], required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--budget-grid", default="0.125,0.25")
    parser.add_argument("--probe2-mode", choices=["resolution", "frames"], default="resolution")
    parser.add_argument("--res-grid", default="280,392,560")
    parser.add_argument("--probe2-frames", type=int, default=32)
    parser.add_argument("--low-manifest", default=None)
    parser.add_argument("--frame-grid", default="16,32,48,64,128")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--probe-layer", type=int, default=2)
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager", "flash_attention_2"], default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    manifest_path = Path(args.manifest)
    budgets = tuple(float(x.strip()) for x in args.budget_grid.split(",") if x.strip())
    frames = tuple(int(x.strip()) for x in args.frame_grid.split(",") if x.strip())
    resolutions = tuple(int(x.strip()) for x in args.res_grid.split(",") if x.strip())

    if args.probe in ("1", "all"):
        p1_dir = out_dir / "probe1" if args.probe == "all" else out_dir
        run_probe1(
            manifest_path=manifest_path,
            model_name=args.model,
            out_dir=p1_dir,
            budget_grid=budgets,
            max_samples=args.max_samples,
            dtype_name=args.dtype,
            probe_layer=int(args.probe_layer),
            attn_implementation=args.attn_implementation,
        )
        print(f"[probe1] Completed -> {p1_dir / 'PROBE1.md'}")

    if args.probe in ("2", "all"):
        p2_dir = out_dir / "probe2" if args.probe == "all" else out_dir
        if args.probe2_mode == "resolution":
            run_probe2_resolution(
                manifest_path=manifest_path,
                model_name=args.model,
                out_dir=p2_dir,
                res_grid=resolutions,
                num_frames=int(args.probe2_frames),
                low_manifest_path=Path(args.low_manifest) if args.low_manifest else None,
                max_samples=args.max_samples,
                dtype_name=args.dtype,
                attn_implementation=args.attn_implementation,
            )
            print(f"[probe2] Completed -> {p2_dir / 'PROBE2_RES.md'}")
        else:
            run_probe2(
                manifest_path=manifest_path,
                model_name=args.model,
                out_dir=p2_dir,
                frame_grid=frames,
                max_samples=args.max_samples,
                dtype_name=args.dtype,
                attn_implementation=args.attn_implementation,
            )
            print(f"[probe2] Completed -> {p2_dir / 'PROBE2.md'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
