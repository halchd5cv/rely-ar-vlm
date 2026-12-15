"""C11 dev32 decomposition: A (full) vs B (raw drop) vs C (merge) vs D (mRoPE rearrangement).

Mathematical contrasts (per video cluster, paired across 4 cyclic shifts and held-out 1..3):
  - Deletion effect:   Delta_del   = B - A       (same orig/T33 text pos, sparse visual subset)
  - Merge effect:      Delta_merge = C - B       (identical kept indices & 3D mRoPE positions)
  - Suffix pos effect: Delta_suf   = C_T33 - C_orig
  - Temporal repack:   Delta_tpack = D_tpack - C_T33  (same merged tensor & T33 suffix; T remapped)
  - Legacy 1d changes both visual and suffix positions. Use visual_1d for fixed text.
Note: Run 42's compact_visual_position_ids was a no-op on dev32 because unique(T) is already
contiguous (15..57). D_tpack redistributes T monotonically by token rank across [t_min, t_max].
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory import c11_local_merge as c11
from research.visual_memory.a1_oracle_headroom import DEV32_MANIFEST_SHA256, apply_teacher_positions
from research.visual_memory.eval_position_controls import LETTERS, base, encode_video, load_dev32

MODES = ("orig", "T33")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_position_variant(
    raw_pos: np.ndarray,
    visual_mask: np.ndarray,
    keep_mask: np.ndarray,
    mode: str,
    pos_kind: str,
) -> np.ndarray:
    """Slice ``raw_pos`` ``(3, 1, L)`` by ``keep_mask`` and apply position rearrangement ``pos_kind``."""
    base_pos = apply_teacher_positions(raw_pos, visual_mask, mode)
    sliced = base_pos[:, :, keep_mask].copy()
    if pos_kind == "keep":
        return sliced
    kept_vis = visual_mask[keep_mask]
    vis_idx = np.flatnonzero(kept_vis)
    k = len(vis_idx)
    if k == 0:
        return sliced
    if pos_kind == "tpack":
        t_vals = sliced[0, 0, vis_idx]
        t_min, t_max = int(t_vals.min()), int(t_vals.max())
        new_t = t_min + (np.arange(k, dtype=sliced.dtype) * (t_max - t_min)) // max(k - 1, 1)
        for b in range(sliced.shape[1]):
            sliced[0, b, vis_idx] = new_t
        return sliced
    if pos_kind == "no_hw":
        # Preserve temporal coordinates, remove within-frame spatial variation.
        sliced[1:, 0, vis_idx] = sliced[1:, 0, vis_idx].min(axis=1, keepdims=True)
        return sliced
    if pos_kind in ("1d", "visual_1d"):
        vis_start = int(sliced[0, 0, vis_idx[0]])
        seq = vis_start + np.arange(k, dtype=sliced.dtype)
        for axis in range(3):
            for b in range(sliced.shape[1]):
                sliced[axis, b, vis_idx] = seq
        if pos_kind == "visual_1d":
            return sliced
        post_idx = np.arange(int(vis_idx[-1]) + 1, sliced.shape[2], dtype=np.int64)
        if post_idx.size > 0:
            delta = (vis_start + k) - int(sliced[0, 0, post_idx[0]])
            if delta != 0:
                sliced[:, :, post_idx] += delta
        return sliced
    raise ValueError(f"Unknown pos_kind: {pos_kind}")


def build_883_slot_swap_specs(feats: Any, idx_region0: np.ndarray) -> dict[str, tuple[np.ndarray, Any]]:
    """2x2 fixed-slot content-vs-coordinate control on video 883 (replacing slot 1113 vs 1244)."""
    import torch

    pos_r0 = idx_region0.astype(np.int64)
    if 1113 not in pos_r0 or 1244 in pos_r0:
        raise ValueError("Expected slot 1113 in region0 and 1244 absent")
    pos_swap = np.sort(np.where(pos_r0 == 1113, 1244, pos_r0))
    loc_1113 = int(np.flatnonzero(pos_r0 == 1113)[0])
    loc_1244 = int(np.flatnonzero(pos_swap == 1244)[0])

    r0_t = torch.as_tensor(pos_r0, device=feats.device, dtype=torch.long)
    sw_t = torch.as_tensor(pos_swap, device=feats.device, dtype=torch.long)
    feat_1244_at_1113 = feats[r0_t].clone()
    feat_1244_at_1113[loc_1113] = feats[1244]
    feat_1113_at_1244 = feats[sw_t].clone()
    feat_1113_at_1244[loc_1244] = feats[1113]

    return {
        "slot_add1244_drop1113": (pos_swap, feats[sw_t]),
        "slot_feat1244_pos1113": (pos_r0, feat_1244_at_1113),
        "slot_feat1113_pos1244": (pos_swap, feat_1113_at_1244),
    }


def _arm_specs(caps: Sequence[int]) -> list[tuple[str, int | None, str, str]]:
    """Return list of ``(arm_name, cap, feat_kind, pos_kind)``."""
    specs: list[tuple[str, int | None, str, str]] = [("full", None, "full", "keep")]
    for cap in caps:
        specs.extend(
            [
                (f"raw_{cap}", cap, "raw", "keep"),
                (f"merge_{cap}", cap, "merge", "keep"),
                (f"d_tpack_{cap}", cap, "merge", "tpack"),
                (f"d_1d_{cap}", cap, "merge", "1d"),
            ]
        )
    return specs


def summarize(rows: list[dict[str, Any]], caps: Sequence[int]) -> dict[str, Any]:
    by_key = {(r["video_id"], r["question_id"], r["mode"], r["arm"], r["shift"]): r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("Duplicate prediction key")
    q_keys = sorted({(r["video_id"], r["question_id"]) for r in rows})
    vids = sorted({v for v, _ in q_keys})
    arm_names = [a for a, *_ in _arm_specs(caps)]

    def _agg_arm(arm: str, mode: str, shifts: tuple[int, ...]) -> dict[str, Any]:
        vals = [by_key[v, q, mode, arm, s]["correct"] for v, q in q_keys for s in shifts]
        margins = [by_key[v, q, mode, arm, s]["margin"] for v, q in q_keys for s in shifts]
        return {
            "acc_pct": round(100.0 * float(np.mean(vals)), 2),
            "mean_margin": round(float(np.mean(margins)), 6),
        }

    arms_summary = {
        f"{arm}__{mode}": {
            "all4": _agg_arm(arm, mode, (0, 1, 2, 3)),
            "held123": _agg_arm(arm, mode, (1, 2, 3)),
        }
        for arm in arm_names
        for mode in MODES
    }

    draws = np.random.default_rng(55).integers(len(vids), size=(10000, len(vids)))
    contrasts_list: list[tuple[str, tuple[str, str], tuple[str, str]]] = [
        ("full_T33_vs_orig", ("full", "T33"), ("full", "orig")),
    ]
    for cap in caps:
        for mode in MODES:
            contrasts_list.extend(
                [
                    (f"del_{cap}_{mode}", (f"raw_{cap}", mode), ("full", mode)),
                    (f"merge_{cap}_{mode}", (f"merge_{cap}", mode), (f"raw_{cap}", mode)),
                ]
            )
        contrasts_list.extend(
            [
                (f"suffix_T33_vs_orig_{cap}", (f"merge_{cap}", "T33"), (f"merge_{cap}", "orig")),
                (f"d_tpack_vs_merge_T33_{cap}", (f"d_tpack_{cap}", "T33"), (f"merge_{cap}", "T33")),
                (f"d_1d_vs_merge_T33_{cap}", (f"d_1d_{cap}", "T33"), (f"merge_{cap}", "T33")),
            ]
        )

    contrasts: dict[str, Any] = {}
    for cname, (a_arm, a_mode), (b_arm, b_mode) in contrasts_list:
        for tag, shifts in (("all4", (0, 1, 2, 3)), ("held123", (1, 2, 3))):
            per_vid = defaultdict(list)
            broken = corrected = 0
            for v, q in q_keys:
                diffs = []
                for s in shifts:
                    ca = by_key[v, q, a_mode, a_arm, s]["correct"]
                    cb = by_key[v, q, b_mode, b_arm, s]["correct"]
                    diffs.append(ca - cb)
                    if cb == 1 and ca == 0:
                        broken += 1
                    elif cb == 0 and ca == 1:
                        corrected += 1
                per_vid[v].append(float(np.mean(diffs)) * 100.0)
            v_arr = np.array([float(np.mean(per_vid[v])) for v in vids], dtype=float)
            contrasts[f"{cname}__{tag}"] = {
                "delta_pp": round(float(v_arr.mean()), 4),
                "ci95_pp": [round(float(x), 4) for x in np.quantile(v_arr[draws].mean(1), [0.025, 0.975])],
                "broken": broken,
                "corrected": corrected,
            }

    return {"videos": len(vids), "questions": len(q_keys), "arms": arms_summary, "contrasts": contrasts}


def evaluate_video(
    vid_idx: int,
    vid: str,
    items: list[dict[str, Any]],
    model: Any,
    processor: Any,
    sub: dict[str, Any],
    option_ids: dict[str, int],
    caps: Sequence[int],
    out: Path,
    *,
    run_883_swap: bool = True,
) -> list[dict[str, Any]]:
    import torch

    ckpt_jsonl = out / f"video_{vid_idx:02d}.jsonl"
    ckpt_npz = out / f"video_{vid_idx:02d}.npz"
    if ckpt_jsonl.exists() and ckpt_npz.exists():
        return [json.loads(line) for line in ckpt_jsonl.read_text(encoding="utf8").splitlines() if line.strip()]

    feats, grid, seconds = encode_video(items, model, processor, sub)
    n = len(feats)
    num_tgrids = int(grid[0, 0].item())
    timestamps = base._build_timestamps_from_grid(n, grid)
    spatial_hw = base._infer_post_merge_hw(n, grid)

    kept_by_cap: dict[int, np.ndarray] = {}
    banks: dict[tuple[int | None, str], tuple[np.ndarray, Any]] = {(None, "full"): (np.arange(n, dtype=np.int64), feats)}
    for cap in caps:
        idx_arr, merged = base._run_candidate_selection_and_merge(
            vis_feats=feats, timestamps=timestamps, spatial_hw=spatial_hw, num_tgrids=num_tgrids, cap=cap
        )
        idx_arr = np.sort(np.asarray(idx_arr, dtype=np.int64))
        ids_t = torch.as_tensor(idx_arr, device=feats.device, dtype=torch.long)
        kept_by_cap[cap] = idx_arr
        banks[(cap, "raw")] = (idx_arr, feats[ids_t])
        merged_kept = merged[ids_t] if len(merged) == n else merged
        if len(merged_kept) != len(idx_arr):
            raise ValueError(f"Expected {len(idx_arr)} merged features, got {len(merged_kept)}")
        banks[(cap, "merge")] = (idx_arr, merged_kept.to(feats.dtype))

    arm_list = [(name, *banks[(cap, fkind)], pkind) for name, cap, fkind, pkind in _arm_specs(caps)]
    if run_883_swap and vid == c11.VIDEO and 3800 in caps:
        _, idx_883 = c11.frozen_indices()
        for s_name, (s_idx, s_feats) in build_883_slot_swap_specs(feats, idx_883["region0"]).items():
            arm_list.append((s_name, s_idx, s_feats, "keep"))

    tid = int(model.config.video_token_id)
    rows: list[dict[str, Any]] = []
    for item in items:
        q = str(item["question_id"])
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            shift = int(perm["shift"])
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor,
                tokenizer=processor.tokenizer,
                video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n,
                device=feats.device,
            )
            raw_pos = base._compute_video_rope_position_ids(
                sub["get_rope_index"],
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                video_grid_thw=grid,
                second_per_grid_ts=seconds,
                mm_token_type_ids=base._video_type_ids(ids, tid),
            ).cpu().numpy()
            visual = (ids[0] == tid).cpu().numpy()
            slots = np.flatnonzero(visual)
            for mode in MODES:
                for arm_name, indices, vis_feats, pkind in arm_list:
                    keep = ~visual
                    keep[slots[indices]] = True
                    packed = ids[:, torch.as_tensor(keep, device=ids.device)]
                    positions = build_position_variant(raw_pos, visual, keep, mode, pkind)
                    logits, ms = base._run_lm_prefill_with_vis_embeds(
                        submods=sub,
                        input_ids=packed,
                        video_tid=tid,
                        vis_embeds=vis_feats,
                        keep_mask=torch.ones_like(packed[0], dtype=torch.bool),
                        position_ids=torch.as_tensor(positions, device=ids.device),
                        compact_pos=False,
                        option_token_ids=option_ids,
                    )
                    vals = np.array([logits[k] for k in LETTERS], dtype=float)
                    gt = (LETTERS.index(item["answer"]) + shift) % 4
                    rows.append(
                        {
                            "video_id": vid,
                            "question_id": q,
                            "mode": mode,
                            "shift": shift,
                            "arm": arm_name,
                            "answer": item["answer"],
                            "pred": LETTERS[(int(vals.argmax()) - shift) % 4],
                            "logits": vals.tolist(),
                            "correct": int(vals.argmax() == gt),
                            "margin": float(vals[gt] - np.delete(vals, gt).max()),
                            "prefill_ms": float(ms),
                            "position_hash": sha256_bytes(positions.tobytes()),
                        }
                    )
    np.savez_compressed(ckpt_npz, grid=grid.cpu().numpy(), **{f"idx_{cap}": v for cap, v in kept_by_cap.items()})
    ckpt_jsonl.write_text("\n".join(json.dumps(r, allow_nan=False) for r in rows) + "\n", encoding="utf8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--caps", default="1900,3800")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--no-883-slot-swap", action="store_true")
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if sha256_bytes(args.manifest.read_bytes()) != DEV32_MANIFEST_SHA256:
        raise ValueError("Expected frozen dev32 512f manifest")
    caps = [int(x.strip()) for x in args.caps.split(",") if x.strip()]
    groups = load_dev32(args.manifest)
    vids = sorted(groups)[: args.max_videos] if args.max_videos else sorted(groups)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "commit": base._git_head_short(base.REPO_ROOT),
        "model": args.model_name,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "attention": "sdpa",
        "precision": "bfloat16",
        "manifest_sha256": DEV32_MANIFEST_SHA256,
        "caps": caps,
        "max_videos": args.max_videos,
    }
    (args.out_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    ).eval()
    sub = base._resolve_qwen_vl_submodules(model)
    option_ids = {k: int(processor.tokenizer.encode(k, add_special_tokens=False)[-1]) for k in LETTERS}

    all_rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for i, vid in enumerate(vids, 1):
            vrows = evaluate_video(
                i,
                vid,
                sorted(groups[vid], key=lambda x: x["question_id"]),
                model,
                processor,
                sub,
                option_ids,
                caps,
                args.out_dir,
                run_883_swap=not args.no_883_slot_swap,
            )
            all_rows.extend(vrows)
            print(f"[{i}/{len(vids)}] {vid}: {len(vrows)} rows", flush=True)

    summary = summarize(all_rows, caps)
    summary["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"videos": summary["videos"], "questions": summary["questions"], "contrasts": summary["contrasts"]}))


if __name__ == "__main__":
    main()
