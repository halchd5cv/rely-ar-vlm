"""C9 Step 4 (Cloud GPU): Pure 3,300-token common-memory control for C3 attribution.

Separates "gain from adding 500 focal segment tokens" from "effect of dropping
500 uniform background tokens" by evaluating the exact 3,300-token common
index set shared by all 16 C3 segment plans (1900 cand backbone + 1400 uniform).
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
from research.visual_memory import c3_conditional_recovery as c3
from research.visual_memory import eval_option_c_v2 as v2
from research.visual_memory.eval_position_controls import LETTERS, base, encode_video, load_dev32


def common_3300_indices(n: int, backbone: np.ndarray) -> np.ndarray:
    """Return the exact 3,300 common visual indices shared across all C3 plans."""
    if n < 3800 or len(backbone) != 1900 or np.any(np.diff(backbone) <= 0) or backbone[0] < 0 or backbone[-1] >= n:
        raise ValueError("Invalid total token count n or 1900 backbone")
    off = np.setdiff1d(np.arange(n), backbone)
    uniform = off[a1.uniform_indices(len(off), 1900)]
    common = np.union1d(backbone, uniform[a1.uniform_indices(1900, 1400)])
    if len(common) != 3300:
        raise ValueError(f"Expected 3300 common indices, got {len(common)}")
    return common


def validate_record(record, items, paired=False):
    if (str(record["video_id"]) != items[0]["video_id"] or
            list(record["question_ids"]) != [x["question_id"] for x in items] or
            list(record["answers"]) != [x["answer"] for x in items]):
        raise ValueError("Video, question or answer mismatch")
    grid = record["grid"]
    if grid.shape != (1, 3) or np.any(grid <= 0) or grid[0, 0] % 16:
        raise ValueError("Invalid grid")
    expected = common_3300_indices(int(grid.prod()) // 4, record["idx_cand_1900"])
    if not np.array_equal(record["common_3300"], expected):
        raise ValueError("Invalid common positions")
    if record["logits"].shape != (3, 4, 4) or not np.isfinite(record["logits"]).all():
        raise ValueError("Invalid logits")


    if paired:
        for key, shape in (("teacher", (3,4,4)), ("cand", (3,4,4)), ("uniform", (3,4,4)),
                           ("screen", (3,16,4)), ("selected_credit", (3,3))):
            if record[key].shape != shape or not np.isfinite(record[key]).all():
                raise ValueError(f"Invalid {key}")
        if np.any((record["selected_credit"] < 0) | (record["selected_credit"] > 1)):
            raise ValueError("Invalid selected credit")


def winners(screen, answer):
    label = LETTERS.index(answer)
    margin = screen[:, label] - np.delete(screen, label, axis=1).max(1)
    return np.flatnonzero(margin == margin.max())


def summarize_common3300_vs_c3(
    common_dir: Path,
    c3_dir: Path,
    *,
    seed: int = 55,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Compare held-out shifts [1, 2, 3] of common_3300 against C3 arms."""
    per_vid_acc: dict[str, list[float]] = {
        "common_3300": [],
        "uniform": [],
        "cand": [],
        "segment_mean": [],
        "conditional_gt": [],
    }
    fix_harm: dict[str, dict[str, float]] = {
        "uniform": {"fix": 0.0, "harm": 0.0},
        "cand": {"fix": 0.0, "harm": 0.0},
        "conditional_gt": {"fix": 0.0, "harm": 0.0},
    }

    for v_idx in range(1, 33):
        with np.load(common_dir / f"video_{v_idx:02d}.npz") as zc, np.load(c3_dir / f"video_{v_idx:02d}.npz") as z3:
            if str(zc["video_id"]) != str(z3["video_id"]):
                raise ValueError(f"Video ID mismatch at video_{v_idx:02d}")
            if not np.array_equal(zc["question_ids"], z3["question_ids"]) or not np.array_equal(zc["answers"], z3["answers"]):
                raise ValueError(f"Question/answer mismatch at video_{v_idx:02d}")
            if not np.array_equal(zc["idx_cand_1900"], z3["idx_cand_1900"]):
                raise ValueError(f"Backbone mismatch at video_{v_idx:02d}")
            common = np.intersect1d(z3["plans"][0], z3["plans"][1])
            if (not np.array_equal(zc["grid"], z3["grid"]) or
                    not np.array_equal(zc["common_3300"], common) or
                    not all(np.isin(common, row).all() for row in z3["plans"])):
                raise ValueError(f"Common position mismatch at video_{v_idx:02d}")

            answers = [str(a) for a in z3["answers"]]
            labels = np.array([LETTERS.index(a) for a in answers])
            gt = (labels[:, None] + np.arange(4)) % 4

            c_logits = zc["logits"]  # (3, 4, 4)
            if c_logits.shape != (3, 4, 4) or not np.isfinite(c_logits).all():
                raise ValueError(f"Invalid common_3300 logits at video_{v_idx:02d}")
            c_held = (c_logits.argmax(-1) == gt)[:, 1:]  # (3, 3)

            m3 = c3.video_metrics(z3, f"video_{v_idx:02d}")
            per_vid_acc["common_3300"].append(float(c_held.mean()))
            for k in ("uniform", "cand", "segment_mean", "conditional_gt"):
                per_vid_acc[k].append(float(m3[k].mean()))

            # Held-out fix / harm vs common_3300 (3 questions x 3 held shifts = 9 evals/video)
            z3_logits = z3["logits"]
            correct3 = z3_logits.argmax(-1) == gt[:, :, None]
            held3 = correct3[:, 1:, :]  # (3, 3, 22)
            for arm_name in ("uniform", "cand"):
                arm_held = held3[:, :, c3.ARMS.index(arm_name)]
                fix_harm[arm_name]["fix"] += float(np.sum((c_held == 0) & (arm_held == 1)))
                fix_harm[arm_name]["harm"] += float(np.sum((c_held == 1) & (arm_held == 0)))

            z0 = z3_logits[:, 0].astype(float)
            mask = labels[:, None, None] == np.arange(4)
            margin = np.where(mask, z0, -np.inf).max(-1) - np.where(mask, -np.inf, z0).max(-1)
            utility = margin[:, :16] - margin[:, [c3.ARMS.index("uniform")]]
            top = utility == utility.max(axis=1, keepdims=True)
            cond_held = (held3[:, :, :16] * top[:, None, :]).sum(axis=2) / top.sum(axis=1, keepdims=True)
            fix_harm["conditional_gt"]["fix"] += float(np.sum(np.where(c_held == 0, cond_held, 0.0)))
            fix_harm["conditional_gt"]["harm"] += float(np.sum(np.where(c_held == 1, 1.0 - cond_held, 0.0)))

    draws = np.random.default_rng(seed).integers(32, size=(n_boot, 32))
    means = {k: np.array(v, dtype=np.float64) for k, v in per_vid_acc.items()}
    contrasts: dict[str, Any] = {}
    for arm in ("uniform", "segment_mean", "conditional_gt", "cand"):
        diff = (means[arm] - means["common_3300"]) * 100.0
        contrasts[f"{arm}_minus_common_3300"] = {
            "delta_pp": float(diff.mean()),
            "ci95_pp": np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            "positive": int((diff > 1e-10).sum()),
            "negative": int((diff < -1e-10).sum()),
        }

    return {
        "videos": 32,
        "evaluation_shifts": [1, 2, 3],
        "accuracy": {k: float(v.mean()) for k, v in means.items()},
        "contrasts_vs_common_3300": contrasts,
        "fix_harm_vs_common_3300": fix_harm,
    }


def evaluate_video(items, model, processor, sub, option_ids, mode, paired=False):
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub)
    device = feats.device
    tid = int(model.config.video_token_id)
    n, grids = len(feats), int(grid[0, 0])
    hw = base._infer_post_merge_hw(n, grid)
    if not hw or n != grids * hw[0] * hw[1] or grids % 16:
        raise ValueError("Need 16 equal temporal segments")
    stamps = base._build_timestamps_from_grid(n, grid)

    idx, merged = base._run_candidate_selection_and_merge(
        vis_feats=feats, timestamps=stamps, spatial_hw=hw, num_tgrids=grids, cap=1900, merge_threshold=0.5
    )
    backbone = np.sort(idx)
    compact = merged[torch.as_tensor(backbone, device=device)]
    archive = v2.FeatureArchive(feats, "int4")
    del merged

    common_idx = common_3300_indices(n, backbone)
    bank_feats = v2.blend_hybrid_features(archive, compact, common_idx, backbone)

    logits = np.full((3, 4, 4), np.nan, dtype=np.float32)
    extra = {}
    if paired:
        idx, merged = base._run_candidate_selection_and_merge(
            vis_feats=feats, timestamps=stamps, spatial_hw=hw, num_tgrids=grids, cap=3800, merge_threshold=0.5)
        idx = np.sort(idx)
        candidate = merged[torch.as_tensor(idx, device=device)]
        del merged
        plans = c3.plans(n, backbone, items[0]["video_id"])
        extra = {k: np.full_like(logits, np.nan) for k in ("teacher", "cand", "uniform")}
        extra.update(screen=np.full((3,16,4), np.nan), selected_credit=np.full((3,3), np.nan),
                     idx_cand_3800=idx)
    for qi, item in enumerate(items):
        for perm in sorted(base.build_cyclic_option_permutations(item["options"], item["answer"]), key=lambda x: x["shift"]):
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor,
                tokenizer=processor.tokenizer,
                video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n,
                device=device,
            )
            raw = base._compute_video_rope_position_ids(
                sub["get_rope_index"],
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                video_grid_thw=grid,
                second_per_grid_ts=seconds,
                mm_token_type_ids=base._video_type_ids(ids, tid),
            )
            vis = (ids[0] == tid).cpu().numpy()
            if vis.sum() != n:
                raise ValueError("Vision slot count mismatch")
            pos = a1.apply_teacher_positions(raw.cpu().numpy(), vis, mode)
            def score(indices, bank=None):
                if bank is None:
                    bank = v2.blend_hybrid_features(archive, compact, indices, backbone)
                keep = ~vis
                keep[np.flatnonzero(vis)[indices]] = True
                packed = ids[:, torch.as_tensor(keep, device=device)]
                result, _ = base._run_lm_prefill_with_vis_embeds(
                    submods=sub, input_ids=packed, video_tid=tid, vis_embeds=bank,
                    keep_mask=torch.ones_like(packed[0], dtype=torch.bool),
                    position_ids=torch.as_tensor(pos[:, :, keep], device=device),
                    compact_pos=False, option_token_ids=option_ids)
                return [result[k] for k in LETTERS]

            shift = perm["shift"]
            logits[qi, shift] = score(common_idx, bank_feats)
            if paired:
                extra["teacher"][qi, shift] = score(np.arange(n), feats)
                extra["cand"][qi, shift] = score(idx, candidate)
                extra["uniform"][qi, shift] = score(plans[-1])
                # Only shift 0 scans 16 segments. Evaluate all tied winners on held shifts.
                if shift == 0:
                    extra["screen"][qi] = [score(row) for row in plans[:16]]
                else:
                    chosen = winners(extra["screen"][qi], item["answer"])
                    gt = (LETTERS.index(item["answer"]) + shift) % 4
                    extra["selected_credit"][qi, shift-1] = np.mean([
                        np.argmax(score(plans[j])) == gt for j in chosen])

    return dict(
        video_id=items[0]["video_id"],
        question_ids=[i["question_id"] for i in items],
        answers=[i["answer"] for i in items],
        grid=grid.cpu().numpy(),
        idx_cand_1900=backbone,
        common_3300=common_idx,
        logits=logits, **extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pure 3300-token common memory control on dev32.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--teacher", choices=["orig", "T33"], default="T33")
    parser.add_argument("--c3-dir", type=Path, default=None)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != a1.DEV32_MANIFEST_SHA256:
        raise ValueError("Requires locked dev32 512f manifest")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups = load_dev32(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        stage="c9_paired" if args.paired else "c9_common3300",
        commit=base._git_head_short(base.REPO_ROOT),
        teacher=args.teacher,
        manifest_sha256=a1.DEV32_MANIFEST_SHA256,
        model=args.model_name,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        # Paired runs include a 15,360-token teacher. Use one backend across all arms.
        attention="sdpa" if args.paired else "eager",
        precision="int4",
        kept_vis=3300,
    )
    config = args.out_dir / "run.json"
    if not config.exists() and any(args.out_dir.iterdir()):
        raise ValueError("Existing results lack run metadata")
    if config.exists() and json.loads(config.read_text(encoding="utf8")) != meta:
        raise ValueError("Changed configuration; use a fresh --out-dir")
    config.write_text(json.dumps(meta, indent=2), encoding="utf8")

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, dtype=torch.bfloat16, device_map="auto", attn_implementation=meta["attention"]
    ).eval()
    sub = base._resolve_qwen_vl_submodules(model)
    option_ids = {k: int(processor.tokenizer.encode(k, add_special_tokens=False)[-1]) for k in LETTERS}

    t0 = time.perf_counter()
    with torch.inference_mode():
        for idx, vid in enumerate(sorted(groups), 1):
            if args.smoke and idx > 1:
                return
            path = args.out_dir / f"video_{idx:02d}.npz"
            if path.exists():
                with np.load(path) as cached:
                    validate_record(cached, groups[vid], args.paired)
                    if args.paired:
                        print(f"{args.teacher} {path.name} cached peak={int(cached['peak_bytes'])/2**30:.2f} GiB")
                continue
            if args.paired:
                torch.cuda.reset_peak_memory_stats()
            record = evaluate_video(groups[vid], model, processor, sub, option_ids, args.teacher, args.paired)
            if args.paired:
                record["peak_bytes"] = torch.cuda.max_memory_allocated()
                print(f"{args.teacher} {meta['attention']} peak={record['peak_bytes']/2**30:.2f} GiB")
            tmp = args.out_dir / f"video_{idx:02d}.tmp.npz"
            np.savez_compressed(tmp, **record)
            with np.load(tmp) as saved:
                validate_record(saved, groups[vid], args.paired)
            tmp.replace(path)
            print(f"[{idx}/{len(groups)}] {vid} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    if args.c3_dir is not None and args.c3_dir.exists():
        summary = summarize_common3300_vs_c3(args.out_dir, args.c3_dir)
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
