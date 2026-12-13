"""Gate A1 (G3a): Shared vs. per-question Oracle headroom on dev32.

Evaluates whether a single query-agnostic compressed visual memory shared across
all questions of a video (Mainline A) retains sufficient accuracy headroom over
existing blind baselines (Uniform, Cycle 1 Candidate) without losing heavily to
per-question selection (Option C).

Key counterfactual utility definitions for temporal segment ``g``:
  1. Label-free posterior distortion (primary A1/A2 signal):
         u_KL(g) = D_KL(p_teacher || p_{-g}) = sum_c p_teacher(c) log(p_teacher(c) / p_{-g}(c))
     where option probabilities are temperature-1 softmax after undoing cyclic
     option shifts. Does not touch ground-truth answers.
  2. Diagnostic ground-truth margin loss:
         u_GT(g) = M_teacher - M_{-g}
     where M = logit(answer) - max_{c != answer} logit(c).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory import eval_position_controls as epc
from research.visual_memory.eval_position_controls import LETTERS, base, digest, encode_video, load_dev32

DEV32_MANIFEST_SHA256 = "c2b2bedc4ae9e17e65db36066e99688f8af88ae3f87d5f84d83b543a3a4174cd"
DEFAULT_BUDGETS: tuple[int, ...] = (1900, 3800)


def segment_bounds(num_tgrids: int, num_segments: int = 16) -> list[tuple[int, int]]:
    """Split ``[0, num_tgrids)`` into ``num_segments`` contiguous ``[start, end)`` bounds."""
    if num_tgrids <= 0 or num_segments <= 0 or num_segments > num_tgrids:
        raise ValueError(f"Invalid segmentation: num_tgrids={num_tgrids}, num_segments={num_segments}")
    chunks = np.array_split(np.arange(num_tgrids, dtype=np.int64), num_segments)
    return [(int(c[0]), int(c[-1]) + 1) for c in chunks]


def option_probs(option_logits: dict[str, float], shift: int) -> np.ndarray:
    """Undo cyclic option shift and return temperature-1 probabilities over A/B/C/D."""
    z = np.roll(np.array([float(option_logits[k]) for k in LETTERS], dtype=np.float64), -int(shift))
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def canonical_margin(option_logits: dict[str, float], original_answer: str, shift: int) -> float:
    """Compute ``logit(answer) - max_{c != answer} logit(c)`` in canonical option order."""
    z = np.roll(np.array([float(option_logits[k]) for k in LETTERS], dtype=np.float64), -int(shift))
    ans_idx = LETTERS.index(str(original_answer).strip().upper())
    other_max = float(np.max([z[i] for i in range(4) if i != ans_idx]))
    return float(z[ans_idx] - other_max)


def counterfactual_utility(
    teacher_logits: dict[str, float],
    masked_logits: dict[str, float],
    original_answer: str,
    shift: int,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Return ``(u_kl, u_gt)`` measuring segment deletion impact."""
    p_t = np.clip(option_probs(teacher_logits, shift), eps, 1.0)
    p_m = np.clip(option_probs(masked_logits, shift), eps, 1.0)
    p_t = p_t / p_t.sum()
    p_m = p_m / p_m.sum()
    u_kl = float(np.sum(p_t * np.log(p_t / p_m)))
    u_gt = canonical_margin(teacher_logits, original_answer, shift) - canonical_margin(
        masked_logits, original_answer, shift
    )
    return u_kl, u_gt


def aggregate_shared_scores(per_question_scores: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Aggregate ``(Q, G)`` question utilities into a single shared ``(G,)`` video score vector.

    When ``normalize=True``, positive utility mass is L1-normalized per question before
    averaging so no single high-confidence question monopolizes the shared budget.
    """
    scores = np.asarray(per_question_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty score matrix, got {scores.shape}")
    pos = np.maximum(scores, 0.0)
    if normalize:
        sums = pos.sum(axis=1, keepdims=True)
        normed = np.divide(pos, sums, out=np.zeros_like(pos), where=sums > 0)
        return normed.mean(axis=0)
    return pos.mean(axis=0)


def uniform_indices(total_vis: int, cap: int) -> np.ndarray:
    """Deterministically select ``cap`` sorted unique visual token indices across ``total_vis``."""
    if cap <= 0 or total_vis <= 0:
        raise ValueError(f"Expected positive total_vis and cap, got {total_vis}, {cap}")
    if cap >= total_vis:
        return np.arange(total_vis, dtype=np.int64)
    idx = np.linspace(0, total_vis - 1, num=cap, dtype=np.int64)
    if len(np.unique(idx)) != cap:
        raise ValueError("Uniform index spacing failed uniqueness check")
    return idx


def allocate_tokens_from_scores(
    segment_scores: np.ndarray,
    tgrid_area: int,
    num_tgrids: int,
    cap: int,
    segments: Sequence[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Select exact ``cap`` sorted unique token indices prioritized by descending segment score."""
    if segments is None:
        segments = segment_bounds(num_tgrids, len(segment_scores))
    if len(segments) != len(segment_scores):
        raise ValueError("Segment score length mismatch")
    total_vis = num_tgrids * tgrid_area
    if cap >= total_vis:
        return np.arange(total_vis, dtype=np.int64)
    if cap <= 0 or tgrid_area <= 0:
        raise ValueError(f"Invalid cap={cap} or tgrid_area={tgrid_area}")

    order = sorted(range(len(segments)), key=lambda g: (-float(segment_scores[g]), g))
    chosen: list[np.ndarray] = []
    remaining = int(cap)
    for g in order:
        if remaining <= 0:
            break
        start_t, end_t = segments[g]
        seg_tokens = np.arange(start_t * tgrid_area, end_t * tgrid_area, dtype=np.int64)
        if len(seg_tokens) <= remaining:
            chosen.append(seg_tokens)
            remaining -= len(seg_tokens)
        else:
            pick = np.linspace(0, len(seg_tokens) - 1, num=remaining, dtype=np.int64)
            chosen.append(seg_tokens[pick])
            remaining = 0

    out = np.sort(np.concatenate(chosen))
    if len(out) != cap or len(np.unique(out)) != cap:
        raise ValueError(f"Allocated {len(out)} tokens instead of {cap}")
    return out


def build_arm_names(budgets: Sequence[int] = DEFAULT_BUDGETS) -> list[str]:
    arms = ["teacher"]
    for cap in budgets:
        arms.extend(
            [
                f"uniform_{cap}",
                f"cand_{cap}",
                f"a_oracle_kl_{cap}",
                f"c_oracle_kl_{cap}",
                f"a_oracle_gt_{cap}",
                f"c_oracle_gt_{cap}",
            ]
        )
    return arms


def apply_teacher_positions(pos: np.ndarray, visual: np.ndarray, teacher_mode: str) -> np.ndarray:
    """Apply controlled suffix positions (``orig`` or ``T33`` from E5/Run 44)."""
    end = int(np.flatnonzero(visual)[-1]) + 1
    if pos.shape != (3, 1, len(visual)) or end + 1 >= len(visual):
        raise ValueError("Unexpected mRoPE geometry")
    variant = pos.copy()
    if teacher_mode == "T33":
        variant[0, 0, end + 1 :] += 33
    elif teacher_mode != "orig":
        raise ValueError(f"Unsupported teacher_mode: {teacher_mode}")
    return variant


def summarize_a1(
    rows: list[dict[str, Any]],
    keys: Sequence[tuple[str, str]],
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    *,
    seed: int = 55,
    n_boot: int = 10000,
    min_headroom: float = 0.04,
    max_c_gap: float = 0.05,
) -> dict[str, Any]:
    """Summarize A1 accuracy, paired video-level bootstrap CIs, and A->C gate flags."""
    arms = build_arm_names(budgets)
    summary = epc.summarize(rows, keys, arms=arms, comparisons=[])

    paired: dict[tuple[str, str], dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        paired[(r["video_id"], r["question_id"])][(r["arm"], int(r["shift"]))] = r

    vids = sorted({v for v, _ in keys})
    draws = np.random.default_rng(seed).integers(len(vids), size=(n_boot, len(vids)))

    gates: dict[str, Any] = {}
    for cap in budgets:
        pairs = [
            ("a_oracle_kl_minus_cand", f"a_oracle_kl_{cap}", f"cand_{cap}"),
            ("a_oracle_kl_minus_uniform", f"a_oracle_kl_{cap}", f"uniform_{cap}"),
            ("c_oracle_kl_minus_a_oracle_kl", f"c_oracle_kl_{cap}", f"a_oracle_kl_{cap}"),
            ("a_oracle_gt_minus_cand", f"a_oracle_gt_{cap}", f"cand_{cap}"),
            ("a_oracle_gt_minus_uniform", f"a_oracle_gt_{cap}", f"uniform_{cap}"),
            ("c_oracle_gt_minus_a_oracle_gt", f"c_oracle_gt_{cap}", f"a_oracle_gt_{cap}"),
        ]
        cap_contrasts: dict[str, Any] = {}
        for cname, arm_a, arm_b in pairs:
            per_vid = []
            for v in vids:
                q_diffs = [
                    np.mean([paired[(v, q)][(arm_a, s)]["correct"] - paired[(v, q)][(arm_b, s)]["correct"] for s in range(4)])
                    for vid, q in keys
                    if vid == v
                ]
                per_vid.append(float(np.mean(q_diffs)))
            arr = np.array(per_vid, dtype=np.float64)
            cap_contrasts[cname] = {
                "delta": float(arr.mean()),
                "ci95": np.quantile(arr[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                "positive_videos": int((arr > 0).sum()),
            }

        best_blind_acc = max(summary["arms"][f"cand_{cap}"]["mean_accuracy"], summary["arms"][f"uniform_{cap}"]["mean_accuracy"])
        kl_headroom = summary["arms"][f"a_oracle_kl_{cap}"]["mean_accuracy"] - best_blind_acc
        kl_c_gap = cap_contrasts["c_oracle_kl_minus_a_oracle_kl"]["delta"]
        gt_headroom = summary["arms"][f"a_oracle_gt_{cap}"]["mean_accuracy"] - best_blind_acc
        gt_c_gap = cap_contrasts["c_oracle_gt_minus_a_oracle_gt"]["delta"]

        gates[str(cap)] = {
            "contrasts": cap_contrasts,
            "best_blind_accuracy": float(best_blind_acc),
            "kl_headroom_vs_best_blind": float(kl_headroom),
            "kl_c_minus_a_gap": float(kl_c_gap),
            "a_headroom_pass_kl": bool(kl_headroom >= min_headroom),
            "c_gap_triggered_kl": bool(kl_c_gap >= max_c_gap),
            "gate_pass_kl": bool(kl_headroom >= min_headroom and kl_c_gap < max_c_gap),
            "gt_headroom_vs_best_blind": float(gt_headroom),
            "gt_c_minus_a_gap": float(gt_c_gap),
            "a_headroom_pass_gt": bool(gt_headroom >= min_headroom),
            "c_gap_triggered_gt": bool(gt_c_gap >= max_c_gap),
        }

    summary["a1_gates"] = gates
    return summary


def evaluate_video(
    items: list[dict[str, Any]],
    model: Any,
    processor: Any,
    sub: dict[str, Any],
    option_ids: dict[str, int],
    audit_path: Path,
    *,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    num_segments: int = 16,
    teacher_mode: str = "orig",
    utility_shifts: int = 1,
    normalize_shared: bool = True,
):
    """Run leave-one-segment-out counterfactual scoring and evaluate A/C Oracles on one video."""
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub)
    n = int(len(feats))
    grids = int(grid[0, 0].item())
    tid = int(model.config.video_token_id)
    hw = base._infer_post_merge_hw(n, grid)
    if hw is None or grids * hw[0] * hw[1] != n:
        raise ValueError(f"Expected uniform grid geometry, got n={n}, grids={grids}, hw={hw}")
    area = int(hw[0] * hw[1])
    segs = segment_bounds(grids, num_segments)

    # Precompute Cycle 1 candidate banks once per video.
    cand_banks: dict[int, tuple[np.ndarray, Any]] = {}
    timestamps = base._build_timestamps_from_grid(n, grid)
    for cap in budgets:
        kept, merged = base._run_candidate_selection_and_merge(
            vis_feats=feats, timestamps=timestamps, spatial_hw=hw, num_tgrids=grids, cap=int(cap)
        )
        if len(np.unique(kept)) != int(cap):
            raise ValueError(f"Candidate budget mismatch for cap={cap}")
        cand_banks[int(cap)] = (np.sort(kept), merged)

    # Step 1: Build prompts/positions once per (question, shift) and compute full-teacher + LOO segment utilities.
    prompt_cache: dict[tuple[str, int], tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = {}
    teacher_logits_map: dict[tuple[str, int], dict[str, float]] = {}
    teacher_ms_map: dict[tuple[str, int], float] = {}
    q_u_kl = np.zeros((len(items), num_segments), dtype=np.float64)
    q_u_gt = np.zeros((len(items), num_segments), dtype=np.float64)

    for q_idx, item in enumerate(items):
        qid = str(item["question_id"])
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            shift = int(perm["shift"])
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor,
                tokenizer=processor.tokenizer,
                video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n,
                device=model.device,
            )
            raw = base._compute_video_rope_position_ids(
                sub["get_rope_index"],
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                video_grid_thw=grid,
                second_per_grid_ts=seconds,
                mm_token_type_ids=base._video_type_ids(ids, tid),
            ).cpu().numpy()
            visual = (ids[0] == tid).cpu().numpy()
            slots = np.flatnonzero(visual)
            if len(slots) != n:
                raise ValueError("Video slot count mismatch")
            pos = apply_teacher_positions(raw, visual, teacher_mode)
            prompt_cache[(qid, shift)] = (ids, visual, slots, pos)

            # Full teacher prefill (used as teacher arm & LOO baseline)
            full_mask = torch.ones(ids.shape[1], dtype=torch.bool, device=ids.device)
            t_logits, t_ms = base._run_lm_prefill_with_vis_embeds(
                submods=sub,
                input_ids=ids,
                video_tid=tid,
                vis_embeds=feats,
                keep_mask=full_mask,
                position_ids=torch.as_tensor(pos, device=ids.device),
                compact_pos=False,
                option_token_ids=option_ids,
            )
            teacher_logits_map[(qid, shift)] = t_logits
            teacher_ms_map[(qid, shift)] = t_ms

            if shift < utility_shifts:
                for g_idx, (st, ed) in enumerate(segs):
                    loo_keep = np.ones(ids.shape[1], dtype=bool)
                    drop_vis = np.arange(st * area, ed * area, dtype=np.int64)
                    loo_keep[slots[drop_vis]] = False
                    m_logits, _ = base._run_lm_prefill_with_vis_embeds(
                        submods=sub,
                        input_ids=ids,
                        video_tid=tid,
                        vis_embeds=feats,
                        keep_mask=torch.as_tensor(loo_keep, device=ids.device),
                        position_ids=torch.as_tensor(pos, device=ids.device),
                        compact_pos=False,
                        option_token_ids=option_ids,
                    )
                    u_kl, u_gt = counterfactual_utility(t_logits, m_logits, item["answer"], shift)
                    q_u_kl[q_idx, g_idx] += u_kl / utility_shifts
                    q_u_gt[q_idx, g_idx] += u_gt / utility_shifts

    shared_u_kl = aggregate_shared_scores(q_u_kl, normalize=normalize_shared)
    shared_u_gt = aggregate_shared_scores(q_u_gt, normalize=normalize_shared)

    # Step 2: Construct exact token index sets for shared & per-question arms, and evaluate all 4 shifts.
    shared_indices: dict[str, np.ndarray] = {"teacher": np.arange(n, dtype=np.int64)}
    per_q_indices: dict[str, dict[str, np.ndarray]] = {}
    for cap in budgets:
        c = int(cap)
        shared_indices[f"uniform_{c}"] = uniform_indices(n, c)
        shared_indices[f"cand_{c}"] = cand_banks[c][0]
        shared_indices[f"a_oracle_kl_{c}"] = allocate_tokens_from_scores(shared_u_kl, area, grids, c, segs)
        shared_indices[f"a_oracle_gt_{c}"] = allocate_tokens_from_scores(shared_u_gt, area, grids, c, segs)
        for q_idx, item in enumerate(items):
            qid = str(item["question_id"])
            per_q_indices.setdefault(qid, {})
            per_q_indices[qid][f"c_oracle_kl_{c}"] = allocate_tokens_from_scores(q_u_kl[q_idx], area, grids, c, segs)
            per_q_indices[qid][f"c_oracle_gt_{c}"] = allocate_tokens_from_scores(q_u_gt[q_idx], area, grids, c, segs)

    audit_payload: dict[str, Any] = {
        "grid": grid.cpu().numpy(),
        "segment_bounds": np.array(segs, dtype=np.int64),
        "q_u_kl": q_u_kl,
        "q_u_gt": q_u_gt,
        "shared_u_kl": shared_u_kl,
        "shared_u_gt": shared_u_gt,
        **{f"idx_{k}": v for k, v in shared_indices.items()},
    }
    for qid, qmap in per_q_indices.items():
        for k, v in qmap.items():
            audit_payload[f"idx_{qid}_{k}"] = v
    np.savez_compressed(audit_path, **audit_payload)

    rows: list[dict[str, Any]] = []
    for item in items:
        qid = str(item["question_id"])
        arm_inputs: dict[str, tuple[np.ndarray, Any]] = {}
        for k, idx in shared_indices.items():
            vis_bank = cand_banks[int(k.split("_")[-1])][1] if k.startswith("cand_") else feats
            arm_inputs[k] = (idx, vis_bank)
        for k, idx in per_q_indices[qid].items():
            arm_inputs[k] = (idx, feats)

        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            shift = int(perm["shift"])
            ids, visual, slots, pos = prompt_cache[(qid, shift)]
            for arm, (idx, vis_bank) in arm_inputs.items():
                keep = ~visual
                keep[slots[idx]] = True
                if arm == "teacher":
                    logits = teacher_logits_map[(qid, shift)]
                    ms = teacher_ms_map[(qid, shift)]
                else:
                    logits, ms = base._run_lm_prefill_with_vis_embeds(
                        submods=sub,
                        input_ids=ids,
                        video_tid=tid,
                        vis_embeds=vis_bank,
                        keep_mask=torch.as_tensor(keep, device=ids.device),
                        position_ids=torch.as_tensor(pos, device=ids.device),
                        compact_pos=False,
                        option_token_ids=option_ids,
                    )
                row = base._score_logits_record(
                    logits,
                    perm["answer"],
                    experiment=f"a1_{teacher_mode}",
                    arm=arm,
                    item=item,
                    extra=dict(
                        shift=shift,
                        original_answer=item["answer"],
                        kept_vis=len(idx),
                        index_sha256=digest(np.sort(idx)),
                        position_sha256=digest(pos[:, :, keep]),
                        prefill_ms=ms,
                    ),
                )
                if row["non_finite_logits"]:
                    raise ValueError(f"Non-finite logits for {qid} {arm}")
                row["original_pred"] = LETTERS[(LETTERS.index(row["pred"]) - shift) % 4]
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate A1: Shared vs. per-question Oracle headroom on dev32.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--num-segments", type=int, default=16)
    parser.add_argument("--teacher", choices=["orig", "T33"], default="orig")
    parser.add_argument("--utility-shifts", type=int, choices=[1, 4], default=1)
    parser.add_argument("--no-normalize-shared", action="store_true")
    args = parser.parse_args()

    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if manifest_sha != DEV32_MANIFEST_SHA256:
        raise ValueError(f"Gate A1 strictly requires dev32 manifest ({DEV32_MANIFEST_SHA256}), got {manifest_sha}")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups = load_dev32(args.manifest)
    keys = [(v, x["question_id"]) for v in sorted(groups) for x in groups[v]]
    arms = build_arm_names(args.budgets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        stage="a1",
        commit=base._git_head_short(base.REPO_ROOT),
        model=args.model_name,
        manifest_sha256=manifest_sha,
        budgets=list(args.budgets),
        num_segments=args.num_segments,
        teacher=args.teacher,
        utility_shifts=args.utility_shifts,
        normalize_shared=not args.no_normalize_shared,
        arms=arms,
        transformers=str(transformers.__version__),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    config = args.out_dir / "run.json"
    if config.exists() and json.loads(config.read_text(encoding="utf8")) != meta:
        raise ValueError("Changed configuration; use a fresh --out-dir")
    config.write_text(json.dumps(meta, indent=2), encoding="utf8")

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    ).eval()
    sub = base._resolve_qwen_vl_submodules(model)
    option_ids = {a: int(processor.tokenizer.encode(a, add_special_tokens=False)[-1]) for a in LETTERS}

    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for i, vid in enumerate(sorted(groups), 1):
            path = args.out_dir / f"video_{i:02d}.jsonl"
            if path.exists():
                batch = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
            else:
                batch = evaluate_video(
                    groups[vid],
                    model,
                    processor,
                    sub,
                    option_ids,
                    path.with_suffix(".npz"),
                    budgets=args.budgets,
                    num_segments=args.num_segments,
                    teacher_mode=args.teacher,
                    utility_shifts=args.utility_shifts,
                    normalize_shared=not args.no_normalize_shared,
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x) + "\n" for x in batch), encoding="utf8")
                tmp.replace(path)
            epc.summarize(batch, [k for k in keys if k[0] == vid], arms=arms, comparisons=[])
            rows.extend(batch)
            print(f"[{i}/{len(groups)}] {vid} {len(rows)}/{len(keys) * len(arms) * 4}", flush=True)

    report = summarize_a1(rows, keys, budgets=args.budgets)
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
