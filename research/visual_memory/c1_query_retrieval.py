"""Option C Gate C1: Bounded summary index over a full feature archive + causally debiased query-conditioned retrieval.

Implements Stage-1 bounded visual memory indexing (G=16 segment summaries plus
a uniform/candidate temporal backbone) and Stage-2 query-time segment retrieval
with Total Direct Effect (TDE) causal debiasing:

    s_causal(q, g) = s_raw(q, g) - alpha * s_null(g)

where s_null(g) is the query-agnostic similarity between segment summary g and
a neutral prompt ("Describe the main events in this video.") capturing hubness
and static visual-text confounder bias.

Evaluates two retrieval scorers (Layer-0 token embedding cosine vs. Layer-14
contextualized LM hidden-state cosine), pure vs. hybrid backbone+retrieval
allocation, and strict apples-to-apples comparison against Cycle 1 Candidate
at identical token budgets (1900 / 3800) and controlled positions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory import a1_oracle_headroom as a1
from research.visual_memory import eval_position_controls as epc
from research.visual_memory.eval_position_controls import LETTERS, base, digest, encode_video, load_dev32

NEUTRAL_QUERY = "Describe the main events in this video."
DEFAULT_BUDGETS: tuple[int, ...] = (1900, 3800)
ARM_STEMS: tuple[str, ...] = (
    "cand",
    "c_l0_raw",
    "c_l0_causal",
    "c_lm_raw_pure",
    "c_lm_causal_pure",
    "c_lm_raw_hyb",
    "c_lm_causal_hyb",
)


def causal_debias_scores(
    raw_scores: np.ndarray,
    null_scores: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Subtract query-agnostic confounder bias (TDE): ``s_causal = s_raw - alpha * s_null``."""
    raw = np.asarray(raw_scores, dtype=np.float64)
    null = np.asarray(null_scores, dtype=np.float64)
    if raw.shape != null.shape:
        raise ValueError(f"Shape mismatch between raw {raw.shape} and null {null.shape}")
    return raw - float(alpha) * null


def hybrid_allocate_tokens(
    segment_scores: np.ndarray,
    backbone_idx: np.ndarray,
    tgrid_area: int,
    num_tgrids: int,
    cap: int,
    backbone_ratio: float = 0.5,
    segments: Sequence[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Allocate ``cap`` sorted unique tokens combining global backbone + top-scoring segments.

    Reserves ``k_back = round(cap * backbone_ratio)`` evenly spaced anchors from
    ``backbone_idx`` to preserve global temporal coverage, then fills the remaining
    ``cap - k_back`` budget from segments in descending ``segment_scores`` order.
    """
    if not 0.0 <= backbone_ratio <= 1.0:
        raise ValueError(f"backbone_ratio must be in [0, 1], got {backbone_ratio}")
    if segments is None:
        segments = a1.segment_bounds(num_tgrids, len(segment_scores))
    if len(segments) != len(segment_scores):
        raise ValueError("Segment score length mismatch")
    total_vis = int(num_tgrids * tgrid_area)
    if cap >= total_vis:
        return np.arange(total_vis, dtype=np.int64)
    if cap <= 0 or tgrid_area <= 0:
        raise ValueError(f"Invalid cap={cap} or tgrid_area={tgrid_area}")

    backbone_sorted = np.unique(np.asarray(backbone_idx, dtype=np.int64))
    k_back = min(int(round(cap * backbone_ratio)), len(backbone_sorted), int(cap))
    if k_back > 0:
        pick_b = np.linspace(0, len(backbone_sorted) - 1, num=k_back, dtype=np.int64)
        back_chosen = backbone_sorted[pick_b]
    else:
        back_chosen = np.empty(0, dtype=np.int64)

    taken = np.zeros(total_vis, dtype=bool)
    taken[back_chosen] = True
    chosen: list[np.ndarray] = [back_chosen] if k_back > 0 else []
    remaining = int(cap) - k_back

    order = sorted(range(len(segments)), key=lambda g: (-float(segment_scores[g]), g))
    for g in order:
        if remaining <= 0:
            break
        start_t, end_t = segments[g]
        seg_tokens = np.arange(start_t * tgrid_area, end_t * tgrid_area, dtype=np.int64)
        avail = seg_tokens[~taken[seg_tokens]]
        if len(avail) == 0:
            continue
        if len(avail) <= remaining:
            chosen.append(avail)
            taken[avail] = True
            remaining -= len(avail)
        else:
            pick = np.linspace(0, len(avail) - 1, num=remaining, dtype=np.int64)
            sel = avail[pick]
            chosen.append(sel)
            taken[sel] = True
            remaining = 0

    out = np.sort(np.concatenate(chosen))
    if len(out) != cap or len(np.unique(out)) != cap:
        raise ValueError(f"Hybrid allocation produced {len(out)} tokens instead of {cap}")
    return out


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks (handling ties) without external dependencies."""
    arr = np.asarray(x, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(arr, dtype=np.float64)
    n = len(arr)
    i = 0
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Spearman rank correlation between two 1D arrays."""
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    ra_c = ra - ra.mean()
    rb_c = rb - rb.mean()
    denom = float(np.sqrt(np.sum(ra_c ** 2) * np.sum(rb_c ** 2)))
    return float(np.sum(ra_c * rb_c) / denom) if denom > 0.0 else 0.0


def retrieval_recall_vs_oracle(
    pred_scores: np.ndarray,
    oracle_scores: np.ndarray,
    top_k: int = 4,
) -> tuple[float, float]:
    """Return ``(top_k_recall, spearman_rho)`` against oracle counterfactual utilities."""
    pred = np.asarray(pred_scores, dtype=np.float64)
    oracle = np.asarray(oracle_scores, dtype=np.float64)
    if pred.shape != oracle.shape or pred.ndim != 1 or top_k <= 0:
        raise ValueError(f"Invalid shapes {pred.shape}, {oracle.shape} or top_k={top_k}")
    k = min(int(top_k), len(pred))
    top_pred = set(np.argsort(-pred, kind="mergesort")[:k].tolist())
    top_oracle = set(np.argsort(-oracle, kind="mergesort")[:k].tolist())
    recall = float(len(top_pred & top_oracle) / k)
    rho = spearman_rank_corr(pred, oracle)
    return recall, rho


def build_c1_arms(budgets: Sequence[int] = DEFAULT_BUDGETS) -> list[str]:
    return [f"{stem}_{cap}" for cap in budgets for stem in ARM_STEMS]


def summarize_c1(
    rows: list[dict[str, Any]],
    keys: Sequence[tuple[str, str]],
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    *,
    seed: int = 55,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Summarize C1 retrieval accuracy, overhead metrics, and paired bootstrap CIs."""
    arms = build_c1_arms(budgets)
    summary = epc.summarize(rows, keys, arms=arms, comparisons=[])

    paired: dict[tuple[str, str], dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        paired[(r["video_id"], r["question_id"])][(r["arm"], int(r["shift"]))] = r
        by_arm[r["arm"]].append(r)

    overhead = {
        arm: {
            "mean_retrieval_ms": float(np.mean([x.get("retrieval_ms", 0.0) for x in by_arm[arm]])),
            "mean_prefill_ms": float(np.mean([x.get("prefill_ms", 0.0) for x in by_arm[arm]])),
            "mean_archive_bytes": float(np.mean([x["archive_bytes"] for x in by_arm[arm]])),
            "mean_index_bytes": float(np.mean([x.get("index_bytes", 0) for x in by_arm[arm]])),
        }
        for arm in arms
    }

    vids = sorted({v for v, _ in keys})
    draws = np.random.default_rng(seed).integers(len(vids), size=(n_boot, len(vids)))

    contrasts: dict[str, Any] = {}
    for cap in budgets:
        pairs = [
            (f"c_l0_raw_{cap}_minus_cand_{cap}", f"c_l0_raw_{cap}", f"cand_{cap}"),
            (f"c_l0_causal_{cap}_minus_cand_{cap}", f"c_l0_causal_{cap}", f"cand_{cap}"),
            (f"c_lm_raw_pure_{cap}_minus_cand_{cap}", f"c_lm_raw_pure_{cap}", f"cand_{cap}"),
            (f"c_lm_causal_pure_{cap}_minus_cand_{cap}", f"c_lm_causal_pure_{cap}", f"cand_{cap}"),
            (f"c_lm_raw_hyb_{cap}_minus_cand_{cap}", f"c_lm_raw_hyb_{cap}", f"cand_{cap}"),
            (f"c_lm_causal_hyb_{cap}_minus_cand_{cap}", f"c_lm_causal_hyb_{cap}", f"cand_{cap}"),
            (f"c_lm_causal_pure_{cap}_minus_raw_pure_{cap}", f"c_lm_causal_pure_{cap}", f"c_lm_raw_pure_{cap}"),
            (f"c_lm_causal_hyb_{cap}_minus_raw_hyb_{cap}", f"c_lm_causal_hyb_{cap}", f"c_lm_raw_hyb_{cap}"),
        ]
        cap_dict: dict[str, Any] = {}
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
            cap_dict[cname] = {
                "delta": float(arr.mean()),
                "ci95": np.quantile(arr[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                "positive_videos": int((arr > 0).sum()),
            }
        contrasts[str(cap)] = cap_dict

    summary["overhead"] = overhead
    summary["c1_contrasts"] = contrasts
    return summary


def _encode_probe_scores(
    sub: dict[str, Any],
    tokenizer: Any,
    summary_feats: Any,
    prompt_text: str,
    probe_layer: int,
    device: Any,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Layer-0 token cosine and Layer-``probe_layer`` contextualized cosine scores.

    Uses a short (~50-token) ``[segment_summaries, prompt_tokens]`` forward pass with
    ``use_cache=False, output_hidden_states=True`` which is safe under SDPA.
    """
    import torch
    import torch.nn.functional as F

    has_cuda = bool(torch.cuda.is_available())
    if has_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    q_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if not q_ids:
        raise ValueError("Empty question token IDs")
    q_tensor = torch.tensor([q_ids], dtype=torch.long, device=device)
    q_embeds = sub["embed_tokens"](q_tensor)  # (1, L_q, D)

    # Layer-0 static cosine between pooled query embedding and each segment summary
    s_norm = F.normalize(summary_feats.float(), dim=-1)  # (G, D)
    q_l0 = F.normalize(q_embeds[0].float().mean(dim=0, keepdim=True), dim=-1)  # (1, D)
    l0_scores = (s_norm @ q_l0.squeeze(0)).detach().cpu().numpy()

    # Contextualized probe at layer ``probe_layer`` over compact [G, L_q] sequence
    vis_prefix = summary_feats.unsqueeze(0).to(device=device, dtype=q_embeds.dtype)
    inputs_embeds = torch.cat([vis_prefix, q_embeds], dim=1)
    attn_mask = torch.ones((1, int(inputs_embeds.shape[1])), dtype=torch.long, device=device)
    lm_out = sub["language_model"](
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = lm_out.hidden_states[probe_layer][0].float()
    g = int(summary_feats.shape[0])
    v_h = F.normalize(hidden[:g], dim=-1)
    q_h = F.normalize(hidden[g:].mean(dim=0), dim=-1)
    lm_scores = (v_h @ q_h).detach().cpu().numpy()

    if has_cuda:
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return l0_scores, lm_scores, ms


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
    probe_layer: int = 14,
    backbone_ratio: float = 0.5,
    causal_alpha: float = 1.0,
    merge_threshold: float = 0.5,
    disable_merge: bool = False,
):
    """Run C1 bounded-memory indexing & causally debiased retrieval on one dev32 video."""
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub)
    n = int(len(feats))
    grids = int(grid[0, 0].item())
    tid = int(model.config.video_token_id)
    hw = base._infer_post_merge_hw(n, grid)
    if hw is None or grids * hw[0] * hw[1] != n:
        raise ValueError(f"Expected uniform grid geometry, got n={n}, grids={grids}, hw={hw}")
    area = int(hw[0] * hw[1])
    segs = a1.segment_bounds(grids, num_segments)

    # Stage 1: Build compact G-segment summary index + baseline candidate banks
    summary_list = [feats[st * area : ed * area].mean(dim=0) for st, ed in segs]
    summary_feats = torch.stack(summary_list, dim=0)  # (G, D)
    index_bytes = int(summary_feats.numel() * summary_feats.element_size())

    timestamps = base._build_timestamps_from_grid(n, grid)
    cand_banks: dict[int, tuple[np.ndarray, Any]] = {}
    for cap in budgets:
        kept, merged = base._run_candidate_selection_and_merge(
            vis_feats=feats,
            timestamps=timestamps,
            spatial_hw=hw,
            num_tgrids=grids,
            cap=int(cap),
            merge_threshold=merge_threshold,
        )
        if len(np.unique(kept)) != int(cap):
            raise ValueError(f"Candidate budget mismatch for cap={cap}")
        cand_banks[int(cap)] = (np.sort(kept), merged)

    # Query-agnostic neutral baseline scores for causal debiasing (computed once per video)
    null_l0, null_lm, null_ms = _encode_probe_scores(
        sub, processor.tokenizer, summary_feats, NEUTRAL_QUERY, probe_layer, model.device
    )

    # Stage 2: Score segments per question, allocate tokens, apply intra-tgrid merge, and evaluate 4 shifts
    audit_payload: dict[str, Any] = {
        "grid": grid.cpu().numpy(),
        "segment_bounds": np.array(segs, dtype=np.int64),
        "null_l0": null_l0,
        "null_lm": null_lm,
        "index_bytes": np.array([index_bytes], dtype=np.int64),
    }
    rows: list[dict[str, Any]] = []

    for item in items:
        qid = str(item["question_id"])
        raw_l0, raw_lm, q_ms = _encode_probe_scores(
            sub, processor.tokenizer, summary_feats, item["question"], probe_layer, model.device
        )
        causal_l0 = causal_debias_scores(raw_l0, null_l0, alpha=causal_alpha)
        causal_lm = causal_debias_scores(raw_lm, null_lm, alpha=causal_alpha)
        audit_payload[f"{qid}_raw_l0"] = raw_l0
        audit_payload[f"{qid}_causal_l0"] = causal_l0
        audit_payload[f"{qid}_raw_lm"] = raw_lm
        audit_payload[f"{qid}_causal_lm"] = causal_lm

        arm_inputs: dict[str, tuple[np.ndarray, Any, float, int]] = {}
        for cap in budgets:
            c = int(cap)
            cand_idx, cand_merged = cand_banks[c]
            arm_inputs[f"cand_{c}"] = (cand_idx, cand_merged, 0.0, 0)

            plans = {
                f"c_l0_raw_{c}": (a1.allocate_tokens_from_scores(raw_l0, area, grids, c, segs), q_ms),
                f"c_l0_causal_{c}": (a1.allocate_tokens_from_scores(causal_l0, area, grids, c, segs), q_ms + null_ms),
                f"c_lm_raw_pure_{c}": (a1.allocate_tokens_from_scores(raw_lm, area, grids, c, segs), q_ms),
                f"c_lm_causal_pure_{c}": (a1.allocate_tokens_from_scores(causal_lm, area, grids, c, segs), q_ms + null_ms),
                f"c_lm_raw_hyb_{c}": (
                    hybrid_allocate_tokens(raw_lm, cand_idx, area, grids, c, backbone_ratio, segs),
                    q_ms,
                ),
                f"c_lm_causal_hyb_{c}": (
                    hybrid_allocate_tokens(causal_lm, cand_idx, area, grids, c, backbone_ratio, segs),
                    q_ms + null_ms,
                ),
            }
            for arm_name, (idx, ret_ms) in plans.items():
                audit_payload[f"idx_{qid}_{arm_name}"] = idx
                if disable_merge:
                    vis_bank = feats
                else:
                    kt = torch.as_tensor(idx, device=feats.device, dtype=torch.long)
                    pooled, _, _ = base.merge_dropped_into_kept_intra_tgrid_torch(
                        feats, kt, grids, merge_threshold=merge_threshold
                    )
                    vis_bank = feats.clone()
                    vis_bank[kt] = pooled.to(feats.dtype)
                arm_inputs[arm_name] = (idx, vis_bank, float(ret_ms), index_bytes)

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
            if len(slots) != n:
                raise ValueError("Video slot count mismatch")
            pos = a1.apply_teacher_positions(raw_pos, visual, teacher_mode)

            for arm_name, (idx, vis_bank, ret_ms, ibytes) in arm_inputs.items():
                keep = ~visual
                keep[slots[idx]] = True
                logits, prefill_ms = base._run_lm_prefill_with_vis_embeds(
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
                    experiment=f"c1_{teacher_mode}",
                    arm=arm_name,
                    item=item,
                    extra=dict(
                        shift=shift,
                        original_answer=item["answer"],
                        kept_vis=len(idx),
                        index_sha256=digest(np.sort(idx)),
                        position_sha256=digest(pos[:, :, keep]),
                        prefill_ms=prefill_ms,
                        retrieval_ms=ret_ms,
                        index_bytes=ibytes,
                        archive_bytes=feats.numel() * feats.element_size() if ibytes else 0,
                    ),
                )
                if row["non_finite_logits"]:
                    raise ValueError(f"Non-finite logits for {qid} {arm_name}")
                row["original_pred"] = LETTERS[(LETTERS.index(row["pred"]) - shift) % 4]
                rows.append(row)

    np.savez_compressed(audit_path, **audit_payload)
    return rows


def audit_oracle_recall(c1_dir: Path, a1_dir: Path, groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compare C1 retrieval segment scores against A1 saved ``q_u_gt`` oracle utilities."""
    scorers = ("raw_l0", "causal_l0", "raw_lm", "causal_lm")
    recalls: dict[str, list[float]] = defaultdict(list)
    rhos: dict[str, list[float]] = defaultdict(list)
    for i, vid in enumerate(sorted(groups), 1):
        c1_npz = c1_dir / f"video_{i:02d}.npz"
        a1_npz = a1_dir / f"video_{i:02d}.npz"
        if not c1_npz.exists() or not a1_npz.exists():
            continue
        with np.load(c1_npz) as zc, np.load(a1_npz) as za:
            q_u_gt = za["q_u_gt"]
            for q_idx, item in enumerate(groups[vid]):
                qid = str(item["question_id"])
                for sc in scorers:
                    r, rho = retrieval_recall_vs_oracle(zc[f"{qid}_{sc}"], q_u_gt[q_idx], top_k=4)
                    recalls[sc].append(r)
                    rhos[sc].append(rho)
    return {
        sc: {
            "top4_recall_vs_u_gt": float(np.mean(recalls[sc])) if recalls[sc] else 0.0,
            "spearman_vs_u_gt": float(np.mean(rhos[sc])) if rhos[sc] else 0.0,
        }
        for sc in scorers
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Option C Gate C1: causally debiased query retrieval on dev32.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--num-segments", type=int, default=16)
    parser.add_argument("--teacher", choices=["orig", "T33"], default="orig")
    parser.add_argument("--probe-layer", type=int, default=14)
    parser.add_argument("--backbone-ratio", type=float, default=0.5)
    parser.add_argument("--causal-alpha", type=float, default=1.0)
    parser.add_argument("--disable-merge", action="store_true")
    parser.add_argument("--a1-dir", type=Path, default=None)
    args = parser.parse_args()

    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if manifest_sha != a1.DEV32_MANIFEST_SHA256:
        raise ValueError(f"Gate C1 requires dev32 manifest ({a1.DEV32_MANIFEST_SHA256}), got {manifest_sha}")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups = load_dev32(args.manifest)
    keys = [(v, x["question_id"]) for v in sorted(groups) for x in groups[v]]
    arms = build_c1_arms(args.budgets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        stage="c1",
        commit=base._git_head_short(base.REPO_ROOT),
        model=args.model_name,
        manifest_sha256=manifest_sha,
        budgets=list(args.budgets),
        num_segments=args.num_segments,
        teacher=args.teacher,
        probe_layer=args.probe_layer,
        backbone_ratio=args.backbone_ratio,
        causal_alpha=args.causal_alpha,
        disable_merge=args.disable_merge,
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
                    probe_layer=args.probe_layer,
                    backbone_ratio=args.backbone_ratio,
                    causal_alpha=args.causal_alpha,
                    disable_merge=args.disable_merge,
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x) + "\n" for x in batch), encoding="utf8")
                tmp.replace(path)
            epc.summarize(batch, [k for k in keys if k[0] == vid], arms=arms, comparisons=[])
            rows.extend(batch)
            print(f"[{i}/{len(groups)}] {vid} {len(rows)}/{len(keys) * len(arms) * 4}", flush=True)

    report = summarize_c1(rows, keys, budgets=args.budgets)
    if args.a1_dir is not None and args.a1_dir.exists():
        report["oracle_alignment"] = audit_oracle_recall(args.out_dir, args.a1_dir, groups)
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
