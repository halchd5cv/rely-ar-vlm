"""Cloud GPU verification suite for Experiments E2-E4 on the E1 flip subset.

Runs causal interventions on the 18 dev videos / 25 flip questions (9 F1->C0
and 16 F0->C1) identified by Experiment E1, caching ViT visual features once
per video:
  - E2a: Monotonic budget ladder (cap = 480, 950, 1900, 3800, 7680, Full)
  - E2b: 8-segment (64f) temporal window isolation + progressive distractors
  - E3:  Spurious-gain controls (text_only, mismatched_video, 4x cyclic
         option permutations on Full512 & Cand1900, 5-seed matched-K random)
  - E4a: Sparse 512f mRoPE vs compacted consecutive mRoPE at cap1900
  - E4b: Best segment vs static-repeat padding to total_vis vs Full512
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local CPU envs without PyTorch
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.analyze_dev32_failures import compute_gt_margin  # noqa: E402
from research.visual_memory.analyze_compression_flips import compute_top1_top2_gap  # noqa: E402
from research.visual_memory.cloud_vlm import (  # noqa: E402
    OPTION_LETTERS,
    _resolve_qwen_vl_submodules,
    _sanitize_json_value,
    _unwrap_visual_features,
    build_mcqa_prompt,
    extract_option_choice,
)
from research.visual_memory.eval_fluxmem import (  # noqa: E402
    _compute_video_rope_position_ids,
    _git_head_short,
)
from research.visual_memory.eval_native_videos import (  # noqa: E402
    _build_timestamps_from_grid,
    _infer_post_merge_hw,
    merge_dropped_into_kept_intra_tgrid_np,
    merge_dropped_into_kept_intra_tgrid_torch,
)
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402
from research.visual_memory.run_probes import select_streaming_zero_probe  # noqa: E402

DEFAULT_SUBSET_JSON = (
    REPO_ROOT / "research/results/baselines_2026/dev32_compression_flips_e1/e2_e4_diagnostic_subset.json"
)
DEFAULT_BUDGET_CAPS: tuple[int | None, ...] = (480, 950, 1900, 3800, 7680, None)
_OPT_PREFIX_RE = re.compile(r"^[A-Da-d][\.\:\)]\s*")


def load_flip_subset(subset_json: Path, manifest_path: Path) -> list[dict[str, Any]]:
    """Filters ``manifest_path`` to the exact E1 flip subset, preserving E1 tags."""
    if not subset_json.is_file():
        raise FileNotFoundError(f"Subset JSON not found: {subset_json}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest JSONL not found: {manifest_path}")

    subset_data = json.loads(subset_json.read_text(encoding="utf-8"))
    meta_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for q in subset_data.get("questions", []):
        key = (str(q["video_id"]), str(q["question_id"]))
        meta_by_key[key] = q
    if not meta_by_key:
        raise ValueError(f"No questions found in {subset_json}")

    raw_items = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matched: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in raw_items:
        vid = str(row.get("video_id") or row.get("videoID") or "").strip()
        qid = str(row.get("question_id") or row.get("id") or "").strip()
        key = (vid, qid)
        if key in meta_by_key:
            if key in seen:
                raise ValueError(f"Duplicate key {key} in {manifest_path}")
            seen.add(key)
            enriched = dict(row)
            enriched["quadrant"] = str(meta_by_key[key]["quadrant"])
            enriched["subgroup_128_512"] = str(meta_by_key[key]["subgroup_128_512"])
            matched.append(enriched)

    missing = sorted(set(meta_by_key.keys()) - seen)
    if missing:
        raise ValueError(f"Missing {len(missing)} subset keys in {manifest_path}: {missing[:5]}")
    return matched


def _strip_option_prefix(text: str) -> str:
    return _OPT_PREFIX_RE.sub("", str(text).strip())


def build_cyclic_option_permutations(
    options: Sequence[str],
    answer: str,
) -> list[dict[str, Any]]:
    """Builds 4 cyclic option shifts (0..3), updating both option labels and answer."""
    if len(options) != 4:
        raise ValueError(f"Expected 4 options, got {len(options)}")
    ans = str(answer).strip().upper()
    if ans not in OPTION_LETTERS:
        raise ValueError(f"Unexpected answer letter {answer!r}")
    ans_idx = OPTION_LETTERS.index(ans)
    bare = [_strip_option_prefix(o) for o in options]

    perms: list[dict[str, Any]] = []
    for shift in range(4):
        # Position i receives old option (i - shift) % 4; old ans_idx moves to (ans_idx + shift) % 4.
        new_opts = [f"{OPTION_LETTERS[i]}. {bare[(i - shift) % 4]}" for i in range(4)]
        new_ans = OPTION_LETTERS[(ans_idx + shift) % 4]
        perms.append({"shift": shift, "options": new_opts, "answer": new_ans})
    return perms


def build_temporal_segment_indices(
    total_vis: int,
    num_tgrids: int,
    num_segments: int = 8,
) -> list[np.ndarray]:
    """Partitions ``num_tgrids`` into contiguous segments and returns token indices."""
    n_vis = int(total_vis)
    t_cnt = int(num_tgrids)
    n_seg = int(num_segments)
    if n_vis <= 0 or t_cnt <= 0 or n_seg <= 0:
        raise ValueError(f"Invalid arguments: total_vis={n_vis}, num_tgrids={t_cnt}, num_segments={n_seg}")
    if n_vis % t_cnt != 0:
        raise ValueError(f"total_vis ({n_vis}) must be divisible by num_tgrids ({t_cnt})")
    per_grid = n_vis // t_cnt
    eff_seg = min(n_seg, t_cnt)
    tgrid_groups = np.array_split(np.arange(t_cnt, dtype=np.int64), eff_seg)

    segments: list[np.ndarray] = []
    for tg_arr in tgrid_groups:
        start = int(tg_arr[0]) * per_grid
        end = (int(tg_arr[-1]) + 1) * per_grid
        segments.append(np.arange(start, end, dtype=np.int64))
    return segments


def build_progressive_distractor_indices(
    segment_indices: Sequence[np.ndarray],
    best_seg_id: int,
    add_counts: Sequence[int] = (0, 1, 3, 7),
) -> list[tuple[int, np.ndarray]]:
    """Combines ``best_seg_id`` with ``0/1/3/7`` other segments in deterministic order."""
    n_seg = len(segment_indices)
    if not (0 <= int(best_seg_id) < n_seg):
        raise IndexError(f"best_seg_id={best_seg_id} out of range [0, {n_seg})")

    other_ids = [i for i in range(n_seg) if i != int(best_seg_id)]
    # Deterministic spread across remaining segments
    ordered_others: list[int] = []
    if other_ids:
        used: set[int] = set()
        step_order = sorted(
            other_ids,
            key=lambda idx: (-abs(idx - int(best_seg_id)), idx),
        )
        for idx in step_order:
            if idx not in used:
                ordered_others.append(idx)
                used.add(idx)

    out: list[tuple[int, np.ndarray]] = []
    for k_add in add_counts:
        take = min(int(k_add), len(ordered_others))
        chosen_segs = sorted([int(best_seg_id)] + ordered_others[:take])
        merged = np.sort(np.concatenate([segment_indices[s] for s in chosen_segs])).astype(np.int64)
        out.append((take, merged))
    return out


def window_controls(segs, best_seg_id, video_id):
    """Only the best arm uses the label. Other anchors are fixed per video."""
    seed = int.from_bytes(hashlib.sha256(video_id.encode()).digest()[:8], "little")
    random_id = int(np.random.default_rng(seed).integers(len(segs)))
    for name, anchor in (("best", best_seg_id), ("fixed", 0), ("random", random_id)):
        for added, indices in build_progressive_distractor_indices(segs, anchor, (0, 1, 3, 7)):
            yield f"{name}_plus_{added}", anchor, indices


def nested_grid_controls(total_vis, num_tgrids):
    """Subsample complete post-ViT grids without re-encoding or changing positions."""
    grids = np.arange(total_vis, dtype=np.int64).reshape(num_tgrids, -1)
    for stride in (8, 4, 2, 1):
        yield f"grid_stride_{stride}", grids[::stride].reshape(-1)


def donor_padding(source, donor, keep):
    """Map the donor sequence to the target length, retaining the original segment."""
    idx = np.arange(len(source)) * len(donor) // len(source)
    padded = donor[idx]
    padded[keep] = source[keep]
    return padded


def select_matched_k_random_indices(total_vis: int, budget: int, seed: int) -> np.ndarray:
    """Selects ``min(total_vis, budget)`` sorted random indices for a fixed seed."""
    n = int(total_vis)
    k = max(0, min(n, int(budget)))
    if k == 0 or n <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n, size=k, replace=False)).astype(np.int64)


def compact_visual_position_ids(
    position_ids: Any,
    vis_mask: Any,
    keep_mask: Any,
) -> Any:
    """Slices ``position_ids`` by ``keep_mask`` and compacts kept visual temporal IDs.

    Preserves each kept visual token's ``(H, W)`` spatial coordinates, remaps kept
    temporal coordinates to consecutive integers starting at the original ``vis_start``
    coordinate, and shifts post-visual text positions to follow immediately after.
    Supports both 3D mRoPE ``(3, B, L)`` and 2D ``(B, L)`` in NumPy or PyTorch.
    """
    is_torch = hasattr(position_ids, "detach")
    if is_torch:
        import torch as _torch

        pos_np = position_ids.detach().cpu().numpy()
        vm_np = vis_mask.detach().cpu().numpy().astype(bool)
        km_np = keep_mask.detach().cpu().numpy().astype(bool)
        out_np = compact_visual_position_ids(pos_np, vm_np, km_np)
        return _torch.as_tensor(out_np, device=position_ids.device, dtype=position_ids.dtype)

    pos = np.asarray(position_ids)
    vm = np.asarray(vis_mask, dtype=bool).reshape(-1)
    km = np.asarray(keep_mask, dtype=bool).reshape(-1)
    if pos.ndim == 2:
        sliced = pos[:, km].copy()
        seq_len = sliced.shape[1]
        return np.broadcast_to(np.arange(seq_len, dtype=pos.dtype)[None, :], sliced.shape).copy()
    if pos.ndim != 3:
        raise ValueError(f"Unsupported position_ids ndim={pos.ndim}")

    sliced = pos[:, :, km].copy()
    kept_vis_mask = vm[km]
    vis_orig_idx = np.flatnonzero(vm)
    kept_vis_idx = np.flatnonzero(kept_vis_mask)
    if vis_orig_idx.size == 0 or kept_vis_idx.size == 0:
        return sliced

    vis_start_t = int(pos[0, 0, vis_orig_idx[0]])
    orig_t_vals = sliced[0, 0, kept_vis_idx]
    _, inverse = np.unique(orig_t_vals, return_inverse=True)
    new_vis_t = vis_start_t + inverse.astype(pos.dtype)
    sliced[:, 0, kept_vis_idx] = sliced[:, 0, kept_vis_idx]  # no-op clarity
    for b in range(sliced.shape[1]):
        sliced[0, b, kept_vis_idx] = new_vis_t

    last_kept_vis_pos = int(kept_vis_idx[-1])
    post_text_idx = np.arange(last_kept_vis_pos + 1, sliced.shape[2], dtype=np.int64)
    if post_text_idx.size > 0:
        old_post_start = int(sliced[0, 0, post_text_idx[0]])
        new_post_start = int(new_vis_t.max()) + 1
        delta = new_post_start - old_post_start
        if delta != 0:
            sliced[:, :, post_text_idx] += delta
    return sliced


def _score_logits_record(
    raw_logits: dict[str, float],
    answer: str,
    *,
    experiment: str,
    arm: str,
    item: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    non_finite = not all(np.isfinite(float(v)) for v in raw_logits.values())
    if non_finite:
        pred = "INVALID"
        entropy = float("nan")
    else:
        pred, entropy = extract_option_choice(raw_logits)
    ans = str(answer).strip().upper()
    correct = int(not non_finite and pred == ans)
    rec: dict[str, Any] = {
        "experiment": experiment,
        "arm": arm,
        "video_id": str(item["video_id"]),
        "question_id": str(item["question_id"]),
        "quadrant": str(item.get("quadrant", "unknown")),
        "subgroup_128_512": str(item.get("subgroup_128_512", "unknown")),
        "task_type": str(item.get("task_type", "unknown")),
        "answer": ans,
        "pred": pred,
        "correct": correct,
        "non_finite_logits": bool(non_finite),
        "option_logits": _sanitize_json_value(raw_logits),
        "option_entropy": _sanitize_json_value(entropy),
        "gt_margin": compute_gt_margin(raw_logits, ans) if not non_finite else None,
        "top12_gap": compute_top1_top2_gap(raw_logits) if not non_finite else None,
    }
    if extra:
        rec.update(extra)
    return _sanitize_json_value(rec)


def _dry_run_logits_for_arm(item: dict[str, Any], arm: str, kept_vis: int, total_vis: int, answer: str) -> dict[str, float]:
    """Deterministic synthetic 4-option logits for CPU dry-run testing."""
    seed_str = f"{item['video_id']}|{item['question_id']}|{arm}|{kept_vis}|{total_vis}|{answer}"
    digest = hashlib.sha256(seed_str.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    base = rng.normal(loc=22.0, scale=0.8, size=4)
    # Bias answer slightly higher when compressed around ~1900 in dry-run
    ans_idx = OPTION_LETTERS.index(answer)
    if 0 < kept_vis <= 3800:
        base[ans_idx] += 1.2
    return {OPTION_LETTERS[i]: float(base[i]) for i in range(4)}


def _video_type_ids(input_ids, video_tid):
    """Qwen2.5-VL video-only prompts use 0 for text and 2 for video patches."""
    return (input_ids == video_tid) * 2


def _build_prompt_ids_from_video_meta(
    *,
    processor: Any,
    tokenizer: Any,
    video_tid: int,
    prompt_text: str,
    total_vis: int,
    device: Any,
) -> Any:
    """Constructs ``input_ids`` for a new prompt without re-decoding 512 PIL frames."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": []},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    tok_ids = tokenizer.encode(chat_text, add_special_tokens=False)
    v_positions = [i for i, tid in enumerate(tok_ids) if int(tid) == int(video_tid)]
    if len(v_positions) != 1:
        raise RuntimeError(f"Expected 1 video placeholder token in chat_text, found {len(v_positions)}")
    vp = v_positions[0]
    expanded = tok_ids[:vp] + [int(video_tid)] * int(total_vis) + tok_ids[vp + 1 :]
    return torch.tensor([expanded], dtype=torch.long, device=device)


def _run_lm_prefill_with_vis_embeds(
    *,
    submods: dict[str, Any],
    input_ids: Any,
    video_tid: int,
    vis_embeds: Any,
    keep_mask: Any,
    position_ids: Any,
    compact_pos: bool,
    option_token_ids: dict[str, int],
) -> tuple[dict[str, float], float]:
    """Runs LM prefill given full ``input_ids``, full ``vis_embeds``, and ``keep_mask``."""
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    vis_mask = input_ids[0] == int(video_tid)
    full_embeds = submods["embed_tokens"](input_ids).clone()
    full_embeds[0, vis_mask] = vis_embeds.to(device=full_embeds.device, dtype=full_embeds.dtype)

    comp_embeds = full_embeds[:, keep_mask, :]
    comp_attn = torch.ones((1, int(comp_embeds.shape[1])), device=comp_embeds.device, dtype=torch.long)
    if compact_pos:
        comp_pos = compact_visual_position_ids(position_ids, vis_mask, keep_mask)
    else:
        comp_pos = position_ids[:, :, keep_mask] if position_ids.ndim == 3 else position_ids[:, keep_mask]

    if has_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    lm_out = submods["language_model"](
        inputs_embeds=comp_embeds,
        attention_mask=comp_attn,
        position_ids=comp_pos,
        use_cache=False,
    )
    last_hidden = lm_out.last_hidden_state[:, -1:, :]
    logits = submods["lm_head"](last_hidden)[0, -1, :]
    if has_cuda:
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    opt_logits = {
        letter: float(logits[tok_id].detach().cpu().item())
        for letter, tok_id in option_token_ids.items()
    }
    return opt_logits, prefill_ms


def _run_lm_with_replaced_vis(
    *,
    submods: dict[str, Any],
    prompt_input_ids: Any,
    video_tid: int,
    new_vis_embeds: Any,
    new_vis_pos: Any,
    orig_full_pos: Any,
    option_token_ids: dict[str, int],
) -> tuple[dict[str, float], float]:
    """Splices a different-length visual embedding tensor & position_ids into a prompt."""
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    vis_positions = torch.nonzero(prompt_input_ids[0] == int(video_tid), as_tuple=True)[0]
    v_start = int(vis_positions[0].item())
    v_end = int(vis_positions[-1].item()) + 1

    pre_embeds = submods["embed_tokens"](prompt_input_ids[:, :v_start])
    post_embeds = submods["embed_tokens"](prompt_input_ids[:, v_end:])
    vis_part = new_vis_embeds.unsqueeze(0).to(device=pre_embeds.device, dtype=pre_embeds.dtype)
    comp_embeds = torch.cat([pre_embeds, vis_part, post_embeds], dim=1)
    comp_attn = torch.ones((1, int(comp_embeds.shape[1])), device=comp_embeds.device, dtype=torch.long)

    pre_pos = orig_full_pos[:, :, :v_start]
    post_pos = orig_full_pos[:, :, v_end:].clone()
    vis_p = new_vis_pos.to(device=orig_full_pos.device, dtype=orig_full_pos.dtype).clone()
    if vis_p.shape[2] > 0:
        vis_p[0] = vis_p[0] + (v_start - int(vis_p[0, 0, 0].item()))
    if post_pos.shape[2] > 0 and vis_p.shape[2] > 0:
        old_post_start = int(post_pos[0, 0, 0].item())
        new_post_start = int(vis_p[0, 0, -1].item()) + 1
        post_pos = post_pos + (new_post_start - old_post_start)
    comp_pos = torch.cat([pre_pos, vis_p, post_pos], dim=2)

    if has_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    lm_out = submods["language_model"](
        inputs_embeds=comp_embeds,
        attention_mask=comp_attn,
        position_ids=comp_pos,
        use_cache=False,
    )
    last_hidden = lm_out.last_hidden_state[:, -1:, :]
    logits = submods["lm_head"](last_hidden)[0, -1, :]
    if has_cuda:
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    opt_logits = {
        letter: float(logits[tok_id].detach().cpu().item())
        for letter, tok_id in option_token_ids.items()
    }
    return opt_logits, prefill_ms


def _run_candidate_selection_and_merge(
    *,
    vis_feats: Any,
    timestamps: np.ndarray,
    spatial_hw: tuple[int, int] | None,
    num_tgrids: int,
    cap: int | None,
    merge_threshold: float = 0.5,
) -> tuple[np.ndarray, Any]:
    """Runs StreamingZeroProbe (spatial2x2 + merge_only) and returns (kept_idx_np, merged_full_vis)."""
    total_vis = int(vis_feats.shape[0])
    if cap is None or int(cap) >= total_vis:
        return np.arange(total_vis, dtype=np.int64), vis_feats
    kept_np = select_streaming_zero_probe(
        vis_feats,
        timestamps,
        budget=int(cap),
        decay=1.0,
        spatial_block_size=2 if spatial_hw is not None else 0,
        spatial_grid_hw=spatial_hw,
        intra_frame_dedup_order="forward",
    )
    is_torch = hasattr(vis_feats, "detach")
    if is_torch:
        kept_t = torch.as_tensor(kept_np, device=vis_feats.device, dtype=torch.long)
        merged_kept, _, _ = merge_dropped_into_kept_intra_tgrid_torch(
            vis_feats, kept_t, max(1, int(num_tgrids)), merge_threshold=float(merge_threshold)
        )
        out_vis = vis_feats.clone()
        out_vis[kept_t] = merged_kept.to(dtype=vis_feats.dtype)
        return kept_np, out_vis

    merged_kept_np, _, _ = merge_dropped_into_kept_intra_tgrid_np(
        vis_feats, kept_np, max(1, int(num_tgrids)), merge_threshold=float(merge_threshold)
    )
    out_np = np.asarray(vis_feats).copy()
    out_np[kept_np] = merged_kept_np
    return kept_np, out_np


def summarize_e2_e4_records(
    *,
    e2_ladder: list[dict[str, Any]],
    e2_windows: list[dict[str, Any]],
    e3_controls: list[dict[str, Any]],
    e4_interventions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregates accuracy and median GT-margin by arm and E1 quadrant."""

    def _agg(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[(str(r["arm"]), str(r["quadrant"]))].append(r)
        out: list[dict[str, Any]] = []
        for (arm, quad), grp in sorted(grouped.items()):
            margins = [float(x["gt_margin"]) for x in grp if x.get("gt_margin") is not None]
            out.append(
                {
                    "arm": arm,
                    "quadrant": quad,
                    "n": len(grp),
                    "correct": sum(int(x["correct"]) for x in grp),
                    "acc": float(np.mean([int(x["correct"]) for x in grp])),
                    "gt_margin_median": float(np.median(margins)) if margins else None,
                }
            )
        return out

    return _sanitize_json_value(
        {
            "e2_budget_ladder": _agg(e2_ladder),
            "e2_window_isolation": _agg(e2_windows),
            "e3_controls": _agg(e3_controls),
            "e4_interventions": _agg(e4_interventions),
        }
    )


def render_e2_e4_markdown(summary: dict[str, Any]) -> str:
    """Renders unified E2-E4 summary tables split by E1 quadrant."""
    lines = [f"# E2-E4 | {summary['mode']} | {summary['num_questions']} questions", "",
             "Best windows use ground truth. Seed and option repeats count as rows, not independent questions.", ""]
    sections = [
        ("e2_budget_ladder", "## 1. E2a Budget Ladder (`StreamingZeroProbe_spatial2x2_merge_only`)"),
        ("e2_window_isolation", "## 2. E2b 8-Segment Window Isolation & Progressive Distractors"),
        ("e3_controls", "## 3. E3 Spurious-Gain & Boundary-Jitter Controls"),
        ("e4_interventions", "## 4. E4 mRoPE Span vs Static-Repeat Padding vs Real Distractors"),
    ]
    for key, heading in sections:
        lines.extend([heading, "", "| Arm | Quadrant | Correct / N | Acc | GT-Margin Med |", "|---|---|---:|---:|---:|"])
        for row in summary.get(key, []):
            gm = f"{row['gt_margin_median']:+.3f}" if row["gt_margin_median"] is not None else "-"
            lines.append(
                f"| `{row['arm']}` | `{row['quadrant']}` | `{row['correct']} / {row['n']}` | `{row['acc']:.1%}` | `{gm}` |"
            )
        lines.append("")
    return "\n".join(lines)


def run_flip_interventions(
    *,
    items: Sequence[dict[str, Any]],
    mode: str,
    out_dir: Path,
    experiments: Sequence[str] = ("e2", "e3", "e4"),
    model_name: str = "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct",
    dtype_name: str = "bfloat16",
    attn_impl: str | None = "sdpa",
) -> dict[str, Any]:
    """Executes E2-E4 interventions in either ``dry-run`` or ``cloud`` mode."""
    exp_set = {e.lower() for e in experiments}
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_video[str(it["video_id"])].append(dict(it))
    video_order = sorted(by_video.keys())
    if len(video_order) < 2 and exp_set.intersection({"e3", "e4"}):
        raise ValueError("Cross-video controls require at least two distinct videos")

    e2_ladder: list[dict[str, Any]] = []
    e2_windows: list[dict[str, Any]] = []
    e3_controls: list[dict[str, Any]] = []
    e4_interventions: list[dict[str, Any]] = []

    if mode == "dry-run":
        total_vis = 64
        num_tgrids = 8
        for idx_v, vid in enumerate(video_order):
            next_vid = video_order[(idx_v + 1) % len(video_order)]
            segs = build_temporal_segment_indices(total_vis, num_tgrids, num_segments=8)
            for it in by_video[vid]:
                ans = str(it["answer"]).strip().upper()
                if "e2" in exp_set:
                    for arm, indices in nested_grid_controls(total_vis, num_tgrids):
                        lg = _dry_run_logits_for_arm(it, arm, len(indices), total_vis, ans)
                        e2_windows.append(_score_logits_record(lg, ans, experiment="e2_window", arm=arm, item=it, extra={"kept_vis": len(indices)}))
                    for cap in DEFAULT_BUDGET_CAPS:
                        k_vis = total_vis if cap is None else min(total_vis, int(cap))
                        arm = f"cap_{cap}" if cap is not None else "cap_full"
                        lg = _dry_run_logits_for_arm(it, arm, k_vis, total_vis, ans)
                        e2_ladder.append(_score_logits_record(lg, ans, experiment="e2_ladder", arm=arm, item=it, extra={"kept_vis": k_vis, "total_vis": total_vis}))

                    best_seg_id = 0
                    best_margin = -1e9
                    for sid, s_idx in enumerate(segs):
                        lg = _dry_run_logits_for_arm(it, f"seg_{sid}", int(s_idx.size), total_vis, ans)
                        rec = _score_logits_record(lg, ans, experiment="e2_window", arm=f"seg_{sid}", item=it, extra={"kept_vis": int(s_idx.size)})
                        e2_windows.append(rec)
                        if rec["gt_margin"] is not None and rec["gt_margin"] > best_margin:
                            best_margin = float(rec["gt_margin"])
                            best_seg_id = sid
                    for arm, anchor, p_idx in window_controls(segs, best_seg_id, vid):
                        lg = _dry_run_logits_for_arm(it, arm, int(p_idx.size), total_vis, ans)
                        e2_windows.append(_score_logits_record(lg, ans, experiment="e2_window", arm=arm, item=it, extra={"anchor_seg_id": anchor, "kept_vis": int(p_idx.size)}))

                if "e3" in exp_set:
                    e3_controls.append(_score_logits_record(_dry_run_logits_for_arm(it, "text_only", 0, 0, ans), ans, experiment="e3", arm="text_only", item=it))
                    e3_controls.append(_score_logits_record(_dry_run_logits_for_arm(it, f"mismatch_{next_vid}", 16, total_vis, ans), ans, experiment="e3", arm="mismatched_video", item=it, extra={"mismatch_video_id": next_vid}))
                    for p in build_cyclic_option_permutations(it["options"], ans):
                        for base_arm in ("full512", "cand1900"):
                            arm = f"opt_perm_{base_arm}_s{p['shift']}"
                            lg = _dry_run_logits_for_arm(it, arm, 16 if base_arm == "cand1900" else total_vis, total_vis, p["answer"])
                            e3_controls.append(_score_logits_record(lg, p["answer"], experiment="e3", arm=f"opt_perm_{base_arm}", item=it, extra={"shift": p["shift"]}))
                    for seed in range(5):
                        r_idx = select_matched_k_random_indices(total_vis, 16, seed)
                        lg = _dry_run_logits_for_arm(it, f"rand_s{seed}", int(r_idx.size), total_vis, ans)
                        e3_controls.append(_score_logits_record(lg, ans, experiment="e3", arm="matched_k_random", item=it, extra={"seed": seed, "kept_vis": int(r_idx.size)}))
                        lg = _dry_run_logits_for_arm(it, f"rand_merge_s{seed}", len(r_idx), total_vis, ans)
                        e3_controls.append(_score_logits_record(lg, ans, experiment="e3", arm="matched_k_random_merge", item=it,
                                           extra={"seed": seed, "kept_vis": len(r_idx)}))

                if "e4" in exp_set:
                    for arm in ("mrope_sparse_cap1900", "mrope_compact_cap1900", "best_seg_compact", "pad_static_repeat", "pad_other_video", "full512_ref"):
                        kv = 16 if "cap1900" in arm else (8 if arm == "best_seg_compact" else total_vis)
                        lg = _dry_run_logits_for_arm(it, arm, kv, total_vis, ans)
                        e4_interventions.append(_score_logits_record(lg, ans, experiment="e4", arm=arm, item=it, extra={"kept_vis": kv, "total_vis": total_vis}))
    else:
        import transformers  # noqa: F401
        from PIL import Image
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText

            model_cls: Any = AutoModelForImageTextToText
        except ImportError:
            from transformers import Qwen2_5_VLForConditionalGeneration

            model_cls = Qwen2_5_VLForConditionalGeneration

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        torch_dtype = dtype_map[dtype_name]

        print(f"[eval_flip_interventions] Loading {model_name} ({dtype_name}, attn={attn_impl}) ...")
        processor = AutoProcessor.from_pretrained(model_name)
        tokenizer = processor.tokenizer
        option_token_ids = {
            letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
            for letter in OPTION_LETTERS
        }
        model_kwargs: dict[str, Any] = {"dtype": torch_dtype, "device_map": "auto"}
        if attn_impl:
            model_kwargs["attn_implementation"] = attn_impl
        model = model_cls.from_pretrained(model_name, **model_kwargs)
        model.eval()
        submods = _resolve_qwen_vl_submodules(model)
        video_tid = int(getattr(model.config, "video_token_id", None) or tokenizer.convert_tokens_to_ids("<|video_pad|>"))

        cap1900_cpu_cache: dict[str, tuple[Any, Any]] = {}
        with torch.inference_mode():
            # Encode the last video once up front so even the first has a distinct donor.
            order = video_order[-1:] + video_order if "e4" in exp_set else video_order
            for v_idx, vid in enumerate(order, 0 if "e4" in exp_set else 1):
                v_items = by_video[vid]
                first_it = v_items[0]
                if len(first_it["frame_paths"]) != 512 or any(
                    row["frame_paths"] != first_it["frame_paths"] for row in v_items
                ):
                    raise ValueError(f"Expected identical 512-frame lists for all questions of {vid}")
                frames_input = [Image.open(p).convert("RGB") for p in first_it["frame_paths"]]
                first_prompt = build_mcqa_prompt(first_it["question"], first_it["options"])
                chat_text = processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "video", "video": frames_input}, {"type": "text", "text": first_prompt}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                base_inputs = processor(text=[chat_text], videos=[frames_input], padding=True, return_tensors="pt").to(model.device)
                del frames_input

                px_videos = base_inputs["pixel_values_videos"].to(dtype=torch_dtype)
                grid_thw = base_inputs["video_grid_thw"]
                sec_per_grid = base_inputs.get("second_per_grid_ts")
                mm_type_ids = base_inputs.get("mm_token_type_ids")
                if mm_type_ids is None:
                    mm_type_ids = _video_type_ids(base_inputs["input_ids"], video_tid)
                if hasattr(model, "get_video_features"):
                    vis_out = model.get_video_features(px_videos, grid_thw)
                else:
                    vis_out = submods["visual"](px_videos, grid_thw=grid_thw)
                vis_feats = _unwrap_visual_features(vis_out).to(device=model.device, dtype=torch_dtype)
                del px_videos, vis_out

                if "e4" in exp_set and v_idx == 0:
                    donor, donor_id = vis_feats.cpu(), vid
                    del vis_feats, base_inputs
                    continue
                total_vis = int(vis_feats.shape[0])
                num_tgrids = int(grid_thw[0, 0].item())
                timestamps = _build_timestamps_from_grid(total_vis, grid_thw)
                spatial_hw = _infer_post_merge_hw(total_vis, grid_thw)
                segs = build_temporal_segment_indices(total_vis, num_tgrids, num_segments=8)

                # Precompute candidate selections once per video
                cap_selections: dict[int | None, tuple[np.ndarray, Any]] = {}
                for cap in DEFAULT_BUDGET_CAPS:
                    cap_selections[cap] = _run_candidate_selection_and_merge(
                        vis_feats=vis_feats,
                        timestamps=timestamps,
                        spatial_hw=spatial_hw,
                        num_tgrids=num_tgrids,
                        cap=cap,
                    )

                # Save compact cap1900 visual embeddings & positions on CPU for mismatched_video pass
                kept1900_np, merged1900_vis = cap_selections[1900]
                kept1900_t = torch.as_tensor(kept1900_np, device=model.device, dtype=torch.long)
                base_pos_first = _compute_video_rope_position_ids(
                    submods["get_rope_index"],
                    input_ids=base_inputs["input_ids"],
                    attention_mask=base_inputs["attention_mask"],
                    video_grid_thw=grid_thw,
                    second_per_grid_ts=sec_per_grid,
                    mm_token_type_ids=mm_type_ids,
                )
                vis_mask_first = base_inputs["input_ids"][0] == video_tid
                vis_pos_first = base_pos_first[:, :, vis_mask_first]
                cap1900_cpu_cache[vid] = (
                    merged1900_vis[kept1900_t].detach().cpu(),
                    vis_pos_first[:, :, kept1900_t].detach().cpu(),
                )
                print(f"[eval_flip_interventions] [{v_idx}/{len(video_order)}] Encoded {vid}: total_vis={total_vis}, num_tgrids={num_tgrids}", flush=True)

                for it in v_items:
                    ans = str(it["answer"]).strip().upper()
                    prompt_text = build_mcqa_prompt(it["question"], it["options"])
                    q_input_ids = _build_prompt_ids_from_video_meta(
                        processor=processor,
                        tokenizer=tokenizer,
                        video_tid=video_tid,
                        prompt_text=prompt_text,
                        total_vis=total_vis,
                        device=model.device,
                    )
                    q_attn = torch.ones_like(q_input_ids)
                    q_pos = _compute_video_rope_position_ids(
                        submods["get_rope_index"],
                        input_ids=q_input_ids,
                        attention_mask=q_attn,
                        video_grid_thw=grid_thw,
                        second_per_grid_ts=sec_per_grid,
                        mm_token_type_ids=_video_type_ids(q_input_ids, video_tid),
                    )
                    vis_positions = torch.nonzero(q_input_ids[0] == video_tid, as_tuple=True)[0]
                    vis_mask_q = q_input_ids[0] == video_tid

                    def _make_keep_mask(kept_np: np.ndarray) -> Any:
                        km = ~vis_mask_q
                        if kept_np.size > 0:
                            kt = torch.as_tensor(kept_np, device=model.device, dtype=torch.long)
                            km[vis_positions[kt]] = True
                        return km

                    best_seg_id = 0
                    if "e2" in exp_set:
                        for arm, indices in nested_grid_controls(total_vis, num_tgrids):
                            lg, p_ms = _run_lm_prefill_with_vis_embeds(
                                submods=submods, input_ids=q_input_ids, video_tid=video_tid, vis_embeds=vis_feats,
                                keep_mask=_make_keep_mask(indices), position_ids=q_pos, compact_pos=False,
                                option_token_ids=option_token_ids,
                            )
                            e2_windows.append(_score_logits_record(lg, ans, experiment="e2_window", arm=arm, item=it,
                                               extra={"kept_vis": len(indices), "prefill_ms": p_ms}))
                        for cap in DEFAULT_BUDGET_CAPS:
                            k_np, m_vis = cap_selections[cap]
                            km = _make_keep_mask(k_np)
                            lg, p_ms = _run_lm_prefill_with_vis_embeds(
                                submods=submods,
                                input_ids=q_input_ids,
                                video_tid=video_tid,
                                vis_embeds=m_vis,
                                keep_mask=km,
                                position_ids=q_pos,
                                compact_pos=False,
                                option_token_ids=option_token_ids,
                            )
                            arm = f"cap_{cap}" if cap is not None else "cap_full"
                            e2_ladder.append(_score_logits_record(lg, ans, experiment="e2_ladder", arm=arm, item=it, extra={"kept_vis": int(k_np.size), "total_vis": total_vis, "prefill_ms": p_ms}))

                        best_margin = -1e9
                        for sid, s_idx in enumerate(segs):
                            km = _make_keep_mask(s_idx)
                            lg, p_ms = _run_lm_prefill_with_vis_embeds(
                                submods=submods,
                                input_ids=q_input_ids,
                                video_tid=video_tid,
                                vis_embeds=vis_feats,
                                keep_mask=km,
                                position_ids=q_pos,
                                compact_pos=True,
                                option_token_ids=option_token_ids,
                            )
                            rec = _score_logits_record(lg, ans, experiment="e2_window", arm=f"seg_{sid}", item=it, extra={"kept_vis": int(s_idx.size), "prefill_ms": p_ms})
                            e2_windows.append(rec)
                            if rec["gt_margin"] is not None and rec["gt_margin"] > best_margin:
                                best_margin = float(rec["gt_margin"])
                                best_seg_id = sid

                        for arm, anchor, p_idx in window_controls(segs, best_seg_id, vid):
                            km = _make_keep_mask(p_idx)
                            lg, p_ms = _run_lm_prefill_with_vis_embeds(
                                submods=submods,
                                input_ids=q_input_ids,
                                video_tid=video_tid,
                                vis_embeds=vis_feats,
                                keep_mask=km,
                                position_ids=q_pos,
                                compact_pos=True,
                                option_token_ids=option_token_ids,
                            )
                            e2_windows.append(_score_logits_record(lg, ans, experiment="e2_window", arm=arm, item=it, extra={"anchor_seg_id": anchor, "kept_vis": int(p_idx.size), "prefill_ms": p_ms}))

                    if "e3" in exp_set:
                        # 1. text_only
                        txt_chat = processor.apply_chat_template(
                            [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        txt_in = processor(text=[txt_chat], padding=True, return_tensors="pt").to(model.device)
                        txt_out = model(**txt_in, use_cache=False)
                        t_logits = {l: float(txt_out.logits[0, -1, tid].detach().cpu().item()) for l, tid in option_token_ids.items()}
                        e3_controls.append(_score_logits_record(t_logits, ans, experiment="e3", arm="text_only", item=it))
                        del txt_out, txt_in

                        # 2. option_perm (4 cyclic shifts on Full512 & Cand1900)
                        for perm in build_cyclic_option_permutations(it["options"], ans):
                            p_txt = build_mcqa_prompt(it["question"], perm["options"])
                            p_ids = _build_prompt_ids_from_video_meta(
                                processor=processor,
                                tokenizer=tokenizer,
                                video_tid=video_tid,
                                prompt_text=p_txt,
                                total_vis=total_vis,
                                device=model.device,
                            )
                            p_attn = torch.ones_like(p_ids)
                            p_pos = _compute_video_rope_position_ids(
                                submods["get_rope_index"],
                                input_ids=p_ids,
                                attention_mask=p_attn,
                                video_grid_thw=grid_thw,
                                second_per_grid_ts=sec_per_grid,
                                mm_token_type_ids=_video_type_ids(p_ids, video_tid),
                            )
                            lg_f, _ = _run_lm_prefill_with_vis_embeds(
                                submods=submods, input_ids=p_ids, video_tid=video_tid, vis_embeds=vis_feats,
                                keep_mask=torch.ones_like(p_ids[0], dtype=torch.bool), position_ids=p_pos, compact_pos=False, option_token_ids=option_token_ids,
                            )
                            e3_controls.append(_score_logits_record(lg_f, perm["answer"], experiment="e3", arm="opt_perm_full512", item=it, extra={"shift": perm["shift"]}))

                            p_keep = p_ids[0] != video_tid
                            p_keep[torch.where(~p_keep)[0][kept1900_t]] = True
                            lg_c, _ = _run_lm_prefill_with_vis_embeds(
                                submods=submods, input_ids=p_ids, video_tid=video_tid, vis_embeds=merged1900_vis,
                                keep_mask=p_keep, position_ids=p_pos, compact_pos=False, option_token_ids=option_token_ids,
                            )
                            e3_controls.append(_score_logits_record(lg_c, perm["answer"], experiment="e3", arm="opt_perm_cand1900", item=it, extra={"shift": perm["shift"]}))

                        # 3. matched_k_random (5 seeds at cap1900)
                        for seed in range(5):
                            r_np = select_matched_k_random_indices(total_vis, 1900, seed)
                            km_r = _make_keep_mask(r_np)
                            lg_r, p_ms = _run_lm_prefill_with_vis_embeds(
                                submods=submods, input_ids=q_input_ids, video_tid=video_tid, vis_embeds=vis_feats,
                                keep_mask=km_r, position_ids=q_pos, compact_pos=False, option_token_ids=option_token_ids,
                            )
                            e3_controls.append(_score_logits_record(lg_r, ans, experiment="e3", arm="matched_k_random", item=it, extra={"seed": seed, "kept_vis": int(r_np.size), "prefill_ms": p_ms}))
                            rt = torch.as_tensor(r_np, device=vis_feats.device, dtype=torch.long)
                            merged, _, _ = merge_dropped_into_kept_intra_tgrid_torch(
                                vis_feats, rt, num_tgrids, merge_threshold=0.5)
                            random_vis = vis_feats.clone()
                            random_vis[rt] = merged.to(dtype=vis_feats.dtype)
                            lg_m, p_ms = _run_lm_prefill_with_vis_embeds(
                                submods=submods, input_ids=q_input_ids, video_tid=video_tid, vis_embeds=random_vis,
                                keep_mask=km_r, position_ids=q_pos, compact_pos=False, option_token_ids=option_token_ids,
                            )
                            e3_controls.append(_score_logits_record(lg_m, ans, experiment="e3", arm="matched_k_random_merge",
                                item=it, extra={"seed": seed, "kept_vis": len(r_np), "prefill_ms": p_ms}))
                            del random_vis, merged

                    if "e4" in exp_set:
                        km_c1900 = _make_keep_mask(kept1900_np)
                        for compact_flag, arm_name in ((False, "mrope_sparse_cap1900"), (True, "mrope_compact_cap1900")):
                            lg_m, p_ms = _run_lm_prefill_with_vis_embeds(
                                submods=submods, input_ids=q_input_ids, video_tid=video_tid, vis_embeds=merged1900_vis,
                                keep_mask=km_c1900, position_ids=q_pos, compact_pos=compact_flag, option_token_ids=option_token_ids,
                            )
                            e4_interventions.append(_score_logits_record(lg_m, ans, experiment="e4", arm=arm_name, item=it, extra={"kept_vis": int(kept1900_np.size), "total_vis": total_vis, "prefill_ms": p_ms}))

                        if "e2" not in exp_set:
                            best_margin = -1e9
                            for sid, s_idx in enumerate(segs):
                                lg_tmp, _ = _run_lm_prefill_with_vis_embeds(
                                    submods=submods, input_ids=q_input_ids, video_tid=video_tid, vis_embeds=vis_feats,
                                    keep_mask=_make_keep_mask(s_idx), position_ids=q_pos, compact_pos=True, option_token_ids=option_token_ids,
                                )
                                gm_tmp = compute_gt_margin(lg_tmp, ans)
                                if gm_tmp is not None and gm_tmp > best_margin:
                                    best_margin = float(gm_tmp)
                                    best_seg_id = sid

                        best_idx = segs[best_seg_id]
                        lg_best, p_ms_b = _run_lm_prefill_with_vis_embeds(
                            submods=submods, input_ids=q_input_ids, video_tid=video_tid, vis_embeds=vis_feats,
                            keep_mask=_make_keep_mask(best_idx), position_ids=q_pos, compact_pos=True, option_token_ids=option_token_ids,
                        )
                        e4_interventions.append(_score_logits_record(lg_best, ans, experiment="e4", arm="best_seg_compact", item=it, extra={"best_seg_id": best_seg_id, "kept_vis": int(best_idx.size), "total_vis": total_vis, "prefill_ms": p_ms_b}))

                        # Static-repeat padding: repeat first tgrid across all other positions outside best_seg
                        per_grid = total_vis // max(1, num_tgrids)
                        pad_vis = vis_feats[:per_grid].repeat(num_tgrids, 1)
                        best_t = torch.as_tensor(best_idx, device=model.device, dtype=torch.long)
                        pad_vis[best_t] = vis_feats[best_t]
                        lg_pad, p_ms_p = _run_lm_prefill_with_vis_embeds(
                            submods=submods, input_ids=q_input_ids, video_tid=video_tid, vis_embeds=pad_vis,
                            keep_mask=_make_keep_mask(np.arange(total_vis, dtype=np.int64)), position_ids=q_pos, compact_pos=False, option_token_ids=option_token_ids,
                        )
                        e4_interventions.append(_score_logits_record(lg_pad, ans, experiment="e4", arm="pad_static_repeat", item=it, extra={"best_seg_id": best_seg_id, "kept_vis": total_vis, "total_vis": total_vis, "prefill_ms": p_ms_p}))
                        del pad_vis
                        other = donor_padding(vis_feats, donor.to(vis_feats.device), best_t)
                        lg_other, p_ms = _run_lm_prefill_with_vis_embeds(
                            submods=submods, input_ids=q_input_ids, video_tid=video_tid, vis_embeds=other,
                            keep_mask=_make_keep_mask(np.arange(total_vis)), position_ids=q_pos, compact_pos=False,
                            option_token_ids=option_token_ids,
                        )
                        e4_interventions.append(_score_logits_record(lg_other, ans, experiment="e4", arm="pad_other_video",
                            item=it, extra={"best_seg_id": best_seg_id, "donor_video_id": donor_id,
                                            "kept_vis": total_vis, "prefill_ms": p_ms}))
                        del other

                        lg_fref, p_ms_f = _run_lm_prefill_with_vis_embeds(
                            submods=submods, input_ids=q_input_ids, video_tid=video_tid, vis_embeds=vis_feats,
                            keep_mask=_make_keep_mask(np.arange(total_vis, dtype=np.int64)), position_ids=q_pos, compact_pos=False, option_token_ids=option_token_ids,
                        )
                        e4_interventions.append(_score_logits_record(lg_fref, ans, experiment="e4", arm="full512_ref", item=it, extra={"kept_vis": total_vis, "total_vis": total_vis, "prefill_ms": p_ms_f}))

                if "e4" in exp_set:
                    donor, donor_id = vis_feats.cpu(), vid
                del vis_feats, cap_selections, base_inputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # E3 mismatched_video pass using tiny cached CPU cap1900 visual features
            if "e3" in exp_set:
                for idx_v, vid in enumerate(video_order):
                    next_vid = video_order[(idx_v + 1) % len(video_order)]
                    mis_vis_cpu, mis_pos_cpu = cap1900_cpu_cache[next_vid]
                    # Reconstruct lightweight dummy grid matching length for get_rope_index on prompt text
                    for it in by_video[vid]:
                        ans = str(it["answer"]).strip().upper()
                        prompt_text = build_mcqa_prompt(it["question"], it["options"])
                        mis_len = int(mis_vis_cpu.shape[0])
                        q_ids = _build_prompt_ids_from_video_meta(
                            processor=processor, tokenizer=tokenizer, video_tid=video_tid,
                            prompt_text=prompt_text, total_vis=mis_len, device=model.device,
                        )
                        # Build base_pos matching q_ids length so post_text positions are exact
                        q_len = int(q_ids.shape[1])
                        dummy_pos = torch.arange(q_len, device=model.device, dtype=torch.long).view(1, 1, q_len).expand(3, 1, q_len).clone()
                        lg_mis, p_ms = _run_lm_with_replaced_vis(
                            submods=submods, prompt_input_ids=q_ids, video_tid=video_tid,
                            new_vis_embeds=mis_vis_cpu, new_vis_pos=mis_pos_cpu,
                            orig_full_pos=dummy_pos, option_token_ids=option_token_ids,
                        )
                        e3_controls.append(_score_logits_record(lg_mis, ans, experiment="e3", arm="mismatched_video", item=it, extra={"mismatch_video_id": next_vid, "kept_vis": mis_len, "prefill_ms": p_ms}))

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in (
        ("e2_budget_ladder.jsonl", e2_ladder),
        ("e2_window_isolation.jsonl", e2_windows),
        ("e3_controls.jsonl", e3_controls),
        ("e4_mrope_and_padding.jsonl", e4_interventions),
    ):
        (out_dir / fname).write_text(
            "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows),
            encoding="utf-8",
        )

    summary = summarize_e2_e4_records(
        e2_ladder=e2_ladder,
        e2_windows=e2_windows,
        e3_controls=e3_controls,
        e4_interventions=e4_interventions,
    )
    summary["mode"] = mode
    summary["num_videos"] = len(video_order)
    summary["num_questions"] = len(items)
    summary["rely_commit"] = _git_head_short(REPO_ROOT)
    (out_dir / "summary_e2_e4.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    md = render_e2_e4_markdown(summary)
    (out_dir / "SUMMARY_E2_E4.md").write_text(md, encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run E2-E4 causal flip-intervention suite.")
    parser.add_argument("--mode", choices=["cloud", "dry-run"], default="cloud")
    parser.add_argument("--subset-json", type=Path, default=DEFAULT_SUBSET_JSON)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--model-name", type=str, default="/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--experiments", nargs="+", choices=["e2", "e3", "e4"], default=["e2", "e3", "e4"])
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    args = parser.parse_args(argv)

    if args.mode == "dry-run":
        if args.manifest is not None and args.manifest.is_file():
            items = load_flip_subset(args.subset_json, args.manifest)
        else:
            subset_data = json.loads(args.subset_json.read_text(encoding="utf-8"))
            items = [
                {
                    "video_id": str(q["video_id"]),
                    "question_id": str(q["question_id"]),
                    "quadrant": str(q["quadrant"]),
                    "subgroup_128_512": str(q["subgroup_128_512"]),
                    "task_type": "Synthetic",
                    "question": f"Synthetic flip question {q['question_id']}",
                    "options": ["opt A", "opt B", "opt C", "opt D"],
                    "answer": "A",
                    "frame_paths": [],
                }
                for q in subset_data["questions"]
            ]
    else:
        if args.manifest is None or not args.manifest.is_file():
            raise FileNotFoundError(f"Cloud mode requires an existing --manifest JSONL, got {args.manifest!r}")
        raw_items = load_flip_subset(args.subset_json, args.manifest)
        items = validate_manifest_items(raw_items, require_frames=True)
        # Preserve E1 quadrant/subgroup tags after validate_manifest_items
        tag_map = {(str(r["video_id"]), str(r["question_id"])): (r["quadrant"], r["subgroup_128_512"]) for r in raw_items}
        for it in items:
            q_tag, s_tag = tag_map[(str(it["video_id"]), str(it["question_id"]))]
            it["quadrant"] = q_tag
            it["subgroup_128_512"] = s_tag

    summary = run_flip_interventions(
        items=items,
        mode=args.mode,
        out_dir=args.out_dir,
        experiments=args.experiments,
        model_name=args.model_name,
        dtype_name=args.dtype,
        attn_impl=args.attn_impl,
    )
    print(render_e2_e4_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
