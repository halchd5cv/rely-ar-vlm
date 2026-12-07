"""Spatial token inspection & evidence restoration intervention on Video-MME.

Addresses Section 15 / Run 19 review items (#78-#81):
1. Saves exact post-merge 2D spatial token indices ``(t, y, x)`` for evidence
   temporal grids and renders kept/dropped spatial overlay PNGs on source frames.
2. Directly restores dropped evidence tokens under three controls:
   - ``restore_additive``: ``kept_idx | ev_idx``
   - ``restore_equal_budget``: restores dropped evidence while evicting an equal
     number of non-evidence kept tokens (exact budget preserved)
   - ``restore_random_control``: restores an equal count of random non-evidence
     dropped tokens (exact token-count control for ``restore_additive``)
3. Runs the ``#79`` fixed-prune-index cache intervention (``stc_cache_off_fixed_prune``)
   holding STC's pruned indices fixed while switching ViT features from cached
   to full un-cached ViT features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local CPU envs without PyTorch
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    select_uniform_temporal_indices_np,
)
from research.visual_memory.eval_stc import STCEngine  # noqa: E402
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402
from research.visual_memory.run_probes import select_streaming_zero_probe  # noqa: E402

DEFAULT_MANIFEST_128F = (
    REPO_ROOT / "research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl"
)
DEFAULT_ANNOTATIONS_128F = (
    REPO_ROOT / "research/results/baselines_2026/failure_diagnosis_128f/disagreement_cases.jsonl"
)
DEFAULT_OUT_DIR = REPO_ROOT / "research/results/baselines_2026/evidence_restoration_128f"
DEFAULT_CLEAR_VISUAL_QIDS = ("850-1", "845-3", "856-1", "850-3", "646-2", "621-2", "857-1")
DEFAULT_SEEDS = (42, 101, 202, 303, 404)
DEFAULT_METHODS = (
    "StreamingZeroProbe@0.25",
    "StreamingZeroProbe@0.50",
    "STC@0.25",
    "STC_PrunerOnly@0.25",
)


def infer_spatial_grid_shape(
    total_vis: int,
    video_grid_thw: Any,
    *,
    spatial_merge_size: int = 2,
) -> tuple[int, int, int]:
    """Returns post-merge ``(T_grid, H_m, W_m)`` verified against ``total_vis``."""
    if video_grid_thw is None:
        raise ValueError("video_grid_thw is required to infer spatial grid shape")
    arr = np.asarray(video_grid_thw.detach().cpu() if hasattr(video_grid_thw, "detach") else video_grid_thw)
    if arr.ndim < 2 or arr.shape[0] != 1 or arr.shape[1] < 3:
        raise ValueError(f"Expected single-video video_grid_thw shape (1, 3), got {arr.shape}")
    t_grid, h_p, w_p = int(arr[0, 0]), int(arr[0, 1]), int(arr[0, 2])
    merge = max(1, int(spatial_merge_size))
    if h_p % merge != 0 or w_p % merge != 0:
        raise ValueError(f"Patch grid ({h_p}, {w_p}) not divisible by spatial_merge_size={merge}")
    h_m, w_m = h_p // merge, w_p // merge
    if t_grid * h_m * w_m != int(total_vis):
        raise ValueError(
            f"Grid shape ({t_grid}, {h_m}, {w_m}) gives {t_grid * h_m * w_m} tokens != total_vis={total_vis}"
        )
    return t_grid, h_m, w_m


def flat_to_tyx(indices: Sequence[int] | np.ndarray, h_m: int, w_m: int) -> list[list[int]]:
    """Converts flat visual token indices into sorted ``[t, y, x]`` coordinates."""
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return []
    per_grid = int(h_m) * int(w_m)
    t_arr = idx // per_grid
    rem = idx % per_grid
    y_arr = rem // int(w_m)
    x_arr = rem % int(w_m)
    return [[int(t), int(y), int(x)] for t, y, x in zip(t_arr, y_arr, x_arr)]


def _bbox_yx_cells(
    bbox: Sequence[float],
    h_m: int,
    w_m: int,
) -> list[tuple[int, int]]:
    """Maps normalized ``[x0, y0, x1, y1]`` box to post-merge ``(y, x)`` grid cells."""
    if len(bbox) != 4:
        raise ValueError(f"Expected normalized bbox [x0, y0, x1, y1], got {bbox!r}")
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    cells: list[tuple[int, int]] = []
    for y in range(h_m):
        cy0, cy1 = y / float(h_m), (y + 1) / float(h_m)
        if cy1 <= y0 or cy0 >= y1:
            continue
        for x in range(w_m):
            cx0, cx1 = x / float(w_m), (x + 1) / float(w_m)
            if cx1 <= x0 or cx0 >= x1:
                continue
            cells.append((y, x))
    if not cells:
        cy = min(h_m - 1, max(0, int(((y0 + y1) * 0.5) * h_m)))
        cx = min(w_m - 1, max(0, int(((x0 + x1) * 0.5) * w_m)))
        cells.append((cy, cx))
    return cells


def evidence_token_indices(
    spans: Sequence[Sequence[int]],
    grid_shape: tuple[int, int, int],
    *,
    temporal_patch_size: int = 2,
    bboxes: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    """Returns sorted flat visual token indices covering annotated spans (and optional bboxes)."""
    t_grid, h_m, w_m = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])
    per_grid = h_m * w_m
    step = max(1, int(temporal_patch_size))
    out: set[int] = set()

    for idx_sp, span in enumerate(spans):
        if len(span) != 2:
            raise ValueError(f"Expected [start_frame, end_frame], got {span!r}")
        f0, f1 = int(span[0]), int(span[1])
        if f1 < f0:
            f0, f1 = f1, f0
        t0 = max(0, f0 // step)
        t1 = min(t_grid - 1, f1 // step)
        if bboxes is not None and len(bboxes) > 0:
            box = bboxes[idx_sp] if idx_sp < len(bboxes) else bboxes[-1]
            yx_list = _bbox_yx_cells(box, h_m, w_m)
        else:
            yx_list = [(y, x) for y in range(h_m) for x in range(w_m)]
        for t in range(t0, t1 + 1):
            base = t * per_grid
            for y, x in yx_list:
                out.add(base + y * w_m + x)

    return np.array(sorted(out), dtype=np.int64)


def build_equal_budget_swap_plan(
    kept_idx: Sequence[int] | np.ndarray,
    total_vis: int,
    ev_idx: Sequence[int] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Computes the deterministic evicted/added token sets for equal-budget restoration."""
    kept = np.unique(np.asarray(kept_idx, dtype=np.int64))
    ev = np.unique(np.asarray(ev_idx, dtype=np.int64))
    ev = ev[(ev >= 0) & (ev < int(total_vis))]
    dropped_ev = np.setdiff1d(ev, kept, assume_unique=True)
    kept_non_ev = np.setdiff1d(kept, ev, assume_unique=True)
    swap_k = min(int(dropped_ev.size), int(kept_non_ev.size))
    if swap_k == 0:
        empty = np.empty(0, dtype=np.int64)
        return {
            "evicted": empty,
            "dropped_ev": dropped_ev,
            "added_ev": empty,
            "restored_idx": kept,
        }
    evict_pos = np.linspace(0, int(kept_non_ev.size) - 1, num=swap_k, dtype=np.int64)
    evicted = kept_non_ev[np.unique(evict_pos)]
    actual_swap = int(evicted.size)
    kept_remaining = np.setdiff1d(kept, evicted, assume_unique=True)
    added_ev = dropped_ev[:actual_swap]
    return {
        "evicted": evicted,
        "dropped_ev": dropped_ev,
        "added_ev": added_ev,
        "restored_idx": np.union1d(kept_remaining, added_ev),
    }


def build_random_equal_budget_indices(
    kept_idx: Sequence[int] | np.ndarray,
    total_vis: int,
    ev_idx: Sequence[int] | np.ndarray,
    evicted: Sequence[int] | np.ndarray,
    swap_k: int,
    *,
    seed: int,
) -> np.ndarray | None:
    """Replaces the exact ``evicted`` set with ``swap_k`` random dropped non-evidence tokens.

    Returns ``None`` if fewer than ``swap_k`` candidate tokens are available so equal
    budget is never silently violated.
    """
    kept = np.unique(np.asarray(kept_idx, dtype=np.int64))
    ev = np.unique(np.asarray(ev_idx, dtype=np.int64))
    evicted_arr = np.unique(np.asarray(evicted, dtype=np.int64))
    kept_remaining = np.setdiff1d(kept, evicted_arr, assume_unique=True)
    if int(swap_k) <= 0:
        return kept_remaining
    all_idx = np.arange(int(total_vis), dtype=np.int64)
    forbidden = np.union1d(kept, ev)
    pool = np.setdiff1d(all_idx, forbidden, assume_unique=True)
    if int(pool.size) < int(swap_k):
        return None
    rng = np.random.default_rng(int(seed))
    chosen = np.sort(rng.choice(pool, size=int(swap_k), replace=False).astype(np.int64))
    out = np.union1d(kept_remaining, chosen)
    if int(out.size) != int(kept.size):
        raise ValueError(f"Equal-budget invariant violated: {out.size} != {kept.size}")
    return out


def build_same_tgrid_nontarget_equal_budget_indices(
    kept_idx: Sequence[int] | np.ndarray,
    ev_idx: Sequence[int] | np.ndarray,
    ev_tgrid_all_idx: Sequence[int] | np.ndarray,
    evicted: Sequence[int] | np.ndarray,
    swap_k: int,
    *,
    seed: int,
) -> tuple[np.ndarray, int] | None:
    """Replaces ``evicted`` with ``swap_k`` dropped tokens in the same evidence t-grids outside ``ev_idx``.

    Returns ``None`` if ``swap_k <= 0`` or fewer than ``swap_k`` non-target candidates
    exist inside the evidence temporal grids.
    """
    kept = np.unique(np.asarray(kept_idx, dtype=np.int64))
    ev = np.unique(np.asarray(ev_idx, dtype=np.int64))
    tgrid_all = np.unique(np.asarray(ev_tgrid_all_idx, dtype=np.int64))
    evicted_arr = np.unique(np.asarray(evicted, dtype=np.int64))
    kept_remaining = np.setdiff1d(kept, evicted_arr, assume_unique=True)
    pool = np.setdiff1d(tgrid_all, np.union1d(kept, ev), assume_unique=True)
    if int(swap_k) <= 0 or int(pool.size) < int(swap_k):
        return None
    rng = np.random.default_rng(int(seed))
    chosen = np.sort(rng.choice(pool, size=int(swap_k), replace=False).astype(np.int64))
    out = np.union1d(kept_remaining, chosen)
    if int(out.size) != int(kept.size):
        raise ValueError(f"Equal-budget invariant violated: {out.size} != {kept.size}")
    return out, int(pool.size)


def build_restored_indices(
    kept_idx: Sequence[int] | np.ndarray,
    total_vis: int,
    ev_idx: Sequence[int] | np.ndarray,
    *,
    mode: str,
    seed: int = 42,
) -> np.ndarray:
    """Constructs restored visual token index sets for intervention controls."""
    kept = np.unique(np.asarray(kept_idx, dtype=np.int64))
    ev = np.unique(np.asarray(ev_idx, dtype=np.int64))
    ev = ev[(ev >= 0) & (ev < int(total_vis))]
    dropped_ev = np.setdiff1d(ev, kept, assume_unique=True)

    if mode == "additive":
        return np.union1d(kept, ev)

    if mode == "equal_budget":
        return build_equal_budget_swap_plan(kept, total_vis, ev)["restored_idx"]

    if mode == "random_control":
        k = int(dropped_ev.size)
        if k == 0:
            return kept
        all_idx = np.arange(int(total_vis), dtype=np.int64)
        forbidden = np.union1d(kept, ev)
        pool = np.setdiff1d(all_idx, forbidden, assume_unique=True)
        pick_k = min(k, int(pool.size))
        if pick_k == 0:
            return kept
        rng = np.random.default_rng(int(seed))
        chosen = rng.choice(pool, size=pick_k, replace=False)
        return np.union1d(kept, np.sort(chosen.astype(np.int64)))

    raise ValueError(f"Unsupported restoration mode {mode!r}")


def ground_truth_margin(option_logits: dict[str, float], answer: str) -> float | None:
    """Computes ``logit[answer] - max(logit[other])``; returns None if non-finite."""
    ans = str(answer).strip().upper()
    if ans not in option_logits:
        return None
    vals = {}
    for k, v in option_logits.items():
        fv = float(v)
        if not np.isfinite(fv):
            return None
        vals[k.strip().upper()] = fv
    others = [v for k, v in vals.items() if k != ans]
    if not others:
        return None
    return float(vals[ans] - max(others))


def render_spatial_overlay(
    frame_path: Path,
    kept_yx: set[tuple[int, int]],
    h_m: int,
    w_m: int,
    out_png: Path,
    *,
    bbox: Sequence[float] | None = None,
) -> bool:
    """Draws kept (green), dropped (red), and optional target bbox (cyan) on a frame."""
    if not frame_path.is_file():
        return False
    from PIL import Image, ImageDraw  # type: ignore[import-not-found]

    base = Image.open(frame_path).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = base.size
    cell_w = width / float(max(1, w_m))
    cell_h = height / float(max(1, h_m))

    for y in range(h_m):
        y0 = int(round(y * cell_h))
        y1 = int(round((y + 1) * cell_h))
        for x in range(w_m):
            x0 = int(round(x * cell_w))
            x1 = int(round((x + 1) * cell_w))
            if (y, x) in kept_yx:
                draw.rectangle([x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)], outline=(30, 225, 70, 220), width=2)
            else:
                draw.rectangle([x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)], fill=(225, 45, 45, 90), outline=(225, 45, 45, 140), width=1)

    if bbox is not None and len(bbox) == 4:
        bx0, by0, bx1, by1 = [float(v) for v in bbox]
        draw.rectangle(
            [
                int(round(bx0 * width)),
                int(round(by0 * height)),
                max(0, int(round(bx1 * width)) - 1),
                max(0, int(round(by1 * height)) - 1),
            ],
            outline=(0, 230, 255, 240),
            width=3,
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(base, overlay).convert("RGB").save(out_png, format="PNG")
    return True


def parse_method_specs(raw: str | Sequence[str]) -> list[tuple[str, float]]:
    """Parses ``METHOD@RATIO`` specs into ``(method, budget_ratio)`` pairs."""
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    specs: list[tuple[str, float]] = []
    for item in items:
        s = item.strip()
        if not s:
            continue
        if "@" not in s:
            raise ValueError(f"Expected METHOD@RATIO, got {s!r}")
        m, r_str = s.split("@", 1)
        specs.append((m.strip(), float(r_str.strip())))
    if not specs:
        raise ValueError("No method specs provided")
    return specs


def parse_seeds_arg(raw: str | Sequence[int] | None) -> list[int]:
    """Parses comma-separated integer seeds."""
    if raw is None:
        return list(DEFAULT_SEEDS)
    if not isinstance(raw, str):
        return [int(x) for x in raw]
    seeds = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not seeds:
        raise ValueError("At least one seed is required in --seeds")
    return seeds


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _is_tie_margin(gt_margin: float | None, tol: float = 1e-6) -> bool:
    return gt_margin is not None and abs(float(gt_margin)) < tol


def _summarize_interventions(case_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates per-method intervention flips (including strict non-tie) and GT margin shifts."""
    summary: dict[str, Any] = {}
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in case_rows:
        by_method.setdefault(str(row["method_spec"]), []).append(row)

    for m_spec, rows in by_method.items():
        base_wrong = [r for r in rows if not r["interventions"]["baseline"]["correct"]]
        m_sum: dict[str, Any] = {
            "num_cases": len(rows),
            "baseline_correct": sum(1 for r in rows if r["interventions"]["baseline"]["correct"]),
            "baseline_wrong": len(base_wrong),
            "interventions": {},
            "multi_seed_controls": {},
        }
        int_names: list[str] = []
        for r in rows:
            for k in r["interventions"].keys():
                if k != "baseline" and k not in int_names:
                    int_names.append(k)

        for i_name in int_names:
            flips_to_ok = 0
            flips_to_ok_strict = 0
            flips_to_bad = 0
            tie_count = 0
            margins: list[float] = []
            improved_margin = 0
            worsened_margin = 0
            for r in rows:
                b = r["interventions"]["baseline"]
                cur = r["interventions"].get(i_name)
                if cur is None:
                    continue
                is_tie = bool(cur.get("is_tie", _is_tie_margin(cur.get("gt_margin"))))
                if is_tie:
                    tie_count += 1
                if (not b["correct"]) and cur["correct"]:
                    flips_to_ok += 1
                    if not is_tie:
                        flips_to_ok_strict += 1
                elif b["correct"] and (not cur["correct"]):
                    flips_to_bad += 1
                if b["gt_margin"] is not None and cur["gt_margin"] is not None:
                    dm = float(cur["gt_margin"]) - float(b["gt_margin"])
                    margins.append(dm)
                    if dm > 1e-6:
                        improved_margin += 1
                    elif dm < -1e-6:
                        worsened_margin += 1
            m_sum["interventions"][i_name] = {
                "evaluated_cases": sum(1 for r in rows if i_name in r["interventions"]),
                "correct": sum(1 for r in rows if r["interventions"].get(i_name, {}).get("correct")),
                "flips_to_correct": flips_to_ok,
                "flips_to_correct_strict": flips_to_ok_strict,
                "flips_to_wrong": flips_to_bad,
                "tie_count": tie_count,
                "margin_improved": improved_margin,
                "margin_worsened": worsened_margin,
                "mean_delta_gt_margin": float(np.mean(margins)) if margins else None,
            }

        ctrl_names: list[str] = []
        for r in rows:
            for k in (r.get("multi_seed_controls") or {}).keys():
                if k not in ctrl_names:
                    ctrl_names.append(k)
            for k in (r.get("infeasible_controls") or {}).keys():
                if k not in ctrl_names:
                    ctrl_names.append(k)

        for c_name in ctrl_names:
            ref_key = "restore_additive" if c_name == "restore_random_additive" else "restore_equal_budget"
            is_eq_ctrl = c_name in (
                "restore_random_equal_budget",
                "restore_same_tgrid_nontarget_equal_budget",
            )
            eval_n = 0
            infeasible_n = 0
            skipped_mismatch = 0
            mean_accs: list[float] = []
            delta_vs_base: list[float] = []
            target_minus_ctrl: list[float] = []
            beats_all_seeds = 0
            for r in rows:
                if c_name in (r.get("infeasible_controls") or {}):
                    infeasible_n += 1
                    continue
                ctrl = (r.get("multi_seed_controls") or {}).get(c_name)
                if not ctrl or ctrl.get("mean_gt_margin") is None:
                    continue
                base_kept = r["interventions"]["baseline"].get("kept_vis_tokens")
                per_seed = ctrl.get("per_seed") or []
                if is_eq_ctrl and base_kept is not None and per_seed:
                    valid_seeds = [s for s in per_seed if s.get("kept_vis_tokens") == base_kept]
                    skipped_mismatch += len(per_seed) - len(valid_seeds)
                    if len(valid_seeds) < len(per_seed):
                        continue
                else:
                    valid_seeds = per_seed

                eval_n += 1
                mean_accs.append(float(ctrl["mean_correct"]))
                b_m = r["interventions"]["baseline"].get("gt_margin")
                if b_m is not None:
                    delta_vs_base.append(float(ctrl["mean_gt_margin"]) - float(b_m))
                t_m = r["interventions"].get(ref_key, {}).get("gt_margin")
                if t_m is not None:
                    target_minus_ctrl.append(float(t_m) - float(ctrl["mean_gt_margin"]))
                    seed_margins = [float(s["gt_margin"]) for s in valid_seeds if s.get("gt_margin") is not None]
                    if seed_margins and all(float(t_m) - sm > 1e-6 for sm in seed_margins):
                        beats_all_seeds += 1
            m_sum["multi_seed_controls"][c_name] = {
                "evaluated_cases": eval_n,
                "infeasible_cases": infeasible_n,
                "skipped_budget_mismatch_seeds": skipped_mismatch,
                "target_reference": ref_key,
                "mean_correct_sum": float(sum(mean_accs)),
                "mean_delta_gt_margin": float(np.mean(delta_vs_base)) if delta_vs_base else None,
                "mean_target_minus_control_margin": float(np.mean(target_minus_ctrl)) if target_minus_ctrl else None,
                "cases_target_beats_control": sum(1 for d in target_minus_ctrl if d > 1e-6),
                "cases_target_beats_all_seeds": beats_all_seeds,
            }

        summary[m_spec] = m_sum
    return summary


def _write_restoration_outputs(
    *,
    out_dir: Path,
    case_rows: Sequence[dict[str, Any]],
    spatial_rows: Sequence[dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = _summarize_interventions(case_rows)
    payload = {
        "meta": meta,
        "summary": agg,
        "cases": list(case_rows),
    }
    (out_dir / "evidence_restoration_results.json").write_text(
        json.dumps(_sanitize_json_value(payload), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    with (out_dir / "spatial_indices.jsonl").open("w", encoding="utf-8") as f:
        for row in spatial_rows:
            f.write(json.dumps(_sanitize_json_value(row), ensure_ascii=False, allow_nan=False) + "\n")

    md_lines = [
        "# Evidence Restoration & Matched Spatial/Cache Interventions",
        "",
        f"- Mode: `{meta.get('mode')}` | QIDs: `{', '.join(meta.get('qids', []))}` | Seeds: `{meta.get('seeds', [])}`",
        f"- Cases evaluated: `{len(set(r['question_id'] for r in case_rows))}` | Method specs: `{', '.join(agg.keys())}`",
        "",
        "## Aggregate Intervention Summary",
        "",
        "| Method Spec | Intervention | Correct / N | Flips (+ / -, strict) | Ties | Margin Improved / Worsened | Mean Δ GT Margin |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for m_spec, m_st in agg.items():
        md_lines.append(
            f"| `{m_spec}` | `baseline` | {m_st['baseline_correct']}/{m_st['num_cases']} | 0 / 0 (0) | 0 | — | 0.000 |"
        )
        for i_name, i_st in m_st["interventions"].items():
            dm_str = f"{i_st['mean_delta_gt_margin']:+.3f}" if i_st["mean_delta_gt_margin"] is not None else "—"
            md_lines.append(
                f"| `{m_spec}` | `{i_name}` | {i_st['correct']}/{i_st['evaluated_cases']} | "
                f"+{i_st['flips_to_correct']} / -{i_st['flips_to_wrong']} (+{i_st['flips_to_correct_strict']}) | "
                f"{i_st['tie_count']} | {i_st['margin_improved']} / {i_st['margin_worsened']} | {dm_str} |"
            )

    md_lines.extend(
        [
            "",
            "## Multi-Seed Matched Control Summary",
            "",
            "| Method Spec | Control | Target Ref | Valid / Infeasible | Skipped Mismatch | Mean Correct | Mean Δ GT Margin | Target − Control (WinMean / WinAll) |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for m_spec, m_st in agg.items():
        for c_name, c_st in m_st["multi_seed_controls"].items():
            dm_str = f"{c_st['mean_delta_gt_margin']:+.3f}" if c_st["mean_delta_gt_margin"] is not None else "—"
            ev_n = c_st["evaluated_cases"]
            inf_n = c_st.get("infeasible_cases", 0)
            sk_n = c_st.get("skipped_budget_mismatch_seeds", 0)
            tm_str = (
                f"{c_st['mean_target_minus_control_margin']:+.3f} "
                f"({c_st['cases_target_beats_control']}/{ev_n} | all:{c_st.get('cases_target_beats_all_seeds', 0)}/{ev_n})"
                if c_st["mean_target_minus_control_margin"] is not None
                else "—"
            )
            mc_str = f"{c_st['mean_correct_sum']:.2f}/{ev_n}" if ev_n > 0 else "—"
            md_lines.append(
                f"| `{m_spec}` | `{c_name}` | `{c_st['target_reference']}` | {ev_n} / {inf_n} | {sk_n} | "
                f"{mc_str} | {dm_str} | {tm_str} |"
            )

    md_lines.extend(
        [
            "",
            "## Per-Case Breakdown",
            "",
            "| QID | Method | Ev Kept / Total | Baseline | Additive | Eq-Budget | Rand-EqB (mean±std) | SameTG-NonTgt (mean±std) | STC Cache-Off (base / eq) |",
            "|---|---|---:|---|---|---|---|---|---|",
        ]
    )

    def _fmt_cell(entry: dict[str, Any] | None) -> str:
        if entry is None:
            return "—"
        mark = "✓" if entry["correct"] else "✗"
        tie_tag = "[TIE]" if entry.get("is_tie") else ""
        mg = f"{entry['gt_margin']:+.2f}" if entry["gt_margin"] is not None else "nan"
        return f"{entry['pred']}{mark}{tie_tag} ({mg})"

    def _fmt_ctrl(ctrl: dict[str, Any] | None) -> str:
        if not ctrl or ctrl.get("mean_gt_margin") is None:
            return "—"
        return f"{ctrl['mean_correct']:.2f} ({ctrl['mean_gt_margin']:+.2f}±{ctrl['std_gt_margin']:.2f})"

    for r in case_rows:
        ints = r["interventions"]
        ctrls = r.get("multi_seed_controls") or {}
        stc_base = ints.get("stc_cache_off_fixed_prune")
        stc_eq = ints.get("stc_cache_off_restored_equal_budget")
        stc_str = f"{_fmt_cell(stc_base)} / {_fmt_cell(stc_eq)}" if (stc_base or stc_eq) else "—"
        md_lines.append(
            f"| `{r['question_id']}` | `{r['method_spec']}` | "
            f"{r['evidence_kept_tokens']}/{r['evidence_total_tokens']} | "
            f"{_fmt_cell(ints.get('baseline'))} | "
            f"{_fmt_cell(ints.get('restore_additive'))} | "
            f"{_fmt_cell(ints.get('restore_equal_budget'))} | "
            f"{_fmt_ctrl(ctrls.get('restore_random_equal_budget'))} | "
            f"{_fmt_ctrl(ctrls.get('restore_same_tgrid_nontarget_equal_budget'))} | "
            f"{stc_str} |"
        )

    (out_dir / "EVIDENCE_RESTORATION.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def _aggregate_seed_runs(seed_runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not seed_runs:
        return {"mean_gt_margin": None, "std_gt_margin": None, "mean_correct": 0.0, "per_seed": []}
    margins = [float(r["gt_margin"]) for r in seed_runs if r.get("gt_margin") is not None]
    corrects = [int(r["correct"]) for r in seed_runs]
    strict_corrects = [int(r["correct"]) for r in seed_runs if not r.get("is_tie")]
    return {
        "num_seeds": len(seed_runs),
        "mean_correct": float(np.mean(corrects)),
        "strict_correct_count": int(sum(strict_corrects)),
        "mean_gt_margin": float(np.mean(margins)) if margins else None,
        "std_gt_margin": float(np.std(margins)) if margins else None,
        "min_gt_margin": float(np.min(margins)) if margins else None,
        "max_gt_margin": float(np.max(margins)) if margins else None,
        "per_seed": list(seed_runs),
    }


def run_interventions_with_evaluator(
    *,
    cases: Sequence[dict[str, Any]],
    method_specs: Sequence[tuple[str, float]],
    eval_case_fn: Callable[[dict[str, Any]], dict[str, Any]],
    out_dir: Path,
    meta: dict[str, Any],
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Runs restoration, matched multi-seed controls, and STC 2x2 interventions."""
    case_rows: list[dict[str, Any]] = []
    spatial_rows: list[dict[str, Any]] = []
    seed_list = [int(s) for s in seeds]

    for item in cases:
        bundle = eval_case_fn(item)
        grid_shape = tuple(int(x) for x in bundle["grid_shape"])
        t_grid, h_m, w_m = grid_shape
        total_vis = int(bundle["total_vis"])
        spans = item["evidence_frame_spans"]
        bboxes = item.get("evidence_bboxes")
        ev_idx = evidence_token_indices(spans, grid_shape, bboxes=bboxes)
        ev_tgrid_all_idx = evidence_token_indices(spans, grid_shape, bboxes=None)
        ev_tgrids = sorted({int(i // (h_m * w_m)) for i in ev_tgrid_all_idx.tolist()})

        for m_name, ratio in method_specs:
            m_spec = f"{m_name}@{ratio:.2f}"
            sel = bundle["select_fn"](m_name, ratio)
            kept_idx = np.unique(np.asarray(sel["kept_idx"], dtype=np.int64))
            kept_ev = np.intersect1d(kept_idx, ev_idx, assume_unique=True)
            use_cached = bool(sel.get("use_cached_vis", False))

            swap_plan = build_equal_budget_swap_plan(kept_idx, total_vis, ev_idx)
            evicted = swap_plan["evicted"]
            swap_k = int(swap_plan["added_ev"].size)
            add_idx = build_restored_indices(kept_idx, total_vis, ev_idx, mode="additive")
            eq_idx = swap_plan["restored_idx"]

            interventions: dict[str, dict[str, Any]] = {
                "baseline": bundle["score_fn"](kept_idx, use_cached_vis=use_cached),
                "restore_additive": bundle["score_fn"](add_idx, use_cached_vis=use_cached),
                "restore_equal_budget": bundle["score_fn"](eq_idx, use_cached_vis=use_cached),
            }
            if use_cached:
                interventions["stc_cache_off_fixed_prune"] = bundle["score_fn"](kept_idx, use_cached_vis=False)
                interventions["stc_cache_off_restored_equal_budget"] = bundle["score_fn"](eq_idx, use_cached_vis=False)
                interventions["stc_cache_off_restored_additive"] = bundle["score_fn"](add_idx, use_cached_vis=False)

            rand_eq_runs: list[dict[str, Any]] = []
            rand_add_runs: list[dict[str, Any]] = []
            nontarget_runs: list[dict[str, Any]] = []
            infeasible_controls: dict[str, str] = {}
            all_idx_arr = np.arange(total_vis, dtype=np.int64)
            rand_eq_pool_size = int(
                np.setdiff1d(all_idx_arr, np.union1d(kept_idx, ev_idx), assume_unique=True).size
            )
            nontarget_pool_size: int | None = None
            if bboxes is not None and len(bboxes) > 0:
                nontarget_pool_size = int(
                    np.setdiff1d(ev_tgrid_all_idx, np.union1d(kept_idx, ev_idx), assume_unique=True).size
                )

            if swap_k > 0 and rand_eq_pool_size < swap_k:
                infeasible_controls["restore_random_equal_budget"] = (
                    f"pool_size({rand_eq_pool_size}) < swap_k({swap_k})"
                )
            if nontarget_pool_size is not None:
                if swap_k <= 0:
                    infeasible_controls["restore_same_tgrid_nontarget_equal_budget"] = "swap_k == 0"
                elif nontarget_pool_size < swap_k:
                    infeasible_controls["restore_same_tgrid_nontarget_equal_budget"] = (
                        f"pool_size({nontarget_pool_size}) < swap_k({swap_k})"
                    )

            for sd in seed_list:
                if "restore_random_equal_budget" not in infeasible_controls:
                    r_eq_idx = build_random_equal_budget_indices(
                        kept_idx, total_vis, ev_idx, evicted, swap_k, seed=sd
                    )
                    if r_eq_idx is not None:
                        r_eq_res = bundle["score_fn"](r_eq_idx, use_cached_vis=use_cached)
                        if int(r_eq_res["kept_vis_tokens"]) != int(kept_idx.size):
                            raise ValueError(
                                f"Budget mismatch on restore_random_equal_budget: "
                                f"{r_eq_res['kept_vis_tokens']} != {kept_idx.size}"
                            )
                        r_eq_res["seed"] = sd
                        rand_eq_runs.append(r_eq_res)

                r_add_idx = build_restored_indices(
                    kept_idx, total_vis, ev_idx, mode="random_control", seed=sd
                )
                r_add_res = bundle["score_fn"](r_add_idx, use_cached_vis=use_cached)
                r_add_res["seed"] = sd
                rand_add_runs.append(r_add_res)

                if (
                    nontarget_pool_size is not None
                    and "restore_same_tgrid_nontarget_equal_budget" not in infeasible_controls
                ):
                    nt_out = build_same_tgrid_nontarget_equal_budget_indices(
                        kept_idx, ev_idx, ev_tgrid_all_idx, evicted, swap_k, seed=sd
                    )
                    if nt_out is not None:
                        nt_idx, pool_sz = nt_out
                        nt_res = bundle["score_fn"](nt_idx, use_cached_vis=use_cached)
                        if int(nt_res["kept_vis_tokens"]) != int(kept_idx.size):
                            raise ValueError(
                                f"Budget mismatch on restore_same_tgrid_nontarget_equal_budget: "
                                f"{nt_res['kept_vis_tokens']} != {kept_idx.size}"
                            )
                        nt_res["seed"] = sd
                        nt_res["pool_size"] = pool_sz
                        nontarget_runs.append(nt_res)

            multi_seed_controls: dict[str, Any] = {
                "restore_random_additive": _aggregate_seed_runs(rand_add_runs),
            }
            if rand_eq_runs:
                multi_seed_controls["restore_random_equal_budget"] = _aggregate_seed_runs(rand_eq_runs)
            if nontarget_runs:
                multi_seed_controls["restore_same_tgrid_nontarget_equal_budget"] = _aggregate_seed_runs(nontarget_runs)

            overlays = bundle["render_overlays_fn"](
                qid=str(item["question_id"]),
                m_spec=m_spec,
                kept_idx=kept_idx,
                ev_tgrids=ev_tgrids,
                grid_shape=grid_shape,
            )

            case_rows.append(
                {
                    "question_id": str(item["question_id"]),
                    "video_id": str(item["video_id"]),
                    "answer": str(item["answer"]).strip().upper(),
                    "method_spec": m_spec,
                    "grid_shape": list(grid_shape),
                    "total_vis_tokens": total_vis,
                    "kept_vis_tokens": int(kept_idx.size),
                    "evidence_frame_spans": spans,
                    "evidence_bboxes": bboxes,
                    "evidence_tgrids": ev_tgrids,
                    "evidence_total_tokens": int(ev_idx.size),
                    "evidence_kept_tokens": int(kept_ev.size),
                    "equal_budget_swap_count": swap_k,
                    "evicted_indices": [int(x) for x in evicted.tolist()],
                    "restored_evidence_indices": [int(x) for x in swap_plan["added_ev"].tolist()],
                    "nontarget_same_tgrid_pool_size": nontarget_pool_size,
                    "infeasible_controls": infeasible_controls,
                    "input_hashes": bundle.get("input_hashes"),
                    "full_reference": bundle["full_reference"],
                    "overlays": overlays,
                    "interventions": interventions,
                    "multi_seed_controls": multi_seed_controls,
                }
            )

            kept_in_ev_grids = kept_idx[np.isin(kept_idx // (h_m * w_m), ev_tgrids)]
            spatial_rows.append(
                {
                    "question_id": str(item["question_id"]),
                    "video_id": str(item["video_id"]),
                    "method_spec": m_spec,
                    "grid_shape": list(grid_shape),
                    "evidence_tgrids": ev_tgrids,
                    "evidence_bboxes": bboxes,
                    "vit_encoded_tgrids": sel.get("vit_encoded_tgrids", list(range(t_grid))),
                    "kept_evidence_tyx": flat_to_tyx(kept_ev, h_m, w_m),
                    "kept_in_evidence_tgrids_tyx": flat_to_tyx(kept_in_ev_grids, h_m, w_m),
                }
            )

    return _write_restoration_outputs(
        out_dir=out_dir,
        case_rows=case_rows,
        spatial_rows=spatial_rows,
        meta=meta,
    )


def _run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Lightweight CPU dry-run exercising index geometry, controls, and serialization."""
    method_specs = parse_method_specs(args.methods)
    seeds = parse_seeds_arg(args.seeds)
    qids = [q.strip() for q in args.qids.split(",") if q.strip()]
    dry_cases = [
        {
            "question_id": qid,
            "video_id": f"dry_vid_{i}",
            "answer": "B",
            "evidence_frame_spans": [[2, 5]],
            "evidence_bboxes": [[0.0, 0.0, 0.5, 0.5]] if i % 2 == 0 else None,
            "frame_paths": [f"frame_{k:03d}.jpg" for k in range(16)],
        }
        for i, qid in enumerate(qids[:3])
    ]

    def _eval_dry_case(item: dict[str, Any]) -> dict[str, Any]:
        # 16 frames -> 8 tgrids, H_m=4, W_m=4 -> 16 tokens/grid, total 128 tokens.
        thw = np.array([[8, 8, 8]], dtype=np.int64)
        total_vis = 128
        grid_shape = infer_spatial_grid_shape(total_vis, thw)
        rng = np.random.default_rng(13)
        feats = rng.normal(size=(total_vis, 16)).astype(np.float32)
        ts = _build_timestamps_from_grid(total_vis, thw)
        ev_set = set(
            evidence_token_indices(
                item["evidence_frame_spans"], grid_shape, bboxes=item.get("evidence_bboxes")
            ).tolist()
        )

        def _score_fn(indices: np.ndarray, *, use_cached_vis: bool = False) -> dict[str, Any]:
            ev_hit = len(set(int(x) for x in indices.tolist()) & ev_set)
            # Simulate accuracy improving as target evidence tokens are restored and un-cached.
            b_logit = 1.0 + 0.15 * ev_hit - (0.6 if use_cached_vis else 0.0)
            logits = {"A": 2.2, "B": float(b_logit), "C": 0.5, "D": 0.3}
            pred, entropy = extract_option_choice(logits)
            ans = str(item["answer"]).strip().upper()
            gt_m = ground_truth_margin(logits, ans)
            return {
                "pred": pred,
                "correct": int(pred == ans),
                "is_tie": _is_tie_margin(gt_m),
                "kept_vis_tokens": int(indices.size),
                "option_logits": logits,
                "option_entropy": entropy,
                "gt_margin": gt_m,
            }

        def _select_fn(m_name: str, ratio: float) -> dict[str, Any]:
            budget = max(1, min(total_vis, int(round(total_vis * ratio))))
            if m_name == "StreamingZeroProbe":
                kept = select_streaming_zero_probe(feats, ts, budget=budget, decay=1.0)
                return {"kept_idx": kept, "use_cached_vis": False}
            if m_name == "UniformTemporalPruner":
                kept = select_uniform_temporal_indices_np(total_vis, budget)
                return {"kept_idx": kept, "use_cached_vis": False}
            # Simulate STC / STC_PrunerOnly selecting 1 token per grid.
            per_grid_b = max(1, int(round((total_vis // 8) * ratio)))
            kept = np.concatenate([np.arange(t * 16, t * 16 + per_grid_b) for t in range(8)])
            enc = [0, 2, 4, 6] if m_name == "STC" else list(range(8))
            return {
                "kept_idx": kept,
                "use_cached_vis": (m_name == "STC"),
                "vit_encoded_tgrids": enc,
            }

        return {
            "grid_shape": grid_shape,
            "total_vis": total_vis,
            "full_reference": _score_fn(np.arange(total_vis, dtype=np.int64)),
            "select_fn": _select_fn,
            "score_fn": _score_fn,
            "render_overlays_fn": lambda **_: [],
        }

    return run_interventions_with_evaluator(
        cases=dry_cases,
        method_specs=method_specs,
        eval_case_fn=_eval_dry_case,
        out_dir=args.out_dir,
        meta={"mode": "dry-run", "qids": [c["question_id"] for c in dry_cases], "seeds": seeds},
        seeds=seeds,
    )


def _run_cloud(args: argparse.Namespace) -> dict[str, Any]:
    if torch is None:
        raise RuntimeError("Cloud mode requires PyTorch and Transformers installed.")
    if not args.manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")
    if not args.annotations.is_file():
        raise FileNotFoundError(f"Annotations JSONL not found: {args.annotations}")

    import transformers  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]
    from transformers import AutoProcessor  # type: ignore[import-not-found]

    try:
        from transformers import AutoModelForImageTextToText

        model_cls: Any = AutoModelForImageTextToText
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_cls = Qwen2_5_VLForConditionalGeneration

    seeds = parse_seeds_arg(args.seeds)
    qids = [q.strip() for q in args.qids.split(",") if q.strip()]
    manifest_sha256 = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    annotations_sha256 = hashlib.sha256(args.annotations.read_bytes()).hexdigest()
    ann_by_qid = {str(r["question_id"]): r for r in _load_jsonl(args.annotations)}
    raw_manifest = _load_jsonl(args.manifest)
    manifest_by_qid = {str(r["question_id"]): r for r in validate_manifest_items(raw_manifest, require_frames=True)}

    cases: list[dict[str, Any]] = []
    for qid in qids:
        if qid not in manifest_by_qid:
            raise KeyError(f"Question {qid!r} not found in manifest {args.manifest}")
        if qid not in ann_by_qid:
            raise KeyError(f"Question {qid!r} not found in annotations {args.annotations}")
        spans = ann_by_qid[qid].get("evidence_frame_spans") or []
        if not spans:
            raise ValueError(f"Question {qid!r} has empty evidence_frame_spans in {args.annotations}")
        merged = dict(manifest_by_qid[qid])
        merged["evidence_frame_spans"] = spans
        if "evidence_bboxes" in ann_by_qid[qid]:
            merged["evidence_bboxes"] = ann_by_qid[qid]["evidence_bboxes"]
        cases.append(merged)

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    processor = AutoProcessor.from_pretrained(args.model_name)
    model_kwargs: dict[str, Any] = {"dtype": torch_dtype, "device_map": "auto"}
    if args.attn_impl:
        model_kwargs["attn_implementation"] = args.attn_impl
    model = model_cls.from_pretrained(args.model_name, **model_kwargs)
    model.eval()
    submods = _resolve_qwen_vl_submodules(model)
    tokenizer = processor.tokenizer
    option_token_ids = {
        letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
        for letter in OPTION_LETTERS
    }
    video_tid = getattr(getattr(model, "config", None), "video_token_id", None)
    if video_tid is None:
        video_tid = tokenizer.convert_tokens_to_ids("<|video_pad|>")

    method_specs = parse_method_specs(args.methods)

    def _eval_cloud_case(item: dict[str, Any]) -> dict[str, Any]:
        frames_input = [Image.open(p).convert("RGB") for p in item["frame_paths"]]
        prompt_text = build_mcqa_prompt(item["question"], item["options"])
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": frames_input},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat_text], videos=[frames_input], padding=True, return_tensors="pt")
        inputs = inputs.to(getattr(model, "device", "cuda"))

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        video_grid_thw = inputs["video_grid_thw"]
        pixel_values_videos = inputs["pixel_values_videos"].to(dtype=torch_dtype)

        with torch.inference_mode():
            input_ids_sha256 = hashlib.sha256(
                input_ids.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            pixel_values_sha256 = hashlib.sha256(
                pixel_values_videos.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            ).hexdigest()

            base_embeds = submods["embed_tokens"](input_ids).clone()
            if hasattr(model, "get_video_features"):
                vis_full_raw = model.get_video_features(pixel_values_videos, video_grid_thw)
            else:
                vis_full_raw = submods["visual"](pixel_values_videos, grid_thw=video_grid_thw)
            vis_feats_full = _unwrap_visual_features(vis_full_raw).to(
                device=base_embeds.device, dtype=base_embeds.dtype
            )
            vis_mask = input_ids[0] == int(video_tid)
            vis_positions = vis_mask.nonzero(as_tuple=True)[0]
            total_vis = int(vis_mask.sum().item())
            grid_shape = infer_spatial_grid_shape(total_vis, video_grid_thw)

            position_ids = _compute_video_rope_position_ids(
                submods["get_rope_index"],
                input_ids=input_ids,
                attention_mask=attention_mask,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=inputs.get("second_per_grid_ts"),
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
            )

            embeds_full = base_embeds.clone()
            embeds_full[0, vis_mask] = vis_feats_full

            vis_feats_cached: list[Any] = [None]

            def _score_fn(indices: np.ndarray, *, use_cached_vis: bool = False) -> dict[str, Any]:
                kept_rel = torch.as_tensor(indices, device=base_embeds.device, dtype=torch.long)
                keep_mask = ~vis_mask
                if kept_rel.numel() > 0:
                    keep_mask[vis_positions[kept_rel]] = True
                src_embeds = embeds_full
                if use_cached_vis and vis_feats_cached[0] is not None:
                    src_embeds = base_embeds.clone()
                    src_embeds[0, vis_mask] = vis_feats_cached[0]
                comp_embeds = src_embeds[:, keep_mask, :]
                comp_attn = attention_mask[:, keep_mask]
                comp_pos = position_ids[:, :, keep_mask] if position_ids.ndim == 3 else position_ids[:, keep_mask]
                lm_out = submods["language_model"](
                    inputs_embeds=comp_embeds,
                    attention_mask=comp_attn,
                    position_ids=comp_pos,
                    use_cache=False,
                )
                last_logits = submods["lm_head"](lm_out.last_hidden_state[:, -1:, :])[0, -1, :]
                raw_logits = {
                    letter: float(last_logits[tok_id].detach().cpu().item())
                    for letter, tok_id in option_token_ids.items()
                }
                non_finite = not all(np.isfinite(v) for v in raw_logits.values())
                if non_finite:
                    pred, entropy = "INVALID", float("nan")
                else:
                    pred, entropy = extract_option_choice(raw_logits)
                ans = str(item["answer"]).strip().upper()
                gt_m = ground_truth_margin(raw_logits, ans)
                return {
                    "pred": pred,
                    "correct": int((not non_finite) and pred == ans),
                    "is_tie": _is_tie_margin(gt_m),
                    "kept_vis_tokens": int(kept_rel.numel()),
                    "option_logits": raw_logits,
                    "option_entropy": entropy,
                    "gt_margin": gt_m,
                }

            def _select_fn(m_name: str, ratio: float) -> dict[str, Any]:
                target_budget = max(1, min(total_vis, int(round(total_vis * float(ratio)))))
                if m_name == "StreamingZeroProbe":
                    ts = _build_timestamps_from_grid(total_vis, video_grid_thw)
                    kept = select_streaming_zero_probe(vis_feats_full, ts, budget=target_budget, decay=1.0)
                    return {"kept_idx": kept, "use_cached_vis": False}
                if m_name == "UniformTemporalPruner":
                    kept = select_uniform_temporal_indices_np(total_vis, target_budget)
                    return {"kept_idx": kept, "use_cached_vis": False}
                if m_name in ("STC", "STC_PrunerOnly"):
                    cacher_strategy = "selective" if m_name == "STC" else "none"
                    engine = STCEngine(
                        cacher_strategy=cacher_strategy,
                        prune_strategy="gaussian",
                        budget_ratio=float(ratio),
                    )
                    if cacher_strategy == "selective":
                        v_cached, v_stats = engine.encode_video_with_cacher(
                            model=model,
                            submods=submods,
                            pixel_values_videos=pixel_values_videos,
                            video_grid_thw=video_grid_thw,
                            dtype=torch_dtype,
                        )
                        v_cached = v_cached.to(device=base_embeds.device, dtype=base_embeds.dtype)
                        vis_feats_cached[0] = v_cached
                        kept_t = engine.prune_visual_tokens_torch(v_cached, num_grids=grid_shape[0])
                        return {
                            "kept_idx": kept_t.detach().cpu().numpy(),
                            "use_cached_vis": True,
                            "vit_encoded_tgrids": list(v_stats.get("vit_encoded_tgrids", [])),
                        }
                    kept_t = engine.prune_visual_tokens_torch(vis_feats_full, num_grids=grid_shape[0])
                    return {
                        "kept_idx": kept_t.detach().cpu().numpy(),
                        "use_cached_vis": False,
                        "vit_encoded_tgrids": list(range(grid_shape[0])),
                    }
                raise ValueError(f"Unsupported method {m_name!r}")

            def _render_overlays_fn(
                *,
                qid: str,
                m_spec: str,
                kept_idx: np.ndarray,
                ev_tgrids: Sequence[int],
                grid_shape: tuple[int, int, int],
            ) -> list[str]:
                _, h_m, w_m = grid_shape
                per_grid = h_m * w_m
                saved: list[str] = []
                safe_spec = m_spec.replace("@", "_")
                bboxes = item.get("evidence_bboxes")
                ev_frames: list[tuple[int, Sequence[float] | None]] = []
                seen_f: set[int] = set()
                for idx_sp, (f0, f1) in enumerate(item["evidence_frame_spans"]):
                    sp_box = bboxes[idx_sp] if (bboxes and idx_sp < len(bboxes)) else (bboxes[-1] if bboxes else None)
                    step = max(1, (f1 - f0 + 1) // 2)
                    for f in range(int(f0), int(f1) + 1, step):
                        if f not in seen_f:
                            seen_f.add(f)
                            ev_frames.append((f, sp_box))
                for f_idx, f_box in ev_frames[: int(args.max_overlay_frames)]:
                    if f_idx < 0 or f_idx >= len(item["frame_paths"]):
                        continue
                    t = min(grid_shape[0] - 1, f_idx // 2)
                    in_t = kept_idx[(kept_idx >= t * per_grid) & (kept_idx < (t + 1) * per_grid)] - t * per_grid
                    kept_yx = {(int(i // w_m), int(i % w_m)) for i in in_t.tolist()}
                    out_png = args.out_dir / "overlays" / f"{qid}_{safe_spec}_f{f_idx:03d}_t{t:02d}.png"
                    if render_spatial_overlay(Path(item["frame_paths"][f_idx]), kept_yx, h_m, w_m, out_png, bbox=f_box):
                        saved.append(str(out_png))
                return saved

            full_ref = _score_fn(np.arange(total_vis, dtype=np.int64), use_cached_vis=False)

            def _re_encode_vis_hash() -> str:
                if hasattr(model, "get_video_features"):
                    raw = model.get_video_features(pixel_values_videos, video_grid_thw)
                else:
                    raw = submods["visual"](pixel_values_videos, grid_thw=video_grid_thw)
                feats = _unwrap_visual_features(raw).detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                return hashlib.sha256(feats).hexdigest()

            return {
                "grid_shape": grid_shape,
                "total_vis": total_vis,
                "input_hashes": {
                    "input_ids_sha256": input_ids_sha256,
                    "pixel_values_sha256": pixel_values_sha256,
                },
                "full_reference": full_ref,
                "select_fn": _select_fn,
                "score_fn": _score_fn,
                "render_overlays_fn": _render_overlays_fn,
                "re_encode_vis_hash_fn": _re_encode_vis_hash,
            }

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    sdpa_state = {
        "flash": bool(torch.backends.cuda.flash_sdp_enabled()) if torch.cuda.is_available() else False,
        "mem_efficient": bool(torch.backends.cuda.mem_efficient_sdp_enabled()) if torch.cuda.is_available() else False,
        "math": bool(torch.backends.cuda.math_sdp_enabled()) if torch.cuda.is_available() else False,
    }
    cloud_meta = {
        "mode": "cloud",
        "git_head": _git_head_short(REPO_ROOT),
        "model_name": str(args.model_name),
        "torch_version": str(getattr(torch, "__version__", "unknown")),
        "transformers_version": str(getattr(transformers, "__version__", "unknown")),
        "cuda_version": str(getattr(torch.version, "cuda", None)),
        "gpu_name": gpu_name,
        "sdpa_backends": sdpa_state,
        "manifest_sha256": manifest_sha256,
        "annotations_sha256": annotations_sha256,
        "dtype": str(args.dtype),
        "attn_impl": args.attn_impl,
        "qids": qids,
        "seeds": seeds,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with torch.inference_mode():
        if int(args.drift_check_repeats) > 0:
            repeats = int(args.drift_check_repeats)
            drift_rows: list[dict[str, Any]] = []
            for item in cases:
                bundle = _eval_cloud_case(item)
                vis_hashes = [bundle["re_encode_vis_hash_fn"]() for _ in range(repeats)]
                full_runs = [
                    bundle["score_fn"](np.arange(int(bundle["total_vis"]), dtype=np.int64), use_cached_vis=False)
                    for _ in range(repeats)
                ]
                full_max_diff = max(
                    abs(full_runs[0]["option_logits"][k] - r["option_logits"][k])
                    for r in full_runs[1:]
                    for k in OPTION_LETTERS
                ) if repeats > 1 else 0.0
                method_drifts: dict[str, Any] = {}
                for m_name, ratio in method_specs:
                    m_spec = f"{m_name}@{ratio:.2f}"
                    sel0 = bundle["select_fn"](m_name, ratio)
                    kept0 = np.unique(np.asarray(sel0["kept_idx"], dtype=np.int64))
                    use_c = bool(sel0.get("use_cached_vis", False))
                    fixed_runs = [bundle["score_fn"](kept0, use_cached_vis=use_c) for _ in range(repeats)]
                    sel_repeats = [
                        np.unique(np.asarray(bundle["select_fn"](m_name, ratio)["kept_idx"], dtype=np.int64)).tolist()
                        for _ in range(repeats)
                    ]
                    m_max_diff = max(
                        abs(fixed_runs[0]["option_logits"][k] - r["option_logits"][k])
                        for r in fixed_runs[1:]
                        for k in OPTION_LETTERS
                    ) if repeats > 1 else 0.0
                    method_drifts[m_spec] = {
                        "kept_vis_tokens": int(kept0.size),
                        "selector_deterministic": all(sr == sel_repeats[0] for sr in sel_repeats),
                        "fixed_index_max_abs_logit_diff": float(m_max_diff),
                        "fixed_index_pred_set": sorted({r["pred"] for r in fixed_runs}),
                        "repeats": fixed_runs,
                    }
                drift_rows.append(
                    {
                        "question_id": str(item["question_id"]),
                        "input_hashes": bundle["input_hashes"],
                        "vit_feature_hashes_unique": len(set(vis_hashes)),
                        "full_max_abs_logit_diff": float(full_max_diff),
                        "full_pred_set": sorted({r["pred"] for r in full_runs}),
                        "methods": method_drifts,
                    }
                )
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "drift_check.json").write_text(
                json.dumps(
                    _sanitize_json_value({"meta": cloud_meta, "repeats": repeats, "cases": drift_rows}),
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

        return run_interventions_with_evaluator(
            cases=cases,
            method_specs=method_specs,
            eval_case_fn=_eval_cloud_case,
            out_dir=args.out_dir,
            meta=cloud_meta,
            seeds=seeds,
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Spatial token inspection & evidence restoration intervention.")
    p.add_argument("--mode", choices=["dry-run", "cloud"], default="dry-run")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_128F)
    p.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS_128F)
    p.add_argument("--model-name", type=str, default="/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--qids", type=str, default=",".join(DEFAULT_CLEAR_VISUAL_QIDS))
    p.add_argument("--methods", type=str, default=",".join(DEFAULT_METHODS))
    p.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    p.add_argument("--drift-check-repeats", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--max-overlay-frames", type=int, default=4)
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.mode == "dry-run":
        payload = _run_dry_run(args)
    else:
        payload = _run_cloud(args)
    print(f"[run_evidence_restoration] wrote {len(payload['cases'])} rows -> {args.out_dir / 'EVIDENCE_RESTORATION.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
