"""Unit and dry-run tests for ``research.visual_memory.run_evidence_restoration``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.run_evidence_restoration import (  # noqa: E402
    build_equal_budget_swap_plan,
    build_random_equal_budget_indices,
    build_restored_indices,
    build_same_tgrid_nontarget_equal_budget_indices,
    evidence_token_indices,
    flat_to_tyx,
    ground_truth_margin,
    infer_spatial_grid_shape,
    main as restoration_main,
    render_spatial_overlay,
)


def test_spatial_grid_tyx_and_evidence_indices() -> None:
    shape = infer_spatial_grid_shape(128, np.array([[8, 8, 8]], dtype=np.int64))
    assert shape == (8, 4, 4)

    tyx = flat_to_tyx([0, 5, 16, 127], h_m=4, w_m=4)
    assert tyx == [[0, 0, 0], [0, 1, 1], [1, 0, 0], [7, 3, 3]]

    # Span [2, 3] -> tgrid 1 -> 16 tokens [16..31]
    ev_full = evidence_token_indices([[2, 3]], shape, temporal_patch_size=2)
    assert ev_full.tolist() == list(range(16, 32))

    # With bbox covering top-left quadrant [0.0, 0.0, 0.5, 0.5] -> (y in {0,1}, x in {0,1}) on tgrid 1
    ev_box = evidence_token_indices(
        [[2, 3]], shape, temporal_patch_size=2, bboxes=[[0.0, 0.0, 0.5, 0.5]]
    )
    assert ev_box.tolist() == [16, 17, 20, 21]


def test_build_restored_indices_controls_and_gt_margin() -> None:
    kept = np.array([0, 1, 2, 3, 16, 40, 41, 42], dtype=np.int64)
    ev = np.array([16, 17, 18, 19], dtype=np.int64)
    total_vis = 64

    add = build_restored_indices(kept, total_vis, ev, mode="additive")
    assert add.tolist() == [0, 1, 2, 3, 16, 17, 18, 19, 40, 41, 42]

    eq = build_restored_indices(kept, total_vis, ev, mode="equal_budget")
    assert eq.size == kept.size
    assert set(ev.tolist()).issubset(set(eq.tolist()))

    rnd = build_restored_indices(kept, total_vis, ev, mode="random_control", seed=7)
    assert rnd.size == add.size
    assert set(rnd.tolist()) & {17, 18, 19} == set()

    mg = ground_truth_margin({"A": 1.5, "B": 3.2, "C": 2.0, "D": 0.1}, "B")
    assert mg == pytest.approx(1.2)
    mg_wrong = ground_truth_margin({"A": 1.5, "B": 3.2, "C": 2.0, "D": 0.1}, "C")
    assert mg_wrong == pytest.approx(-1.2)


def test_matched_equal_budget_random_and_same_tgrid_nontarget_controls() -> None:
    # 4 tgrids x 4x4 = 64 tokens; tgrid 1 is [16..31]. Target bbox covers [16, 17, 20, 21].
    kept = np.array([0, 1, 2, 3, 16, 25, 40, 41, 42], dtype=np.int64)
    ev = np.array([16, 17, 20, 21], dtype=np.int64)
    ev_tgrid_all = np.arange(16, 32, dtype=np.int64)
    total_vis = 64

    plan = build_equal_budget_swap_plan(kept, total_vis, ev)
    evicted = plan["evicted"]
    swap_k = int(plan["added_ev"].size)
    assert swap_k == 3
    assert plan["restored_idx"].size == kept.size

    rand_eq = build_random_equal_budget_indices(kept, total_vis, ev, evicted, swap_k, seed=101)
    assert rand_eq.size == kept.size
    assert set(rand_eq.tolist()) & set(evicted.tolist()) == set()
    assert set(rand_eq.tolist()) & {17, 20, 21} == set()

    nt_out = build_same_tgrid_nontarget_equal_budget_indices(
        kept, ev, ev_tgrid_all, evicted, swap_k, seed=202
    )
    assert nt_out is not None
    nt_idx, pool_sz = nt_out
    assert pool_sz == 11  # 16 in tgrid 1 minus {16,17,20,21,25} = 11
    assert nt_idx.size == kept.size
    assert set(nt_idx.tolist()) & set(evicted.tolist()) == set()
    added_nt = set(nt_idx.tolist()) - set(kept.tolist())
    assert len(added_nt) == 3
    assert added_nt.issubset(set(ev_tgrid_all.tolist()) - set(ev.tolist()))


def test_render_spatial_overlay_and_dry_run_cli(tmp_path: Path) -> None:
    from PIL import Image  # type: ignore[import-not-found]

    src = tmp_path / "frame.jpg"
    Image.new("RGB", (112, 112), color=(120, 140, 160)).save(src)
    out_png = tmp_path / "overlay.png"
    assert render_spatial_overlay(src, {(0, 0), (1, 1)}, 4, 4, out_png) is True
    assert out_png.is_file()
    assert render_spatial_overlay(tmp_path / "missing.jpg", set(), 4, 4, out_png) is False

    out_dir = tmp_path / "dry_restore"
    rc = restoration_main(
        [
            "--mode",
            "dry-run",
            "--qids",
            "850-1,845-3",
            "--methods",
            "StreamingZeroProbe@0.25,STC@0.25",
            "--seeds",
            "42,101,202",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    res_path = out_dir / "evidence_restoration_results.json"
    sp_path = out_dir / "spatial_indices.jsonl"
    md_path = out_dir / "EVIDENCE_RESTORATION.md"
    assert res_path.is_file()
    assert sp_path.is_file()
    assert md_path.is_file()

    data = json.loads(res_path.read_text(encoding="utf-8"))
    assert len(data["cases"]) == 4  # 2 qids x 2 methods
    stc_rows = [r for r in data["cases"] if r["method_spec"] == "STC@0.25"]
    assert "stc_cache_off_fixed_prune" in stc_rows[0]["interventions"]
    assert "stc_cache_off_restored_equal_budget" in stc_rows[0]["interventions"]
    assert "restore_random_equal_budget" in stc_rows[0]["multi_seed_controls"]
    assert stc_rows[0]["multi_seed_controls"]["restore_random_equal_budget"]["num_seeds"] == 3
    # Case 0 ("850-1") has evidence_bboxes in dry-run, so same-tgrid non-target control must exist
    assert "restore_same_tgrid_nontarget_equal_budget" in stc_rows[0]["multi_seed_controls"]
    sp_lines = [json.loads(l) for l in sp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(sp_lines) == 4
    assert "kept_in_evidence_tgrids_tyx" in sp_lines[0]
