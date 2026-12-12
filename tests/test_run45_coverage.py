import json

import numpy as np
import pytest

from research.visual_memory.eval_run44 import ROOT, TARGETS
from research.visual_memory.spatial_coverage import coverage_report, coverage_swaps, RANDOM_ARMS


def test_run43_replay():
    root = ROOT / "cycle2_position_scan_dev32_run43"
    def loss(idx):
        return sum(dist[idx[idx // area == t] % area].min(axis=0).sum() for t in times)

    totals = []
    baseline = []
    for path in sorted(root.glob("video_*.npz")):
        rows = list(map(json.loads, path.with_suffix(".jsonl").read_bytes().splitlines()))
        vid = rows[0]["video_id"]
        if vid in TARGETS.values():
            continue
        for q in sorted({r["question_id"] for r in rows}):
            baseline.append([sum(r["correct"] for r in rows if r["question_id"] == q and r["arm"] == a)
                             for a in ("A1", "C1", "D1")])
        with np.load(path) as data:
            hw = tuple(data["grid"][0, 1:] // 2)
            area = hw[0] * hw[1]
            coords = np.indices(hw).reshape(2, -1).T
            dist = ((coords[:, None] - coords) ** 2).sum(axis=2)
            c, d = data["C"], data["D"]
        banks = coverage_swaps(c, d, hw)
        removed = np.setdiff1d(c, banks["coverage"])
        times = np.unique(removed // area)
        assert len(times) == len(removed) > 0 and not np.intersect1d(removed, d).size
        for idx in banks.values():
            assert len(idx) == len(set(idx)) == 3800
            np.testing.assert_array_equal(idx // area, np.sort(c) // area)
            np.testing.assert_array_equal(np.setdiff1d(c, idx), removed)
            assert set(idx) - set(c) <= set(d)
        best = loss(banks["coverage"])
        random = [loss(banks[a]) for a in RANDOM_ARMS]
        assert best <= min(random)
        totals.append((len(times), loss(c), best, np.mean(random)))
    assert len(totals) == 29
    full, compressed, larger = np.array(baseline).T
    assert len(full) == 87
    print("Full, 3800, 7680", full.sum(), compressed.sum(), larger.sum())
    print("3800 improves / hurts vs Full", sum(compressed > full), sum(compressed < full))
    print("grids, original, coverage, random", np.sum(totals, axis=0))
    print("min/max grids", min(t[0] for t in totals), max(t[0] for t in totals))


def test_video_pairing():
    rows = [dict(video_id=vid, arm=arm, correct=int(arm == "coverage" and vid == "a"),
                 gt_margin=float(arm == "random0"))
            for vid in ("a", "b") for arm in ("coverage", "3800", *RANDOM_ARMS)]
    result = coverage_report(rows)
    assert result["correct"]["coverage-3800"]["delta"] == .5
    assert result["gt_margin"]["coverage-random"]["delta"] == pytest.approx(-.2)
    assert result["correct"]["coverage-random"]["video_bootstrap_95"] == [0, 1]
