import numpy as np
import pytest

from research.visual_memory import c20_localization as c20
from research.visual_memory import c21_intersection as c21


def test_grid_schedule():
    seg = c20.segments(15360, 256)
    plans = c20.make_plans(seg, np.linspace(0, 15359, 1900, dtype=int))
    arms = c20.schedule(seg, plans, True)
    assert sum(len(s) for _,_,s in arms.values()) == 424
    for j, name in enumerate(c20.ENDPOINTS):
        src, pos, _ = arms[name]
        donor = arms[c20.ENDPOINTS[1-j]][0]
        for family in c20.FAMILIES:
            for i in range(8):
                group, _, shifts = arms[f"{j}_{family}_{i}"]
                assert shifts == (0,)
                used = np.zeros(3500, int)
                for k in range(8):
                    cell = f"{i}_{k}" if family == "local" else f"{k}_{i}"
                    swapped, coords, held = arms[f"{j}_cell_{cell}"]
                    assert held == (1,2,3) and np.array_equal(coords, pos)
                    mask = swapped != src
                    assert mask.sum() == 25 and np.array_equal(swapped[mask], donor[mask])
                    used += mask
                np.testing.assert_array_equal(used, src != group)


def test_tied_controls():
    grid = np.zeros((8,8))
    grid[0,0] = 14
    result = c21.contrasts(grid, [0,1], [0])
    assert result == dict(hit=7, same_row=0, same_col=1, neither=0, gap=6.5)
    assert c21.contrasts(grid, range(8), range(8))["gap"] == pytest.approx(0)


def test_held_cells_cannot_reselect(tmp_path):
    rows = []
    for j, name in enumerate(c20.ENDPOINTS):
        def add(arm, shift, value):
            rows.append(dict(question_id="q", arm=arm, shift=shift, margin=value, pred="A"))
        for s in range(4):
            add(name, s, 0)
        for i in range(8):
            add(f"{j}_local_{i}", 0, int(i == 2))
            add(f"{j}_spread_{i}", 0, int(i == 4))
            for k in range(8):
                for s in (1,2,3):
                    add(f"{j}_cell_{i}_{k}", s, 10*(i == k == 7) + j*((i,k) == (2,4)))
    cases = [dict(video_id=v, rows=rows) for v in c21.REFERENCES]
    stats = c21.summarize(cases, tmp_path)
    assert stats["dev24"]["gap_ci95"] == [.5, .5]
    assert stats["replay8"]["abs_margin_gap"] == .5
