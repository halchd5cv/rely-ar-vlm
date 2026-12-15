import numpy as np

from research.visual_memory import c3_conditional_recovery as c3
from research.visual_memory import c9_common3300 as c9


def test_common_3300_matches_intersection_of_all_c3_plans():
    n = 15360
    backbone = np.linspace(0, n - 1, 1900, dtype=np.int64)
    common = c9.common_3300_indices(n, backbone)
    assert len(common) == 3300
    assert np.all(np.diff(common) > 0)

    all_plans = c3.plans(n, backbone, "vid_test")[:16]
    inter = all_plans[0]
    for row in all_plans[1:]:
        inter = np.intersect1d(inter, row)
    assert np.array_equal(common, inter)
