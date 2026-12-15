import numpy as np
import pytest

from research.visual_memory import c9_compression_anatomy as c9


def test_decompose_harm_fix_exact_counts():
    t = [1, 1, 1, 0, 0, 0]
    c = [1, 0, 0, 1, 0, 0]
    res = c9.decompose_harm_fix(t, c)
    assert res["n"] == 6
    assert res["both_ok"] == 1
    assert res["harm"] == 2
    assert res["fix"] == 1
    assert res["both_wrong"] == 2
    assert res["harm_rate"] == pytest.approx(2 / 3)
    assert res["fix_rate"] == pytest.approx(1 / 3)
    assert res["net_pp"] == pytest.approx((1 - 2) / 6 * 100.0)


def test_positive_top2_concentration():
    assert c9.positive_top2_concentration(np.array([-1.0, 0.0, -0.5])) == 0.0
    u = np.array([0.0, 3.0, 1.0, 0.0, 4.0, 2.0])  # positive sum = 10, top2 = 4+3 = 7
    assert c9.positive_top2_concentration(u) == pytest.approx(0.7)
