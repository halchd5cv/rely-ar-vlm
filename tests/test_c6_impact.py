import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.special import softmax
from scipy.stats import spearmanr

from research.visual_memory import c6_impact as c6


def test_magnitude_does_not_determine_direction():
    z = np.zeros((len(c6.ARMS), 4))
    z[c6.U] = [0, 1, 0, 0]
    z[0] = [2, 1, 0, 0]
    z[1] = [0, 1, 2, 0]
    z[2] = z[c6.U]+7
    s, _ = c6.impact(z, np.array(0))
    ref = jensenshannon(softmax(z[0]), softmax(z[c6.U]))**2
    np.testing.assert_allclose(s["js"][:3], [ref, ref, 0], atol=1e-14)
    np.testing.assert_array_equal(s["margin"][:3], [2, -1, 0])
    np.testing.assert_array_equal(s["flip"][:3], [1, 0, 0])
    assert s["log_gt"][0] > 0 > s["log_gt"][1]


def test_cyclic_relabel_and_ties():
    z = np.random.default_rng(55).normal(size=(len(c6.ARMS), 4))
    s, _ = c6.impact(np.stack([np.roll(z, j, axis=-1) for j in range(4)]), np.arange(4))
    for v in s.values():
        np.testing.assert_allclose(v, np.tile(v[0], (4, 1)), atol=1e-14)
    assert c6.chosen(np.ones(16), np.arange(16)) == 7.5
    a, b = np.array([1, 2, 2, 4]), np.array([3, 1, 1, 2])
    np.testing.assert_allclose(c6.rho(a, b), spearmanr(a, b).statistic)
    assert np.isnan(c6.rho(a, np.ones(4)))


def test_bootstrap_resamples_videos():
    x = np.array([[1., 1., 1.], [-1., -1., -1.]])
    draws = np.array([[0, 0], [1, 1]])
    np.testing.assert_allclose(c6.interval(x, draws), [6, 0., -.95, .95])
