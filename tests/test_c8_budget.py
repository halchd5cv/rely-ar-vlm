from itertools import combinations
from math import comb

import numpy as np

from research.visual_memory import c8_budget as c8


def test_uniform_random_exact_order_statistics():
    assert len(c8.FOUR) == 1820
    expected = [comb(i, 3)/comb(16, 4) for i in range(16)]
    np.testing.assert_allclose(c8.select(c8.FOUR, np.arange(16)), expected)
    np.testing.assert_allclose(c8.select(c8.FOUR, np.ones(16)), np.ones(16)/16)


def test_set_and_winner_ties_are_separate():
    scores = np.array([9, 8, 7, 6, 6, 6] + [0]*10)
    sets = c8.top_sets(scores)
    np.testing.assert_array_equal(sets, [[0,1,2,3], [0,1,2,4], [0,1,2,5]])
    js = np.array([2, 0, 0, 2, 3, 0] + [0]*10)
    np.testing.assert_allclose(c8.select(sets, js), [.5, 0, 0, 1/6, 1/3]+[0]*11)


def test_equal_allocation_matches_fixed_count_randomization():
    high = np.array([True, False, False, True])
    js = np.array([1., 0., .5, .5])
    u = np.array([.5, 1., 0., 0.])
    gate, equal = c8.allocations(js, u, high)
    np.testing.assert_allclose(gate, [1, 1, 0, .5])
    exact = [np.where(np.isin(np.arange(4), pair), js, u) for pair in combinations(range(4), 2)]
    np.testing.assert_allclose(equal, np.mean(exact, axis=0))


def test_swap_keeps_pool_and_gold_cannot_change_js():
    scores = np.tile(np.arange(16.), (1,3,1))
    reverse = scores[..., ::-1]
    js = scores.copy()
    js[0,1:] = reverse[0,1:]
    a = c8.routes(js, scores, scores, scores)
    b = c8.routes(js, reverse, scores, scores)
    assert a["visual"][0]["swap"][0,0,12] == 1
    for pool in c8.POOLS:
        for k in ("js", "mean", "swap"):
            np.testing.assert_array_equal(a[pool][0][k], b[pool][0][k])
