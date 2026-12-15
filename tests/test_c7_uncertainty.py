import numpy as np

from research.visual_memory import c7_uncertainty as c7


def test_held_labels_and_gaps_cannot_change_training():
    rng = np.random.default_rng(55)
    folds = np.arange(8)//2
    x = rng.normal(size=(8, 3, 16, 4))
    gap = rng.uniform(size=(8, 3))
    y = c7.c4.ranks(rng.normal(size=(8, 3, 16)))
    cuts, pred = c7.fit(x, gap, y, folds)
    y[:2] *= -1
    gap[1] = 100
    new_cuts, changed = c7.fit(x, gap, y, folds)
    assert cuts[0] == new_cuts[0] == np.median(gap[2:])
    for k in pred:
        np.testing.assert_allclose(pred[k][0], changed[k][0])


def test_interaction_reverses_segment_order_with_state():
    folds = np.arange(8)//2
    gap = np.tile([0., 1., 2.], (8, 1))
    x = np.broadcast_to(np.arange(16.), (8, 3, 16))
    y = c7.c4.ranks(x*np.where(gap <= 1, 1, -1)[..., None])
    cuts, pred = c7.fit(x[..., None], gap, y, folds)
    assert np.all(cuts == 1)
    np.testing.assert_array_equal(pred["full"].argmax(-1), y.argmax(-1))
    assert np.all(pred["add"].argmax(-1) == 15)


def test_resampling_preserves_group_denominators_and_ties():
    x = np.array([[1., 0., 0.], [0., 0., 1.]])
    mask = np.array([[True, False, False], [True, True, False]])
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    avg, boot = c7.estimate(x, mask, draws)
    assert avg == 1/3
    np.testing.assert_allclose(boot, [1, 1/3, 0])
    np.testing.assert_allclose(c7.weights(np.array([2., 2., 1.])), [.5, .5, 0.])
