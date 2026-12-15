import numpy as np

from research.visual_memory import c4_predictability as c4


def test_tie_aware_recall_and_accuracy():
    scores = np.zeros((1, 3, 16))
    target = np.broadcast_to(np.arange(16), scores.shape)
    held = np.zeros_like(scores)
    held[..., -1] = 1
    accuracy, rho, recall = c4.evaluate(scores, target, held)
    np.testing.assert_allclose(accuracy, 1/16)
    assert np.isnan(rho).all()
    np.testing.assert_allclose(recall, .25)
    scores[..., 13:] = 1
    np.testing.assert_allclose(c4.top4(scores)[..., :13], 1/13)
    np.testing.assert_allclose(c4.top4(scores).sum(-1), 4)


def test_held_video_labels_and_train_scaling_do_not_leak():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(8, 3, 16, 5))
    y = rng.normal(size=x.shape[:-1])
    folds = np.arange(8) % 4
    held = folds == 0
    test = x.copy()
    before = c4.predict(x, y, folds, test)
    x[held] = 1e6
    y[held] = 1e6
    after = c4.predict(x, y, folds, test)
    np.testing.assert_allclose(after[held], before[held])
    assert not np.allclose(after[~held], before[~held])


def test_single_question_features_ignore_siblings():
    rng = np.random.default_rng(21)
    att = rng.random((4, 3, 16))
    density = rng.random((4, 16))
    before = c4.features(att, density)
    att[:, 1:] = rng.random((4, 2, 16))
    after = c4.features(att, density)
    for key in ("time", "coverage", "attention", "primary"):
        np.testing.assert_array_equal(before[key][:, 0], after[key][:, 0])
    assert not np.allclose(before["multi"][:, 0], after["multi"][:, 0])


def test_centered_rank_target_and_exact_recovery():
    x = np.broadcast_to(np.arange(16, dtype=float), (8, 3, 16))
    folds = np.arange(8) % 4
    target = c4.ranks(x)
    np.testing.assert_allclose(target.mean(-1), 0)
    design = x[..., None]
    scores = c4.predict(design, target, folds, design)
    accuracy, rho, recall = c4.evaluate(scores, x, x == 15)
    for value in (accuracy, rho, recall):
        np.testing.assert_allclose(value, 1)
