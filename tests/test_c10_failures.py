import numpy as np
import pytest

from research.visual_memory.c10_failures import decode, repeat


def test_shift_tie_decided_before_restoring_letters():
    scores = np.array([np.roll([3., 0., 0., 3.], s) for s in range(4)])
    pred, margin = decode(scores, 0)
    # D precedes A in all three nonzero rotations.
    np.testing.assert_array_equal(pred, [0, 3, 3, 3])
    np.testing.assert_array_equal(margin, np.zeros(4))
    scores[2, 2] = np.nan
    with pytest.raises(ValueError):
        decode(scores, 0)


def test_correct_margin_excludes_label():
    scores = np.array([np.roll([1., 3., 5., 2.], s) for s in range(4)])
    pred, margin = decode(scores, 2)
    np.testing.assert_array_equal(pred, [2]*4)
    np.testing.assert_array_equal(margin, [2]*4)
    np.testing.assert_array_equal(decode(scores, 0)[1], [-4]*4)


def test_repetition_requires_identical_permutations_for_strict_count():
    mask = np.array([[[1, 1, 0], [0, 1, 1]], [[1, 0, 0], [0, 1, 0]]], bool)
    minimum, same = repeat(mask)
    np.testing.assert_array_equal(minimum, [2, 1])
    np.testing.assert_array_equal(same, [1, 0])
