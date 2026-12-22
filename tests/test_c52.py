import unittest

import numpy as np

from research.visual_memory.c52 import gate


class ResidualGate(unittest.TestCase):
    def test_stability_and_no_swap(self):
        # Two equally promising swaps. Only the second depends on one video.
        folds = [[1., 0.], [1., 2.]]
        delta = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        np.testing.assert_array_equal(gate(delta, [1., 1.], folds), [True, False, False])
        self.assertFalse(gate(delta[1:], [1., 1.], folds).any())
        self.assertEqual(gate(delta[:0], [1., 1.], folds).size, 0)
