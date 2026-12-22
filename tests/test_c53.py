import unittest

import numpy as np

from research.visual_memory.c53 import fit_mlp


class NonlinearUtility(unittest.TestCase):
    def test_interaction_and_question_centering(self):
        # XOR utilities cannot be ordered by a linear combination of these inputs.
        x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        d = np.eye(4) - np.eye(4)[0]
        target = np.array([0., 1., 1., 0.])
        rows = [(x, d, target+offset) for offset in (0, 10, -7)]
        mu, sd, w, bias, v = map(np.asarray, fit_mlp(rows))
        predicted = d @ (np.tanh((x-mu)/sd @ w + bias) @ v)
        np.testing.assert_allclose(predicted, target, atol=.15)
