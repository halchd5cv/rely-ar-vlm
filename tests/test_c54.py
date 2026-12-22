import unittest

import numpy as np

from research.visual_memory.c54 import pair_gradient


class PairGradient(unittest.TestCase):
    def test_finite_difference_and_ties(self):
        teacher = np.array([[2., 1., 1.], [0., 1., 3.]])
        pred = np.array([[.3, .7, .9], [.2, -.5, .1]])

        def loss(x):
            gaps = [p[i]-p[j] for p,y in zip(x, teacher)
                    for i in range(3) for j in range(3) if y[i] > y[j]]
            return np.logaddexp(0., -np.array(gaps)).mean()

        grad = pair_gradient(pred, teacher)
        for index in np.ndindex(pred.shape):
            step = np.zeros_like(pred)
            step[index] = 1e-6
            self.assertAlmostEqual(grad[index], (loss(pred+step)-loss(pred-step))/2e-6)
        np.testing.assert_allclose(grad.sum(1), 0., atol=1e-12)
        np.testing.assert_array_equal(pair_gradient(pred, np.ones_like(pred)), 0.)
