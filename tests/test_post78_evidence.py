"""Small hand-solvable cases, independent of Perception Test downloads."""
import unittest
from itertools import product

import numpy as np

from research.visual_memory import post78_evidence as ev


class TestEvidence(unittest.TestCase):
    def test_frame_mapping_and_masked_boxes(self):
        # 10:6 aspect ratio, IDs 0 and 1 both map to slot zero.
        meta = dict(resolution=[600, 1000], num_frames=1021)
        track = dict(frame_ids=[0, 1, 100, 1020], is_masked=[0, 0, 1, 0],
                     bounding_boxes=[[0, 0, .09, .16], [.1, 0, .19, .16],
                                     [0, 0, 1, 1], [.9, .84, 1, 1]])
        obj = ev.map_track(track, meta)
        self.assertEqual(obj.cells, {0: 3, 255: 1 << 59})
        self.assertEqual(obj.counts.sum(), 3)
        track["is_masked"] = [1] * 4
        self.assertFalse(ev.map_track(track, meta).cells)

    def test_pad_not_stretch(self):
        # A square becomes 168 by 168 with 56 pixels on each side.
        obj = ev.map_track(dict(frame_ids=[0], is_masked=[0],
                                bounding_boxes=[[0, 0, 1, 1]]),
                           dict(resolution=[100, 100], num_frames=32))
        self.assertEqual(obj.counts.sum(), 36)
        self.assertEqual(obj.cells[0] & 1023, 0b0011111100)

    def test_joint_hit_is_not_product_of_marginals(self):
        # Pair (0,1) or (2,3) with equal probability, always shared across targets.
        p = np.zeros(len(ev.PAIRS))
        p[ev.PAIRS == 3] = p[ev.PAIRS == 12] = .5
        for objects in [[{0: 1}, {0: 4}], [{0: 1}, {0: 2}], [{0: 1}, {1: 4}],
                        [{0: 5, 1: 8}, {0: 1, 1: 2}, {1: 1}], [{}]]:
            exact, individual = ev.question_coverage(objects, p[None, :], {})
            brute = []
            for mask in product([3, 12], repeat=2):
                brute.append([any(mask[t] & m for t, m in obj.items()) for obj in objects])
            np.testing.assert_allclose(exact, np.all(brute, axis=1).mean())
            np.testing.assert_allclose(individual[:, 0], np.mean(brute, axis=0))

    def test_distribution_and_fit(self):
        self.assertEqual(len(set(ev.PAIRS)), 1770)
        np.testing.assert_allclose(ev.weighted_pairs(np.ones(60)), 1 / 1770)
        w = np.zeros(60)
        w[:3] = [.5, .3, .2]
        self.assertAlmostEqual(ev.weighted_pairs(w)[ev.PAIRS == 3][0], .5*.3/.5 + .3*.5/.7)
        p = ev.fit([{0: 1}, {0: 2}], np.array([1., 1.]))
        self.assertAlmostEqual(p.sum(), 1.)
        self.assertAlmostEqual(p[ev.PAIRS == 3][0], 1.)

    def test_statistics(self):
        stats = ev.compare(np.array([[0., 1.]] * 12), draws=200, flips=500)
        np.testing.assert_allclose(stats[0]["ci95_pp"], [0., 0.])
        self.assertEqual(stats[0]["p"], 1.)
        self.assertEqual(stats[1]["delta_pp"], 100.)
        self.assertLess(stats[1]["p"], .05)


if __name__ == "__main__":
    unittest.main()
