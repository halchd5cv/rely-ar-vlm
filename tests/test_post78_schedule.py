import unittest

import numpy as np

from research.visual_memory import post78_schedule as s


class TestSchedule(unittest.TestCase):
    def test_inclusion_and_temporal_balance(self):
        m = np.zeros(60)
        m[:4] = [1., .5, .25, .25]
        masks = s.systematic(m, s.ORDER)
        np.testing.assert_array_equal(((masks[:, None] & s.ev.BITS) != 0).sum(0), m*256)
        self.assertTrue(np.all(np.bitwise_or.reduce(masks.reshape(-1, 4), axis=1) == 15))

    def test_budget_floor_and_shuffle(self):
        p = np.zeros(1770)
        p[0] = 1
        masks = s.schedules(p, np.random.default_rng(79))
        self.assertTrue(np.isin(masks, s.ev.PAIRS).all())
        self.assertTrue((np.bitwise_or.reduce(masks[3], axis=1) == 2**60-1).all())
        np.testing.assert_array_equal(np.sort(masks[3]), np.sort(masks[4]))
        self.assertFalse(np.array_equal(masks[3], masks[4]))

    def test_missed_slots_count_when_splitting(self):
        obj = s.ev.Target({0: 0, 1: 1, 2: 1}, np.zeros(60), True)
        result = s.video_scores([[obj]], np.full((5, 10, 3), 3))
        np.testing.assert_array_equal(result["all"], np.ones(5))
        np.testing.assert_array_equal(result["both_halves"], np.zeros(5))
