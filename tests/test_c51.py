import unittest
from unittest.mock import patch

import numpy as np

from research.visual_memory import c51


class GridBudget(unittest.TestCase):
    def test_same_total_wrong_grid(self):
        # A global count check would accept a control moving a token to another grid.
        masks = dict(tde65_single=np.array([0, 4]), learned=np.array([1, 4]),
                     count_matched=np.array([2, 4]))
        plan = dict(priority=[0]*1024)
        result = masks, [0], dict(learned_counts=[1])
        with patch.object(c51.c49.design.Selector, "masks", return_value=result):
            selector = c51.Selector()
            selector.masks(plan, "q")
            masks["count_matched"] = np.array([0, 5])
            with self.assertRaisesRegex(ValueError, "Grid budget"):
                selector.masks(plan, "q")
