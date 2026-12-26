import unittest
from collections import Counter

from research.visual_memory.post78_transfer import map_row


def row(*boxes):
    return dict(width=1000, height=600, frame_count=1021, bboxes=[
        dict(frame_index=t, xmin=x1, ymin=0, xmax=x2, ymax=60) for t, x1, x2 in boxes])


class TestTransfer(unittest.TestCase):
    def test_split_keeps_unreachable_times_and_unions_duplicates(self):
        # Slots 0, 1, 2 split after slot 0, even though only 1 and 2 can be hit.
        obj, (early, late) = map_row(row((8, 0, 60), (0, 0, 10), (4, 0, 60), (5, 100, 160)), Counter())
        self.assertEqual(obj.cells, {1: 3, 2: 1})
        self.assertEqual(early.cells, {})
        self.assertEqual(late.cells, obj.cells)

    def test_preserve_row_when_only_box_invalid(self):
        counts = Counter()
        r = row((1022, 910, 1001))
        obj, halves = map_row(r, counts)
        self.assertEqual(obj.cells, {255: 1 << 9})
        self.assertIsNone(halves)
        self.assertEqual(counts, dict(boxes=1, frame_outside=1, box_outside=1))
        self.assertFalse(map_row(r, Counter(), drop_invalid=True)[0].cells)
