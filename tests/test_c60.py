import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c60_data as oracle


class OracleInputs(unittest.TestCase):
    def test_unordered_candidates_and_ties(self):
        row = dict(question_id="q", choices=["A. 1. cut -> 2. stir", "B. 1. pour -> 2. cut"],
                   metadata=dict(required_timestamps=["0:01:000","0:02:000"],
                                 options_timestamps=[["0:01:000","0:02:000"],["0:02:000","0:01:000"]]))
        first = oracle.evidence(row)
        row["choices"].reverse()
        row["metadata"]["options_timestamps"].reverse()
        row["answer_index"] = 1
        self.assertEqual(oracle.evidence(row),first)
        self.assertEqual(first["ordered"],["cut","pour / stir"])
        self.assertEqual(len(first["targets"]),8)

    def test_nearest(self):
        self.assertEqual(oracle.nearest([10,20,30], [0,15,16,32]), [0,0,1,2])

    def test_local_missing_inputs_never_download(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d, patch.object(oracle.data.reserve, "fetch", side_effect=AssertionError("network")):
            with self.assertRaises(FileNotFoundError):
                oracle.prepare_cache(Path(d))

    def test_estimated_sampling(self):
        index = dict(times=[0,100],cached=[0,1],cached_ms=[50,150])
        result = oracle.sampling(index,[0,100])
        self.assertEqual(result["cached"],[0,1])
        self.assertEqual(len(result["uniform"]),2)
        self.assertNotIn("native",result)
