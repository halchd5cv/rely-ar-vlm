import unittest
from unittest.mock import patch

import numpy as np

from research.visual_memory import c58, c59


class Baselines(unittest.TestCase):
    def test_original_priority_and_source_guard(self):
        keys = {"fg_single":list(range(32))}
        plan = dict(priority=np.arange(15360), stc=np.arange(3500), core=np.arange(3000,5220))
        abd = {a:np.arange(3500) for a in c58.ARMS}
        with patch.object(c58, "masks", return_value=(abd, keys)):
            fresh, _ = c59.masks(plan, "q")
            np.testing.assert_array_equal(fresh["full"], np.arange(15360))
            np.testing.assert_array_equal(fresh["stc"], plan["stc"])
            np.testing.assert_array_equal(fresh["tde65_single"][:40], np.arange(20,60))
            hashes = {a:c59.c57.c55.mask_fingerprint(idx) for a,idx in abd.items()}
            prior = {"mask_hashes":{"q":hashes}}
            reused, _ = c59.masks(plan, "q", prior)
            self.assertEqual(set(reused), set(c59.BASE))
            hashes["D"] = "changed"
            with self.assertRaisesRegex(ValueError, "selection drift"):
                c59.masks(plan, "q", prior)

    def test_full_budget_and_five_shifts(self):
        groups = {"P01-v":[dict(question_id="q", answer="B")]}
        rows = [dict(video_id="P01-v",question_id="q",arm=a,shift=i,mask_hash=a,
                     tokens=15360 if a=="full" else 3500,answer="B",
                     logits=np.roll([0,1,0,0,0],i).tolist())
                for a in c59.ARMS for i in range(5)]
        cases = {"P01-v":dict(n=15360,rows=rows,mask_hashes={"q":{a:a for a in c59.ARMS}})}
        result = c58.summarize(cases, groups, arms=c59.ARMS, pairs=c59.PAIRS)
        self.assertEqual(len(result["comparisons"]),12)
        self.assertEqual(result["accuracy"]["full"],[1,1,1])
        rows[0]["tokens"] = 3500
        with self.assertRaisesRegex(ValueError, "Case drift"):
            c58.summarize(cases, groups, arms=c59.ARMS, pairs=c59.PAIRS)
