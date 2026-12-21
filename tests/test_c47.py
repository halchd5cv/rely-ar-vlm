import unittest
import numpy as np
from research.visual_memory import c47 as m, c47_design as d


class TestGate(unittest.TestCase):
    def test_excess_preserves_ties_and_incumbents(self):
        p = np.zeros(48)
        available = np.arange(48)
        s = np.zeros((2,48))
        self.assertEqual(d.proposals(p,s,available,True)[3], 0)
        s[0,40:] = 1
        self.assertEqual(d.proposals(p,s,available,True)[3], 8)
        self.assertEqual(d.proposals(p,s,available,False)[3], 0)
        s[1,40:43] = 1
        self.assertEqual(d.proposals(p,s,available,True)[3], 5)
        s[0,32:40] = 1
        self.assertEqual(d.proposals(p,s,available,True)[3], 0)
        p[:40] = 1
        s[0,:40] = 0
        self.assertEqual(d.proposals(p,s,available,True)[3], 0)

    def test_equal_capacity_rotation(self):
        proposals = [(range(c),None,None,k) for c,k in [(0,0),(8,7),(2,1),(8,3),(2,0)]]
        self.assertEqual(d.shifted_counts(proposals), [0,3,0,7,1])

    def test_trace_and_matched_deletions(self):
        rng = np.random.default_rng(47)
        x = rng.normal(size=(256,60,8)).astype(np.float32)
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        mean = x.mean(axis=1)
        plan = dict(sim=mean@mean.T, priority=rng.random(15360), core=np.arange(0,13320,6),
                    stc=np.arange(3500),salience={"q":rng.random(256),"blind":rng.random(256)})
        masks, grids, trace = d.masks(plan,"q",features=x)
        replay, _, _ = d.masks(plan,"q",trace=trace)
        self.assertEqual(set(masks),set(d.ARMS))
        single = masks["tde65_single"]
        for k,idx in masks.items():
            np.testing.assert_array_equal(idx,replay[k])
        for k in ("gate","matched","shift"):
            idx = masks[k]
            np.testing.assert_array_equal(idx//60,single//60)
            removed = np.setdiff1d(single,idx)
            self.assertEqual(len(removed),sum(trace["counts"]))
            self.assertTrue(np.isin(plan["core"],idx).all())
            if k != "shift":
                np.testing.assert_array_equal(removed,np.setdiff1d(single,masks["gate"]))
                self.assertEqual(np.bincount(removed//60,minlength=256)[grids].tolist(),trace["counts"])
        trace["counts"][0] = 9
        with self.assertRaisesRegex(ValueError,"count drift"):
            d.masks(plan,"q",trace=trace)

    def test_ablation_blocks_promotion(self):
        rows = [dict(video=str(i),id=str(i),correct=dict.fromkeys(d.ARMS,0),
                     review_ids={k:k for k in d.ARMS}) for i in range(3)]
        for row in rows:
            row["correct"]["gate"] = 1
        self.assertTrue(m.c46.summarize(rows,True,d)["development_pass"])
        for row in rows:
            row["correct"]["shift"] = 1
        self.assertFalse(m.c46.summarize(rows,True,d)["development_pass"])
