import unittest
from unittest.mock import patch

import numpy as np
from research.visual_memory import c48 as m, c48_design as d


class TestQueryGate(unittest.TestCase):
    def test_query_promotes_candidate_and_protects_incumbent(self):
        p = np.r_[np.ones(40), .9]
        a = np.zeros(41)
        q = np.zeros(41)
        free = np.arange(41)
        a[-1] = .06
        self.assertEqual(d.rank_swaps(p,a,q,free)[2], 0)
        q[-1] = .06
        self.assertEqual(d.rank_swaps(p,0.,q,free)[2], 0)
        drop, add, k = d.rank_swaps(p,a,q,free)
        self.assertEqual((drop[0],add[0],k), (39,40,1))
        q[39] = .1
        self.assertEqual(d.rank_swaps(p,a,q,free)[2], 0)
        self.assertEqual(d.rank_swaps(p,a,q,free[:40])[2], 0)

    def test_probe_and_restore_order(self):
        grids = [11,2,7]
        idx, inverse = d.token_indices(grids,3)
        self.assertTrue(np.all(np.diff(idx)>0))
        profile = {}
        with patch.object(m.c46.ev.pilot,'token_relevance',side_effect=[idx,idx*0]) as probe:
            scores = m.probe("question", None, (None,None,None), idx, profile)
            self.assertEqual(probe.call_count,2)
            self.assertEqual(probe.call_args_list[0].args[0],"question")
            self.assertEqual(profile["tokens_per_pass"],9)
        np.testing.assert_array_equal(scores[0].reshape(3,3)[inverse,0]//3,grids)

    def test_replay_and_equal_counts(self):
        rng = np.random.default_rng(48)
        x = rng.normal(size=(256,60,8)).astype(np.float32)
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        mean = x.mean(axis=1)
        plan = dict(sim=mean@mean.T, priority=rng.random(15360), core=np.arange(0,13320,6),
                    stc=np.arange(3500),salience={"q":rng.random(256),"blind":rng.random(256)})
        masks, grids, trace = d.masks(plan,"q",features=x,
                                      probe=lambda idx:rng.normal(0,.1,(2,len(idx))))
        replay, _, _ = d.masks(plan,"q",trace=trace)
        single = masks["tde65_single"]
        self.assertEqual(set(masks),set(d.ARMS))
        for arm, idx in masks.items():
            np.testing.assert_array_equal(idx,replay[arm])
            if arm in d.BASE:
                continue
            np.testing.assert_array_equal(idx//60,single//60)
            self.assertTrue(np.isin(plan["core"],idx).all())
            deleted = np.setdiff1d(single,idx)
            counts = np.bincount(deleted//60,minlength=256)[grids]
            self.assertLessEqual(counts.max(),8)
            if arm in (d.PRIMARY,d.CONTROL):
                self.assertEqual(counts.tolist(),trace["query_counts"])
        self.assertFalse(np.array_equal(masks[d.PRIMARY], masks[d.CONTROL]))
        null, _, _ = d.masks(plan,"q",features=x,probe=lambda idx:np.zeros((2,len(idx))))
        np.testing.assert_array_equal(null[d.PRIMARY],masks["no_query"])
        np.testing.assert_array_equal(null["no_link"],single)
        trace["query_counts"][0] = 9
        with self.assertRaisesRegex(ValueError,"count drift"):
            d.masks(plan,"q",trace=trace)
        trace["prompt_scores"][0][0][0] = np.nan
        with self.assertRaisesRegex(ValueError,"prompt scores"):
            d.masks(plan,"q",trace=trace)

    def test_matched_tie_blocks_promotion(self):
        rows = [dict(video=str(i),id=str(i),correct=dict.fromkeys(d.ARMS,0),
                     review_ids={k:k for k in d.ARMS}) for i in range(3)]
        for row in rows:
            row["correct"][d.PRIMARY] = 1
        self.assertTrue(m.c46.summarize(rows,True,d)["development_pass"])
        for row in rows:
            row["correct"][d.CONTROL] = 1
        self.assertFalse(m.c46.summarize(rows,True,d)["development_pass"])
