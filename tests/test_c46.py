import unittest
from unittest.mock import patch
import numpy as np
from research.visual_memory import c46 as m, c46_design as d


class TestLocal(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(46)
        self.x = rng.normal(size=(256, 60, 8)).astype(np.float32)
        self.x /= np.linalg.norm(self.x, axis=2, keepdims=True)
        mean = self.x.mean(axis=1)
        mean /= np.linalg.norm(mean, axis=1, keepdims=True)
        self.plan = dict(sim=mean @ mean.T, priority=rng.random(15360),
                         core=np.arange(0, 13320, 6), stc=np.arange(3500),
                         salience={"q": rng.random(256), "blind": rng.random(256)})

    def test_known_match(self):
        x = np.array([[[1.,0.],[0.,1.]], [[1.,0.],[-1.,0.]], [[0.,1.],[0.,1.]]])
        scores = d.local_scores(x, [0], [[1,2]])
        np.testing.assert_allclose(scores, [[[1.,0.]], [[0.,0.]]])

    def test_budget_and_trace(self):
        masks, grids, trace = d.masks(self.plan, "q", features=self.x)
        replay, _, _ = d.masks(self.plan, "q", trace=trace)
        for k, idx in masks.items():
            np.testing.assert_array_equal(idx, replay[k])
        self.assertEqual(set(masks), set(d.ARMS))
        for t, (j,h) in zip(grids, trace["peers"]):
            self.assertGreaterEqual(min(abs(t-j), abs(t-h)), 12)
            self.assertNotEqual(j,h)
            self.assertGreaterEqual(self.plan["sim"][t,j], self.plan["sim"][t,h])
        base = masks["tde65_single"]
        deleted = np.setdiff1d(base, masks["local"])
        self.assertEqual(len(deleted), 32*8)
        np.testing.assert_array_equal(deleted, np.setdiff1d(base, masks["local_control"]))
        self.assertFalse(np.intersect1d(self.plan["core"], deleted).size)
        self.assertFalse(np.array_equal(masks["local"], masks["local_control"]))
        trace["peers"][0][0] = -1
        with self.assertRaisesRegex(ValueError, "Peer drift"):
            d.masks(self.plan, "q", trace=trace)

    def test_fallback_and_capacity(self):
        grids = list(range(32))
        pairs = d.peers(np.ones((256,256)), grids)
        self.assertEqual(pairs, [[t,t] for t in grids])
        scores = np.zeros((2,32,60))
        base, _ = d.pack(self.plan, grids, pairs, scores)
        self.plan["core"] = np.r_[np.arange(18), np.arange(60, 60+2202*6, 6)]
        a, _ = d.pack(self.plan, grids, [[31,15]]*32, scores)
        self.assertEqual(len(a), len(base))
        self.assertEqual(len(a[a<60]), 58)
        self.assertTrue(np.all(np.diff(a)>0))

    def test_duplicate_answers_and_drift(self):
        masks, _, _ = d.masks(self.plan, "q", features=self.x)
        with patch.object(m.c45, "timed", lambda fn:(fn(), {})), \
             patch.object(m.ev, "answer", return_value="ok") as answer, \
             patch.object(m.ev, "grade", return_value=dict(response="ok", margins=[1,1])):
            scores, _ = m.c45.score_masks(dict(question="q"), None, None, masks)
        self.assertEqual(answer.call_count, len({m.fingerprint(i) for i in masks.values()}))
        with self.assertRaisesRegex(ValueError, "C45 drift"):
            m.check_reference(next(iter(m.REFERENCES)), {"q":scores})

    def test_gate_requires_local_control(self):
        rows = [dict(id=str(i), video=str(i), correct=dict.fromkeys(d.ARMS,0),
                     review_ids={k:k for k in d.ARMS}) for i in range(3)]
        for r in rows:
            r["correct"]["local"] = 1
        self.assertIsNone(m.summarize(rows)["development_pass"])
        self.assertTrue(m.summarize(rows, True)["development_pass"])
        for r in rows:
            r["correct"]["local_control"] = None
        self.assertFalse(m.summarize(rows, True)["development_pass"])
        for r in rows:
            r["correct"]["local_control"] = 1
        self.assertFalse(m.summarize(rows, True)["development_pass"])
