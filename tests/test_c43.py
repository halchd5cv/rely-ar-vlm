import unittest
from unittest.mock import patch
import numpy as np
from research.visual_memory import c43 as m, c43_design as d


class TestSelection(unittest.TestCase):
    def test_limits(self):
        a, s, p = np.arange(48).reshape(3,16)
        sim = np.zeros((48,48))
        self.assertEqual(d.choose(sim,a,s,p)["ours"],s.tolist())
        sim[a,p] = 1
        arms = d.choose(sim,a,s,p)
        self.assertEqual(arms["ours"],p.tolist())
        self.assertEqual(arms["shift"],s.tolist())
        sim[a[:8],p[:8]] = 0
        arms = d.choose(sim,a,s,p)
        self.assertEqual(arms["ours"],[*p[8:],*s[:8]])
        self.assertEqual(arms["matched"],[*p[:8],*s[:8]])

    def test_masks(self):
        rng = np.random.default_rng(43)
        x = rng.normal(size=(256,16))
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        plan = dict(sim=x@x.T,priority=np.arange(15360),core=np.arange(0,13320,6),
                    stc=np.arange(3500),salience={"q":rng.random(256),"blind":rng.random(256)})
        masks, keys = d.masks(plan,"q")
        self.assertEqual(len(masks),10)
        for name,idx in masks.items():
            self.assertTrue(np.all(np.diff(idx)>0))
            self.assertEqual(len(idx),15360 if name=="full" else 3500)
        single = set(keys["query_single"])
        self.assertEqual(single-set(keys["ours"]),single-set(keys["matched"]))
        self.assertEqual(keys,d.masks(plan,"q")[1])
        row = dict(id="q",question="test")
        with patch.object(m,"timed",lambda fn:(fn(),{})), \
             patch.object(m.ev,"plans",return_value=plan), \
             patch.object(m.ev.pilot,"relevance",return_value=plan["salience"]["q"]), \
             patch.object(m.ev,"answer",return_value="x") as answer, \
             patch.object(m.ev,"grade",return_value=dict(response="x",margins=[1,1])):
            case = m.compare(dict(video="v",items=[row]),None,lambda vid:(None,None,None))
            self.assertEqual(answer.call_count,len({m.fingerprint(idx) for idx in masks.values()}))
            self.assertEqual(set(case["scores"]["q"]),set(d.ARMS))


class TestReport(unittest.TestCase):
    def test_bounds_and_video_sampling(self):
        rows = []
        for i,(x,y) in enumerate([(0,1),(0,1),(None,0)]):
            correct = dict.fromkeys(d.ARMS,x)
            correct["ours"] = y
            keys = dict.fromkeys(["query_single","ours"],[0,12])
            rows.append(dict(id=str(i),video=str(i//2),split="other",correct=correct,
                             review_ids={k:k for k in d.ARMS},evidence=m.report.evidence(keys,[[0,0],[12,12]])))
        r = m.report.summarize(rows)
        t = r["baseline_to_ours"]["query_pair"]
        self.assertEqual(t["lower"],dict(delta=1/3,ci95=[-1.,1.]))
        self.assertEqual(t["upper"]["delta"],2/3)
        self.assertIsNone(r["development_pass"])
        # CI95 spans zero [-1.0, 1.0], so development_pass must be False.
        self.assertFalse(m.report.summarize(rows,True)["development_pass"])
        # Positive across all questions/videos gives lower delta > 0 and ci95[0] > 0.
        win_rows = []
        for i in range(2):
            correct = dict.fromkeys(d.ARMS,0)
            correct["ours"] = 1
            keys = dict.fromkeys(["query_single","ours"],[0,12])
            win_rows.append(dict(id=str(i),video=str(i),split="other",correct=correct,
                                 review_ids={k:k for k in d.ARMS},
                                 evidence=m.report.evidence(keys,[[0,0],[12,12]])))
        self.assertTrue(m.report.summarize(win_rows,True)["development_pass"])
        for row in win_rows:
            row["correct"]["matched"] = row["correct"]["ours"]
        self.assertFalse(m.report.summarize(win_rows,True)["development_pass"])

    def test_reference_drift(self):
        scores = {k:dict(mask="changed") for k in d.BASE}
        with self.assertRaisesRegex(ValueError,"drift: mask"):
            m.check_reference({"lvs2022":scores})
