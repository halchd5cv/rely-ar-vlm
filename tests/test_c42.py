import unittest
import numpy as np
from research.visual_memory import c42 as m


class TestC42(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(256,16))
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        self.plan = dict(stc=list(range(3500)),core=list(range(0,13320,6)),sim=x@x.T,
                         priority=np.arange(256*60),salience={"blind":rng.random(256),"lvs1234":rng.random(256)})
        self.row = dict(id="lvs1234",windows=[[0,4],[252,255]])

    def test_evidence(self):
        d = m.design.masks(self.plan,self.row)
        self.assertEqual(len(d),16)
        affinity = self.plan["sim"][:,np.unique(d["both"]//60)].max(1)
        for k in ("high","low","random"):
            self.assertTrue(np.isin(d["both"],d[k]).all())
            self.assertEqual(len(d[k]),3500)
            np.testing.assert_array_equal(np.bincount(d[k]//960),np.bincount(d["high"]//960))
        means = [affinity[d[k]//60].mean() for k in ("high","random","low")]
        self.assertTrue(means[0]>means[1]>means[2])

    def test_no_oracle(self):
        a = m.design.masks(self.plan,self.row)
        b = m.design.masks(self.plan,dict(self.row,windows=[[32,34],[60,62]]))
        for k in m.ARMS:
            np.testing.assert_array_equal(a[k],b[k])
            self.assertEqual(len(np.unique(a[k])),3500)
        self.plan["salience"]["lvs1234"] *= -1
        c = m.design.masks(self.plan,self.row)
        for k in m.ARMS:
            if k.startswith("blind"):
                np.testing.assert_array_equal(a[k],c[k])

    def test_split(self):
        labels = [s for v in m.SPLIT.values() for s in v["ids"].values()]
        self.assertEqual((len(labels),labels.count("dual"),labels.count("strict")),(128,8,4))

    def test_matrix(self):
        rows = []
        for label,x,y in [("strict",0,1),("dual",1,0),("other",None,1)]:
            scores = dict.fromkeys(m.ARMS+["full",*m.design.ORACLE],0)
            scores.update(high=x,low=y)
            rows.append(dict(split=label,correct=scores,id=label,video="v"))
        groups = m.summarize(rows)["groups"]
        self.assertEqual(groups["strict"]["matrices"]["high->low"]["0->1"],["strict"])
        self.assertEqual(groups["dual"]["matrices"]["high->low"]["matrix"],[[0,1],[1,0]])
        self.assertEqual(groups["all"]["matrices"]["high->low"]["unresolved"],1)
