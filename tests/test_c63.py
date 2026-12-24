import unittest

import numpy as np

from research.visual_memory import c63 as m


class EvidenceSwap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.masks = m.frozen()

    def test_paired_budget_and_locality(self):
        for q,arms in self.masks.items():
            for arm,idx in arms.items():
                edits = dict(m.variants(q,arm,idx))
                self.assertEqual(len(edits),1 if arm=="full" else 19)
                if arm=="full":
                    continue
                base = set(idx)
                for seed in m.SEEDS:
                    for label in ("A","B","AB"):
                        roi = set.union(*(m.region(m.BOXES[q]["AB".index(s)]) for s in label))
                        target = set(edits[f"restore_{label}_{seed}"])
                        random = set(edits[f"random_{label}_{seed}"])
                        self.assertEqual(target-base,roi-base)
                        self.assertEqual(base-target,base-random)
                        self.assertEqual(random & roi,base & roi)
                        for current in (target,random):
                            self.assertEqual(len(current),3500)
                            np.testing.assert_array_equal(np.sort(np.array(list(current))//60),idx//60)

    def test_review_adjustments(self):
        self.assertEqual(m.BOXES["ASII_1828"][0][2],4)
        self.assertEqual(len(m.region(m.BOXES["ASII_340"][1])),8)
        self.assertEqual(set(m.PROBES),{"ASII_495","ASII_1828","ASII_340"})
        for idx in self.masks["ASII_593"].values():
            if len(idx)==3500:
                self.assertFalse(m.region(m.BOXES["ASII_593"][0]) & set(idx))

    def test_exchange_moves_only_reviewed_grids(self):
        for q in m.PROBES:
            a,b = [x[0] for x in m.BOXES[q]]
            for idx in self.masks[q].values():
                src,dst = m.placement(q,idx,"long_swap")
                np.testing.assert_array_equal(np.sort(src),idx)
                self.assertTrue(np.all(np.diff(dst)>0))
                np.testing.assert_array_equal(src%60,dst%60)
                for g in (a,b):
                    self.assertTrue(np.all(dst[src//60==g]//60==a+b-g))
                other = ~np.isin(src//60,[a,b])
                np.testing.assert_array_equal(src[other],dst[other])
                pair,slots = m.placement(q,idx,"pair_swap")
                self.assertEqual(set(pair),set(src[~other]))
                self.assertTrue(np.all(pair[slots<60]//60==b))
                self.assertTrue(np.all(pair[slots>=60]//60==a))
                for task in ("first","second"):
                    self.assertLess(m.placement(q,idx,task)[1].max(),60)

    def test_binary_gate_rejects_static_answer_and_ties(self):
        a = [[2,1],[1,2]]
        b = [[1,2],[2,1]]
        row = dict(first=a,second=b,pair=a,pair_swap=b,long=a,long_swap=b)
        self.assertTrue(m.binary_metrics(row)["tracking_long"])
        self.assertFalse(m.binary_metrics(dict(row,pair_swap=a))["tracking"])
        self.assertFalse(m.binary_metrics(dict(row,first=[[2,2],[1,2]]))["tracking"])
        self.assertFalse(m.binary_metrics(dict(row,long_swap=a))["tracking_long"])

    def test_score_and_mask_audit(self):
        q = "ASII_495"
        idx = self.masks[q]["full"]
        row = dict.fromkeys(m.TASKS,[[1,2],[2,1]])
        row.update(mask=m.c58.b.digest(idx.astype("<i4").tobytes()),logits=np.eye(5).tolist())
        score = m.summarize_arm(q,"A","full",idx,{"base":row})
        self.assertTrue(score["base"]["correct"])
        row["mask"] = "incorrect"
        with self.assertRaises(ValueError):
            m.summarize_arm(q,"A","full",idx,{"base":row})
