import unittest

import numpy as np

from research.visual_memory import c58


class TestC58(unittest.TestCase):
    def test_rotation_and_retrieval(self):
        options = ["1. "+x+" -> 2. stir" for x in "abcde"]
        self.assertEqual(c58.data.retrieval("q", options), c58.data.retrieval("q", options[::-1]))
        for shift, text in c58.prompts("q", options).items():
            for i, item in enumerate(options):
                self.assertIn("ABCDE"[(i+shift)%5]+". "+item, text)
        self.assertEqual(c58.credit([0,2,1,2,2],4), [1/3,0,0])
        self.assertEqual(c58.credit([0,0,0,0,1],4), [1,1,1])

    def test_bridge(self):
        rng = np.random.default_rng(58)
        differences = set()
        for _ in range(40):
            x = rng.normal(size=(256,12))
            x /= np.linalg.norm(x,axis=1,keepdims=True)
            result = c58.c56_design.bilateral_choose(x@x.T, rng.random(256), np.arange(0,256,4), bridge=True)
            base = set(result["single"])
            a,b,d = (set(result[k]) for k in ("ours","bridge","matched"))
            self.assertEqual(base-a, base-b)
            self.assertEqual(base-b, base-d)
            self.assertEqual(len(b),32)
            differences.add((a!=b,b!=d))
        self.assertIn((True,True),differences)

    def test_paired_summary(self):
        rows = [dict(question_id="q",video_id="P01-v",answer="E",arm=a,shift=i,
                     logits=np.roll([0,0,0,0,1],i).tolist(),tokens=3500,mask_hash="same")
                for a in c58.ARMS for i in range(5)]
        case = dict(rows=rows,mask_hashes={"q":dict.fromkeys(c58.ARMS,"same")})
        groups = {"P01-v":[dict(question_id="q",answer="E")]}
        result = c58.summarize({"P01-v":case},groups)
        self.assertEqual(result["accuracy"]["B"],[1,1,1])
        self.assertEqual(result["comparisons"]["A-B"]["holm_p"],1)
        rows.pop()
        with self.assertRaises(ValueError):
            c58.summarize({"P01-v":case},groups)
