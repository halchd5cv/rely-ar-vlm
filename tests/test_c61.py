import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.visual_memory import c61


class OrderControls(unittest.TestCase):
    def test_repeat_and_paired_shuffle(self):
        frames = list(range(80))
        sample = dict(native=frames, cached=[i//5 for i in frames],
                      native_ms=frames, cached_ms=frames)
        seq, control = c61.plan("q",sample,frames)
        self.assertEqual((seq,control),c61.plan("q",sample,frames))
        self.assertEqual(seq["R"][0][:10],[2]*5+[7]*5)
        self.assertEqual(control["stats"]["R_cross_block"],16)
        self.assertEqual(control["stats"]["collisions"],0)
        self.assertEqual(len(set(map(tuple,control["orders"]))),3)
        for ns,rs in zip(seq["NS"],seq["RS"]):
            self.assertEqual(sorted(ns),frames)
            self.assertEqual(rs,[seq["R"][0][i] for i in ns])
            for i in range(0,80,4):
                self.assertEqual(ns[i:i+4],list(range(ns[i],ns[i]+4)))
        sample["cached"] = [i//2 for i in frames]
        self.assertEqual(c61.plan("q",sample,frames)[0]["R"][0][:4],[0,0,2,2])

    def test_paired_interaction(self):
        # N-NS = .5, R-RS = .25. Only the four planned tests enter Holm.
        video = np.tile([[1.],[.5],[.5],[.25],[.25]],(1,3))
        people = {str(i):[video] for i in range(9)}
        s = c61.summarize(people,{"v":[1]})
        self.assertEqual(set(s["accuracy"]),set(c61.ARMS))
        self.assertEqual(len(s["comparisons"]),4)
        effect = s["comparisons"]["N_order-R_order"]
        self.assertEqual(effect["ci95"],[.25,.25])
        self.assertEqual(effect["holm_p"],8/512)
        self.assertEqual(s["participant_deltas"]["0"]["N_order-R_order"],.25)

    def test_missing_cache_never_downloads(self):
        with tempfile.TemporaryDirectory() as d, patch.object(c61.data.reserve,"fetch") as fetch:
            with self.assertRaises(FileNotFoundError):
                c61.prepare(Path(d))
            fetch.assert_not_called()

    def test_fallback_uses_correct_frame_sources(self):
        frames = list(range(80))
        index = dict(times=frames,native=frames,cached=[i//2 for i in frames],
                     native_ms=frames,cached_ms=frames)
        items = [dict(question_id="q",question="?",options=list("ABCDE"),
                      frame_paths=["cached"]*512)]
        with tempfile.TemporaryDirectory() as d, patch.dict(c61.os.environ,DATA_ROOT=d):
            root = Path(d)/"c58_herbench"
            folder = root/"c60_oracle_v1"/"v"
            folder.mkdir(parents=True)
            (root/c61.data.QA).write_bytes(b"[]")
            c61.checkpoint(folder,"index",lambda:index)
            with patch.object(c61.oracle,"annotations",return_value={"q":{"targets":frames}}), \
                    patch.object(c61.c60,"encode") as encode, \
                    patch.object(c61.c60,"score",return_value=[0]*5) as score:
                evaluate = c61.evaluator(Path(d),{})
                evaluate("v",items,None)
                self.assertEqual(encode.call_count,9)
                self.assertEqual(score.call_count,45)
                self.assertEqual(encode.call_args_list[-1].args[0],["cached"]*80)
                self.assertEqual(encode.call_args_list[0].args[0][0],str(folder/"0.jpg"))
