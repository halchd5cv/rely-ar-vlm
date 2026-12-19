import io
import json
import unittest
from unittest.mock import patch
import numpy as np
from research.visual_memory import c41 as m

ev, data = m.ev, m.data


class TestC41(unittest.TestCase):
    def test_source(self):
        vid = "iwXp1fT89-M"
        rows = [dict(vid=vid,question="Q",answer="A",category="Visual_Tracking",
                     hop_level="2-Hop",evidence_slices=x) for x in ([38,24],[8,10])]
        raw = json.dumps(rows).encode()
        with patch.object(data,"SHA",m.b.digest(raw)),patch.object(data,"TARGET",1):
            groups = data.candidates(raw)
            self.assertEqual(len(groups[vid]),1)
            self.assertEqual(groups[vid][0]["windows"],[[66,68],[107,109]])
            m.validate([dict(video=vid,items=groups[vid])],raw)
            with self.assertRaises(ValueError):
                m.validate([],raw)
            with self.assertRaises(ValueError):
                data.candidates(raw+b" ")

    def test_gate(self):
        score = lambda a,b:dict(response="answer",margins=[a,b])
        scores = {k:score(-1,-1) for k in ev.CONTROLS}
        scores["both"] = score(1,1)
        self.assertTrue(ev.eligible(scores))
        for k in ev.CONTROLS:
            for x in (score(0,-1),score(-1,1),dict(response="",margins=[1,1])):
                self.assertFalse(ev.eligible(dict(scores,**{k:x})))
        scores["without_b"] = score(1,1)
        self.assertFalse(ev.eligible(scores))

    def test_replay_budget(self):
        plan = dict(stc=list(range(3500)),core=list(range(0,13320,6)),sim=np.eye(256).tolist(),
                    priority=list(range(256*60)),salience={"blind":list(range(256)),
                                                         "q":list(reversed(range(256)))})
        first = ev.masks(plan,"q")
        self.assertEqual(set(first),{"full",*m.ARMS})
        for arm,idx in ev.masks(plan,"q").items():
            self.assertTrue(np.array_equal(idx,first[arm]))
        plan["stc"][-1] = 0
        with self.assertRaises(ValueError):
            ev.masks(plan,"q")

    def test_flips(self):
        records = []
        for a,b in [(1,0),(0,1),(0,0),(None,1)]:
            correct = {k:b for k in m.ARMS}
            correct["full"] = a
            records.append(dict(correct=correct,id="q",video="v",question="",reference="",
                                answers={k:"reply" for k in correct}))
        s = m.summarize(records)
        self.assertEqual(s["common_n"],3)
        self.assertEqual(s["matrices"]["full->blind_pair"]["matrix"],[[0,1],[1,1]])
        self.assertEqual(len(s["flips"]),14)
        self.assertIsNone(m.summarize([])["matrices"]["full->query_pair"]["after"])

    def test_range(self):
        with patch.object(data,"SIZE",6),patch.object(data.requests,"get") as get,patch.object(data.time,"sleep"):
            first,second = unittest.mock.Mock(),unittest.mock.Mock()
            for r,start,content in [(first,0,b"abc"),(second,3,b"def")]:
                r.status_code = 206
                r.headers = {"Content-Range":f"bytes {start}-5/6"}
                r.raw = io.BytesIO(content)
            get.side_effect = [first,second]
            stream = data.Stream()
            self.assertEqual(stream.read(6)+stream.read(3),b"abcdef")
            self.assertEqual(get.call_args.kwargs["headers"]["Range"],"bytes=3-5")
            self.assertEqual(stream.read(1),b"")
