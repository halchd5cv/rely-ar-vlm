import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from research.visual_memory import c40 as m


class TestC40(unittest.TestCase):
    def test_review(self):
        rows = json.loads(m.DATA.read_bytes())
        for _,a,z,_,_,zh,en,gold in rows:
            self.assertTrue(0 <= a[0] <= a[1] < z[0] <= z[1] < 256)
            self.assertEqual((len(zh.split("|")),len(set(en.split("|"))),len(set(gold))), (4,4,2))
        code = m.b.digest(m.DATA.read_bytes())[:12]+"-"
        items, rejected = m.cohort(code+"".join(row[-1] for row in rows))
        self.assertEqual(sum(map(len,items.values())),22)
        self.assertFalse(rejected)
        self.assertFalse(m.cohort(code+"XX"*11)[0])
        with self.assertRaises(ValueError):
            m.cohort(code+"XX"*10)

    def test_controls(self):
        s = {k:dict(gap=1 if k=="both" else -1) for k in m.CONTROLS}
        self.assertTrue(m.passes(s))
        for k in m.CONTROLS:
            self.assertFalse(m.passes(dict(s,**{k:dict(gap=0)})))
            self.assertFalse(m.passes(dict(s,**{k:dict(gap=-s[k]["gap"])})))

    def test_replay(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            review = m.b.digest(m.DATA.read_bytes())[:12]+"-AB"+"XX"*10
            items,_ = m.cohort(review)
            video,rows = next(iter(items.items()))
            m.b.save(out/"run.json",dict(questions=items,review=review))
            def score(letter,answer):
                x = np.eye(4)["ABCD".index(letter)]
                logits = [np.roll(x,i).tolist() for i in range(4)]
                return dict(logits=logits,**m.c.metric(logits,answer))
            controls = {q["question_id"]:{k:score("A" if k=="both" else "D",q["answer"])
                         for k in m.CONTROLS} for q in rows}
            blank = Path(folder)/"empty"
            blank.mkdir()
            m.b.save(blank/"run.json",dict(questions=items,review=review))
            empty = {q:dict(s,both=s["text"]) for q,s in controls.items()}
            m.checkpoint(blank,"screen_"+video,lambda:empty)
            self.assertIsNone(m.audit(blank)["matrices"]["blind_pair"]["compressed"])
            m.checkpoint(out,"screen_"+video,lambda:controls)
            sim, rank, core, priority = np.eye(256),np.arange(256),np.arange(2220)*6,np.arange(256*60)
            plan = m.design.allocate(sim,rank,core,60,priority)
            stc = list(range(3500))
            retained = {}
            for arm in m.design.ARMS:
                t = np.array(stc if arm=="stc" else plan[arm.split("_")[1]]["idx"])//60
                retained[arm] = [int(((t>=i)&(t<=j)).sum()) for i,j in rows[0]["windows"]]
            scores = dict(controls["p01_left"],full=score("D","A"))
            scores.update({arm:score("A","A") for arm in m.design.ARMS})
            record = dict(scores=scores,answer="A",kind="binding",aware=plan,
                          salience=rank.tolist(),retained=retained)
            case = dict(video=video,questions={"p01_left":record},blind=plan,neutral=rank.tolist(),
                        sim=sim.tolist(),priority=priority.tolist(),core=core.tolist(),stc=stc)
            m.checkpoint(out,"case_"+video,lambda:case)
            report = m.audit(out)
            self.assertEqual(len(report["flips"]),7)
            self.assertEqual(report["matrices"]["query_pair"]["matrix"],[[0,0],[1,0]])
            (out/("case_"+video+".json")).write_bytes(b"{}")
            with self.assertRaises(ValueError):
                m.audit(out)
