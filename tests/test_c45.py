import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from research.visual_memory import c45 as m, c45_design as d


class TestC45Design(unittest.TestCase):
    def test_masks_budget_and_matched_deletion(self):
        rng = np.random.default_rng(450)
        x = rng.normal(size=(256, 16))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        plan = dict(
            sim=x @ x.T,
            priority=np.arange(15360),
            core=np.arange(0, 13320, 6),
            stc=np.arange(3500),
            salience={"q": rng.random(256), "blind": rng.random(256)},
        )
        masks, keys = d.masks(plan, "q")
        self.assertEqual(set(masks), set(d.ARMS))
        for name, idx in masks.items():
            self.assertTrue(np.all(np.diff(idx) > 0))
            self.assertEqual(len(idx), 15360 if name == "full" else 3500)
        for prefix in ("tde50", "tde65"):
            base_s = set(keys[f"{prefix}_single"])
            self.assertEqual(
                base_s - set(keys[f"{prefix}_ours"]),
                base_s - set(keys[f"{prefix}_matched"]),
            )

        row = dict(id="q", question="test")
        with patch.object(m, "timed", lambda fn: (fn(), {})), \
             patch.object(m.ev, "plans", return_value=plan), \
             patch.object(m.ev.pilot, "relevance", return_value=plan["salience"]["q"]), \
             patch.object(m.ev, "answer", return_value="ok") as answer, \
             patch.object(m.ev, "grade", return_value=dict(response="ok", margins=[1, 1])):
            case = m.compare(dict(video="v", items=[row]), None, lambda vid: (None, None, None))
            self.assertEqual(answer.call_count, len({m.fingerprint(idx) for idx in masks.values()}))
            self.assertEqual(set(case["scores"]["q"]), set(d.ARMS))


class TestC45ReviewAndGate(unittest.TestCase):
    def test_inherit_review_multiple_priors(self):
        blind = {
            "a": dict(question="Q1", reference="R1", response="A1", verdict=None),
            "b": dict(question="Q2", reference="R2", response="A2", verdict=None),
            "c": dict(question="Q3", reference="R3", response="A3_new", verdict=None),
        }
        prior1 = {
            "a": dict(question="Q1", reference="R1", response="A1", verdict=1),
            "b": dict(question="Q2", reference="R2", response="A2", verdict=None),
        }
        prior2 = {
            "a": dict(question="Q1", reference="R1", response="A1", verdict=0),
            "b": dict(question="Q2", reference="R2", response="A2", verdict=0),
            "c": dict(question="Q3", reference="R3", response="A3_old", verdict=1),
        }
        paths = []
        try:
            for obj in (prior1, prior2):
                with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as f:
                    json.dump(obj, f)
                    paths.append(Path(f.name))
            merged, reused = m.inherit_review(blind, paths)
        finally:
            for p in paths:
                p.unlink(missing_ok=True)
        self.assertEqual(reused, 2)
        self.assertEqual(merged["a"]["verdict"], 1)  # kept from prior1
        self.assertEqual(merged["b"]["verdict"], 0)  # filled from prior2
        self.assertIsNone(merged["c"]["verdict"])    # response mismatch

    def test_strict_development_pass_gate(self):
        rows = []
        for i, (x, y) in enumerate([(0, 1), (0, 1), (None, 0)]):
            correct = dict.fromkeys(d.ARMS, x)
            correct["tde50_ours"] = y
            keys = {k: [0, 12] for k in d.ARMS if k not in ("full", "stc")}
            rows.append(
                dict(
                    id=str(i),
                    video=str(i // 2),
                    split="other",
                    correct=correct,
                    review_ids={k: k for k in d.ARMS},
                    evidence=m._evidence(keys, [[0, 0], [12, 12]]),
                )
            )
        self.assertFalse(m.summarize(rows, manual=True)["development_pass"])

        win_rows = []
        for i in range(2):
            correct = dict.fromkeys(d.ARMS, 0)
            correct["tde50_ours"] = 1
            correct["tde65_ours"] = 1  # alternate alpha should not block gate
            keys = {k: [0, 12] for k in d.ARMS if k not in ("full", "stc")}
            win_rows.append(
                dict(
                    id=str(i),
                    video=str(i),
                    split="other",
                    correct=correct,
                    review_ids={k: k for k in d.ARMS},
                    evidence=m._evidence(keys, [[0, 0], [12, 12]]),
                )
            )
        self.assertTrue(m.summarize(win_rows, manual=True)["development_pass"])


if __name__ == "__main__":
    unittest.main()
