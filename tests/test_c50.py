import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from research.visual_memory import c50


class Replay(unittest.TestCase):
    def test_prefix(self):
        tokenizer = SimpleNamespace(decode=lambda tokens, **kw: "".join(tokens))
        row = dict(id="q", question="?", reference="a")
        old = dict(response="a"*64, mask="m")
        blind = {}
        for n in (64, 65, 128):
            r = c50.record(row, "learned", old, ["a"]*n, tokenizer, blind)
            self.assertEqual((r["extended"], r["hit128"]), (n>64, n==128))
        self.assertEqual(len(blind), 3)
        with self.assertRaises(ValueError):
            c50.record(row, "learned", old, ["b"]*64, tokenizer, blind)

    def test_paired_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = [dict(id="q", arm=a, review_ids={"64":"x", "128":"y" if a=="learned" else "x"})
                    for a in c50.ARMS]
            c50.b.save(out/"run.json", dict(records=rows))
            labels = {k:dict(verdict=None) for k in "xy"}
            c50.b.save(out/"blind_review.json", labels)
            with self.assertRaises(ValueError):
                c50.review(out, out/"blind_review.json")
            labels["x"]["verdict"], labels["y"]["verdict"] = 0, 1
            c50.b.save(out/"done.json", labels)
            c50.review(out, out/"done.json")
            result = c50.json.loads((out/"reviewed.json").read_bytes())
            self.assertEqual(result["pairs"]["learned_128 vs tde65_single_128"]["wins"], ["q"])
