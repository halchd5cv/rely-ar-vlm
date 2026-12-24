import json
import tempfile
import unittest
from pathlib import Path

from research.visual_memory import c72, c72_design as d


class TestC72(unittest.TestCase):
    def test_arms_and_layers(self):
        self.assertEqual(d.SCAN_LAYERS, (14, 15, 16, 17, 18, 20))
        self.assertEqual(len(d.ARMS), 19)
        self.assertEqual(d.ARMS[0], "full")
        self.assertIn("drop_all_L14", d.ARMS)
        self.assertIn("fastv512_L20", d.ARMS)

    def test_summarize_and_audit_roundtrip(self):
        cases = []
        for i in range(12):
            vid = f"v{i:02d}"
            rows = []
            for q in range(3):
                qid = f"{vid}_{q}"
                for s in range(4):
                    gt = s
                    for arm in d.ARMS:
                        logits = [0.0, 0.0, 0.0, 0.0]
                        if arm == "full" or arm.startswith("fastv512_"):
                            logits[gt] = 2.0
                        elif arm.startswith("random512_"):
                            logits[gt] = 2.0
                            logits[(gt + 1) % 4] = 2.0
                        else:
                            logits[(gt + 1) % 4] = 2.0
                        tok = 15360 if arm == "full" else (0 if arm.startswith("drop_all_") else d.BUDGET)
                        tf, sc, ac = d.credit(logits, gt)
                        rows.append(
                            dict(
                                video_id=vid,
                                question_id=qid,
                                shift=s,
                                arm=arm,
                                answer="A",
                                tokens=tok,
                                mask_hash="EMPTY" if tok == 0 else "h",
                                logits=logits,
                                margin=float(logits[gt] - max(v for idx, v in enumerate(logits) if idx != gt)),
                                pred="A",
                                tie_fraction=tf,
                                strict_correct=sc,
                                argmax_correct=ac,
                                prefix_ms=50.0,
                                suffix_ms=20.0,
                                lm_ms=70.0,
                                position_hash="p",
                            )
                        )
            cases.append(dict(video=vid, rows=rows))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(targets=[c["video"] for c in cases])
            (out / "run.json").write_text(json.dumps(meta), encoding="utf8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            summary = c72.summarize(cases)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            verified = c72.audit(out)
            self.assertEqual(verified, summary)
            for layer in d.SCAN_LAYERS:
                self.assertIn("holm_p_vs_drop", summary["comparisons"][f"fastv512_L{layer}-drop_all_L{layer}"])
                self.assertIn("holm_p_vs_rand", summary["comparisons"][f"fastv512_L{layer}-random512_L{layer}"])
            self.assertEqual(summary["accuracy"]["drop_all_L20"]["mean_tokens"], 0.0)
            self.assertEqual(summary["accuracy"]["fastv512_L20"]["tie_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
