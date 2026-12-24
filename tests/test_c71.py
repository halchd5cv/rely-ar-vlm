import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c56_design, c70_design, c71, c71_design as d


class TestC71(unittest.TestCase):
    def test_select_layer_indices_determinism_and_c70_parity(self):
        rng = np.random.default_rng(71)
        width = 60
        n_vis = 256 * width
        q_attn = rng.uniform(1e-6, 1e-3, size=n_vis)
        b_attn = np.full(n_vis, 1e-5)

        out1 = d.select_layer_indices(q_attn, key="v0:q0:0:L10")
        out2 = d.select_layer_indices(q_attn, key="v0:q0:0:L10")
        out3 = d.select_layer_indices(q_attn, key="v0:q0:0:L11")

        self.assertEqual(set(out1), {"drop_all", "random512", "fastv512"})
        self.assertEqual(len(out1["drop_all"]), 0)
        self.assertEqual(len(out1["random512"]), d.BUDGET)
        self.assertEqual(len(out1["fastv512"]), d.BUDGET)
        np.testing.assert_array_equal(out1["random512"], out2["random512"])
        self.assertFalse(np.array_equal(out1["random512"], out3["random512"]))

        # Exact parity with C70 fastv_raw
        x = rng.normal(size=(256, width, 16)).astype(np.float32)
        x_norm = x / np.linalg.norm(x, axis=-1, keepdims=True)
        fg_prio, _ = c56_design.foreground_plan(x_norm)
        c70_out, _ = c70_design.select_inflight_indices(
            q_attn, b_attn, np.arange(256, dtype=np.int64), np.asarray(fg_prio), width
        )
        np.testing.assert_array_equal(out1["fastv512"], c70_out["fastv_raw"])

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
            summary = c71.summarize(cases)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            verified = c71.audit(out)
            self.assertEqual(verified, summary)
            for layer in d.SCAN_LAYERS:
                self.assertIn("holm_p_vs_drop", summary["comparisons"][f"fastv512_L{layer}-drop_all_L{layer}"])
                self.assertIn("holm_p_vs_rand", summary["comparisons"][f"fastv512_L{layer}-random512_L{layer}"])
            self.assertEqual(summary["accuracy"]["drop_all_L14"]["mean_tokens"], 0.0)
            self.assertEqual(summary["accuracy"]["fastv512_L14"]["tie_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
