import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c56_design, c70, c70_design as d


class TestC70(unittest.TestCase):
    def test_select_inflight_indices_and_sink_cancellation(self):
        rng = np.random.default_rng(70)
        width = 60
        n_tokens = 256 * width
        x = rng.normal(size=(256, width, 16)).astype(np.float32)
        x_norm = x / np.linalg.norm(x, axis=-1, keepdims=True)
        fg_priority, _ = c56_design.foreground_plan(x_norm)
        core_256 = np.sort(rng.choice(n_tokens, size=256, replace=False))

        b_attn = np.full(n_tokens, 1e-5, dtype=np.float64)
        q_attn = np.full(n_tokens, 1e-5, dtype=np.float64)
        # Token 0 is a massive 1000x attention sink (identical in blind & query)
        b_attn[0] = 0.1
        q_attn[0] = 0.1
        # Lift 600 tokens so top-512 is strictly drawn from lifted tokens (no tie with index 0)
        q_attn[100 * width : 110 * width] = 1e-4

        out, keys = d.select_inflight_indices(q_attn, b_attn, core_256, np.asarray(fg_priority), width)
        self.assertEqual(set(out), {"fastv_raw", "causal_tok", "causal_fg"})
        for name, idx in out.items():
            self.assertEqual(len(idx), d.BUDGET, name)
            self.assertTrue(np.all(np.diff(idx) > 0), name)
            self.assertGreaterEqual(int(idx[0]), 0, name)
            self.assertLess(int(idx[-1]), n_tokens, name)

        # FastV falls for the sink token 0; causal_tok cancels it and picks lifted grid 100
        self.assertIn(0, out["fastv_raw"])
        self.assertNotIn(0, out["causal_tok"])
        self.assertIn(100 * width, out["causal_tok"])
        self.assertEqual(len(set(keys)), d.KEYFRAMES)
        self.assertIn(100, keys)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed locally")
    def test_slice_pos_emb_3d_and_4d(self):
        import torch

        keep = torch.tensor([True, False, True, False, True])
        c3, s3 = torch.randn(1, 5, 8), torch.randn(1, 5, 8)
        oc3, os3 = c70._slice_pos_emb((c3, s3), keep)
        self.assertEqual(oc3.shape, (1, 3, 8))
        self.assertEqual(os3.shape, (1, 3, 8))
        c4, s4 = torch.randn(3, 1, 5, 8), torch.randn(3, 1, 5, 8)
        oc4, os4 = c70._slice_pos_emb((c4, s4), keep)
        self.assertEqual(oc4.shape, (3, 1, 3, 8))
        self.assertEqual(os4.shape, (3, 1, 3, 8))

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
                        if arm in ("full", *d.CAUSAL_ARMS):
                            logits[gt] = 2.0
                        elif arm == "stc_512":
                            logits[gt] = 2.0
                            logits[(gt + 1) % 4] = 2.0
                        else:
                            logits[(gt + 1) % 4] = 2.0
                        tf, sc, ac = d.credit(logits, gt)
                        rows.append(
                            dict(
                                video_id=vid,
                                question_id=qid,
                                shift=s,
                                arm=arm,
                                answer="A",
                                tokens=15360 if arm == "full" else d.BUDGET,
                                mask_hash="h",
                                logits=logits,
                                margin=float(logits[gt] - max(v for idx, v in enumerate(logits) if idx != gt)),
                                pred="A",
                                tie_fraction=tf,
                                strict_correct=sc,
                                argmax_correct=ac,
                                lm_ms=100.0,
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
            summary = c70.summarize(cases)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            verified = c70.audit(out)
            self.assertEqual(verified, summary)
            for layer in d.PRUNE_LAYERS:
                for variant in ("causal_tok", "causal_fg"):
                    arm = f"{variant}_L{layer}"
                    self.assertIn("holm_p_vs_fastv", summary["comparisons"][f"{arm}-fastv_raw_L{layer}"])
                    self.assertIn("holm_p_vs_stc", summary["comparisons"][f"{arm}-stc_512"])
            self.assertEqual(summary["accuracy"]["causal_fg_L14"]["tie_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
