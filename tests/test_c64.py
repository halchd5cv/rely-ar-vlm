import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c55_design, c64, c64_design as d


def _synthetic_plan(seed: int = 64, width: int = 60, dim: int = 16):
    rng = np.random.default_rng(seed)
    n_tokens = 256 * width
    x = rng.normal(size=(256, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sim = (x @ x.T).astype(float)
    priority = rng.normal(size=n_tokens)
    salience = {"blind": rng.normal(size=256), "q1": rng.normal(size=256)}
    return n_tokens, sim, priority, salience


class TestC64(unittest.TestCase):
    def test_budget_specs_and_3500_parity_with_c55(self):
        rng = np.random.default_rng(65)
        n_tokens, sim, priority, salience = _synthetic_plan()
        for b in d.BUDGETS:
            core_b, k, per_k = d.BUDGET_SPECS[b]
            self.assertEqual(core_b + k * per_k, b)
            core = np.sort(rng.choice(n_tokens, size=core_b, replace=False))
            uniform = np.sort(rng.choice(n_tokens, size=b, replace=False))
            stc = np.sort(rng.choice(n_tokens, size=b, replace=False))
            plan_b = dict(sim=sim, priority=priority, core=core, uniform=uniform, stc=stc, salience=salience)
            masks, keys = d.masks_for_budget(plan_b, "q1", b)
            self.assertEqual(len(masks), 4)
            for name, idx in masks.items():
                self.assertEqual(len(idx), b, name)
                self.assertTrue(np.all(np.diff(idx) > 0), name)
                self.assertGreaterEqual(int(idx[0]), 0, name)
                self.assertLess(int(idx[-1]), n_tokens, name)
            for name, klist in keys.items():
                self.assertEqual(len(set(klist)), k, name)

            if b == 3500:
                c55_masks, c55_keys = c55_design.masks(plan_b, "q1")
                np.testing.assert_array_equal(masks["query_single_3500"], c55_masks["query_single"])
                np.testing.assert_array_equal(masks["tde65_single_3500"], c55_masks["tde65_single"])
                self.assertEqual(keys["query_single_3500"], c55_keys["query_single"])
                self.assertEqual(keys["tde65_single_3500"], c55_keys["tde65_single"])

    def test_credit_tie_handling(self):
        self.assertEqual(d.credit([2.0, 1.0, 0.0, 0.0], 0), (1.0, 1, 1))
        self.assertEqual(d.credit([2.0, 1.0, 2.0, 0.0], 0), (0.5, 0, 1))
        self.assertEqual(d.credit([2.0, 1.0, 2.0, 0.0], 2), (0.5, 0, 0))
        self.assertEqual(d.credit([2.0, 1.0, 0.0, 0.0], 3), (0.0, 0, 0))

    def test_summarize_and_audit_roundtrip(self):
        cases = []
        for i in range(12):
            vid = f"v{i:02d}"
            rows = []
            for q in range(3):
                qid = f"{vid}_{q}"
                for s in range(4):
                    for arm in d.ARMS:
                        gt = s
                        logits = [0.0, 0.0, 0.0, 0.0]
                        if arm == "full" or arm.startswith("tde65_single_"):
                            logits[gt] = 2.0
                        elif arm.startswith("stc_"):
                            logits[gt] = 2.0
                            logits[(gt + 1) % 4] = 2.0  # tie -> 0.5 tie_fraction, 0 strict
                        else:
                            logits[(gt + 1) % 4] = 2.0
                        tf, sc, ac = d.credit(logits, gt)
                        tokens = 15360 if arm == "full" else int(arm.rsplit("_", 1)[1])
                        rows.append(
                            dict(
                                video_id=vid,
                                question_id=qid,
                                shift=s,
                                arm=arm,
                                answer="A",
                                tokens=tokens,
                                mask_hash="h",
                                logits=logits,
                                margin=float(logits[gt] - max(v for idx, v in enumerate(logits) if idx != gt)),
                                pred="A",
                                tie_fraction=tf,
                                strict_correct=sc,
                                argmax_correct=ac,
                                lm_ms=10.0,
                                position_hash="p",
                            )
                        )
            cases.append(
                dict(
                    video=vid,
                    encode_s=2.5,
                    sim_s=0.1,
                    plan_s={str(b): 0.3 for b in d.BUDGETS},
                    blind_s={str(b): 0.2 for b in d.BUDGETS},
                    query_s={f"{vid}_{q}": {str(b): 0.2 for b in d.BUDGETS} for q in range(3)},
                    rows=rows,
                )
            )

        summary = c64.summarize(cases, seed=64)
        self.assertEqual(summary["accuracy"]["full"]["tie_fraction"], 1.0)
        self.assertEqual(summary["accuracy"]["stc_512"]["tie_fraction"], 0.5)
        self.assertEqual(summary["accuracy"]["stc_512"]["strict_accuracy"], 0.0)
        self.assertEqual(summary["accuracy"]["stc_512"]["argmax_accuracy"], 0.75)
        self.assertEqual(summary["timing"]["mean_encode_s"], 2.5)
        for b in d.BUDGETS:
            comp = summary["comparisons"][f"tde65_single_{b}-stc_{b}"]
            self.assertAlmostEqual(comp["delta"], 0.5)
            self.assertIn("holm_p", comp)
            self.assertLess(comp["holm_p"], 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps({"targets": [c["video"] for c in cases]}), encoding="utf-8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf-8")
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            audited = c64.audit(out)
            self.assertEqual(audited, summary)


if __name__ == "__main__":
    unittest.main()
