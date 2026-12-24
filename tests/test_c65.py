import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c64_design, c65, c65_design as d


def _synthetic_plan(seed: int = 65, width: int = 60, dim: int = 16):
    rng = np.random.default_rng(seed)
    n_tokens = 256 * width
    x = rng.normal(size=(256, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sim = (x @ x.T).astype(float)
    priority = rng.normal(size=n_tokens)
    cores = {
        "0": [],
        "256": np.sort(rng.choice(n_tokens, size=256, replace=False)).tolist(),
        "384": np.sort(rng.choice(n_tokens, size=384, replace=False)).tolist(),
    }
    uniform_512 = np.sort(rng.choice(n_tokens, size=512, replace=False)).tolist()
    stc_512 = np.sort(rng.choice(n_tokens, size=512, replace=False)).tolist()
    salience = {"blind": rng.normal(size=256).tolist(), "q1": rng.normal(size=256).tolist()}
    return dict(
        sim=sim,
        priority=priority,
        cores=cores,
        uniform_512=uniform_512,
        stc_512=stc_512,
        salience=salience,
    )


class TestC65(unittest.TestCase):
    def test_alloc_specs_and_c64_512_parity(self):
        plan = _synthetic_plan()
        n_tokens = len(plan["priority"])
        masks, keys = d.masks(plan, "q1")
        self.assertEqual(tuple(masks), d.ARMS)
        for name, (core_b, k, per_k, _alpha) in d.ALLOC_SPECS.items():
            self.assertEqual(core_b + k * per_k, d.BUDGET, name)
            self.assertEqual(len(set(keys[name])), k, name)
        for name, idx in masks.items():
            expected = n_tokens if name == "full" else d.BUDGET
            self.assertEqual(len(idx), expected, name)
            self.assertTrue(np.all(np.diff(idx) > 0), name)
            self.assertGreaterEqual(int(idx[0]), 0, name)
            self.assertLess(int(idx[-1]), n_tokens, name)

        plan_64 = dict(
            sim=plan["sim"],
            priority=plan["priority"],
            core=plan["cores"]["256"],
            uniform=plan["uniform_512"],
            stc=plan["stc_512"],
            salience=plan["salience"],
        )
        m64, k64 = c64_design.masks_for_budget(plan_64, "q1", 512)
        np.testing.assert_array_equal(masks["query_c256_k8_p32"], m64["query_single_512"])
        np.testing.assert_array_equal(masks["tde65_c256_k8_p32"], m64["tde65_single_512"])
        self.assertEqual(keys["query_c256_k8_p32"], k64["query_single_512"])
        self.assertEqual(keys["tde65_c256_k8_p32"], k64["tde65_single_512"])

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
                        if arm == "full" or arm.startswith("tde65_"):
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
                                lm_ms=10.0,
                                position_hash="p",
                            )
                        )
            cases.append(
                dict(
                    video=vid,
                    encode_s=2.5,
                    sim_s=0.01,
                    plan_s=0.4,
                    blind_s=0.07,
                    query_s={f"{vid}_{q}": 0.06 for q in range(3)},
                    rows=rows,
                )
            )

        summary = c65.summarize(cases, seed=65)
        self.assertEqual(summary["accuracy"]["full"]["tie_fraction"], 1.0)
        self.assertEqual(summary["accuracy"]["stc_512"]["tie_fraction"], 0.5)
        self.assertEqual(summary["accuracy"]["stc_512"]["strict_accuracy"], 0.0)
        self.assertEqual(summary["accuracy"]["stc_512"]["argmax_accuracy"], 0.75)
        for arm in d.TDE_ARMS:
            comp = summary["comparisons"][f"{arm}-stc_512"]
            self.assertAlmostEqual(comp["delta"], 0.5)
            self.assertIn("holm_p", comp)
            self.assertLess(comp["holm_p"], 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps({"targets": [c["video"] for c in cases]}), encoding="utf-8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf-8")
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            audited = c65.audit(out)
            self.assertEqual(audited, summary)


if __name__ == "__main__":
    unittest.main()
