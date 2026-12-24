import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c56_design, c65_design, c66, c66_design as d


def _synthetic_plan(seed: int = 66, width: int = 60, dim: int = 16):
    rng = np.random.default_rng(seed)
    n_tokens = 256 * width
    x = rng.normal(size=(256, width, dim)).astype(np.float32)
    x_norm = x / np.linalg.norm(x, axis=-1, keepdims=True)
    fg_priority, _ = c56_design.foreground_plan(x_norm)
    mean = x_norm.mean(axis=1)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    sim = (mean @ mean.T).astype(float)
    priority = (x_norm * mean[:, None, :]).sum(axis=-1).ravel()
    core_256 = np.sort(rng.choice(n_tokens, size=256, replace=False)).tolist()
    uniform_512 = np.sort(rng.choice(n_tokens, size=512, replace=False)).tolist()
    stc_512 = np.sort(rng.choice(n_tokens, size=512, replace=False)).tolist()
    salience = {
        p: {"blind": rng.normal(size=256).tolist(), "q1": rng.normal(size=256).tolist()}
        for p in c66.PROBES
    }
    plan = dict(
        sim=sim,
        priority=priority,
        core_256=core_256,
        uniform_512=uniform_512,
        stc_512=stc_512,
        salience=salience,
    )
    return x, np.asarray(fg_priority), plan


class TestC66(unittest.TestCase):
    def test_pooled_tokens_nms_and_c65_parity(self):
        x, fg_priority, plan = _synthetic_plan()
        n_tokens = 256 * 60
        idx_256, mean_256, idx_512, dual_512 = d.build_pooled_tokens(x, fg_priority)
        self.assertEqual(idx_256.shape, (256,))
        self.assertEqual(mean_256.shape, (256, 16))
        self.assertEqual(idx_512.shape, (512,))
        self.assertEqual(dual_512.shape, (512, 16))
        self.assertTrue(np.isfinite(mean_256).all())
        self.assertTrue(np.isfinite(dual_512).all())
        self.assertTrue(np.all(np.diff(idx_256) > 0))
        self.assertTrue(np.all(np.diff(idx_512) > 0))
        np.testing.assert_array_equal(idx_256 // 60, np.arange(256))
        np.testing.assert_array_equal(idx_512 // 60, np.repeat(np.arange(256), 2))

        scores = np.zeros(20)
        scores[[5, 6, 7, 12, 19]] = [10, 9, 8, 7, 6]
        picked = d.select_top_k_nms(scores, k=3, min_sep=4)
        self.assertEqual(picked, [5, 12, 19])

        c2f_keys = d.select_top_k_nms(np.arange(256, dtype=float), k=8, min_sep=4)
        masks, keys = d.masks_from_salience(plan, "q1", c2f_keys)
        self.assertEqual(tuple(masks), d.ARMS)
        for name, idx in masks.items():
            expected = n_tokens if name == "full" else d.BUDGET
            self.assertEqual(len(idx), expected, name)
            self.assertTrue(np.all(np.diff(idx) > 0), name)
            self.assertGreaterEqual(int(idx[0]), 0, name)
            self.assertLess(int(idx[-1]), n_tokens, name)
        for name, klist in keys.items():
            self.assertEqual(len(set(klist)), d.KEYFRAMES, name)

        plan_65 = dict(
            sim=plan["sim"],
            priority=plan["priority"],
            cores={"0": [], "256": plan["core_256"], "384": list(range(384))},
            uniform_512=plan["uniform_512"],
            stc_512=plan["stc_512"],
            salience=plan["salience"]["stc_probe"],
        )
        m65, k65 = c65_design.masks(plan_65, "q1")
        np.testing.assert_array_equal(masks["stc_probe_512"], m65["tde65_c256_k8_p32"])
        self.assertEqual(keys["stc_probe_512"], k65["tde65_c256_k8_p32"])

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
                        if arm in ("full", "full_probe_512", *d.PRACTICAL_ARMS):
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
                    fg_plan_s=0.3,
                    plan_s=0.4,
                    blind_s={p: 0.07 for p in c66.PROBES},
                    query_s={f"{vid}_{q}": {k: 0.06 for k in (*c66.PROBES, "c2f_stage2")} for q in range(3)},
                    rows=rows,
                )
            )

        summary = c66.summarize(cases, seed=66)
        self.assertEqual(summary["accuracy"]["full"]["tie_fraction"], 1.0)
        self.assertEqual(summary["accuracy"]["stc_512"]["tie_fraction"], 0.5)
        self.assertEqual(summary["accuracy"]["stc_512"]["strict_accuracy"], 0.0)
        self.assertEqual(summary["accuracy"]["stc_512"]["argmax_accuracy"], 0.75)
        for arm in d.PRACTICAL_ARMS:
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
            audited = c66.audit(out)
            self.assertEqual(audited, summary)


if __name__ == "__main__":
    unittest.main()
