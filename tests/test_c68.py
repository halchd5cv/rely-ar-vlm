import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c56_design, c67_design, c68, c68_design as d


def _synthetic_plan(seed: int = 68, width: int = 60, dim: int = 16):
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
    # Deliberately keep stc_512 confined to the first 128 grids so empty-grid filtering is tested
    stc_512 = np.sort(rng.choice(128 * width, size=512, replace=False)).tolist()

    def _dist():
        raw = rng.uniform(1e-5, 1e-2, size=256)
        return (raw / raw.sum()).tolist()

    salience = {p: {"blind": _dist(), "q1": _dist()} for p in c68.PROBES}
    # Force high score on grid 250 in stc512_attn to prove stc_present filters out empty grids
    salience["stc512_attn"]["q1"][250] = 0.99
    salience["stc512_attn"]["blind"][250] = 1e-6

    plan = dict(
        sim=sim,
        priority=priority,
        fg_priority=np.asarray(fg_priority, dtype=float),
        core_256=core_256,
        uniform_512=uniform_512,
        stc_512=stc_512,
        salience=salience,
    )
    return plan


class TestC68(unittest.TestCase):
    def test_select_per_grid_topk(self):
        rng = np.random.default_rng(0)
        width = 60
        fg = rng.normal(size=256 * width)
        for k in (2, 4):
            idx = d.select_per_grid_topk(fg, width=width, k_per_grid=k)
            self.assertEqual(len(idx), 256 * k)
            self.assertTrue(np.all(np.diff(idx) > 0))
            counts = np.bincount(idx // width, minlength=256)
            np.testing.assert_array_equal(counts, np.full(256, k))
            for g in (0, 17, 255):
                chosen = idx[idx // width == g] - g * width
                expected = np.sort(np.argsort(-fg[g * width : (g + 1) * width], kind="stable")[:k])
                np.testing.assert_array_equal(chosen, expected)

    def test_masks_stc_filter_and_c67_parity(self):
        plan = _synthetic_plan()
        width = 60
        n_tokens = 256 * width
        masks, keys = d.masks_from_salience(plan, "q1")
        self.assertEqual(tuple(masks), d.ARMS)
        for name, idx in masks.items():
            expected = n_tokens if name == "full" else d.BUDGET
            self.assertEqual(len(idx), expected, name)
            self.assertTrue(np.all(np.diff(idx) > 0), name)
            self.assertGreaterEqual(int(idx[0]), 0, name)
            self.assertLess(int(idx[-1]), n_tokens, name)
        for name, klist in keys.items():
            self.assertEqual(len(set(klist)), d.KEYFRAMES, name)

        # stc512 must never select an empty grid (grid 250 has no stc_512 tokens)
        stc_present = set(np.unique(np.asarray(plan["stc_512"], dtype=np.int64) // width).tolist())
        self.assertNotIn(250, stc_present)
        for g in keys["attn_stc512_tde10_fg_512"]:
            self.assertIn(g, stc_present)

        # Controlled 1-factor intra-frame ablation
        self.assertEqual(keys["attn_fg512_tde10_512"], keys["attn_fg512_tde10_fg_512"])
        self.assertFalse(np.array_equal(masks["attn_fg512_tde10_512"], masks["attn_fg512_tde10_fg_512"]))
        self.assertEqual(keys["attn_full_tde10_512"], keys["attn_full_tde10_fg_512"])
        self.assertFalse(np.array_equal(masks["attn_full_tde10_512"], masks["attn_full_tde10_fg_512"]))

        # Exact parity with C67 attn_full_tde_512
        plan_67 = dict(
            sim=plan["sim"],
            priority=plan["priority"],
            fg_priority=plan["fg_priority"],
            core_256=plan["core_256"],
            uniform_512=plan["uniform_512"],
            stc_512=plan["stc_512"],
            salience={
                "pooled256_cos": {"blind": [0.0] * 256, "q1": [0.0] * 256},
                "pooled256_attn": plan["salience"]["fg512_attn"],
                "full_attn": plan["salience"]["full_attn"],
            },
        )
        m67, k67 = c67_design.masks_from_salience(plan_67, "q1")
        np.testing.assert_array_equal(masks["attn_full_tde65_512"], m67["attn_full_tde_512"])
        self.assertEqual(keys["attn_full_tde65_512"], k67["attn_full_tde_512"])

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
                        if arm in ("full", "attn_full_tde65_512", "attn_full_tde10_512", "attn_full_tde10_fg_512", *d.PRACTICAL_ARMS):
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
            cases.append(dict(video=vid, rows=rows))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(targets=[c["video"] for c in cases])
            (out / "run.json").write_text(json.dumps(meta), encoding="utf8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            summary = c68.summarize(cases)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            verified = c68.audit(out)
            self.assertEqual(verified, summary)
            for arm in d.PRACTICAL_ARMS:
                self.assertIn("holm_p", summary["comparisons"][f"{arm}-stc_512"])
            self.assertIn("attn_fg512_tde10_fg_512-attn_fg512_tde10_512", summary["comparisons"])
            self.assertIn("attn_fg512_tde10_fg_512-attn_fg512_tde65_fg_512", summary["comparisons"])
            self.assertIn("attn_full_tde10_fg_512-attn_full_tde10_512", summary["comparisons"])
            self.assertEqual(summary["accuracy"]["attn_fg512_tde10_fg_512"]["tie_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
