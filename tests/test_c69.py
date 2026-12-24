import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c56_design, c68_design, c69, c69_design as d


def _synthetic_plan(seed: int = 69, width: int = 60, dim: int = 16):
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

    def _dist():
        raw = rng.uniform(1e-5, 1e-2, size=256)
        return (raw / raw.sum()).tolist()

    salience = {
        "siglip": {
            "blind": rng.uniform(0.0, 0.3, size=256).tolist(),
            "q1": rng.uniform(0.0, 0.3, size=256).tolist(),
        },
        "full_attn": {
            "blind": _dist(),
            "q1": _dist(),
        },
    }
    return dict(
        sim=sim,
        priority=priority,
        fg_priority=np.asarray(fg_priority, dtype=float),
        core_256=core_256,
        uniform_512=uniform_512,
        stc_512=stc_512,
        salience=salience,
    )


class TestC69(unittest.TestCase):
    def test_pack_shortlist_tokens(self):
        rng = np.random.default_rng(1)
        width = 60
        fg = rng.normal(size=256 * width)
        shortlist = list(range(0, 256, 8))  # 32 grids
        packed = d.pack_shortlist_tokens(shortlist, width=width, priority=fg, per_grid=32)
        self.assertEqual(len(packed), 32 * 32)
        self.assertTrue(np.all(np.diff(packed) > 0))
        for g in shortlist:
            in_g = packed[packed // width == g] - g * width
            expected = np.sort(np.argsort(-fg[g * width : (g + 1) * width], kind="stable")[:32])
            np.testing.assert_array_equal(in_g, expected)

    def test_masks_and_c68_parity(self):
        plan = _synthetic_plan()
        n_tokens = 256 * 60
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

        # Controlled 1-factor intra-frame ablation
        self.assertEqual(keys["siglip_raw_mean_512"], keys["siglip_raw_fg_512"])
        self.assertFalse(np.array_equal(masks["siglip_raw_mean_512"], masks["siglip_raw_fg_512"]))

        # Exact parity with C68 attn_full_tde10_fg_512
        dummy = {"blind": plan["salience"]["full_attn"]["blind"], "q1": plan["salience"]["full_attn"]["q1"]}
        plan_68 = dict(
            priority=plan["priority"],
            fg_priority=plan["fg_priority"],
            core_256=plan["core_256"],
            uniform_512=plan["uniform_512"],
            stc_512=plan["stc_512"],
            salience={
                "fg512_attn": dummy,
                "stc512_attn": dummy,
                "fg1024_attn": dummy,
                "full_attn": plan["salience"]["full_attn"],
            },
        )
        m68, k68 = c68_design.masks_from_salience(plan_68, "q1")
        np.testing.assert_array_equal(masks["attn_full_tde10_fg_512"], m68["attn_full_tde10_fg_512"])
        self.assertEqual(keys["attn_full_tde10_fg_512"], k68["attn_full_tde10_fg_512"])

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
                        if arm in ("full", "attn_full_tde65_fg_512", "attn_full_tde10_fg_512", *d.PRACTICAL_ARMS):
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
            summary = c69.summarize(cases)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            verified = c69.audit(out)
            self.assertEqual(verified, summary)
            for arm in d.PRACTICAL_ARMS:
                self.assertIn("holm_p", summary["comparisons"][f"{arm}-stc_512"])
            self.assertIn("siglip_raw_fg_512-siglip_raw_mean_512", summary["comparisons"])
            self.assertIn("siglip_tde10_fg_512-siglip_raw_fg_512", summary["comparisons"])
            self.assertIn("siglip_c2f_attn_fg_512-siglip_tde10_fg_512", summary["comparisons"])
            self.assertEqual(summary["accuracy"]["siglip_c2f_attn_fg_512"]["tie_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
