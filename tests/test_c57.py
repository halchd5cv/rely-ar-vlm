import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c55, c56_design, c57, c57_design as d


def _synthetic_plan(seed: int = 57, width: int = 60, dim: int = 16):
    rng = np.random.default_rng(seed)
    bg = rng.normal(size=(1, 1, dim))
    bg /= np.linalg.norm(bg)
    x = bg + 0.05 * rng.normal(size=(256, width, dim))
    fg = rng.normal(size=(1, dim))
    fg -= (fg @ bg.reshape(dim, 1)) * bg.reshape(1, dim)
    fg /= np.linalg.norm(fg)
    x[10, :4] = bg.reshape(dim) * 0.2 + fg * 1.0
    x[50, :4] = bg.reshape(dim) * 0.2 + fg * 1.0
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    fg_priority, fg_sim = c56_design.foreground_plan(x)
    mean = x.mean(axis=1)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    n_tokens = 256 * width
    return dict(
        sim=(mean @ mean.T).tolist(),
        priority=(x * mean[:, None, :]).sum(axis=-1).ravel().tolist(),
        fg_priority=fg_priority,
        fg_sim=fg_sim,
        core=np.sort(rng.choice(n_tokens, size=2220, replace=False)).tolist(),
        stc=np.sort(rng.choice(n_tokens, size=3500, replace=False)).tolist(),
        salience={"blind": rng.random(256).tolist(), "q": rng.random(256).tolist()},
    )


class TestC57(unittest.TestCase):
    def test_mask_parity_with_c56(self):
        plan = _synthetic_plan()
        c56_masks, c56_keys = c56_design.masks(plan, "q")
        c57_masks, c57_keys = d.masks(plan, "q")
        self.assertEqual(tuple(c57_masks), d.ARMS)

        mapping = {
            "full": "full",
            "stc": "stc",
            "query_single": "query_single",
            "tde65_single": "tde65_single",
            "fg_single": "fg_single",
            "fg_bg_assoc": "c56_bg_ours",
            "fg_excl_assoc": "c56_ours",
            "fg_anchor_assoc": "c56_matched",
        }
        for c57_arm, c56_arm in mapping.items():
            np.testing.assert_array_equal(c57_masks[c57_arm], c56_masks[c56_arm], err_msg=c57_arm)
            if c57_arm in c57_keys:
                self.assertEqual(c57_keys[c57_arm], c56_keys[c56_arm], c57_arm)
            self.assertTrue(np.all(np.diff(c57_masks[c57_arm]) > 0), c57_arm)
            if c57_arm != "full":
                self.assertEqual(len(c57_masks[c57_arm]), d.BUDGET, c57_arm)

        self.assertEqual(
            set(c57_keys["fg_single"]) - set(c57_keys["fg_excl_assoc"]),
            set(c57_keys["fg_single"]) - set(c57_keys["fg_anchor_assoc"]),
        )

    def test_unseen_reserve_excludes_c32_and_c55(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = c57.unseen_reserve_ids(Path(tmp))
            ids_again = c57.unseen_reserve_ids(Path(tmp))
        c32_ids = c55.c32_video_ids()
        c55_ids = set(c57.C55_TARGETS)
        self.assertEqual(len(c32_ids), 32)
        self.assertEqual(len(c55_ids), 32)
        self.assertEqual(set(ids).intersection(c32_ids), set())
        self.assertEqual(set(ids).intersection(c55_ids), set())
        self.assertGreaterEqual(len(ids), 135)
        self.assertEqual(ids, ids_again)

    def test_expected_grid_width_filters_narrow_aspect(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                ("w16x9.jpg", (280, 157), 60),
                ("h9x16.jpg", (157, 280), 60),
                ("w21x9.jpg", (280, 117), 40),
            ]
            for name, size, expected in cases:
                p = root / name
                Image.new("RGB", size).save(p, format="JPEG")
                self.assertEqual(c57._expected_grid_width(str(p)), expected, name)

    def test_summarize_holm_and_audit(self):
        cases = []
        for i in range(12):
            vid = f"v{i:02d}"
            rows = []
            k_replaced = {}
            for q in range(3):
                qid = f"{vid}_{q}"
                k_replaced[qid] = {"fg_bg_assoc": 2, "fg_excl_assoc": 3, "fg_anchor_assoc": 3}
                for s in range(4):
                    for arm in d.ARMS:
                        correct = 1 if arm in ("fg_anchor_assoc", "full") else 0
                        margin = 1.5 if correct else -1.5
                        rows.append(
                            dict(
                                video_id=vid,
                                question_id=qid,
                                shift=s,
                                arm=arm,
                                answer="A",
                                tokens=3500 if arm != "full" else 15360,
                                mask_hash="h",
                                logits=[1.0, 0.0, 0.0, 0.0],
                                margin=margin,
                                pred="A",
                                correct=correct,
                                strict_correct=correct,
                                lm_ms=10.0,
                                position_hash="p",
                            )
                        )
            cases.append(dict(video=vid, k_replaced=k_replaced, rows=rows))

        summary = c57.summarize(cases, seed=57)
        self.assertTrue(summary["external_pass"])
        self.assertEqual(summary["accuracy"]["fg_anchor_assoc"]["accuracy"], 1.0)
        self.assertEqual(summary["accuracy"]["fg_anchor_assoc"]["shift0_accuracy"], 1.0)
        self.assertEqual(summary["accuracy"]["fg_anchor_assoc"]["all4_accuracy"], 1.0)
        self.assertEqual(summary["accuracy"]["tde65_single"]["accuracy"], 0.0)
        self.assertEqual(summary["mean_k"], {"fg_bg_assoc": 2.0, "fg_excl_assoc": 3.0, "fg_anchor_assoc": 3.0})
        for ctrl in d.CONTROLS:
            self.assertIn("holm_p", summary["primary_vs"][ctrl])
            self.assertLess(summary["primary_vs"][ctrl]["holm_p"], 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "run.json").write_text(json.dumps({"targets": [c["video"] for c in cases]}), encoding="utf-8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf-8")
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            audited = c57.audit(out)
            self.assertEqual(audited, summary)


if __name__ == "__main__":
    unittest.main()
