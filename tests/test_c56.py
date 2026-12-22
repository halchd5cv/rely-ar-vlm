import unittest

import numpy as np

from research.visual_memory import c45_design, c56, c56_design as d


def _synthetic_features(seed: int = 56, width: int = 60, dim: int = 16):
    rng = np.random.default_rng(seed)
    # Shared static background vector across all 256 grids + sparse foreground bursts.
    bg = rng.normal(size=(1, 1, dim))
    bg /= np.linalg.norm(bg)
    x = bg + 0.05 * rng.normal(size=(256, width, dim))
    # Inject a distinct foreground entity into grids 10 and 50 (only 4 patches each).
    fg = rng.normal(size=(1, dim))
    fg -= (fg @ bg.reshape(dim, 1)) * bg.reshape(1, dim)
    fg /= np.linalg.norm(fg)
    x[10, :4] = bg.reshape(dim) * 0.2 + fg * 1.0
    x[50, :4] = bg.reshape(dim) * 0.2 + fg * 1.0
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    return x


class TestC56Design(unittest.TestCase):
    def test_foreground_plan_suppresses_static_background(self):
        feats = _synthetic_features()
        fg_priority, fg_sim = d.foreground_plan(feats)
        prio = np.asarray(fg_priority).reshape(256, 60)
        sim = np.asarray(fg_sim)
        self.assertEqual(sim.shape, (256, 256))
        np.testing.assert_allclose(np.diag(sim), 1.0, atol=1e-6)
        # Foreground patches (0..3) in grid 10 must rank strictly above static background patches (4..59).
        self.assertGreater(prio[10, :4].min(), prio[10, 4:].max())
        # Frames 10 and 50 share the same foreground entity -> much higher similarity than 10 vs 20.
        self.assertGreater(sim[10, 50], sim[10, 20] + 0.4)

    def test_bilateral_gate_protection_and_mask_invariants(self):
        feats = _synthetic_features(seed=77)
        fg_priority, fg_sim = d.foreground_plan(feats)
        mean = feats.mean(axis=1)
        mean /= np.linalg.norm(mean, axis=1, keepdims=True)
        rng = np.random.default_rng(78)
        plan = dict(
            sim=(mean @ mean.T).tolist(),
            priority=(feats * mean[:, None, :]).sum(axis=-1).ravel().tolist(),
            core=np.arange(0, 13320, 6).tolist(),
            stc=np.arange(3500).tolist(),
            salience={"blind": rng.random(256).tolist(), "q": rng.random(256).tolist()},
            fg_priority=fg_priority,
            fg_sim=fg_sim,
        )
        old_masks, old_keys = c45_design.masks(plan, "q")
        masks, keys = d.masks(plan, "q")
        self.assertEqual(tuple(masks), d.ARMS)
        for arm in d.BASE:
            np.testing.assert_array_equal(masks[arm], old_masks[arm], err_msg=arm)
        # fg_single must share the exact 32 keyframes with tde65_single, differing only in intra-grid packing.
        self.assertEqual(keys["fg_single"], old_keys["tde65_single"])
        for arm, idx in masks.items():
            self.assertTrue(np.all(np.diff(idx) > 0), arm)
            self.assertEqual(len(idx), 256 * 60 if arm == "full" else 3500, arm)
        # Exact deletion match between c56_ours and c56_matched.
        self.assertEqual(
            set(keys["fg_single"]) - set(keys["c56_ours"]),
            set(keys["fg_single"]) - set(keys["c56_matched"]),
        )

    def test_step3_flips_and_step5_prescreen(self):
        rows = []
        for i in range(4):
            vid = f"v{i}"
            correct = dict.fromkeys(d.ARMS, 0)
            correct["full"] = 1 if i < 2 else 0
            correct["c56_ours"] = 1 if i in (0, 2, 3) else 0
            keys = {k: [0, 12] for k in d.ARMS if k not in ("full", "stc")}
            rows.append(
                dict(
                    id=f"q{i}",
                    video=vid,
                    split="other",
                    correct=correct,
                    review_ids={k: f"r_{i}_{k}" for k in d.ARMS},
                    evidence=c56._evidence(keys, [[0, 0], [12, 12]], [0, 12]),
                    prescreen=dict(bg_medoids_64=(i < 2), fg_medoids_64=(i < 3)),
                )
            )
        summary = c56.summarize(rows, manual=True)
        self.assertEqual(summary["step5_prescreen"], dict(total=4, bg_medoids_64=2, fg_medoids_64=3))
        flips = summary["step3_flip_matrices"]["c56_ours"]
        self.assertEqual(flips["1->1"], 1)
        self.assertEqual(flips["1->0"], 1)
        self.assertEqual(flips["0->1"], 2)
        self.assertEqual(flips["0->0"], 0)
        self.assertEqual(flips["loss_evidence"], dict(both_true=1, both_false=0))
        self.assertIn("fg_single_comparisons", summary)


if __name__ == "__main__":
    unittest.main()
