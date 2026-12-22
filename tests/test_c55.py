import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c45_design, c55, c55_design


def _synthetic_plan(seed: int = 0, width: int = 60):
    rng = np.random.default_rng(seed)
    n_tokens = 256 * width
    x = rng.normal(size=(256, 16))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sim = (x @ x.T).astype(float)
    priority = rng.normal(size=n_tokens)
    core = np.sort(rng.choice(n_tokens, size=2220, replace=False))
    stc = np.sort(rng.choice(n_tokens, size=3500, replace=False))
    salience = {
        "blind": rng.normal(size=256),
        "q1": rng.normal(size=256),
    }
    return dict(sim=sim, priority=priority, core=core, stc=stc, salience=salience)


class TestC55(unittest.TestCase):
    def test_mask_parity_with_c45(self):
        plan = _synthetic_plan(seed=7, width=60)
        c45_masks, _ = c45_design.masks(plan, "q1")
        c55_masks, c55_keys = c55_design.masks(plan, "q1")
        self.assertEqual(tuple(c55_masks), c55_design.ARMS)
        for arm in ("full", "stc", "query_single", "tde50_single", "tde65_single"):
            np.testing.assert_array_equal(c55_masks[arm], c45_masks[arm], err_msg=arm)
        for arm, idx in c55_masks.items():
            self.assertTrue(np.all(np.diff(idx) > 0), arm)
            self.assertGreaterEqual(int(idx[0]), 0)
            self.assertLess(int(idx[-1]), 256 * 60)
            if arm != "full":
                self.assertEqual(len(idx), c55_design.BUDGET, arm)
        for arm, klist in c55_keys.items():
            self.assertEqual(len(set(klist)), c55_design.KEYFRAMES, arm)

    def test_unseen_reserve_excludes_c32(self):
        with tempfile.TemporaryDirectory() as tmp:
            ids = c55.unseen_reserve_ids(Path(tmp))
        c32_ids = c55.c32_video_ids()
        self.assertEqual(len(c32_ids), 32)
        self.assertEqual(set(ids).intersection(c32_ids), set())
        self.assertGreaterEqual(len(ids), 170)
        self.assertEqual(ids, c55.unseen_reserve_ids(Path(tmp)))

    def test_paired_statistics_and_external_pass(self):
        cases = []
        for i in range(12):
            vid = f"v{i:02d}"
            rows = []
            for q in range(3):
                for s in range(4):
                    for arm in c55_design.ARMS:
                        correct = 1 if arm in ("tde65_single", "full") else 0
                        rows.append(
                            dict(
                                video_id=vid,
                                question_id=f"{vid}_{q}",
                                shift=s,
                                arm=arm,
                                answer="A",
                                tokens=3500 if arm != "full" else 15360,
                                mask_hash="h",
                                logits=[1.0, 0.0, 0.0, 0.0],
                                margin=1.0,
                                pred="A",
                                correct=correct,
                                strict_correct=correct,
                                lm_ms=1.0,
                                position_hash="p",
                            )
                        )
            cases.append(dict(video=vid, rows=rows))

        summary = c55.summarize(cases, seed=55)
        self.assertTrue(summary["external_pass"])
        self.assertEqual(summary["accuracy"]["tde65_single"]["accuracy"], 1.0)
        self.assertEqual(summary["accuracy"]["query_single"]["accuracy"], 0.0)
        self.assertEqual(summary["primary_vs"]["query_single"]["delta"], 1.0)
        self.assertEqual(summary["primary_vs"]["stc"]["ci95"], [1.0, 1.0])
        self.assertLess(summary["primary_vs"]["query_single"]["p_sign_flip"], 0.01)

    def test_sequential_extract_deletes_c55_mp4_and_skips_redownload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "c55_sources"
            cache.mkdir()
            other = root / "other_sources"
            other.mkdir()

            def write_frames(_video_path, folder):
                out = folder / "f512_s280"
                out.mkdir(parents=True, exist_ok=True)
                for i in range(512):
                    (out / f"frame_{i:03d}.jpg").write_bytes(b"jpg")

            # Case 1: video inside c55_sources is deleted right after extraction, and resume skips re-download.
            mp4_1 = cache / "v01.mp4"
            mp4_1.write_bytes(b"video")
            part_1 = cache / "v01.mp4.part"
            part_1.write_bytes(b"partial")
            calls = []

            def recover_1(vid):
                calls.append(vid)
                return mp4_1

            frames_1 = c55._ensure_frames_and_purge_mp4("v01", root / "c55_frames" / "v01", cache, recover_1, write_frames)
            self.assertEqual(calls, ["v01"])
            self.assertEqual(len(frames_1), 512)
            self.assertTrue(all(Path(p).is_file() for p in frames_1))
            self.assertFalse(mp4_1.exists())
            self.assertFalse(part_1.exists())

            # Second call (resume): must NOT call recover again.
            frames_1_again = c55._ensure_frames_and_purge_mp4("v01", root / "c55_frames" / "v01", cache, recover_1, write_frames)
            self.assertEqual(calls, ["v01"])
            self.assertEqual(frames_1_again, frames_1)

            # Case 2: external video outside c55_sources is never deleted.
            mp4_2 = other / "v02.mp4"
            mp4_2.write_bytes(b"external")
            c55._ensure_frames_and_purge_mp4("v02", root / "c55_frames" / "v02", cache, lambda _vid: mp4_2, write_frames)
            self.assertTrue(mp4_2.exists())


if __name__ == "__main__":
    unittest.main()
