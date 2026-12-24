import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import (
    c56_design,
    c66_design,
    c67,
    c67_design as d,
    eval_videomemcomp as vmc,
)


def _synthetic_plan(seed: int = 67, width: int = 60, dim: int = 16):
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

    raw_p256_b = rng.uniform(1e-5, 1e-2, size=256)
    raw_p256_q = rng.uniform(1e-5, 1e-2, size=256)
    raw_full_b = rng.uniform(1e-5, 1e-2, size=256)
    raw_full_q = rng.uniform(1e-5, 1e-2, size=256)
    salience = {
        "pooled256_cos": {
            "blind": rng.normal(size=256).tolist(),
            "q1": rng.normal(size=256).tolist(),
        },
        "pooled256_attn": {
            "blind": (raw_p256_b / raw_p256_b.sum()).tolist(),
            "q1": (raw_p256_q / raw_p256_q.sum()).tolist(),
        },
        "full_attn": {
            "blind": (raw_full_b / raw_full_b.sum()).tolist(),
            "q1": (raw_full_q / raw_full_q.sum()).tolist(),
        },
    }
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


class TestC67(unittest.TestCase):
    def test_log_grid_attention_sink_cancellation(self):
        # Grid 0 is a 10x attention sink (no relative lift); grid 10 has a 5x query surge.
        blind = np.full(256, 1e-3, dtype=np.float64)
        query = np.full(256, 1e-3, dtype=np.float64)
        blind[0] = 0.10
        query[0] = 0.10
        blind[10] = 1e-3
        query[10] = 5e-3

        delta = d.log_grid_attention(query) - d.log_grid_attention(blind)
        self.assertAlmostEqual(delta[0], 0.0, places=6)
        self.assertGreater(delta[10], 1.5)
        self.assertEqual(int(np.argmax(delta)), 10)

        with self.assertRaises(ValueError):
            d.log_grid_attention(np.zeros(128))
        with self.assertRaises(ValueError):
            d.log_grid_attention(np.array([-0.1] + [0.0] * 255))

    def test_masks_and_c66_parity(self):
        plan = _synthetic_plan()
        n_tokens = 256 * 60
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

        # Controlled 1-factor ablation: same keyframes, different intra-frame priority
        self.assertEqual(keys["attn_p256_tde_512"], keys["attn_p256_tde_fg_512"])
        self.assertFalse(np.array_equal(masks["attn_p256_tde_512"], masks["attn_p256_tde_fg_512"]))

        # Exact parity with C66 pooled256_512
        plan_66 = dict(
            sim=plan["sim"],
            priority=plan["priority"],
            core_256=plan["core_256"],
            uniform_512=plan["uniform_512"],
            stc_512=plan["stc_512"],
            salience={
                "stc_probe": plan["salience"]["pooled256_cos"],
                "pooled256": plan["salience"]["pooled256_cos"],
                "pooled512_fg": plan["salience"]["pooled256_cos"],
                "full_probe": plan["salience"]["pooled256_cos"],
            },
        )
        m66, k66 = c66_design.masks_from_salience(plan_66, "q1", list(range(0, 64, 8)))
        np.testing.assert_array_equal(masks["pooled256_cos_512"], m66["pooled256_512"])
        self.assertEqual(keys["pooled256_cos_512"], k66["pooled256_512"])

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed locally")
    def test_extract_last_token_vis_attn_gqa_and_mrope_formats(self):
        import torch

        torch.manual_seed(0)
        seq_len, d_model, num_heads, num_kv_heads, head_dim = 10, 32, 4, 2, 8
        mrope_section = [1, 1, 2]  # sum = 4 = head_dim // 2

        class MockAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads = num_heads
                self.num_key_value_heads = num_kv_heads
                self.head_dim = head_dim
                self.q_proj = torch.nn.Linear(d_model, num_heads * head_dim, bias=False)
                self.k_proj = torch.nn.Linear(d_model, num_kv_heads * head_dim, bias=False)

        attn = MockAttn().eval()
        hs = torch.randn(1, seq_len, d_model)
        vis_mask = torch.tensor([False, True, True, True, True, False, False, False, False, False])

        for label, cos, sin in (
            ("tf5_3d", torch.randn(1, seq_len, head_dim), torch.randn(1, seq_len, head_dim)),
            ("tf4_4d", torch.randn(3, 1, seq_len, head_dim), torch.randn(3, 1, seq_len, head_dim)),
        ):
            out = c67.extract_last_token_vis_attn(attn, hs, (cos, sin), vis_mask, mrope_section)
            self.assertEqual(out.shape, (4,), label)
            self.assertTrue(np.isfinite(out).all(), label)
            self.assertGreaterEqual(float(out.min()), 0.0, label)
            self.assertLessEqual(float(out.sum()), 1.0 + 1e-6, label)

            # Brute-force reference over all seq_len keys
            q_full = attn.q_proj(hs).view(1, seq_len, num_heads, head_dim).transpose(1, 2)
            k_full = attn.k_proj(hs).view(1, seq_len, num_kv_heads, head_dim).transpose(1, 2)
            q_rot = vmc._apply_mrope_q(q_full, cos, sin, mrope_section)[:, :, -1:, :]
            k_rot = vmc._repeat_kv(vmc._apply_mrope_q(k_full, cos, sin, mrope_section), 2)
            ref = torch.softmax(
                (q_rot @ k_rot.transpose(-1, -2)) / math.sqrt(head_dim), dim=-1
            )[0, :, 0, vis_mask].mean(dim=0).detach().numpy()
            np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-6)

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
                        if arm in ("full", "attn_full_tde_512", *d.PRACTICAL_ARMS):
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
            summary = c67.summarize(cases)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            verified = c67.audit(out)
            self.assertEqual(verified, summary)
            for arm in d.PRACTICAL_ARMS:
                self.assertIn("holm_p", summary["comparisons"][f"{arm}-stc_512"])
            self.assertIn("attn_p256_tde_fg_512-attn_p256_tde_512", summary["comparisons"])
            self.assertEqual(summary["accuracy"]["attn_p256_tde_512"]["tie_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
