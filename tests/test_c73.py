import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c73, c73_design as d

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestC73Design(unittest.TestCase):
    def test_arms_and_constants(self):
        self.assertEqual(len(d.ARMS), 14)
        self.assertEqual(len(d.BOUNDED_KV_ARMS), 10)
        self.assertEqual(len(d.HOLM_VS_STC_KV_ARMS), 9)
        self.assertEqual(len(d.HOLM_VS_UNI_GRID_ARMS), 4)
        self.assertEqual(d.TOTAL_LAYER_BUDGET, 14336)
        self.assertEqual(d.ARMS[0], "full")
        self.assertEqual(d.ARMS[-1], "kv_band_grid_512")

    def test_layer_budgets_exact_sums(self):
        b0 = d.layer_budgets("blind_B0")
        self.assertEqual(len(b0), 28)
        self.assertEqual(sum(b0), 0)

        for sched in ("uniform", "pyramid", "trunc16", "inflight16", "band"):
            bs = d.layer_budgets(sched, num_layers=28, base_budget=512, n_vis=15200)
            self.assertEqual(len(bs), 28, msg=sched)
            self.assertEqual(sum(bs), 14336, msg=sched)
            self.assertTrue(all(0 <= x <= 15200 for x in bs), msg=sched)

        t16 = d.layer_budgets("trunc16")
        i16 = d.layer_budgets("inflight16")
        self.assertEqual(t16, i16)
        self.assertEqual(t16[:17], [843] * 12 + [844] * 5)
        self.assertEqual(t16[17:], [0] * 11)

        band = d.layer_budgets("band")
        self.assertEqual(band[:10], [256] * 10)
        self.assertEqual(band[10:18], [1472] * 8)
        self.assertEqual(band[18:], [0] * 10)

        pyr = d.layer_budgets("pyramid")
        self.assertGreater(pyr[0], pyr[-1])

    def test_select_grid_balanced(self):
        num_grids = 256
        width = 60
        n_vis = num_grids * width
        rng = np.random.default_rng(73)
        scores = rng.random(n_vis)

        for budget in (0, 56, 256, 512, 843, 1472, n_vis):
            idx1 = d.select_grid_balanced(scores, budget, num_grids=num_grids)
            idx2 = d.select_grid_balanced(scores, budget, num_grids=num_grids)
            self.assertTrue(np.array_equal(idx1, idx2))
            self.assertEqual(len(idx1), budget)
            if budget > 0:
                self.assertEqual(idx1.dtype, np.int64)
                self.assertTrue(np.all(np.diff(idx1) > 0))
                self.assertGreaterEqual(int(idx1[0]), 0)
                self.assertLess(int(idx1[-1]), n_vis)
            if budget >= num_grids:
                grids_hit = np.unique(idx1 // width)
                self.assertEqual(len(grids_hit), num_grids)

    def test_select_random_and_global_topk(self):
        scores = np.array([0.1, 0.9, 0.5, 0.9, 0.2], dtype=np.float64)
        self.assertEqual(len(d.select_global_topk(scores, 0)), 0)
        top2 = d.select_global_topk(scores, 2)
        self.assertTrue(np.array_equal(top2, np.array([1, 3], dtype=np.int64)))
        self.assertEqual(len(d.select_random_indices(5, 0, key="k")), 0)
        r3_a = d.select_random_indices(100, 10, key="v:L0")
        r3_b = d.select_random_indices(100, 10, key="v:L0")
        self.assertTrue(np.array_equal(r3_a, r3_b))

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
                        if arm in ("full", "full_kv", "kv_band_grid_512"):
                            logits[gt] = 2.0
                        elif arm in ("kv_uni_grid_512", "kv_pyramid_grid_512"):
                            logits[gt] = 2.0
                            logits[(gt + 1) % 4] = 2.0
                        else:
                            logits[(gt + 1) % 4] = 2.0
                        if arm in ("full", "full_kv"):
                            vtok = 15360 * 28
                        elif arm == "kv_blind_B0":
                            vtok = 0
                        else:
                            vtok = d.TOTAL_LAYER_BUDGET
                        tf, sc, ac = d.credit(logits, gt)
                        rows.append(
                            dict(
                                video_id=vid,
                                question_id=qid,
                                shift=s,
                                arm=arm,
                                answer="A",
                                visual_layer_tokens=vtok,
                                visual_kv_bytes=vtok * 1024,
                                total_kv_bytes=(vtok + 28 * 16) * 1024,
                                mask_hash="h",
                                logits=logits,
                                margin=float(logits[gt] - max(v for idx, v in enumerate(logits) if idx != gt)),
                                pred="A",
                                tie_fraction=tf,
                                strict_correct=sc,
                                argmax_correct=ac,
                                write_ms=100.0,
                                score_ms=10.0,
                                read_ms=20.0,
                                lm_1q_ms=130.0,
                                lm_3q_ms=100.0 / 3.0 + 10.0 / 3.0 + 20.0,
                                position_hash="p",
                            )
                        )
            cases.append(dict(video=vid, encode_s=2.5, plan_s=0.5, rows=rows))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(targets=[c["video"] for c in cases])
            (out / "run.json").write_text(json.dumps(meta), encoding="utf8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            summary = c73.summarize(cases)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            verified = c73.audit(out)
            self.assertEqual(verified, summary)

            for arm in d.HOLM_VS_STC_KV_ARMS:
                self.assertIn("holm_p_vs_stc_kv", summary["comparisons"][f"{arm}-stc_512_kv"])
            for arm in d.HOLM_VS_UNI_GRID_ARMS:
                self.assertIn("holm_p_vs_uni_grid", summary["comparisons"][f"{arm}-kv_uni_grid_512"])
            self.assertEqual(summary["accuracy"]["kv_blind_B0"]["mean_visual_layer_tokens"], 0.0)
            self.assertEqual(summary["accuracy"]["kv_band_grid_512"]["tie_fraction"], 1.0)

            # Mutate a bounded arm's visual_layer_tokens and confirm audit rejects it.
            bad_case = json.loads((out / "case_v00.json").read_bytes())
            for r in bad_case["rows"]:
                if r["arm"] == "kv_band_grid_512":
                    r["visual_layer_tokens"] = 14335
                    break
            (out / "case_v00.json").write_text(json.dumps(bad_case), encoding="utf8")
            with self.assertRaises(ValueError):
                c73.audit(out)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestC73Torch(unittest.TestCase):
    def test_slice_layer_kv_and_stats(self):
        import torch

        v_start, v_end, n_vis = 3, 13, 10
        seq_len = v_end + 1  # 14 (4 wrapper + 10 visual)
        k = torch.arange(1 * 2 * seq_len * 4, dtype=torch.bfloat16).reshape(1, 2, seq_len, 4)
        v = k.clone() + 1

        k0, v0 = c73._slice_layer_kv(k, v, v_start, v_end, np.empty(0, dtype=np.int64))
        self.assertEqual(tuple(k0.shape), (1, 2, 4, 4))
        self.assertEqual(tuple(v0.shape), (1, 2, 4, 4))
        vt0, vb0, tb0 = c73._kv_stats([(k0, v0)], v_start)
        self.assertEqual(vt0, 0)
        self.assertEqual(vb0, 0)
        self.assertEqual(tb0, 4 * 2 * 4 * 2 * 2)  # seq * H_kv * D * elem_size * (K+V)

        vis_idx = np.array([1, 4, 9], dtype=np.int64)
        k1, v1 = c73._slice_layer_kv(k, v, v_start, v_end, vis_idx)
        self.assertEqual(tuple(k1.shape), (1, 2, 7, 4))
        expected_pos = torch.tensor([0, 1, 2, 4, 7, 12, 13], dtype=torch.long)
        self.assertTrue(torch.equal(k1, k.index_select(2, expected_pos)))
        self.assertTrue(torch.equal(v1, v.index_select(2, expected_pos)))
        vt1, vb1, tb1 = c73._kv_stats([(k1, v1)], v_start)
        self.assertEqual(vt1, 3)
        self.assertEqual(vb1, 3 * 2 * 4 * 2 * 2)
        self.assertEqual(tb1, 7 * 2 * 4 * 2 * 2)

    def test_read_suffix_from_kv_bank_heterogeneous_non_mutating(self):
        import torch

        class _MockLayer:
            def __init__(self, idx):
                self.idx = idx

            def forward(self, hidden_states, attention_mask=None, past_key_values=None,
                        position_embeddings=None, cache_position=None, use_cache=True):
                k_new = torch.ones((1, 2, hidden_states.shape[1], 4), dtype=hidden_states.dtype) * (self.idx + 1)
                v_new = k_new * 2
                k_all, v_all = past_key_values.update(k_new, v_new, layer_idx=self.idx)
                return hidden_states + float(k_all.shape[2]) * 0.01

            def __call__(self, hidden_states, **kwargs):
                return self.forward(hidden_states, **kwargs)

        class _MockLM:
            def __init__(self):
                self.config = None
                self.rotary_emb = None
                self.norm = None
                self.layers = [_MockLayer(0), _MockLayer(1)]

        lm = _MockLM()
        sub = {"language_model": lm, "lm_head": lambda x: x[..., :4]}
        option_ids = {"A": 0, "B": 1, "C": 2, "D": 3}
        runtime = (None, None, sub, option_ids)

        # Heterogeneous past lengths: L0 has 16+8=24, L1 has 16+0=16.
        k0 = torch.randn((1, 2, 24, 4), dtype=torch.float32)
        v0 = torch.randn((1, 2, 24, 4), dtype=torch.float32)
        k1 = torch.randn((1, 2, 16, 4), dtype=torch.float32)
        v1 = torch.randn((1, 2, 16, 4), dtype=torch.float32)
        kv_list = [(k0, v0), (k1, v1)]
        snap = [(k0.clone(), v0.clone()), (k1.clone(), v1.clone())]

        suf_embeds = torch.zeros((1, 5, 4), dtype=torch.float32)
        suf_pos = torch.arange(5, dtype=torch.long).view(1, 1, 5).expand(3, 1, 5)
        out1, _ = c73._read_suffix_from_kv_bank(runtime, kv_list, suf_embeds, suf_pos)
        out2, _ = c73._read_suffix_from_kv_bank(runtime, kv_list, suf_embeds, suf_pos)
        self.assertEqual(out1, out2)
        for (k_cur, v_cur), (k_ref, v_ref) in zip(kv_list, snap):
            self.assertTrue(torch.equal(k_cur, k_ref))
            self.assertTrue(torch.equal(v_cur, v_ref))


if __name__ == "__main__":
    unittest.main()
