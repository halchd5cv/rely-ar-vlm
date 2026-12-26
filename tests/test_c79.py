"""No network, paid compute or original videos required."""
import copy
import importlib.util
import unittest

import numpy as np

from research.visual_memory import c79, post78_evidence as ev


class TestC79(unittest.TestCase):
    def test_policy_and_exact_marginal_ablation(self):
        d = c79.qa_distributions()
        def marginal(p):
            return np.bincount(ev.I, p, minlength=60) + np.bincount(ev.J, p, minlength=60)
        np.testing.assert_allclose(marginal(d["pair"]), marginal(d["matched"]), atol=1e-11, rtol=0)
        self.assertFalse(np.allclose(d["pair"], d["matched"]))
        for base, spread in (("pair", "spread"), ("power_2.5", "power_spread")):
            np.testing.assert_allclose(marginal(d[base]), marginal(d[spread]), atol=1e-10, rtol=0)
            distance = np.hypot(ev.I % 10 - ev.J % 10, ev.I // 10 - ev.J // 10)
            self.assertGreater(distance @ d[spread], distance @ d[base])
        self.assertGreaterEqual(256 * marginal(d["guarded"]).min(), 1 - 1e-12)
        for p in d.values():
            self.assertAlmostEqual(p.sum(), 1)
            self.assertGreaterEqual(p.min(), 0)

    def test_exact_budget_and_unseen_question_independence(self):
        d = c79.qa_distributions()
        masks = c79.masks("video0", d)
        self.assertEqual(len(masks), 41)
        repeat = c79.masks("video0", d)
        for name, idx in masks.items():
            self.assertEqual(len(idx), 512)
            np.testing.assert_array_equal(np.bincount(idx // 60), np.full(256, 2))
            self.assertTrue(np.all(np.diff(idx) > 0))
            np.testing.assert_array_equal(idx, repeat[name])
        np.testing.assert_array_equal(masks["flat"], np.linspace(0, 15359, 512, dtype=np.int64))
        for seed in c79.SEEDS:
            self.assertCountEqual(map(tuple, masks["flat"].reshape(-1, 2) % 60),
                                  map(tuple, masks[f"shuffle.{seed}"].reshape(-1, 2) % 60))
        self.assertFalse(np.array_equal(masks["pair.79"], masks["pair.179"]))
        self.assertFalse(np.array_equal(masks["pair.79"], c79.masks("video1", d)["pair.79"]))

    def test_reference_and_tamper(self):
        refs, digests = c79.references()
        self.assertEqual((len(refs), len(digests)), (180, 180))
        self.assertEqual(sum(map(len, refs.values())), 2116)
        video = sorted(refs)[0]
        q = refs[video]
        masks = c79.masks(video, c79.qa_distributions())
        rows = [row["logits"] for row in q]
        case = dict(video=video, encode_s=3., arms={
            name: dict(mask=c79.mask_hash(idx), logits=rows, cost_ms=1.,
                       kv_bytes=28 * 2**20) for name, idx in masks.items()})
        report = c79.summarize([case], {video: q})
        self.assertFalse(report["supports_gain"])
        self.assertFalse(report["beats_distance_controls"])
        self.assertEqual(set(report["distance_controls"]), {"spread", "power_spread"})
        self.assertEqual(report["primary"]["flat"]["delta_pp"], 0.)
        for field, value in (("mask", "bad"), ("logits", rows[:-1]), ("kv_bytes", 1)):
            bad = copy.deepcopy(case)
            bad["arms"]["pair.79"][field] = value
            with self.assertRaises(ValueError):
                c79.summarize([bad], {video: q})
        bad = copy.deepcopy(case)
        bad["arms"]["flat"]["logits"][0] = [0.] * len(rows[0])
        with self.assertRaises(ValueError):
            c79.summarize([bad], {video: q})

    def test_average_rotations_then_questions_then_seeds(self):
        # One K=3 question fully correct, one K=5 question always tied.
        ref = [dict(question_id=str(k), shift=s, answer_idx=0, num_options=k)
               for k in (3, 5) for s in range(k)]
        x = np.eye(3).tolist() + [[.5] * 5] * 5
        np.testing.assert_allclose(c79.question_scores([x], ref), [1., .2])
        y = (1 - np.eye(3)).tolist() + np.eye(5).tolist()
        np.testing.assert_allclose(c79.question_scores([x, y], ref), [.5, .6])

    def test_full_flip_counts_and_credit_before_seed_average(self):
        # A single question: Full gets half credit. Two perfect seeds and
        # three misses must register both gains and losses.
        ref = [dict(question_id="q", shift=i, answer_idx=0, num_options=2,
                    logits=[1., 1.], full_score=.5) for i in range(2)]
        masks = c79.masks("v", c79.qa_distributions())
        case = dict(video="v", encode_s=1., arms={
            k: dict(mask=c79.mask_hash(idx), kv_bytes=28*2**20,
                    logits=[[1., 1.]]*2, cost_ms=1.) for k, idx in masks.items()})
        for i, seed in enumerate(c79.SEEDS):
            case["arms"][f"pair.{seed}"]["logits"] = np.eye(2)[::1 if i < 2 else -1].tolist()
        report = c79.summarize([case], {"v": ref})["arms"]["pair"]
        self.assertAlmostEqual(report["lost_pp"], 30.)
        self.assertAlmostEqual(report["gained_pp"], 20.)
        self.assertEqual(report["full_one_to_zero_by_seed"], [0]*5)
        for row in ref:
            row["full_score"] = 1.
        report = c79.summarize([case], {"v": ref})["arms"]["pair"]
        self.assertEqual(report["full_one_to_zero_by_seed"], [0, 0, 1, 1, 1])

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Needs torch and transformers, no checkpoint or network")
    def test_tiny_qwen_cached_vs_single_pass(self):
        import torch
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VLTextConfig, Qwen2_5_VLTextModel,
        )

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(79)
            cfg = Qwen2_5_VLTextConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, max_window_layers=2,
                rope_parameters={"rope_type": "default", "rope_theta": 10000., "mrope_section": [2, 3, 3]},
                attn_implementation="sdpa", bos_token_id=1, eos_token_id=2,
            )
            lm = Qwen2_5_VLTextModel(cfg).eval()
            head = torch.nn.Linear(32, 5, bias=False)
            runtime = (None, None, {"language_model": lm, "lm_head": head}, dict(zip("ABCDE", range(5))))
            x = torch.randn(1, 15364, 32)
            pos = torch.arange(15364).view(1, 1, -1).repeat(3, 1, 1)
            axes = torch.meshgrid(torch.arange(256), torch.arange(6), torch.arange(10), indexing="ij")
            pos[:, 0, 3:-1] = 3 + torch.stack(axes).flatten(1)
            for idx in c79.masks("v", c79.qa_distributions()).values():
                kv, *_ = c79.c77._write_l0_prefix_kv_timed(runtime, x, pos, 3, 15363, idx)
                keep = torch.tensor([0, 1, 2, *(idx + 3), 15363])
                for k in (3, 5):
                    suffix = torch.randn(1, k, 32)
                    sp = pos[:, :, -k:] + k
                    logits, _ = c79.c76._read_suffix_from_kv_bank_k(runtime, kv, suffix, sp, "ABCDE"[:k])
                    direct = lm(inputs_embeds=torch.cat((x[:, keep], suffix), dim=1),
                                position_ids=torch.cat((pos[:, :, keep], sp), dim=2), use_cache=False)
                    expected = head(direct.last_hidden_state[0, -1])[:k]
                    torch.testing.assert_close(torch.tensor(logits), expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
