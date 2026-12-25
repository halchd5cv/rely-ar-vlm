import importlib.util
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c74_design, c75, c75_design as d

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_synthetic_case(vid: str, n_vis: int = 15360, v_start: int = 15, score_fn=None):
    rows = []
    banks = {}
    for arm in d.ARMS:
        budgets = d.layer_budgets(arm, num_layers=28, base_budget=512, n_vis=n_vis)
        vtok = sum(budgets)
        vbytes = vtok * 1024
        tbytes = (vtok + 28 * (v_start + 1)) * 1024
        banks[arm] = dict(
            mask_hash=f"mh_{arm}",
            per_layer_visual_tokens=budgets,
            visual_layer_tokens=vtok,
            visual_kv_bytes=vbytes,
            total_kv_bytes=tbytes,
            select_ms=10.0 if arm != "full_kv" else 0.0,
            slice_ms=1.5 if arm != "full_kv" else 0.0,
            evict_ms=11.5 if arm != "full_kv" else 0.0,
            peak_gpu_slice_alloc_mib=500.0 if arm != "full_kv" else 0.0,
            peak_gpu_slice_reserved_mib=600.0 if arm != "full_kv" else 0.0,
        )

    for q in range(3):
        qid = f"{vid}_{q}"
        for s in range(4):
            gt = s
            for arm in d.ARMS:
                logits = [0.0, 0.0, 0.0, 0.0]
                if score_fn is not None:
                    correct, margin_val = score_fn(vid, q, s, arm)
                else:
                    correct, margin_val = (arm in ("full_kv", "kv_uni28_grid_512"), 2.0)
                if correct:
                    logits[gt] = margin_val
                else:
                    logits[(gt + 1) % 4] = margin_val
                tf, sc, ac = d.credit(logits, gt)
                arr = np.asarray(logits, dtype=float)
                margin = float(arr[gt] - np.delete(arr, gt).max())
                b = banks[arm]
                rows.append(
                    dict(
                        video_id=vid,
                        question_id=qid,
                        shift=s,
                        arm=arm,
                        answer="A",
                        visual_layer_tokens=b["visual_layer_tokens"],
                        visual_kv_bytes=b["visual_kv_bytes"],
                        total_kv_bytes=b["total_kv_bytes"],
                        mask_hash=b["mask_hash"],
                        logits=logits,
                        margin=margin,
                        pred="A",
                        tie_fraction=tf,
                        strict_correct=sc,
                        argmax_correct=ac,
                        read_ms=26.0,
                        peak_gpu_read_alloc_mib=700.0,
                        peak_gpu_read_reserved_mib=800.0,
                        position_hash=f"ph_{qid}_{s}",
                    )
                )
    return dict(
        video=vid,
        grid=[[256, 1, 60]],
        n=n_vis,
        v_start=v_start,
        v_end=v_start + n_vis,
        measured_shared=dict(
            encode_s=2.8,
            shared_full_write_ms=1810.0,
            shared_score_ms=33.0,
            layer_write_ms=[1810.0 / 28.0] * 28,
            layer_score_ms=[33.0 / 28.0] * 28,
            peak_gpu_encode_alloc_mib=18000.0,
            peak_gpu_encode_reserved_mib=21000.0,
            peak_gpu_write_score_alloc_mib=18500.0,
            peak_gpu_write_score_reserved_mib=21500.0,
        ),
        banks=banks,
        rows=rows,
    )


class TestC75Design(unittest.TestCase):
    def test_arms_and_budget_invariants(self):
        self.assertEqual(len(d.ARMS), 16)
        self.assertEqual(len(d.BOUNDED_KV_ARMS), 15)
        self.assertEqual(len(d.LAYER_GROUPS), 7)
        self.assertEqual(len(d.ATT128_ARMS), 7)
        self.assertEqual(len(d.DROP0_ARMS), 7)
        self.assertEqual(d.layer_budgets("kv_uni28_grid_512"), c74_design.layer_budgets("uni28"))

        expected_att_ms = sorted([128] * 4 + [576] * 24)
        expected_drp_ms = sorted([0] * 4 + [597] * 16 + [598] * 8)

        for g, grp in enumerate(d.LAYER_GROUPS):
            b_att = d.layer_budgets(f"kv_att128_g{g}_512")
            self.assertEqual(len(b_att), 28)
            self.assertEqual(sum(b_att), 14336)
            self.assertEqual(sorted(b_att), expected_att_ms)
            self.assertTrue(all(x > 0 for x in b_att))
            self.assertTrue(all(b_att[i] == 128 for i in grp))

            b_drp = d.layer_budgets(f"kv_drop0_g{g}_512")
            self.assertEqual(len(b_drp), 28)
            self.assertEqual(sum(b_drp), 14336)
            self.assertEqual(sorted(b_drp), expected_drp_ms)
            self.assertTrue(all(b_drp[i] == 0 for i in grp))

    def test_grid_balanced_supports_128_and_576(self):
        n_vis = 256 * 60
        scores = np.random.default_rng(75).random(n_vis)
        for b in (0, 128, 512, 576, 597, 598):
            idx = d.select_grid_balanced(scores, b, num_grids=256)
            self.assertEqual(len(idx), b)
            if b > 0:
                self.assertTrue(np.all(np.diff(idx) > 0))
                self.assertGreaterEqual(int(idx[0]), 0)
                self.assertLess(int(idx[-1]), n_vis)

    def test_spearman_rank_corr(self):
        self.assertAlmostEqual(d.spearman_rank_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(d.spearman_rank_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        self.assertIsNone(d.spearman_rank_corr([1, 1, 1], [1, 2, 3]))
        rho_ties = d.spearman_rank_corr([1, 2, 2, 3], [1, 2, 2, 3])
        self.assertAlmostEqual(rho_ties, 1.0)

    def test_summarize_audit_roundtrip_and_tamper_rejection(self):
        # Simulated mid-layer trough at G2/G3 (L8-15) across both tracks.
        def score_fn(vid, q, s, arm):
            trough_map = {
                "full_kv": (True, 2.0),
                "kv_uni28_grid_512": (True, 2.0),
                "kv_att128_g0_512": (True, 1.8),
                "kv_att128_g1_512": (True, 1.6),
                "kv_att128_g2_512": (False, 1.8),
                "kv_att128_g3_512": (False, 2.0),
                "kv_att128_g4_512": (True, 1.4),
                "kv_att128_g5_512": (True, 1.7),
                "kv_att128_g6_512": (True, 1.9),
                "kv_drop0_g0_512": (True, 1.7),
                "kv_drop0_g1_512": (True, 1.5),
                "kv_drop0_g2_512": (False, 2.0),
                "kv_drop0_g3_512": (False, 2.2),
                "kv_drop0_g4_512": (True, 1.3),
                "kv_drop0_g5_512": (True, 1.6),
                "kv_drop0_g6_512": (True, 1.8),
            }
            return trough_map[arm]

        cases = [_make_synthetic_case(f"v{i:02d}", score_fn=score_fn) for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(targets=[c["video"] for c in cases], arms=list(d.ARMS), gpu="mock", commit="abc")
            (out / "run.json").write_text(json.dumps(meta), encoding="utf8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            summary = c75.summarize(cases)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            verified = c75.audit(out)
            self.assertEqual(verified, summary)

            # Verify mid-layer zone contrasts & cross-track consistency
            cc = summary["cross_track_consistency"]
            self.assertAlmostEqual(cc["spearman_tie"], 1.0)
            self.assertAlmostEqual(cc["spearman_margin"], 1.0)
            self.assertTrue(summary["decision_diagnostics"]["tracks_consistent"])
            self.assertTrue(summary["decision_diagnostics"]["att128_has_contiguous_loo_neg_pair"])
            self.assertTrue(summary["decision_diagnostics"]["drop0_has_contiguous_loo_neg_pair"])
            for label in ("Z1_att128_L8_15_vs_L0_7", "Z2_att128_L8_15_vs_L20_27",
                          "Z3_drop0_L8_15_vs_L0_7", "Z4_drop0_L8_15_vs_L20_27"):
                self.assertLess(summary["primary_zone_contrasts"][label]["delta"], 0.0)
            self.assertTrue(summary["decision_diagnostics"]["ready_for_cross_model_c76"])

            # Tamper 1: wrong per_layer_visual_tokens
            orig = (out / "case_v00.json").read_bytes()
            bad = json.loads(orig)
            swapped = list(bad["banks"]["kv_att128_g0_512"]["per_layer_visual_tokens"])
            swapped[0], swapped[10] = swapped[10], swapped[0]
            bad["banks"]["kv_att128_g0_512"]["per_layer_visual_tokens"] = swapped
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaises(ValueError):
                c75.audit(out)

            # Tamper 2: wrong visual_layer_tokens
            bad = json.loads(orig)
            bad["banks"]["kv_drop0_g2_512"]["visual_layer_tokens"] = 14335
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaises(ValueError):
                c75.audit(out)

            # Tamper 3: non-finite logit
            bad = json.loads(orig)
            bad["rows"][0]["logits"][0] = float("nan")
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaises(ValueError):
                c75.audit(out)

            # Tamper 4: summary mismatch
            (out / "case_v00.json").write_bytes(orig)
            bad_s = json.loads((out / "summary.json").read_bytes())
            bad_s["budget"] = 256
            (out / "summary.json").write_text(json.dumps(bad_s), encoding="utf8")
            with self.assertRaises(ValueError):
                c75.audit(out)

    def test_compare_with_ref_c74_and_c73_and_strict_flag(self):
        cases75 = [_make_synthetic_case("v00"), _make_synthetic_case("v01")]

        def _make_ref(overlap_map):
            ref_cases = []
            for c in cases75:
                rows = []
                for r in c["rows"]:
                    if r["arm"] in overlap_map:
                        rc = dict(r)
                        rc["arm"] = overlap_map[r["arm"]]
                        rows.append(rc)
                ref_cases.append(dict(video=c["video"], rows=rows))
            return ref_cases

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out75 = t / "c75"
            out74 = t / "c74"
            out73 = t / "c73"
            for p in (out75, out74, out73):
                p.mkdir()
            (out75 / "run.json").write_text(
                json.dumps(dict(targets=["v00", "v01"], arms=list(d.ARMS), gpu="mock", commit="c75")),
                encoding="utf8",
            )
            (out74 / "run.json").write_text(
                json.dumps(dict(targets=["v00", "v01"], arms=list(c74_design.ARMS), gpu="mock", commit="c74")),
                encoding="utf8",
            )
            (out73 / "run.json").write_text(
                json.dumps(dict(targets=["v00", "v01"], arms=["full_kv", "kv_uni_grid_512"], gpu="mock", commit="c73")),
                encoding="utf8",
            )
            for c in cases75:
                (out75 / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            for c in _make_ref(d.C74_OVERLAP_MAP):
                (out74 / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            for c in _make_ref(d.C73_OVERLAP_MAP):
                (out73 / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            summary = c75.summarize(cases75)
            (out75 / "summary.json").write_text(json.dumps(summary), encoding="utf8")

            # Auto-detect C74 dir, save ref_alignment.json with strict_logits=False
            c75.audit(out75, ref_path=out74, strict_ref_logits=False)
            saved = json.loads((out75 / "ref_alignment.json").read_bytes())
            self.assertEqual(saved["ref_kind"], "c74")
            self.assertFalse(saved["strict_logits"])

            # Re-audit with strict_ref_logits=True passes despite saved strict_logits=False
            c75.audit(out75, ref_path=out74, strict_ref_logits=True)

            # Auto-detect C73 .tar.gz
            tar73 = t / "c73.tar.gz"
            with tarfile.open(tar73, "w:gz") as tf:
                for fname in ("run.json", "case_v00.json", "case_v01.json"):
                    tf.add(out73 / fname, arcname=f"pkg/{fname}")
            rep73 = c75.compare_with_ref(out75, tar73, strict_logits=True)
            self.assertEqual(rep73["ref_kind"], "c73")
            self.assertEqual(len(rep73["arms"]), 2)
            for v in rep73["arms"].values():
                self.assertEqual(v["max_abs_logit_diff"], 0.0)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestC75Torch(unittest.TestCase):
    def test_kv_slice_stats_equal_across_all_15_bounded_arms(self):
        import torch
        from research.visual_memory import c73

        v_start, n_vis = 15, 2048
        v_end = v_start + n_vis
        seq_len = v_end + 1
        k_full = torch.zeros((1, 4, seq_len, 8), dtype=torch.bfloat16)
        v_full = torch.zeros((1, 4, seq_len, 8), dtype=torch.bfloat16)
        scores = np.linspace(0.0, 1.0, n_vis, dtype=np.float64)

        stats_seen = set()
        for arm in d.BOUNDED_KV_ARMS:
            budgets = d.layer_budgets(arm, num_layers=28, base_budget=512, n_vis=n_vis)
            kv_list = []
            for b in budgets:
                idx = d.select_grid_balanced(scores, b, num_grids=256)
                kv_list.append(c73._slice_layer_kv(k_full, v_full, v_start, v_end, idx))
            stats_seen.add(c73._kv_stats(kv_list, v_start))
        self.assertEqual(len(stats_seen), 1)
        vt, vb, tb = next(iter(stats_seen))
        self.assertEqual(vt, d.TOTAL_LAYER_BUDGET)
        self.assertGreater(vb, 0)
        self.assertGreater(tb, vb)


if __name__ == "__main__":
    unittest.main()
