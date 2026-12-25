import importlib.util
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c73_design, c74, c74_design as d

HAS_TORCH = importlib.util.find_spec("torch") is not None
C73_ARCHIVE = Path("research/results/baselines_2026/c73_blind_kv_phase_512_b65f8d4d420f.tar.gz")


def _make_synthetic_case(vid: str, n_vis: int = 15360, v_start: int = 15, arm_override=None):
    rows = []
    banks = {}
    for arm in d.ARMS:
        sched = d.ARM_SCHEDULE[arm]
        budgets = d.layer_budgets(sched, num_layers=28, base_budget=512, n_vis=n_vis)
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
            slice_ms=5.0 if arm != "full_kv" else 0.0,
            evict_ms=15.0 if arm != "full_kv" else 0.0,
            peak_gpu_slice_alloc_mib=500.0 if arm != "full_kv" else 0.0,
            peak_gpu_slice_reserved_mib=600.0 if arm != "full_kv" else 0.0,
        )

    for q in range(3):
        qid = f"{vid}_{q}"
        for s in range(4):
            gt = s
            for arm in d.ARMS:
                logits = [0.0, 0.0, 0.0, 0.0]
                correct = arm_override(vid, q, s, arm) if arm_override else (arm in ("full_kv", "kv_late18_grid_512"))
                if correct:
                    logits[gt] = 2.0
                else:
                    logits[(gt + 1) % 4] = 2.0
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
                        read_ms=25.0,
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
            encode_s=2.5,
            shared_full_write_ms=1800.0,
            shared_score_ms=35.0,
            layer_write_ms=[1800.0 / 28.0] * 28,
            layer_score_ms=[35.0 / 28.0] * 28,
            peak_gpu_encode_alloc_mib=15000.0,
            peak_gpu_encode_reserved_mib=16000.0,
            peak_gpu_write_score_alloc_mib=17000.0,
            peak_gpu_write_score_reserved_mib=18000.0,
        ),
        banks=banks,
        rows=rows,
    )


class TestC74Design(unittest.TestCase):
    def test_arms_and_groups(self):
        self.assertEqual(len(d.CORE_ARMS), 7)
        self.assertEqual(len(d.DIAGNOSTIC_ARMS), 1)
        self.assertEqual(len(d.ARMS), 8)
        self.assertEqual(len(d.BOUNDED_KV_ARMS), 7)
        self.assertEqual(len(d.EQUAL_CUTOFF_18_ARMS), 4)
        self.assertEqual(len(d.ISO_MULTISET_ARMS), 4)
        self.assertEqual(len(d.PRIMARY_HYPOTHESIS_PAIRS), 4)
        self.assertEqual(len(d.SECONDARY_DIAGNOSTIC_PAIRS), 7)
        self.assertEqual(set(d.C73_OVERLAP_MAP.keys()), {
            "full_kv", "kv_uni28_grid_512", "kv_late18_grid_512", "kv_trunc16_grid_512"
        })

    def test_layer_budgets_exact_invariants(self):
        for arm in d.BOUNDED_KV_ARMS:
            bs = d.layer_budgets(d.ARM_SCHEDULE[arm], num_layers=28, base_budget=512, n_vis=15200)
            self.assertEqual(len(bs), 28, msg=arm)
            self.assertEqual(sum(bs), 14336, msg=arm)
            self.assertTrue(all(0 <= x <= 15200 for x in bs), msg=arm)

        self.assertEqual(d.layer_budgets("uni18"), [796] * 10 + [797] * 8 + [0] * 10)
        self.assertEqual(d.layer_budgets("early18"), [1472] * 8 + [256] * 10 + [0] * 10)
        self.assertEqual(d.layer_budgets("mid18"), [256] * 5 + [1472] * 8 + [256] * 5 + [0] * 10)
        self.assertEqual(d.layer_budgets("late18"), [256] * 10 + [1472] * 8 + [0] * 10)
        self.assertEqual(d.layer_budgets("post18"), [256] * 10 + [0] * 8 + [1472] * 8 + [0] * 2)

        # Exact parity with C73 schedules
        self.assertEqual(d.layer_budgets("uni28"), c73_design.layer_budgets("uniform"))
        self.assertEqual(d.layer_budgets("late18"), c73_design.layer_budgets("band"))
        self.assertEqual(d.layer_budgets("trunc16"), c73_design.layer_budgets("trunc16"))

        # Equal cutoff L17 (18 active layers)
        for arm in d.EQUAL_CUTOFF_18_ARMS:
            meta = d.schedule_metadata(d.ARM_SCHEDULE[arm])
            self.assertEqual(meta["active_layers"], 18, msg=arm)
            self.assertEqual(meta["cutoff_layer"], 17, msg=arm)

        # Identical budget multiset across early/mid/late/post
        ref_ms = sorted(d.layer_budgets("late18"))
        for arm in d.ISO_MULTISET_ARMS:
            self.assertEqual(sorted(d.layer_budgets(d.ARM_SCHEDULE[arm])), ref_ms, msg=arm)

    def test_exact_or_mc_sign_flip_p(self):
        p, meth, m = d.exact_or_mc_sign_flip_p([0.0, 0.0, 0.0])
        self.assertEqual((p, meth, m), (1.0, "exact", 0))

        # 3 equal positives: 2 of 8 sign combos achieve |sum| == 3 -> p = 0.25
        p, meth, m = d.exact_or_mc_sign_flip_p([1.0, 1.0, 1.0])
        self.assertEqual(meth, "exact")
        self.assertEqual(m, 3)
        self.assertAlmostEqual(p, 0.25)

        # Analytical check: d = [3, 1, 1, -1], |obs| = 4; half-space (s0=+1) has 8 combos:
        #   sums = 3 + {3, 1, 1, -1, 1, -1, -1, -3} = {6, 4, 4, 2, 4, 2, 2, 0} -> 4 of 8 have |sum| >= 4 -> p = 0.5
        p, meth, m = d.exact_or_mc_sign_flip_p([3.0, 1.0, 1.0, -1.0])
        self.assertAlmostEqual(p, 0.5)
        self.assertEqual((meth, m), ("exact", 4))

        # Zero-padding invariance & sign-negation invariance
        p_pad, _, m_pad = d.exact_or_mc_sign_flip_p([0.0, 3.0, 0.0, 1.0, 1.0, -1.0, 0.0])
        p_neg, _, m_neg = d.exact_or_mc_sign_flip_p([-3.0, -1.0, -1.0, 1.0])
        self.assertAlmostEqual(p_pad, p)
        self.assertAlmostEqual(p_neg, p)
        self.assertEqual((m_pad, m_neg), (4, 4))

        # Monte Carlo fallback for m > exact_max_nnz
        rng = np.random.default_rng(74)
        big = rng.normal(0.0, 1.0, size=25)
        p_mc, meth_mc, m_mc = d.exact_or_mc_sign_flip_p(big, exact_max_nnz=20, mc_draws=5000, seed=74)
        self.assertEqual(meth_mc, "mc_5000")
        self.assertEqual(m_mc, 25)
        self.assertTrue(0.0 < p_mc <= 1.0)

    @unittest.skipUnless(C73_ARCHIVE.exists(), "Local C73 archive not present")
    def test_exact_sign_flip_reproduces_c73_band_vs_trunc16(self):
        _, cases = c74._load_cases_from_source(C73_ARCHIVE)
        deltas = []
        for c in cases:
            va = np.mean([r["tie_fraction"] for r in c["rows"] if r["arm"] == "kv_band_grid_512"])
            vb = np.mean([r["tie_fraction"] for r in c["rows"] if r["arm"] == "kv_trunc16_grid_512"])
            deltas.append(va - vb)
        arr = np.asarray(deltas, dtype=float)
        p, meth, nnz = d.exact_or_mc_sign_flip_p(arr)
        self.assertEqual(meth, "exact")
        self.assertEqual(nnz, 13)
        self.assertEqual(int((arr > 1e-12).sum()), 8)
        self.assertEqual(int((arr < -1e-12).sum()), 5)
        self.assertEqual(int((np.abs(arr) <= 1e-12).sum()), 19)
        self.assertAlmostEqual(p, 0.222900390625, places=9)

    def test_outlier_driver_and_question_changes(self):
        # Single video v00 drives the entire gain (+1.0), all others tie (0.0).
        def override(vid, q, s, arm):
            if vid == "v00":
                return arm == "kv_late18_grid_512"
            return False

        cases = [_make_synthetic_case(f"v{i:02d}", arm_override=override) for i in range(6)]
        summary = c74.summarize(cases)
        comp = summary["primary_comparisons"]["H2_nonuniform_at_L17"]
        self.assertEqual((comp["wins"], comp["ties"], comp["losses"]), (1, 5, 0))
        self.assertEqual(comp["leave_one_video_out_min_delta"], 0.0)
        self.assertEqual(len(comp["per_question_changes"]), 3)
        self.assertFalse(summary["decision_diagnostics"]["H2_nonuniform_supported"])

    def test_summarize_audit_roundtrip_and_tamper_rejection(self):
        cases = [_make_synthetic_case(f"v{i:02d}") for i in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(targets=[c["video"] for c in cases], gpu="mock", commit="abc")
            (out / "run.json").write_text(json.dumps(meta), encoding="utf8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            summary = c74.summarize(cases)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf8")
            verified = c74.audit(out)
            self.assertEqual(verified, summary)

            # Family sizes and measured vs estimated timing separation
            self.assertEqual(summary["primary_family_size"], 4)
            self.assertEqual(summary["secondary_family_size"], 7)
            for label in summary["primary_comparisons"]:
                self.assertIn("holm_p_primary", summary["primary_comparisons"][label])
            self.assertFalse(summary["timing"]["measured_shared"]["is_estimated"])
            self.assertFalse(summary["timing"]["measured_per_arm"]["kv_late18_grid_512"]["is_estimated"])
            self.assertTrue(summary["timing"]["estimated_per_arm"]["kv_late18_grid_512"]["is_estimated"])

            # Tamper 1: wrong visual_layer_tokens
            orig = (out / "case_v00.json").read_bytes()
            bad = json.loads(orig)
            bad["banks"]["kv_uni18_grid_512"]["visual_layer_tokens"] = 14335
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaises(ValueError):
                c74.audit(out)

            # Tamper 2: wrong per_layer_visual_tokens schedule (even with same sum)
            bad = json.loads(orig)
            swapped = list(bad["banks"]["kv_uni18_grid_512"]["per_layer_visual_tokens"])
            swapped[0], swapped[10] = swapped[10], swapped[0]
            bad["banks"]["kv_uni18_grid_512"]["per_layer_visual_tokens"] = swapped
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaises(ValueError):
                c74.audit(out)

            # Tamper 3: mutated tie_fraction
            bad = json.loads(orig)
            bad["rows"][0]["tie_fraction"] = 0.25
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaises(ValueError):
                c74.audit(out)

            # Tamper 4: non-finite logit
            bad = json.loads(orig)
            bad["rows"][0]["logits"][0] = float("nan")
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf8")
            with self.assertRaises(ValueError):
                c74.audit(out)

            # Restore case_v00, tamper summary.json
            (out / "case_v00.json").write_bytes(orig)
            bad_s = json.loads((out / "summary.json").read_bytes())
            bad_s["budget"] = 256
            (out / "summary.json").write_text(json.dumps(bad_s), encoding="utf8")
            with self.assertRaises(ValueError):
                c74.audit(out)

    def test_compare_with_c73_dir_and_tar(self):
        cases74 = [_make_synthetic_case("v00"), _make_synthetic_case("v01")]
        cases73 = []
        for c in cases74:
            rows73 = []
            for r in c["rows"]:
                if r["arm"] in d.C73_OVERLAP_MAP:
                    rc = dict(r)
                    rc["arm"] = d.C73_OVERLAP_MAP[r["arm"]]
                    rows73.append(rc)
            cases73.append(dict(video=c["video"], rows=rows73))

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out74 = t / "c74"
            out73 = t / "c73"
            out74.mkdir()
            out73.mkdir()
            meta = dict(targets=["v00", "v01"], gpu="mock", commit="abc")
            (out74 / "run.json").write_text(json.dumps(meta), encoding="utf8")
            (out73 / "run.json").write_text(json.dumps(meta), encoding="utf8")
            for c in cases74:
                (out74 / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            for c in cases73:
                (out73 / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")

            # Directory exact match
            rep = c74.compare_with_c73(out74, out73, strict_logits=True)
            self.assertEqual(len(rep["arms"]), 4)
            for arm_rep in rep["arms"].values():
                self.assertEqual(arm_rep["max_abs_logit_diff"], 0.0)
                self.assertEqual(arm_rep["n_pred_flips"], 0)

            # Archive (.tar.gz) exact match
            tar_path = t / "c73.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(out73 / "run.json", arcname="pkg/run.json")
                tf.add(out73 / "case_v00.json", arcname="pkg/case_v00.json")
                tf.add(out73 / "case_v01.json", arcname="pkg/case_v01.json")
            rep_tar = c74.compare_with_c73(out74, tar_path, strict_logits=True)
            self.assertEqual(rep_tar, rep)

            # Logit drift reported when non-strict, rejected when strict
            c0_path = out73 / "case_v00.json"
            orig_c0 = c0_path.read_bytes()
            c0 = json.loads(orig_c0)
            c0["rows"][0]["logits"][0] += 0.125
            c0_path.write_text(json.dumps(c0), encoding="utf8")
            rep_drift = c74.compare_with_c73(out74, out73, strict_logits=False)
            first_key = next(iter(rep_drift["arms"]))
            self.assertAlmostEqual(rep_drift["arms"][first_key]["max_abs_logit_diff"], 0.125)
            with self.assertRaises(ValueError):
                c74.compare_with_c73(out74, out73, strict_logits=True)

            # mask_hash mismatch rejected
            c0 = json.loads(orig_c0)
            c0["rows"][0]["mask_hash"] = "wrong_mh"
            c0_path.write_text(json.dumps(c0), encoding="utf8")
            with self.assertRaises(ValueError):
                c74.compare_with_c73(out74, out73)

            # position_hash mismatch rejected
            c0 = json.loads(orig_c0)
            c0["rows"][0]["position_hash"] = "wrong_ph"
            c0_path.write_text(json.dumps(c0), encoding="utf8")
            with self.assertRaises(ValueError):
                c74.compare_with_c73(out74, out73)

            # visual_kv_bytes mismatch rejected
            c0 = json.loads(orig_c0)
            c0["rows"][0]["visual_kv_bytes"] += 1024
            c0_path.write_text(json.dumps(c0), encoding="utf8")
            with self.assertRaises(ValueError):
                c74.compare_with_c73(out74, out73)

    def test_audit_strict_c73_logits_ignores_saved_flag(self):
        cases74 = [_make_synthetic_case("v00"), _make_synthetic_case("v01")]
        cases73 = []
        for c in cases74:
            rows73 = []
            for r in c["rows"]:
                if r["arm"] in d.C73_OVERLAP_MAP:
                    rc = dict(r)
                    rc["arm"] = d.C73_OVERLAP_MAP[r["arm"]]
                    rows73.append(rc)
            cases73.append(dict(video=c["video"], rows=rows73))

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            out74 = t / "c74"
            out73 = t / "c73"
            out74.mkdir()
            out73.mkdir()
            meta = dict(targets=["v00", "v01"], gpu="mock", commit="abc")
            (out74 / "run.json").write_text(json.dumps(meta), encoding="utf8")
            (out73 / "run.json").write_text(json.dumps(meta), encoding="utf8")
            for c in cases74:
                (out74 / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            for c in cases73:
                (out73 / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf8")
            summary = c74.summarize(cases74)
            (out74 / "summary.json").write_text(json.dumps(summary), encoding="utf8")

            # First audit saves c73_alignment.json with strict_logits=False.
            c74.audit(out74, c73_ref=out73, strict_c73_logits=False)
            saved = json.loads((out74 / "c73_alignment.json").read_bytes())
            self.assertFalse(saved["strict_logits"])

            # Re-auditing with strict_c73_logits=True passes when logits match exactly.
            c74.audit(out74, c73_ref=out73, strict_c73_logits=True)

            # Mutating actual alignment results still triggers ValueError.
            bad_align = json.loads((out74 / "c73_alignment.json").read_bytes())
            first_key = next(iter(bad_align["arms"]))
            bad_align["arms"][first_key]["n_pred_flips"] = 1
            (out74 / "c73_alignment.json").write_text(json.dumps(bad_align), encoding="utf8")
            with self.assertRaises(ValueError):
                c74.audit(out74, c73_ref=out73, strict_c73_logits=True)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestC74Torch(unittest.TestCase):
    def test_kv_slice_stats_equal_across_all_bounded_schedules(self):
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
            budgets = d.layer_budgets(d.ARM_SCHEDULE[arm], num_layers=28, base_budget=512, n_vis=n_vis)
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
