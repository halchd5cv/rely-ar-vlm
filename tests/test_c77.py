import hashlib
import importlib.util
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c74, c77, c77_analyze, c77_design as d

HAS_TORCH = importlib.util.find_spec("torch") is not None
C76_ARCHIVE = (
    Path(__file__).resolve().parents[1]
    / "research/results/baselines_2026/c76_cross_dataset_sensitivity_a9be113ffb11.tar.gz"
)
C77_ARCHIVE = (
    Path(__file__).resolve().parents[1]
    / "research/results/baselines_2026/c77_joint_reduction_gate_474328399399.tar.gz"
)


def _make_synthetic_case(
    vid: str,
    dg: int = 600,
    q_opts: tuple[int, ...] = (5, 5),
    n_vis: int = 15360,
    v_start: int = 15,
    score_fn=None,
) -> dict:
    banks = {}
    for arm in d.ARMS:
        budgets = d.layer_budgets(arm, num_layers=28, n_vis=n_vis)
        vtok = sum(budgets)
        vbytes = vtok * 1024
        tbytes = (vtok + 28 * (v_start + 1)) * 1024
        cov = [256 if b >= 256 else 0 for b in budgets]
        is_inf = arm in d.INFLIGHT16_ARMS
        write_ms = 1040.0 if is_inf else (60.0 if arm in d.L0_ARMS else 1810.0)
        score_ms = 19.0 if is_inf else (0.0 if arm in ("full_kv",) + d.L0_ARMS else 34.0)
        banks[arm] = dict(
            mask_hash=f"mh_{arm}",
            per_layer_visual_tokens=budgets,
            per_layer_grids_covered=cov,
            min_active_grids_covered=256,
            visual_layer_tokens=vtok,
            visual_kv_bytes=vbytes,
            total_kv_bytes=tbytes,
            write_ms=write_ms,
            score_ms=score_ms,
            select_ms=5.0 if arm != "full_kv" else 0.0,
            slice_ms=1.0 if arm in d.POST_WRITE_ARMS else 0.0,
            evict_ms=6.0 if arm in d.POST_WRITE_ARMS else (5.0 if arm in d.L0_ARMS else 0.0),
            peak_gpu_write_alloc_mib=18000.0,
            peak_gpu_write_reserved_mib=21000.0,
            peak_gpu_slice_alloc_mib=500.0 if arm in d.POST_WRITE_ARMS else 0.0,
            peak_gpu_slice_reserved_mib=600.0 if arm in d.POST_WRITE_ARMS else 0.0,
        )

    rows = []
    for qi, k_opts in enumerate(q_opts):
        qid = f"{vid}_{qi}"
        ans_idx = qi % k_opts
        letters = d.ALL_LETTERS[:k_opts]
        for s in range(k_opts):
            gt = (ans_idx + s) % k_opts
            for arm in d.ARMS:
                logits = [0.0] * k_opts
                if score_fn is not None:
                    correct, mv = score_fn(vid, qi, s, arm)
                else:
                    correct, mv = (arm == "full_kv", 2.0)
                if correct:
                    logits[gt] = mv
                else:
                    logits[(gt + 1) % k_opts] = mv
                tf, sc, ac = d.credit_k(logits, gt)
                mg = d.margin_k(logits, gt)
                b = banks[arm]
                rows.append(
                    dict(
                        video_id=vid,
                        question_id=qid,
                        question_category="S2E",
                        shift=s,
                        num_options=k_opts,
                        arm=arm,
                        answer=letters[ans_idx],
                        answer_idx=ans_idx,
                        visual_layer_tokens=b["visual_layer_tokens"],
                        visual_kv_bytes=b["visual_kv_bytes"],
                        total_kv_bytes=b["total_kv_bytes"],
                        mask_hash=b["mask_hash"],
                        logits=logits,
                        margin=mg,
                        pred=letters[(int(np.argmax(logits)) - s) % k_opts],
                        tie_fraction=tf,
                        strict_correct=sc,
                        argmax_correct=ac,
                        read_ms=27.0,
                        peak_gpu_read_alloc_mib=700.0,
                        peak_gpu_read_reserved_mib=800.0,
                        position_hash=f"ph_{qid}_{s}",
                    )
                )
    return dict(
        video=vid,
        duration_group=dg,
        duration=400.0 if dg == 600 else 1500.0,
        topic_category="KH-Knowledge-History",
        n_questions=len(q_opts),
        grid=[[256, 12, 20]],
        n=n_vis,
        v_start=v_start,
        v_end=v_start + n_vis,
        measured_shared=dict(
            encode_s=3.0,
            shared_full_write_ms=1810.0,
            shared_score_ms=34.0,
            write_l0_15_ms=1030.0,
            score_l0_15_ms=19.0,
            wrap_l16_27_ms=10.0,
            measured_inflight16_write_ms=1040.0,
            measured_inflight16_score_ms=19.0,
            layer_write_ms=[1810.0 / 28.0] * 28,
            layer_score_ms=[34.0 / 28.0] * 28,
            peak_gpu_encode_alloc_mib=18500.0,
            peak_gpu_encode_reserved_mib=21500.0,
            peak_gpu_write_score_alloc_mib=18900.0,
            peak_gpu_write_score_reserved_mib=21500.0,
        ),
        banks=banks,
        rows=rows,
    )


class TestC77Design(unittest.TestCase):
    def test_12_arms_budgets_cutoffs_multisets_and_coverage(self):
        self.assertEqual(len(d.ARMS), 12)
        self.assertEqual(len(d.BOUNDED_ARMS), 11)
        self.assertEqual(len(d.L0_ARMS), 3)
        self.assertEqual(len(d.POST_WRITE_ARMS), 8)
        self.assertEqual(len(d.INFLIGHT16_ARMS), 5)

        expected_totals = {
            "kv_uni28_grid_512": 14336,
            "stc_512_kv": 14336,
            "uniform_512_kv": 14336,
            "stc_256_kv": 7168,
            "kv_cut16_grid_512": 8192,
            "kv_inflight16_grid_512": 8192,
            "kv_inflight16_slim_grid_512": 6144,
            "kv_inflight16_flip_grid_512": 6144,
            "kv_inflight16_uni_grid_512": 14336,
            "kv_inflight16_band_grid_512": 14336,
            "kv_late18_grid_512": 14336,
        }
        for arm, exp_tot in expected_totals.items():
            b = d.layer_budgets(arm, n_vis=15360)
            self.assertEqual(len(b), 28)
            self.assertEqual(sum(b), exp_tot, arm)
            self.assertTrue(all(x == 0 or x >= 256 for x in b), arm)

        # slim12 and flip12 share exact multiset and L15 cutoff
        slim_b = d.layer_budgets("kv_inflight16_slim_grid_512")
        flip_b = d.layer_budgets("kv_inflight16_flip_grid_512")
        self.assertEqual(sorted(slim_b), sorted(flip_b))
        self.assertEqual(d.cutoff_layer("kv_inflight16_slim_grid_512"), 15)
        self.assertEqual(d.cutoff_layer("kv_inflight16_flip_grid_512"), 15)
        self.assertEqual(d.cutoff_layer("kv_late18_grid_512"), 17)

        # Verify active-layer 256/256 grid coverage enforcement & tamper rejection
        n_vis = 256 * 60
        scores = np.random.default_rng(77).random(n_vis)
        b_slim = d.layer_budgets("kv_inflight16_slim_grid_512", n_vis=n_vis)
        idxs = [d.select_grid_balanced(scores, x, num_grids=256) for x in b_slim]
        cov = d.verify_active_temporal_grid_coverage(idxs, b_slim, n_vis, "kv_inflight16_slim_grid_512")
        self.assertEqual(cov, [256] * 16 + [0] * 12)

        bad_idxs = list(idxs)
        bad_idxs[0] = np.arange(256, dtype=np.int64)
        with self.assertRaises(ValueError):
            d.verify_active_temporal_grid_coverage(bad_idxs, b_slim, n_vis, "kv_inflight16_slim_grid_512")

        bad_zero = list(idxs)
        bad_zero[16] = np.array([0], dtype=np.int64)
        with self.assertRaises(ValueError):
            d.verify_active_temporal_grid_coverage(bad_zero, b_slim, n_vis, "kv_inflight16_slim_grid_512")

    def test_three_branch_decision_routes_and_smoke_disable(self):
        # 1) accuracy_and_efficiency_win: F1 + F2 both pass
        def win_both(vid, qi, s, arm):
            if arm in ("full_kv", "kv_late18_grid_512", "kv_inflight16_band_grid_512"):
                return True, 2.0
            if arm in ("stc_512_kv", "uniform_512_kv", "stc_256_kv"):
                return False, 2.0
            return (qi % 2 == 0), 1.5

        cases_a = [_make_synthetic_case(f"v{i:02d}", score_fn=win_both) for i in range(16)]
        sum_a = c77.summarize(cases_a, is_smoke=False)
        self.assertEqual(sum_a["decision_diagnostics"]["route"], "accuracy_and_efficiency_win")
        self.assertTrue(sum_a["decision_diagnostics"]["f1_any_confirmed"])
        self.assertTrue(sum_a["decision_diagnostics"]["f2_any_confirmed"])

        # 2) pareto_savings_saturation_win: F1 fails (uni28==late18==inflight16), G1 passes, F2c/F2d win
        def win_pareto(vid, qi, s, arm):
            if arm in ("stc_512_kv", "uniform_512_kv", "stc_256_kv"):
                return False, 2.0
            return True, 2.0

        cases_b = [_make_synthetic_case(f"v{i:02d}", score_fn=win_pareto) for i in range(16)]
        sum_b = c77.summarize(cases_b, is_smoke=False)
        self.assertEqual(sum_b["decision_diagnostics"]["route"], "pareto_savings_saturation_win")
        self.assertFalse(sum_b["decision_diagnostics"]["f1_any_confirmed"])
        self.assertTrue(sum_b["decision_diagnostics"]["g1a_inflight16_non_inferior"])
        self.assertTrue(sum_b["decision_diagnostics"]["g1b_slim12_non_inferior"])
        self.assertTrue(sum_b["decision_diagnostics"]["f2_inflight16_or_slim_beats_stc"])

        # 3) stop_static_layer_pruning: inflight16 & slim12 collapse vs uni28
        def collapse(vid, qi, s, arm):
            if arm in ("full_kv", "kv_uni28_grid_512"):
                return True, 2.0
            return False, 2.0

        cases_c = [_make_synthetic_case(f"v{i:02d}", score_fn=collapse) for i in range(16)]
        sum_c = c77.summarize(cases_c, is_smoke=False)
        self.assertEqual(sum_c["decision_diagnostics"]["route"], "stop_static_layer_pruning")

        # 4) Smoke mode disables confirmatory gates
        sum_smoke = c77.summarize(cases_a[:2], is_smoke=True)
        self.assertEqual(sum_smoke["decision_diagnostics"]["route"], "smoke_only")
        self.assertFalse(sum_smoke["decision_diagnostics"]["confirmatory_allowed"])

    def test_audit_analyze_and_tamper_rejection(self):
        cases = [_make_synthetic_case(f"v{i:02d}", q_opts=(4, 5) if i % 2 == 0 else (5,)) for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(
                status="formal_longvideobench_c77",
                is_smoke=False,
                targets=[c["video"] for c in cases],
                arms=list(d.ARMS),
                manifest_sha256="abc123",
                model="mock",
                gpu="mock",
                commit="c77test",
            )
            (out / "run.json").write_text(json.dumps(meta), encoding="utf-8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf-8")
            summary = c77.summarize(cases, is_smoke=False)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            self.assertEqual(c77.audit(out), summary)
            md_path = out / "C77_REPORT.md"
            c77_analyze.analyze(out, out_md=md_path)
            self.assertTrue(md_path.is_file())
            txt = md_path.read_text(encoding="utf-8")
            self.assertIn("route", txt)
            self.assertIn("LM写加速", txt)
            self.assertIn("含ViT总写加速", txt)

            orig = (out / "case_v00.json").read_bytes()
            # Tamper 1: budget mismatch
            bad = json.loads(orig)
            bad["banks"]["kv_inflight16_slim_grid_512"]["visual_layer_tokens"] = 6143
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                c77.audit(out)

            # Tamper 2: zero-budget layer non-zero coverage
            bad = json.loads(orig)
            bad["banks"]["kv_inflight16_grid_512"]["per_layer_grids_covered"][16] = 1
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                c77.audit(out)

            # Tamper 3: non-finite logit
            bad = json.loads(orig)
            bad["rows"][0]["logits"][0] = float("nan")
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                c77.audit(out)

            # Tamper 4: summary.json mismatch
            (out / "case_v00.json").write_bytes(orig)
            bad_s = json.loads((out / "summary.json").read_bytes())
            bad_s["budget"] = 256
            (out / "summary.json").write_text(json.dumps(bad_s), encoding="utf-8")
            with self.assertRaises(ValueError):
                c77.audit(out)

    @unittest.skipUnless(C76_ARCHIVE.is_file(), "C76 archive not present")
    def test_real_c76_archive_alignment_and_additivity(self):
        _, ref_cases = c74._load_cases_from_source(C76_ARCHIVE)
        self.assertEqual(len(ref_cases), 180)
        sub_ref = ref_cases[:180]
        # Build matching C77 cases from real C76 full_kv & kv_uni28_grid_512 rows
        cases = []
        for rc in sub_ref:
            vid = str(rc["video"])
            n_vis = int(rc["n"])
            v_start = int(rc["v_start"])
            banks = {}
            for arm in d.ARMS:
                if arm in d.C76_OVERLAP_ARMS:
                    rb = rc["banks"][arm]
                    banks[arm] = dict(
                        mask_hash=rb["mask_hash"],
                        per_layer_visual_tokens=rb["per_layer_visual_tokens"],
                        per_layer_grids_covered=rb["per_layer_grids_covered"],
                        min_active_grids_covered=int(rb["min_grids_covered"]),
                        visual_layer_tokens=int(rb["visual_layer_tokens"]),
                        visual_kv_bytes=int(rb["visual_kv_bytes"]),
                        total_kv_bytes=int(rb["total_kv_bytes"]),
                        write_ms=1800.0,
                        score_ms=0.0 if arm == "full_kv" else 34.0,
                        select_ms=0.0 if arm == "full_kv" else 5.0,
                        slice_ms=0.0 if arm == "full_kv" else 1.0,
                        evict_ms=0.0 if arm == "full_kv" else 6.0,
                        peak_gpu_write_alloc_mib=18000.0,
                        peak_gpu_write_reserved_mib=21000.0,
                        peak_gpu_slice_alloc_mib=0.0,
                        peak_gpu_slice_reserved_mib=0.0,
                    )
                else:
                    budgets = d.layer_budgets(arm, num_layers=28, n_vis=n_vis)
                    vtok = sum(budgets)
                    vbytes = vtok * 1024
                    banks[arm] = dict(
                        mask_hash=f"mh_{arm}",
                        per_layer_visual_tokens=budgets,
                        per_layer_grids_covered=[256 if b >= 256 else 0 for b in budgets],
                        min_active_grids_covered=256,
                        visual_layer_tokens=vtok,
                        visual_kv_bytes=vbytes,
                        total_kv_bytes=(vtok + 28 * (v_start + 1)) * 1024,
                        write_ms=1040.0 if arm in d.INFLIGHT16_ARMS else 1800.0,
                        score_ms=19.0 if arm in d.INFLIGHT16_ARMS else 0.0,
                        select_ms=5.0,
                        slice_ms=1.0,
                        evict_ms=6.0,
                        peak_gpu_write_alloc_mib=18000.0,
                        peak_gpu_write_reserved_mib=21000.0,
                        peak_gpu_slice_alloc_mib=0.0,
                        peak_gpu_slice_reserved_mib=0.0,
                    )

            rows = []
            # Copy real anchor rows verbatim, and mirror kv_uni28_grid_512 for the remaining 10 arms
            uni_rows = [r for r in rc["rows"] if r["arm"] == "kv_uni28_grid_512"]
            for arm in d.ARMS:
                src_rows = [r for r in rc["rows"] if r["arm"] == arm] if arm in d.C76_OVERLAP_ARMS else uni_rows
                b = banks[arm]
                for r in src_rows:
                    nr = dict(r)
                    nr["arm"] = arm
                    nr["mask_hash"] = b["mask_hash"]
                    nr["visual_layer_tokens"] = b["visual_layer_tokens"]
                    nr["visual_kv_bytes"] = b["visual_kv_bytes"]
                    nr["total_kv_bytes"] = b["total_kv_bytes"]
                    rows.append(nr)
            cases.append(
                dict(
                    video=vid,
                    duration_group=rc["duration_group"],
                    duration=rc["duration"],
                    topic_category=rc["topic_category"],
                    n_questions=rc["n_questions"],
                    grid=rc["grid"],
                    n=n_vis,
                    v_start=v_start,
                    v_end=rc["v_end"],
                    measured_shared=dict(
                        encode_s=3.0,
                        shared_full_write_ms=1800.0,
                        shared_score_ms=34.0,
                        write_l0_15_ms=1030.0,
                        score_l0_15_ms=19.0,
                        wrap_l16_27_ms=10.0,
                        measured_inflight16_write_ms=1040.0,
                        measured_inflight16_score_ms=19.0,
                    ),
                    banks=banks,
                    rows=rows,
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(
                status="formal_longvideobench_c77",
                is_smoke=False,
                targets=[c["video"] for c in cases],
                arms=list(d.ARMS),
            )
            (out / "run.json").write_text(json.dumps(meta), encoding="utf-8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf-8")
            summary = c77.summarize(cases, c76_ref=C76_ARCHIVE, is_smoke=False)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            # Strict zero-drift alignment and additivity must pass
            c77.audit(out, c76_ref=C76_ARCHIVE, strict_c76_logits=True)
            add = summary["c76_joint_additivity"]
            self.assertIn("deep_joint_G4_G5_G6", add)
            self.assertIn("slim_joint_G0_G1_G4_G5_G6", add)
            self.assertEqual(add["deep_joint_G4_G5_G6"]["n_videos"], 180)
            # Strict logit check must reject a tampered logit
            bad_case = json.loads((out / f"case_{cases[0]['video']}.json").read_bytes())
            for r in bad_case["rows"]:
                if r["arm"] == "kv_uni28_grid_512":
                    r["logits"][0] += 0.25
                    break
            (out / f"case_{cases[0]['video']}.json").write_text(json.dumps(bad_case), encoding="utf-8")
            with self.assertRaises(ValueError):
                c77.compare_with_c76(out, C76_ARCHIVE, strict_logits=True)

    @unittest.skipUnless(C77_ARCHIVE.is_file() and C76_ARCHIVE.is_file(), "C77 or C76 archive not present")
    def test_real_c77_archive_strict_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(C77_ARCHIVE, "r:gz") as tf:
                tf.extractall(tmp)
            root = Path(tmp) / "c77_joint_reduction_gate_474328399399"
            lines = [ln.strip() for ln in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 187)
            for ln in lines:
                digest, rel = ln.split()
                self.assertEqual(hashlib.sha256((root / rel).read_bytes()).hexdigest(), digest, rel)

            summary = c77.audit(root, c76_ref=C76_ARCHIVE, strict_c76_logits=True)
            self.assertEqual(summary["decision_diagnostics"]["route"], "pareto_savings_saturation_win")
            align = c77.compare_with_c76(root, C76_ARCHIVE, strict_logits=True)
            for arm in d.C76_OVERLAP_ARMS:
                self.assertEqual(align["arms"][arm]["max_abs_logit_diff"], 0.0)
                self.assertEqual(align["arms"][arm]["prediction_flips"], 0)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestC77Torch(unittest.TestCase):
    def test_kv_slice_bytes_and_stc_grid_coverage(self):
        import torch
        from research.visual_memory import c73, eval_stc

        v_start, n_vis = 15, 2048
        v_end = v_start + n_vis
        k_full = torch.zeros((1, 4, v_end + 1, 8), dtype=torch.bfloat16)
        v_full = torch.zeros((1, 4, v_end + 1, 8), dtype=torch.bfloat16)
        scores = np.linspace(0.0, 1.0, n_vis, dtype=np.float64)

        for arm in d.POST_WRITE_ARMS:
            budgets = d.layer_budgets(arm, num_layers=28, n_vis=n_vis)
            idxs = [d.select_grid_balanced(scores, b, num_grids=256) for b in budgets]
            d.verify_active_temporal_grid_coverage(idxs, budgets, n_vis, arm, num_grids=256)
            kv_list = [c73._slice_layer_kv(k_full, v_full, v_start, v_end, idx) for idx in idxs]
            vt, vb, tb = c73._kv_stats(kv_list, v_start)
            self.assertEqual(vt, sum(budgets))
            self.assertEqual(vb, vt * 4 * 8 * 2 * 2)  # K+V, BF16=2B
            self.assertGreater(tb, vb)

        # Verify STCEngine.prune_visual_tokens_torch covers 256/256 grids at both cap=512 and cap=256
        feats = torch.randn((n_vis, 32), dtype=torch.bfloat16)
        for cap in (512, 256):
            idx = eval_stc.STCEngine(token_cap=cap, prune_strategy="gaussian").prune_visual_tokens_torch(
                feats, num_grids=256
            ).cpu().numpy()
            self.assertEqual(len(idx), cap)
            self.assertEqual(d.temporal_grid_coverage(idx, n_vis, num_grids=256), 256)


if __name__ == "__main__":
    unittest.main()
