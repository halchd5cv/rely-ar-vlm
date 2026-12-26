import hashlib
import importlib.util
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import c74, c78, c78_analyze, c78_design as d
from research.visual_memory.a1_oracle_headroom import uniform_indices

HAS_TORCH = importlib.util.find_spec("torch") is not None
C77_ARCHIVE = (
    Path(__file__).resolve().parents[1]
    / "research/results/baselines_2026/c77_joint_reduction_gate_474328399399.tar.gz"
)
C78_ARCHIVE = (
    Path(__file__).resolve().parents[1]
    / "research/results/baselines_2026/c78_uniform_slim_pareto_c47daf4d8239.tar.gz"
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
        cov = d.expected_per_layer_grid_coverage(arm, num_layers=28, n_vis=n_vis)
        is_orig = arm == "kv_inflight16_slim_grid_512"
        banks[arm] = dict(
            mask_hash=f"mh_{arm}",
            per_layer_visual_tokens=budgets,
            per_layer_grids_covered=cov,
            min_active_grids_covered=int(min(c for c, b in zip(cov, budgets) if b > 0)),
            visual_layer_tokens=vtok,
            visual_kv_bytes=vbytes,
            total_kv_bytes=tbytes,
            select_ms=5.0 if is_orig else 0.5,
            write_ms=1050.0 if is_orig else 45.0,
            score_ms=19.0 if is_orig else (2.0 if arm == "u512_slim12_attn" else 0.0),
            slice_ms=1.0 if (is_orig or arm not in d.L0_DIRECT_ARMS) else 0.0,
            evict_ms=6.0 if is_orig else 1.5,
            peak_gpu_write_alloc_mib=18800.0 if is_orig else 16100.0,
            peak_gpu_write_reserved_mib=21000.0 if is_orig else 16800.0,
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
                    correct, mv = (arm == "uniform_512_kv", 2.0)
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
                        read_ms=28.0,
                        peak_gpu_read_alloc_mib=16200.0,
                        peak_gpu_read_reserved_mib=16800.0,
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
            encode_s=2.8,
            peak_gpu_encode_alloc_mib=18500.0,
            peak_gpu_encode_reserved_mib=20000.0,
        ),
        banks=banks,
        rows=rows,
    )


def _make_synthetic_e2e(videos: list[str], rounds: int = 2) -> dict:
    records = []
    for r in range(rounds):
        for vid in videos:
            for arm in d.E2E_BENCH_ARMS:
                is_full = arm == "full_kv"
                is_orig = arm == "kv_inflight16_slim_grid_512"
                records.append(
                    dict(
                        video_id=vid,
                        round=r,
                        arm=arm,
                        visual_kv_mib=840.0 if is_full else (28.0 if arm == "uniform_512_kv" else 12.0),
                        e2e_encode_ms=2750.0,
                        e2e_select_ms=6.0 if is_orig else 0.3,
                        e2e_write_ms=1830.0 if is_full else (1050.0 if is_orig else 45.0),
                        e2e_score_ms=19.0 if is_orig else 0.0,
                        e2e_slice_ms=1.0 if is_orig else 0.2,
                        e2e_lm_write_total_ms=1830.0 if is_full else (1076.0 if is_orig else 45.5),
                        e2e_read_ms=63.0 if is_full else 29.0,
                        e2e_total_1q_ms=4643.0 if is_full else (3855.0 if is_orig else 2824.5),
                        e2e_peak_alloc_mib=19200.0 if is_full else (18800.0 if is_orig else 18575.0),
                        e2e_peak_reserved_mib=21600.0 if is_full else (21000.0 if is_orig else 20000.0),
                    )
                )
    return c78.summarize_e2e_benchmark(records, videos, rounds)


class TestC78Design(unittest.TestCase):
    def test_9_arms_budgets_multisets_and_global_coverage(self):
        self.assertEqual(len(d.ARMS), 9)
        self.assertEqual(len(d.E2E_BENCH_ARMS), 10)
        expected_totals = {
            "uniform_512_kv": 14336,
            "uniform_256_kv": 7168,
            "uniform_220_kv": 6160,
            "u512_uni28_12m": 6144,
            "u512_inflight16": 8192,
            "u512_slim12_uni": 6144,
            "u512_slim12_attn": 6144,
            "u512_flip12_uni": 6144,
            "kv_inflight16_slim_grid_512": 6144,
        }
        for arm, exp_tot in expected_totals.items():
            b = d.layer_budgets(arm, n_vis=15360)
            self.assertEqual(len(b), 28)
            self.assertEqual(sum(b), exp_tot, arm)

        # slim12_uni and flip12_uni exact multiset & cutoff parity
        self.assertEqual(
            sorted(d.layer_budgets("u512_slim12_uni")),
            sorted(d.layer_budgets("u512_flip12_uni")),
        )
        self.assertEqual(d.cutoff_layer("u512_slim12_uni"), 15)
        self.assertEqual(d.cutoff_layer("u512_flip12_uni"), 15)
        self.assertEqual(d.cutoff_layer("u512_uni28_12m"), 27)

        # Verify global grid coverage after mapping local u512 indices back to 15,360 space
        n_vis = 15360
        u512 = uniform_indices(n_vis, 512)
        for arm in ("u512_slim12_uni", "u512_uni28_12m", "u512_flip12_uni"):
            budgets = d.layer_budgets(arm, n_vis=n_vis)
            idxs = [
                np.empty(0, dtype=np.int64) if b == 0 else u512[uniform_indices(512, b)]
                for b in budgets
            ]
            cov = d.verify_temporal_grid_coverage(idxs, budgets, n_vis, arm)
            self.assertEqual(cov, d.expected_per_layer_grid_coverage(arm, n_vis=n_vis))

        # Tamper must raise ValueError
        b_slim = d.layer_budgets("u512_slim12_uni", n_vis=n_vis)
        bad_idxs = [np.empty(0, dtype=np.int64) if b == 0 else u512[uniform_indices(512, b)] for b in b_slim]
        bad_idxs[0] = u512[:256]  # covers only first half of video
        with self.assertRaises(ValueError):
            d.verify_temporal_grid_coverage(bad_idxs, b_slim, n_vis, "u512_slim12_uni")

        # Stratified E2E bench picker
        meta = {f"s{i}": 600 for i in range(10)}
        meta.update({f"l{i}": 3600 for i in range(10)})
        picked = d.select_e2e_bench_videos(meta, n_videos=4, seed=78)
        self.assertEqual(picked, d.select_e2e_bench_videos(meta, n_videos=4, seed=78))
        self.assertEqual(sum(1 for v in picked if meta[v] == 600), 2)
        self.assertEqual(sum(1 for v in picked if meta[v] == 3600), 2)

    def test_four_route_decision_gate_and_smoke_disable(self):
        # 1) u512_slim12_pareto_dominant
        def dom_fn(vid, qi, s, arm):
            if arm in ("uniform_512_kv", "u512_inflight16", "u512_slim12_uni", "u512_slim12_attn", "kv_inflight16_slim_grid_512"):
                return True, 2.0
            return False, 2.0

        sum_dom = c78.summarize([_make_synthetic_case(f"v{i:02d}", score_fn=dom_fn) for i in range(16)], is_smoke=False)
        self.assertEqual(sum_dom["decision_diagnostics"]["route"], "u512_slim12_pareto_dominant")

        # 2) orig_slim12_saliency_needed
        def orig_fn(vid, qi, s, arm):
            return (arm in ("uniform_512_kv", "kv_inflight16_slim_grid_512")), 2.0

        sum_orig = c78.summarize([_make_synthetic_case(f"v{i:02d}", score_fn=orig_fn) for i in range(16)], is_smoke=False)
        self.assertEqual(sum_orig["decision_diagnostics"]["route"], "orig_slim12_saliency_needed")

        # 3) u512_early_exit_savings_only
        def ee_fn(vid, qi, s, arm):
            return (arm in ("uniform_512_kv", "u512_inflight16", "kv_inflight16_slim_grid_512")), 2.0

        sum_ee = c78.summarize([_make_synthetic_case(f"v{i:02d}", score_fn=ee_fn) for i in range(16)], is_smoke=False)
        # Note: orig_slim12 also wins here -> orig_slim12_saliency_needed; flip orig off to hit early_exit route
        def ee_only_fn(vid, qi, s, arm):
            return (arm in ("uniform_512_kv", "u512_inflight16")), 2.0

        sum_ee_only = c78.summarize([_make_synthetic_case(f"v{i:02d}", score_fn=ee_only_fn) for i in range(16)], is_smoke=False)
        self.assertEqual(sum_ee_only["decision_diagnostics"]["route"], "u512_early_exit_savings_only")
        self.assertEqual(sum_ee["decision_diagnostics"]["route"], "orig_slim12_saliency_needed")

        # 4) stop_l0_slim12
        def stop_fn(vid, qi, s, arm):
            return (arm == "uniform_512_kv"), 2.0

        sum_stop = c78.summarize([_make_synthetic_case(f"v{i:02d}", score_fn=stop_fn) for i in range(16)], is_smoke=False)
        self.assertEqual(sum_stop["decision_diagnostics"]["route"], "stop_l0_slim12")

        # 5) smoke_only
        sum_smoke = c78.summarize([_make_synthetic_case("v00", score_fn=dom_fn)], is_smoke=True)
        self.assertEqual(sum_smoke["decision_diagnostics"]["route"], "smoke_only")

    def test_audit_e2e_analyze_and_tamper_rejection(self):
        cases = [_make_synthetic_case(f"v{i:02d}", q_opts=(4, 5) if i % 2 == 0 else (5,)) for i in range(10)]
        e2e = _make_synthetic_e2e([c["video"] for c in cases[:2]], rounds=2)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(
                status="formal_longvideobench_c78",
                is_smoke=False,
                targets=[c["video"] for c in cases],
                arms=list(d.ARMS),
                manifest_sha256="abc123",
                model="mock",
                gpu="mock",
                commit="c78test",
            )
            (out / "run.json").write_text(json.dumps(meta), encoding="utf-8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf-8")
            (out / "e2e_benchmark.json").write_text(json.dumps(e2e), encoding="utf-8")
            summary = c78.summarize(cases, e2e_benchmark=e2e, is_smoke=False)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            self.assertEqual(c78.audit(out), summary)
            md_path = out / "C78_REPORT.md"
            c78_analyze.analyze(out, out_md=md_path)
            txt = md_path.read_text(encoding="utf-8")
            self.assertIn("独立端到端", txt)
            self.assertIn("route", txt)

            orig = (out / "case_v00.json").read_bytes()
            # Tamper 1: grid coverage mismatch on uniform_220_kv
            bad = json.loads(orig)
            bad["banks"]["uniform_220_kv"]["per_layer_grids_covered"][0] = 200
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                c78.audit(out)

            # Tamper 2: e2e_benchmark.json summary tampered
            (out / "case_v00.json").write_bytes(orig)
            bad_e2e = json.loads((out / "e2e_benchmark.json").read_bytes())
            bad_e2e["arms"]["uniform_512_kv"]["e2e_total_1q_ms"]["median"] = 1.0
            (out / "e2e_benchmark.json").write_text(json.dumps(bad_e2e), encoding="utf-8")
            with self.assertRaises(ValueError):
                c78.audit(out)

    @unittest.skipUnless(C77_ARCHIVE.is_file(), "C77 archive not present")
    def test_real_c77_archive_dual_anchor_alignment_and_cross_path_audit(self):
        _, ref_cases = c74._load_cases_from_source(C77_ARCHIVE)
        self.assertEqual(len(ref_cases), 180)
        cases = []
        for rc in ref_cases[:12]:
            vid = str(rc["video"])
            n_vis = int(rc["n"])
            v_start = int(rc["v_start"])
            banks = {}
            for arm in d.ARMS:
                if arm in d.C77_OVERLAP_ARMS:
                    rb = rc["banks"][arm]
                    cov = list(rb["per_layer_grids_covered"])
                    banks[arm] = dict(
                        mask_hash=rb["mask_hash"],
                        per_layer_visual_tokens=rb["per_layer_visual_tokens"],
                        per_layer_grids_covered=cov,
                        min_active_grids_covered=256,
                        visual_layer_tokens=int(rb["visual_layer_tokens"]),
                        visual_kv_bytes=int(rb["visual_kv_bytes"]),
                        total_kv_bytes=int(rb["total_kv_bytes"]),
                        select_ms=0.2,
                        write_ms=60.0,
                        score_ms=0.0,
                        slice_ms=0.0,
                        evict_ms=0.2,
                        peak_gpu_write_alloc_mib=16100.0,
                        peak_gpu_write_reserved_mib=16800.0,
                    )
                else:
                    budgets = d.layer_budgets(arm, num_layers=28, n_vis=n_vis)
                    vtok = sum(budgets)
                    cov = d.expected_per_layer_grid_coverage(arm, num_layers=28, n_vis=n_vis)
                    banks[arm] = dict(
                        mask_hash=f"mh_{arm}",
                        per_layer_visual_tokens=budgets,
                        per_layer_grids_covered=cov,
                        min_active_grids_covered=int(min(c for c, b in zip(cov, budgets) if b > 0)),
                        visual_layer_tokens=vtok,
                        visual_kv_bytes=vtok * 1024,
                        total_kv_bytes=(vtok + 28 * (v_start + 1)) * 1024,
                        select_ms=0.3,
                        write_ms=45.0,
                        score_ms=0.0,
                        slice_ms=0.5,
                        evict_ms=0.8,
                        peak_gpu_write_alloc_mib=16100.0,
                        peak_gpu_write_reserved_mib=16800.0,
                    )
            u512_rows = [r for r in rc["rows"] if r["arm"] == "uniform_512_kv"]
            rows = []
            for arm in d.ARMS:
                src_rows = [r for r in rc["rows"] if r["arm"] == arm] if arm in d.C77_OVERLAP_ARMS else u512_rows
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
                    measured_shared=dict(encode_s=2.8, peak_gpu_encode_alloc_mib=18500.0, peak_gpu_encode_reserved_mib=20000.0),
                    banks=banks,
                    rows=rows,
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(status="formal_longvideobench_c78", is_smoke=False, targets=[c["video"] for c in cases], arms=list(d.ARMS))
            (out / "run.json").write_text(json.dumps(meta), encoding="utf-8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf-8")
            summary = c78.summarize(cases, is_smoke=False)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            # Simulate remote c77_ref path in saved c77_alignment.json -> cross-path audit must still pass
            al = c78.compare_with_c77(out, C77_ARCHIVE, strict_logits=True)
            al["c77_ref"] = "/root/autodl-tmp/outputs/c77_joint_reduction_gate_474328399399.tar.gz"
            (out / "c77_alignment.json").write_text(json.dumps(al), encoding="utf-8")
            c78.audit(out, c77_ref=C77_ARCHIVE, strict_c77_logits=True)

    @unittest.skipUnless(C78_ARCHIVE.is_file() and C77_ARCHIVE.is_file(), "C78 or C77 archive not present")
    def test_real_c78_archive_strict_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(C78_ARCHIVE, "r:gz") as tf:
                tf.extractall(tmp)
            root = Path(tmp) / "c78_uniform_slim_pareto_c47daf4d8239"
            lines = [ln.strip() for ln in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 188)
            for ln in lines:
                digest, rel = ln.split()
                self.assertEqual(hashlib.sha256((root / rel).read_bytes()).hexdigest(), digest, rel)

            summary = c78.audit(root, c77_ref=C77_ARCHIVE, strict_c77_logits=True)
            self.assertEqual(summary["decision_diagnostics"]["route"], "stop_l0_slim12")
            align = c78.compare_with_c77(root, C77_ARCHIVE, strict_logits=True)
            for arm in d.C77_OVERLAP_ARMS:
                self.assertEqual(align["arms"][arm]["max_abs_logit_diff"], 0.0)
                self.assertEqual(align["arms"][arm]["prediction_flips"], 0)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestC78Torch(unittest.TestCase):
    def test_u512_local_slice_global_coverage_and_kv_bytes(self):
        import torch
        from research.visual_memory import c73

        v_start, n_vis = 15, 2048
        u512 = uniform_indices(n_vis, 512)
        k_sub = torch.zeros((1, 4, v_start + 512 + 1, 8), dtype=torch.bfloat16)
        v_sub = torch.zeros((1, 4, v_start + 512 + 1, 8), dtype=torch.bfloat16)
        for arm in ("u512_inflight16", "u512_slim12_uni", "u512_flip12_uni", "u512_uni28_12m"):
            budgets = d.layer_budgets(arm, num_layers=28, n_vis=n_vis)
            local_idxs = [
                np.empty(0, dtype=np.int64) if b == 0 else uniform_indices(512, b)
                for b in budgets
            ]
            global_idxs = [np.empty(0, dtype=np.int64) if len(li) == 0 else u512[li] for li in local_idxs]
            d.verify_temporal_grid_coverage(global_idxs, budgets, n_vis, arm)
            kv_list = [c73._slice_layer_kv(k_sub, v_sub, v_start, v_start + 512, li) for li in local_idxs]
            vt, vb, _ = c73._kv_stats(kv_list, v_start)
            self.assertEqual(vt, sum(budgets))
            self.assertEqual(vb, vt * 4 * 8 * 2 * 2)


if __name__ == "__main__":
    unittest.main()
