import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.visual_memory import (
    c75_design,
    c76,
    c76_analyze,
    c76_data as data76,
    c76_design as d,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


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
        budgets = d.layer_budgets(arm, num_layers=28, base_budget=512, n_vis=n_vis)
        vtok = sum(budgets)
        vbytes = vtok * 1024
        tbytes = (vtok + 28 * (v_start + 1)) * 1024
        cov = [256 if b >= 256 else (b if b > 0 else 0) for b in budgets]
        banks[arm] = dict(
            mask_hash=f"mh_{arm}",
            per_layer_visual_tokens=budgets,
            per_layer_grids_covered=cov,
            min_grids_covered=int(min(cov)),
            visual_layer_tokens=vtok,
            visual_kv_bytes=vbytes,
            total_kv_bytes=tbytes,
            select_ms=10.0 if arm != "full_kv" else 0.0,
            slice_ms=1.5 if arm != "full_kv" else 0.0,
            evict_ms=11.5 if arm != "full_kv" else 0.0,
            peak_gpu_slice_alloc_mib=500.0 if arm != "full_kv" else 0.0,
            peak_gpu_slice_reserved_mib=600.0 if arm != "full_kv" else 0.0,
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
                    correct, mv = (arm in ("full_kv", "kv_uni28_grid_512"), 2.0)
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
                        read_ms=26.0,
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


class TestC76Design(unittest.TestCase):
    def test_23_arms_budgets_and_multisets(self):
        self.assertEqual(len(d.ARMS), 23)
        self.assertEqual(len(d.BOUNDED_KV_ARMS), 22)
        self.assertEqual(len(d.FULL_COVERAGE_ARMS), 8)
        self.assertEqual(len(d.ATT256_ARMS), 7)
        self.assertEqual(len(d.ATT128_ARMS), 7)
        self.assertEqual(len(d.DROP0_ARMS), 7)
        self.assertEqual(d.layer_budgets("kv_uni28_grid_512"), [512] * 28)

        for g, grp in enumerate(d.LAYER_GROUPS):
            b256 = d.layer_budgets(f"kv_att256_g{g}_512")
            self.assertEqual(sum(b256), 14336)
            self.assertEqual(sorted(b256), d.expected_multiset("att256"))
            self.assertTrue(all(b256[i] == 256 for i in grp))
            self.assertTrue(all(b >= 256 for b in b256))

            # Exact parity with C75 for att128 and drop0
            self.assertEqual(
                d.layer_budgets(f"kv_att128_g{g}_512"),
                c75_design.layer_budgets(f"kv_att128_g{g}_512"),
            )
            self.assertEqual(
                d.layer_budgets(f"kv_drop0_g{g}_512"),
                c75_design.layer_budgets(f"kv_drop0_g{g}_512"),
            )

    def test_temporal_grid_coverage_enforcement(self):
        n_vis = 256 * 60
        scores = np.random.default_rng(76).random(n_vis)

        # Full coverage for uni28 and att256 (budget >= 256)
        for arm in ("kv_uni28_grid_512", "kv_att256_g3_512"):
            budgets = d.layer_budgets(arm, n_vis=n_vis)
            idxs = [d.select_grid_balanced(scores, b, num_grids=256) for b in budgets]
            cov = d.verify_temporal_grid_coverage(idxs, n_vis, arm, num_grids=256)
            self.assertEqual(cov, [256] * 28)

        # Confounded drop in att128 (<256 merges bins) and drop0 (0)
        b128 = d.layer_budgets("kv_att128_g3_512", n_vis=n_vis)
        idx128 = [d.select_grid_balanced(scores, b, num_grids=256) for b in b128]
        cov128 = d.verify_temporal_grid_coverage(idx128, n_vis, "kv_att128_g3_512", num_grids=256)
        self.assertTrue(all(cov128[i] == 128 for i in d.LAYER_GROUPS[3]))

        b0 = d.layer_budgets("kv_drop0_g3_512", n_vis=n_vis)
        idx0 = [d.select_grid_balanced(scores, b, num_grids=256) for b in b0]
        cov0 = d.verify_temporal_grid_coverage(idx0, n_vis, "kv_drop0_g3_512", num_grids=256)
        self.assertTrue(all(cov0[i] == 0 for i in d.LAYER_GROUPS[3]))

        # Tampering an att256 layer to miss one grid must raise ValueError
        bad_idxs = [d.select_grid_balanced(scores, b, num_grids=256) for b in d.layer_budgets("kv_att256_g3_512", n_vis=n_vis)]
        bad_idxs[12] = np.arange(256, dtype=np.int64)  # only grids 0..4
        with self.assertRaises(ValueError):
            d.verify_temporal_grid_coverage(bad_idxs, n_vis, "kv_att256_g3_512", num_grids=256)

    def test_variable_k_prompts_permutations_and_credit(self):
        for k in (3, 4, 5):
            opts = [f"option_{i}" for i in range(k)]
            p_text = d.build_mcqa_prompt_k("What happened?", opts)
            self.assertIn(d.format_letters_prose(d.ALL_LETTERS[:k]), p_text)
            perms = d.build_cyclic_option_permutations_k(opts, answer_idx=k - 1)
            self.assertEqual(len(perms), k)
            # Answer lands in every slot exactly once across K cyclic shifts
            self.assertEqual(sorted(p["answer_idx"] for p in perms), list(range(k)))
            for p in perms:
                expected_text = f"option_{k - 1}"
                self.assertTrue(p["options"][p["answer_idx"]].endswith(expected_text))

        # Exact tie handling on 5-way logits
        tf, sc, ac = d.credit_k([1.0, 2.0, 2.0, 0.5, 0.0], gt=2)
        self.assertAlmostEqual(tf, 0.5)
        self.assertEqual(sc, 0)
        self.assertEqual(ac, 0)
        self.assertAlmostEqual(d.margin_k([1.0, 2.0, 2.0, 0.5, 0.0], gt=2), 0.0)

        # Unique winner
        tf, sc, ac = d.credit_k([0.0, 0.0, 3.0, 1.0, 0.0], gt=2)
        self.assertEqual((tf, sc, ac), (1.0, 1, 1))
        self.assertAlmostEqual(d.margin_k([0.0, 0.0, 3.0, 1.0, 0.0], gt=2), 2.0)

    def test_filter_and_stratified_cohort_and_manifest_sha(self):
        excluded = {"VMME_01"}
        raw = [
            # Eligible 5-opt dg=600
            dict(video_id="V1", id="V1_0", video_path="V1.mp4", question="What color is the car?",
                 candidates=["a", "b", "c", "d", "e"], correct_choice=2, duration_group=600,
                 duration=300.0, question_category="S2O", topic_category="T1"),
            # Eligible 3-opt dg=600
            dict(video_id="V2", id="V2_0", video_path="V2.mp4", question="Who appears first?",
                 candidates=["White", "Black", "Asian"], correct_choice=1, duration_group=600,
                 duration=400.0, question_category="O3O", topic_category="T1"),
            # Eligible 4-opt dg=3600
            dict(video_id="V3", id="V3_0", video_path="V3.mp4", question="What happened next?",
                 candidates=["a", "b", "c", "d"], correct_choice=0, duration_group=3600,
                 duration=1200.0, question_category="E3E", topic_category="T2"),
            # Eligible dg=3600
            dict(video_id="V4", id="V4_0", video_path="V4.mp4", question="Where is the dog?",
                 candidates=["a", "b", "c", "d", "e"], correct_choice=4, duration_group=3600,
                 duration=1500.0, question_category="S2E", topic_category="T2"),
            # Excluded: short duration
            dict(video_id="VS", id="VS_0", video_path="VS.mp4", question="Q?",
                 candidates=["a", "b", "c", "d"], correct_choice=0, duration_group=60,
                 duration=30.0, question_category="S2E"),
            # Excluded: Video-MME overlap
            dict(video_id="VMME_01", id="VMME_01_0", video_path="VMME_01.mp4", question="Q?",
                 candidates=["a", "b", "c", "d"], correct_choice=0, duration_group=600,
                 duration=300.0, question_category="S2E"),
            # Excluded: T* category
            dict(video_id="VT", id="VT_0", video_path="VT.mp4", question="What happens?",
                 candidates=["a", "b", "c", "d"], correct_choice=0, duration_group=600,
                 duration=300.0, question_category="TOS"),
            # Excluded: subtitle keyword in visual category
            dict(video_id="VKW", id="VKW_0", video_path="VKW.mp4", question="After the subtitle appears?",
                 candidates=["a", "b", "c", "d"], correct_choice=0, duration_group=600,
                 duration=300.0, question_category="E3E"),
            # Excluded: malformed correct_choice
            dict(video_id="VBAD", id="VBAD_0", video_path="VBAD.mp4", question="Q?",
                 candidates=["a", "b", "c"], correct_choice=3, duration_group=600,
                 duration=300.0, question_category="S2E"),
        ]
        elig, audit_info = data76.filter_longvideobench_val(raw, excluded)
        self.assertEqual(set(elig.keys()), {"V1", "V2", "V3", "V4"})
        self.assertEqual(audit_info["counts"]["excluded_short_duration"], 1)
        self.assertEqual(audit_info["counts"]["excluded_videomme_overlap"], 1)
        self.assertEqual(audit_info["counts"]["excluded_subtitle_t_category"], 1)
        self.assertEqual(audit_info["counts"]["excluded_subtitle_keyword"], 1)
        self.assertEqual(audit_info["counts"]["excluded_malformed"], 1)

        p1, b1, q1 = data76.select_stratified_cohort(elig, target_videos=2, seed=76)
        p2, b2, q2 = data76.select_stratified_cohort(elig, target_videos=2, seed=76)
        self.assertEqual((p1, b1, q1), (p2, b2, q2))
        self.assertEqual(q1, {"600": 1, "3600": 1})
        self.assertEqual(len(p1["600"]) + len(b1["600"]), 2)

        # Manifest SHA-256 verification
        with tempfile.TemporaryDirectory() as tmp:
            mp = Path(tmp) / "manifest.jsonl"
            row = dict(elig["V1"][0], frame_paths=[f"f_{i}.jpg" for i in range(512)])
            payload = json.dumps(row) + "\n"
            mp.write_text(payload, encoding="utf-8")
            sha = hashlib.sha256(mp.read_bytes()).hexdigest()
            (Path(tmp) / "manifest.sha256").write_text(f"{sha}  manifest.jsonl\n", encoding="utf-8")
            groups, got_sha = data76.load_frozen_manifest(mp, require_frames=False)
            self.assertEqual(got_sha, sha)
            self.assertEqual(set(groups.keys()), {"V1"})
            # Tamper must fail
            mp.write_text(payload + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                data76.load_frozen_manifest(mp, require_frames=False)

    def test_power_analysis_on_c75_archive(self):
        c75_tar = (
            Path(__file__).resolve().parents[1]
            / "research/results/baselines_2026/c75_kv_layer_sensitivity_bb5f7dc3a03e.tar.gz"
        )
        if not c75_tar.is_file():
            self.skipTest("C75 archive not present")
        pw = d.compute_c75_power_analysis(c75_tar)
        self.assertEqual(pw["n_c75_videos"], 32)
        g3_s = pw["contrasts"]["att128_G3_vs_L0_7"]["mde_table"]["3.0pp"]["power_at_n"]["180"]
        g3_d = pw["contrasts"]["att128_G3_vs_L20_27"]["mde_table"]["3.0pp"]["power_at_n"]["180"]
        self.assertGreaterEqual(g3_s["q_adj"], 0.80)
        self.assertGreaterEqual(g3_d["q_adj"], 0.80)

    def test_summarize_audit_analyze_and_tamper_rejection(self):
        def score_fn(vid, qi, s, arm):
            # Strong G3 trough across all 3 tracks -> primary_att256_g3_confirmed=True
            if arm in ("full_kv", "kv_uni28_grid_512"):
                return True, 2.0
            if arm.endswith("_g3_512"):
                return False, 2.0
            if arm.endswith("_g2_512"):
                return (qi % 2 == 0), 1.5
            return True, 1.8

        # Unequal question counts & mixed option counts (3, 4, 5)
        cases = [
            _make_synthetic_case(
                f"v{i:02d}",
                dg=600 if i < 6 else 3600,
                q_opts=(3, 4, 5) if i % 3 == 0 else ((5,) if i % 3 == 1 else (4, 5)),
                score_fn=score_fn,
            )
            for i in range(12)
        ]
        c75_tar = (
            Path(__file__).resolve().parents[1]
            / "research/results/baselines_2026/c75_kv_layer_sensitivity_bb5f7dc3a03e.tar.gz"
        )
        c75_ref = c75_tar if c75_tar.is_file() else None

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            meta = dict(
                status="formal_longvideobench",
                is_smoke=False,
                targets=[c["video"] for c in cases],
                arms=list(d.ARMS),
                manifest_sha256="abc123",
                model="mock",
                gpu="mock",
                commit="c76test",
            )
            (out / "run.json").write_text(json.dumps(meta), encoding="utf-8")
            for c in cases:
                (out / f"case_{c['video']}.json").write_text(json.dumps(c), encoding="utf-8")
            summary = c76.summarize(cases, c75_ref=c75_ref, is_smoke=False)
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            verified = c76.audit(out, c75_ref=c75_ref)
            self.assertEqual(verified, summary)
            self.assertTrue(summary["decision_diagnostics"]["primary_att256_g3_confirmed"])
            self.assertTrue(summary["decision_diagnostics"]["ready_for_cross_model_c77"])
            self.assertAlmostEqual(summary["stability"]["att256"]["tie"]["p_g3_most_sensitive"], 1.0)
            if c75_ref is not None:
                self.assertIn("c76_vs_c75_att128", summary["cross_dataset_spearman"])

            # Verify smoke mode disables confirmatory decisions
            smoke_sum = c76.summarize(cases[:2], is_smoke=True)
            self.assertFalse(smoke_sum["decision_diagnostics"]["confirmatory_allowed"])
            self.assertFalse(smoke_sum["decision_diagnostics"]["primary_att256_g3_confirmed"])

            # Verify offline report generator
            md_path = out / "C76_REPORT.md"
            c76_analyze.analyze(out, c75_ref=c75_ref, out_md=md_path)
            self.assertTrue(md_path.is_file())
            self.assertIn("primary_att256_g3_confirmed", md_path.read_text(encoding="utf-8"))

            # Tamper 1: grid coverage violation on att256
            orig = (out / "case_v00.json").read_bytes()
            bad = json.loads(orig)
            bad["banks"]["kv_att256_g3_512"]["per_layer_grids_covered"][12] = 200
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                c76.audit(out, c75_ref=c75_ref)

            # Tamper 2: budget sum mismatch
            bad = json.loads(orig)
            bad["banks"]["kv_att256_g0_512"]["visual_layer_tokens"] = 14335
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                c76.audit(out, c75_ref=c75_ref)

            # Tamper 3: non-finite logit
            bad = json.loads(orig)
            bad["rows"][0]["logits"][0] = float("nan")
            (out / "case_v00.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                c76.audit(out, c75_ref=c75_ref)

            # Tamper 4: summary mismatch
            (out / "case_v00.json").write_bytes(orig)
            bad_s = json.loads((out / "summary.json").read_bytes())
            bad_s["budget"] = 256
            (out / "summary.json").write_text(json.dumps(bad_s), encoding="utf-8")
            with self.assertRaises(ValueError):
                c76.audit(out, c75_ref=c75_ref)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestC76Torch(unittest.TestCase):
    def test_kv_slice_stats_equal_across_all_22_bounded_arms(self):
        import torch
        from research.visual_memory import c73

        v_start, n_vis = 15, 2048
        v_end = v_start + n_vis
        k_full = torch.zeros((1, 4, v_end + 1, 8), dtype=torch.bfloat16)
        v_full = torch.zeros((1, 4, v_end + 1, 8), dtype=torch.bfloat16)
        scores = np.linspace(0.0, 1.0, n_vis, dtype=np.float64)

        stats_seen = set()
        for arm in d.BOUNDED_KV_ARMS:
            budgets = d.layer_budgets(arm, num_layers=28, base_budget=512, n_vis=n_vis)
            idxs = [d.select_grid_balanced(scores, b, num_grids=256) for b in budgets]
            d.verify_temporal_grid_coverage(idxs, n_vis, arm, num_grids=256)
            kv_list = [c73._slice_layer_kv(k_full, v_full, v_start, v_end, idx) for idx in idxs]
            stats_seen.add(c73._kv_stats(kv_list, v_start))
        self.assertEqual(len(stats_seen), 1)
        vt, vb, tb = next(iter(stats_seen))
        self.assertEqual(vt, d.TOTAL_LAYER_BUDGET)
        self.assertGreater(vb, 0)
        self.assertGreater(tb, vb)


if __name__ == "__main__":
    unittest.main()
