"""Unit tests for Causal-TDE, Open-Set GLA calibration, leakage guards, and optional PyTorch losses."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "methods"))
sys.path.insert(0, str(ROOT / "research" / "eval"))
sys.path.insert(0, str(ROOT / "research" / "data"))

from causal_tde import CausalTDEConfig, compose_counterfactual_context, compute_tde_logits, extract_three_views
from collect_train import verify_disjoint
from gla_calibrator import (
    GLAConfig,
    apply_gla,
    compute_knownness,
    cross_validate_gla,
    estimate_unsupervised_prior,
    fit_source_gla_calibrator,
    predict_open_set,
    rcps_binomial_ucb,
)
from prepare_hf_train import ARTICLE_TYPE_MAP, DEFAULT_LIMITS
from report import evaluate
from run_b32_v2_cloud import adapter_path, load_and_validate_manifest
from research.train.split import grouped_validation_ids, unique_calibration_ids

HAS_TORCH = importlib.util.find_spec("torch") is not None


class CausalTDETests(unittest.TestCase):
    def test_v2_cloud_manifest_and_adapter_paths(self):
        manifest = ROOT / "research" / "data" / "manifests" / "rely-diag-v2.csv"
        rows = load_and_validate_manifest(manifest)
        self.assertEqual(len(rows), 341)
        self.assertEqual(
            adapter_path("/runs", 42),
            Path("/runs/s42-unique-calibration-vyq6vsy9/causal_gla_adapter.npz"),
        )
        self.assertEqual(
            adapter_path("/runs", 123),
            Path("/runs/seeds-123-2026-6G7Ogw/b32-v2-s123/causal_gla_adapter.npz"),
        )

    def test_calibration_counts_unique_images_without_changing_holdout(self):
        rows = [dict(id="train", sha256="a"), dict(id="v1", sha256="b"),
                dict(id="v2", sha256="b"), dict(id="v3", sha256="c")]
        held = {"v1", "v2", "v3"}
        self.assertEqual(unique_calibration_ids(rows, held), {"v1", "v3"})
        self.assertEqual(held, {"v1", "v2", "v3"})
        self.assertEqual(unique_calibration_ids(rows, set()), set())

    def test_validation_split_keeps_duplicate_images_together(self):
        rows = []
        for label in ("top", "pants"):
            for index in range(10):
                image_sha = f"{label}-{index}"
                rows.append({
                    "id": f"{label}-{index}-a",
                    "sha256": image_sha,
                    "label": label,
                    "domain": "clean",
                })
                if index == 0:
                    rows.append({
                        "id": f"{label}-{index}-b",
                        "sha256": image_sha,
                        "label": label,
                        "domain": "clean",
                    })

        for seed in (42, 123, 2026):
            held_out = grouped_validation_ids(rows, val_ratio=0.2, seed=seed)
            train_sha = {row["sha256"] for row in rows if row["id"] not in held_out}
            validation_sha = {row["sha256"] for row in rows if row["id"] in held_out}
            self.assertFalse(train_sha & validation_sha)
            for image_sha in {row["sha256"] for row in rows}:
                members = [row["id"] for row in rows if row["sha256"] == image_sha]
                self.assertIn(sum(item_id in held_out for item_id in members), (0, len(members)))

    def test_validation_split_rejects_conflicting_duplicate_metadata(self):
        rows = [
            {"id": "a", "sha256": "same", "label": "top", "domain": "clean"},
            {"id": "b", "sha256": "same", "label": "pants", "domain": "clean"},
        ]
        with self.assertRaisesRegex(ValueError, "conflicting label/domain"):
            grouped_validation_ids(rows, val_ratio=0.2, seed=42)

    def test_three_views_fallback_on_unreliable_mask(self):
        img = Image.new("RGBA", (64, 64), (200, 200, 200, 255))
        _, _, _, reliable_empty, area_empty = extract_three_views(img, mask_fn=lambda _: np.zeros((64, 64), dtype=bool))
        self.assertFalse(reliable_empty)
        self.assertAlmostEqual(area_empty, 0.0)

        _, _, _, reliable_full, area_full = extract_three_views(img, mask_fn=lambda _: np.ones((64, 64), dtype=bool))
        self.assertFalse(reliable_full)
        self.assertAlmostEqual(area_full, 1.0)

    def test_three_views_valid_mask_crops_foreground(self):
        arr = np.full((80, 80, 3), 240, dtype=np.uint8)
        arr[20:60, 25:55] = [30, 80, 180]
        img = Image.fromarray(arr).convert("RGBA")

        def box_mask(_):
            m = np.zeros((80, 80), dtype=bool)
            m[20:60, 25:55] = True
            return m

        rgb, fg, ctx, reliable, area = extract_three_views(img, mask_fn=box_mask)
        self.assertTrue(reliable)
        self.assertGreater(area, 0.1)
        self.assertLess(fg.size[0], rgb.size[0])
        self.assertEqual(ctx.size, rgb.size)

    def test_tde_logits_subtract_centered_context_and_fallback(self):
        cfg = CausalTDEConfig(alpha=0.5, beta=0.5, logit_scale=10.0)
        cf = [0.2, 0.1, 0.1]
        cfg_v = [0.4, 0.1, 0.1]
        cc = [0.1, 0.4, 0.1]  # context spurs class 1
        z_tde = compute_tde_logits(cf, cfg_v, cc, fg_reliable=True, config=cfg)
        self.assertGreater(z_tde[0], z_tde[1])
        # Unreliable fallback returns pure full logits
        z_fb = compute_tde_logits(cf, cfg_v, cc, fg_reliable=False, config=cfg)
        np.testing.assert_allclose(z_fb, np.array(cf) * 10.0)

    def test_counterfactual_context_compositing_changes_background(self):
        arr = np.full((80, 80, 3), 250, dtype=np.uint8)
        arr[20:60, 25:55] = [20, 40, 200]
        img = Image.fromarray(arr).convert("RGBA")

        def box_mask(_):
            m = np.zeros((80, 80), dtype=bool)
            m[20:60, 25:55] = True
            return m

        ccc, bg = compose_counterfactual_context(img, mask_fn=box_mask, rng=np.random.default_rng(3), canvas_size=96)
        self.assertEqual(ccc.size, (96, 96))
        self.assertEqual(bg.size, (96, 96))
        # Cluttered composite differs substantially from pure white studio background
        self.assertGreater(float(np.abs(np.asarray(ccc, float) - 250.0).mean()), 15.0)


class GLACalibratorTests(unittest.TestCase):
    def test_gla_reduces_dominant_prior_class(self):
        z = np.array([[2.0, 2.0, 2.0]])
        prior = np.array([0.7, 0.2, 0.1])
        _, probs = apply_gla(z, prior=prior, temperature=1.0, gamma=1.0)
        self.assertLess(probs[0, 0], probs[0, 2])
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)

    def test_unsupervised_prior_sums_to_one(self):
        z = np.array([[5.0, 1.0, 0.5], [4.0, 1.0, 0.5], [0.5, 4.0, 1.0]])
        p = estimate_unsupervised_prior(z)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
        self.assertGreater(p[0], p[2])

    def test_oof_cv_runs_without_leakage_and_returns_valid_probs(self):
        rng = np.random.default_rng(7)
        classes = ["top", "pants", "ring"]
        z_known, z_other, labels, domains = [], [], [], []
        for idx, c in enumerate(classes):
            for dom in ("clean", "context"):
                for _ in range(10):
                    v = rng.normal(0.0, 0.5, size=3)
                    v[idx] += 3.5 if dom == "clean" else 2.5
                    z_known.append(v)
                    z_other.append(float(rng.normal(0.5, 0.3)))
                    labels.append(c)
                    domains.append(dom)
        for _ in range(20):
            z_known.append(rng.normal(0.0, 0.4, size=3))
            z_other.append(float(rng.normal(3.0, 0.3)))
            labels.append("other")
            domains.append("near-ood")

        oof = cross_validate_gla(np.array(z_known), np.array(z_other), labels, domains, classes, n_splits=5, seed=0)
        self.assertEqual(len(oof["decisions"]), len(labels))
        np.testing.assert_allclose(oof["probs"].sum(axis=1), np.ones(len(labels)), atol=1e-6)
        self.assertTrue(np.all((oof["knownness"] >= 0.0) & (oof["knownness"] <= 1.0)))

    def test_report_backwards_compatible_with_probs_and_knownness(self):
        records = [
            {
                "id": "a1", "domain": "clean", "label": "top", "decision": "top",
                "cos": {"top": 0.28, "ring": 0.21, "other": 0.19},
                "probs": {"top": 0.85, "ring": 0.15}, "knownness": 0.91, "latency_ms": 25.0,
            },
            {
                "id": "o1", "domain": "near-ood", "label": "other", "decision": "other",
                "cos": {"top": 0.22, "ring": 0.21, "other": 0.24},
                "probs": {"top": 0.55, "ring": 0.45}, "knownness": 0.25, "latency_ms": 26.0,
            },
        ]
        m, _ = evaluate(records)
        self.assertIn("auroc_knownness", m["threshold_free"])
        self.assertAlmostEqual(m["threshold_free"]["auroc_knownness"], 1.0)

    def test_product_classifier_gla_ens_parity_with_calibrator(self):
        from product_vision import PROMPTS, ProductClassifier, unit

        clf = ProductClassifier(Path("."))
        rng = np.random.default_rng(11)
        n_prompts = sum(len(v) for v in PROMPTS.values())
        clf.text = unit(rng.normal(size=(n_prompts, 16))).astype(np.float32)
        emb = unit(rng.normal(size=(1, 16))).astype(np.float32)
        clf.adapter = {
            "w1": np.zeros((4, 16), dtype=np.float32),
            "b1": np.zeros((4,), dtype=np.float32),
            "w2": np.zeros((16, 4), dtype=np.float32),
            "b2": np.zeros((16,), dtype=np.float32),
            "res_scale": np.array(0.1, dtype=np.float32),
            "logit_scale": np.array(100.0, dtype=np.float32),
            "gamma_src": np.array(0.0, dtype=np.float32),
            "gamma_zs": np.array(0.0, dtype=np.float32),
            "lambda_zs": np.array(1.0, dtype=np.float32),
            "temperature": np.array(1.35, dtype=np.float32),
            "w_msp": np.array(0.6, dtype=np.float32),
            "energy_temp": np.array(1.5, dtype=np.float32),
            "tau_ood": np.array(0.0, dtype=np.float32),
            "min_margin": np.array(0.0, dtype=np.float32),
        }
        cat, probs_dict, kn = clf._gla_ens_predict(emb)
        known = [c for c in PROMPTS if c != "other"]
        cos = clf._group_scores(emb)
        z_k = (100.0 * cos[:len(known)])[None, :]
        z_o = np.array([100.0 * cos[len(known)]])
        dec, probs_ref, kn_ref, _ = predict_open_set(
            z_k, z_o, known, prior=None,
            config=GLAConfig(temperature=1.35, gamma=0.0, w_msp=0.6, energy_temp=1.5, tau_ood=0.0, min_margin=0.0),
        )
        self.assertEqual(cat, str(dec[0]))
        self.assertAlmostEqual(kn, float(kn_ref[0]), places=5)
        for idx, k in enumerate(known):
            self.assertAlmostEqual(probs_dict[k], float(probs_ref[0, idx]), places=5)

    def test_source_rcps_calibrator_respects_binomial_bound(self):
        self.assertLessEqual(rcps_binomial_ucb(15, 400, delta=0.05), 0.06)
        self.assertGreater(rcps_binomial_ucb(16, 400, delta=0.05), 0.06)

        rng = np.random.default_rng(13)
        classes = ["top", "pants", "ring"]
        zk, zo, labels, domains = [], [], [], []
        for idx, c in enumerate(classes):
            for _ in range(40):
                v = rng.normal(0.0, 0.4, size=3)
                v[idx] += 4.0
                zk.append(v)
                zo.append(float(rng.normal(0.5, 0.3)))
                labels.append(c)
                domains.append("clean")
        for _ in range(100):
            zk.append(rng.normal(0.0, 0.4, size=3))
            zo.append(float(rng.normal(3.2, 0.4)))
            labels.append("other")
            domains.append("near-ood")

        cfg, diag = fit_source_gla_calibrator(
            np.array(zk), np.array(zo), labels, classes, domains=domains,
            z_known_zs=np.array(zk), z_other_zs=np.array(zo), max_ood_far=0.06, rcps_delta=0.05,
        )
        self.assertAlmostEqual(cfg.temperature, 1.35)
        self.assertLessEqual(diag["rcps_ucb_far"], 0.06)

    def test_prepare_hf_train_mapping_covers_all_known_and_ood(self):
        mapped_labels = {lbl for lbl, _ in ARTICLE_TYPE_MAP.values()}
        self.assertEqual(mapped_labels, set(DEFAULT_LIMITS.keys()))
        self.assertEqual(DEFAULT_LIMITS["other"], 400)

    def test_fashionpedia_context_crop_and_mapping(self):
        from prepare_fashionpedia_context import DEFAULT_CONTEXT_LIMITS, FASHIONPEDIA_CAT_MAP, crop_with_context

        self.assertEqual(FASHIONPEDIA_CAT_MAP[13][0], "glasses")
        self.assertEqual(FASHIONPEDIA_CAT_MAP[23][0], "shoe")
        self.assertEqual(FASHIONPEDIA_CAT_MAP[0][0], "top")
        self.assertEqual(FASHIONPEDIA_CAT_MAP[6][0], "pants")
        self.assertEqual(FASHIONPEDIA_CAT_MAP[10][0], "other")
        self.assertEqual(set(DEFAULT_CONTEXT_LIMITS.keys()), {"top", "pants", "shoe", "glasses", "other"})

        im = Image.new("RGB", (400, 600), (120, 130, 140))
        crop = crop_with_context(im, [150, 200, 250, 300], pad_ratio=0.5)
        self.assertIsNotNone(crop)
        self.assertEqual(crop.size, (200, 200))

    def test_patch_causal_recovers_small_object_from_cluttered_patches(self):
        from patch_causal import PatchCausalConfig, compute_patch_causal_logits

        # 4-dim orthogonal toy space: 0=earrings, 1=necklace, 2=other, 3=human_face_confounder
        text = np.eye(3, 4, dtype=np.float32)  # 3 prompts: earrings, necklace, other
        conf = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        offsets = [0, 1, 2, 3]
        # Global CLS is diluted by face + spurious necklace activation
        cls_emb = np.array([[0.15, 0.35, 0.20, 0.90]], dtype=np.float32)
        # 16 local patches: 14 are face/background with slight necklace bias, 2 are crisp earrings
        patches = np.tile(np.array([0.05, 0.25, 0.15, 0.95], dtype=np.float32), (1, 16, 1))
        patches[0, 0] = np.array([0.95, 0.05, 0.05, 0.05], dtype=np.float32)
        patches[0, 1] = np.array([0.92, 0.05, 0.05, 0.05], dtype=np.float32)

        res = compute_patch_causal_logits(
            cls_emb, patches, text, conf, offsets, known_idx=[0, 1], other_idx=2,
            config=PatchCausalConfig(alpha_loc=0.55, beta_conf=0.5, beta_bg=0.3, top_k=2),
        )
        # Global CLS alone preferred class 1 (necklace), but PatchCausal recovers class 0 (earrings)
        self.assertGreater(res["cos_global"][0, 1], res["cos_global"][0, 0])
        self.assertGreater(res["z_known"][0, 0], res["z_known"][0, 1])

    def test_collect_context_test_blacklist_and_disjoint_queries(self):
        from collect_context_test import CONTEXT_TEST_SPECS, load_combined_blacklists
        from context_identity import normalize_artist
        from collect_wikimedia import SPECS

        v1_queries = {q for _, _, _, _, qs in SPECS for q in qs}
        ctx_queries = {q for _, _, _, qs in CONTEXT_TEST_SPECS for q in qs}
        self.assertEqual(len(CONTEXT_TEST_SPECS), 7)
        self.assertEqual(v1_queries & ctx_queries, set())
        self.assertIsNone(normalize_artist("Unknown"))
        self.assertEqual(normalize_artist("  Jane  Doe "), "jane doe")

        shas, sources, _ = load_combined_blacklists([
            ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv",
            ROOT / "research" / "data" / "manifests" / "rely-diag-v2.csv",
        ], require_dhash=False)
        self.assertGreaterEqual(len(shas), 481)
        self.assertGreaterEqual(len(sources), 481)

    def test_product_classifier_respects_gamma_src_infer_zero(self):
        from product_vision import PROMPTS, ProductClassifier, unit

        clf = ProductClassifier(Path("."))
        rng = np.random.default_rng(19)
        n_prompts = sum(len(v) for v in PROMPTS.values())
        clf.text = unit(rng.normal(size=(n_prompts, 16))).astype(np.float32)
        emb = unit(rng.normal(size=(1, 16))).astype(np.float32)
        skewed_prior = np.array([0.2, 0.2, 0.2, 0.2, 0.14, 0.01, 0.05], dtype=np.float32)
        base_adapter = {
            "w1": np.zeros((4, 16), dtype=np.float32),
            "b1": np.zeros((4,), dtype=np.float32),
            "w2": np.zeros((16, 4), dtype=np.float32),
            "b2": np.zeros((16,), dtype=np.float32),
            "res_scale": np.array(0.1, dtype=np.float32),
            "logit_scale": np.array(100.0, dtype=np.float32),
            "prior_src": skewed_prior,
            "gamma_src": np.array(0.8, dtype=np.float32),
            "gamma_zs": np.array(0.0, dtype=np.float32),
            "lambda_zs": np.array(0.0, dtype=np.float32),
            "temperature": np.array(1.35, dtype=np.float32),
            "tau_ood": np.array(0.0, dtype=np.float32),
            "min_margin": np.array(0.0, dtype=np.float32),
        }
        # Legacy .npz without gamma_src_infer falls back to gamma_src=0.8 (boosts rare class 'ring')
        clf.adapter = dict(base_adapter)
        _, probs_legacy, _ = clf._gla_ens_predict(emb)
        # v2 .npz with gamma_src_infer=0.0 avoids double debiasing
        clf.adapter = {**base_adapter, "gamma_src_infer": np.array(0.0, dtype=np.float32)}
        _, probs_v2, _ = clf._gla_ens_predict(emb)
        self.assertGreater(probs_legacy["ring"], probs_v2["ring"])


class DisjointGuardTests(unittest.TestCase):
    def test_verify_disjoint_rejects_test_overlap(self):
        manifest = ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv"
        # Known sha256 from line 2 of rely-diag-v1.csv
        bad_row = [{"id": "dup-1", "sha256": "0ffa825497c510d9d5269c660df5b19241406f5f8ca423bd96e09be6ec5a6474", "source": "x"}]
        with self.assertRaises(ValueError):
            verify_disjoint(bad_row, manifest)
        clean_row = [{"id": "ok-1", "sha256": "deadbeef" * 8, "source": "https://example.org/new.jpg"}]
        self.assertTrue(verify_disjoint(clean_row, manifest))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local CPU venv")
class PyTorchTrainTests(unittest.TestCase):
    def test_adapter_losses_and_npz_export(self):
        import torch
        sys.path.insert(0, str(ROOT / "research" / "train"))
        from losses import causal_gla_total_loss
        from model import CausalGLAAdapter

        adapter = CausalGLAAdapter(embed_dim=16, hidden_dim=8)
        e_full = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
        e_fg = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
        e_ctx = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
        text = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
        offsets = [0, 2, 4, 6, 8]

        z_fg, h_fg = adapter.category_logits(e_fg, text, offsets)
        z_full, h_full = adapter.category_logits(e_full, text, offsets)
        z_ctx, _ = adapter.category_logits(e_ctx, text, offsets)
        targets = torch.tensor([0, 1, 2, 0, -1, -1])
        is_known = torch.tensor([True, True, True, True, False, False])
        loss, parts = causal_gla_total_loss(z_fg[:, :3], z_full[:, :3], z_ctx[:, :3], h_fg, h_full, targets, is_known)
        loss.backward()
        self.assertGreater(parts["total"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            out = adapter.export_npz(
                Path(td) / "adapter.npz",
                gamma_src=0.8,
                gamma_src_infer=0.0,
                calibration={"temperature": 1.35, "tau_ood": 0.75},
                feature_contract={"version": 1, "backend": "torch-fp32"},
            )
            self.assertTrue(out.exists())
            with np.load(out) as data:
                import json
                self.assertEqual(json.loads(str(data["feature_contract"]))["backend"], "torch-fp32")
                self.assertEqual(data["w1"].shape, (8, 16))
                self.assertAlmostEqual(float(data["gamma_src_infer"]), 0.0, places=5)
                self.assertAlmostEqual(float(data["tau_ood"]), 0.75, places=5)

    def test_v2_relative_ood_and_anchor_loss(self):
        import torch
        sys.path.insert(0, str(ROOT / "research" / "train"))
        from losses import causal_gla_total_loss
        from model import CausalGLAAdapter

        adapter = CausalGLAAdapter(embed_dim=16, hidden_dim=8)
        e_full = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
        e_fg = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
        e_ctx = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
        text = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
        offsets = [0, 2, 4, 6, 8]

        z_fg, h_fg = adapter.category_logits(e_fg, text, offsets)
        z_full, h_full = adapter.category_logits(e_full, text, offsets)
        z_ctx, _ = adapter.category_logits(e_ctx, text, offsets)
        targets = torch.tensor([0, 1, 2, 0, -1, -1])
        is_known = torch.tensor([True, True, True, True, False, False])
        loss, parts = causal_gla_total_loss(
            z_fg[:, :3], z_full[:, :3], z_ctx[:, :3], h_fg, h_full, targets, is_known,
            ood_mode="relative", logits_other_full=z_full[:, 3], emb_zs_full=e_full, lambda_anchor=0.5,
        )
        loss.backward()
        self.assertIn("anchor", parts)
        self.assertGreaterEqual(parts["ood"], 0.0)
        self.assertGreaterEqual(parts["anchor"], 0.0)


if __name__ == "__main__":
    unittest.main()
