import unittest

import numpy as np

from inference_contract import resolve_lambda_zs
from research.eval.diagnose_patch_reliability import KNOWN, coverage_curve
from research.methods.gla_calibrator import fit_gla_fold, predict_open_set
from research.methods.patch_causal import zero_shot_control_logits


class PatchReliabilityTests(unittest.TestCase):
    def test_fallback_rejects_entire_unknown_tie(self):
        labels = np.array(["top"] * 12 + ["other"] * 4)
        known = np.tile([3., 0.], (len(labels), 1))
        other = np.full(len(labels), -20.)
        for fit_prior in (False, True):
            prior, cfg = fit_gla_fold(known, other, labels, ["top", "pants"], fit_prior=fit_prior)
            dec, _, scores, _ = predict_open_set(known, other, ["top", "pants"], prior=prior, config=cfg)
            self.assertTrue(np.all(dec[-4:] == "other"))
            self.assertGreater(cfg.tau_ood, max(scores[-4:]))

    def test_weight_inheritance_override_and_legacy(self):
        self.assertEqual(resolve_lambda_zs({"lambda_zs": 0.3}), 0.3)
        self.assertEqual(resolve_lambda_zs({"lambda_zs": 0.3}, 0), 0)
        self.assertEqual(resolve_lambda_zs({}), 1)
        with self.assertRaises(ValueError):
            resolve_lambda_zs({}, np.nan)

    def test_postfusion_prior_is_identical_for_both_representations(self):
        g = dict(z_known=np.array([[1., 2.]]), z_other=np.array([3.]))
        loc = dict(z_known=np.array([[5., 2.]]), z_other=np.array([4.]))
        weights = dict(prior_zs=np.array([.8, .2]), gamma_zs=.5)
        controls = {name: (k, o) for name, k, o in zero_shot_control_logits(g, loc, weights)}
        for name, raw in (("global", g), ("local", loc)):
            off, on = (controls[f"zs-{name}-{mode}"] for mode in ("no-prior", "source-prior"))
            np.testing.assert_array_equal(off[0], raw["z_known"])
            np.testing.assert_allclose(on[0] - off[0], [-.5 * np.log(weights["prior_zs"])])
            np.testing.assert_array_equal(on[1], raw["z_other"])

    def test_coverage_preserves_ties_and_applies_both_gates_to_unknowns(self):
        labels = np.array([KNOWN[0], KNOWN[1], KNOWN[0], KNOWN[1], "other", "other"])
        domains = np.array(["context"] * 4 + ["near-ood", "far-ood"])
        probs = np.zeros((6, len(KNOWN)))
        probs[:, 0] = 1
        probs[[3, 5], :2] = .5
        scores = np.array([.8, .8, .6, .99, .81, .96])
        points = coverage_curve(labels, domains, probs, scores, min_margin=.01)
        self.assertEqual([p["accepted_context"] for p in points], [2, 3])
        self.assertEqual([p["risk"] for p in points], [.5, 1 / 3])
        self.assertEqual([(p["false_accepts_near"], p["false_accepts_far"]) for p in points], [(1, 0), (1, 0)])
