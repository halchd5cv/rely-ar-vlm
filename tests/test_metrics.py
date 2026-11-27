"""Hand-computed checks for research/eval/metrics.py."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "eval"))
from metrics import aurc, auroc, bootstrap_ci, ece, fpr_at_tpr, macro_f1, mcnemar
from report import evaluate


class MetricTests(unittest.TestCase):
    def test_macro_f1_penalises_rejection_and_false_acceptance(self):
        # a: TP1 FP1 (unknown accepted) FN1 (rejected) -> 0.5 ; b: perfect -> 1.0
        f1 = macro_f1(["a", "a", "b", "other"], ["a", "other", "b", "a"], ["a", "b"])
        self.assertAlmostEqual(f1, 0.75)

    def test_auroc_counts_ties_as_half(self):
        self.assertAlmostEqual(auroc([3, 2], [1, 2]), 3.5 / 4)
        self.assertAlmostEqual(auroc([1, 1], [1, 1]), 0.5)

    def test_fpr_at_tpr(self):
        # keep 50 % of knowns -> tau = 0.8 -> one of two unknowns passes
        self.assertAlmostEqual(fpr_at_tpr([0.9, 0.8, 0.7, 0.6], [0.85, 0.5], tpr=0.5), 0.5)

    def test_ece(self):
        # bin (0.8,0.9]: acc .5 vs conf .9 ; bin (0,0.1]: acc 0 vs conf .1
        self.assertAlmostEqual(ece([0.9, 0.9, 0.1, 0.1], [1, 0, 0, 0], bins=10), 0.5 * 0.4 + 0.5 * 0.1)

    def test_aurc(self):
        self.assertAlmostEqual(aurc([0.9, 0.8, 0.7], [1, 0, 1]), (0 + 1 / 2 + 1 / 3) / 3)

    def test_mcnemar_exact(self):
        self.assertEqual(mcnemar([1, 1, 1, 0], [0, 0, 0, 0]), (3, 0, 0.25))
        self.assertEqual(mcnemar([1, 0], [1, 0])[2], 1.0)

    def test_bootstrap_contains_point_estimate(self):
        lo, hi = bootstrap_ci(lambda x: float(x.mean()), [0, 1] * 50, n_boot=500)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_stratified_domain_context_gap(self):
        records = [
            {"id": "c1", "domain": "clean", "label": "top", "decision": "top", "cos": {"top": 0.31, "ring": 0.20, "other": 0.18}, "latency_ms": 20.0},
            {"id": "c2", "domain": "clean", "label": "ring", "decision": "ring", "cos": {"top": 0.19, "ring": 0.30, "other": 0.18}, "latency_ms": 20.0},
            {"id": "x1", "domain": "context", "label": "top", "decision": "other", "cos": {"top": 0.25, "ring": 0.21, "other": 0.26}, "latency_ms": 22.0},
            {"id": "x2", "domain": "context", "label": "ring", "decision": "top", "cos": {"top": 0.28, "ring": 0.24, "other": 0.19}, "latency_ms": 22.0},
            {"id": "o1", "domain": "near-ood", "label": "other", "decision": "top", "cos": {"top": 0.29, "ring": 0.21, "other": 0.19}, "latency_ms": 21.0},
            {"id": "o2", "domain": "far-ood", "label": "other", "decision": "other", "cos": {"top": 0.18, "ring": 0.17, "other": 0.30}, "latency_ms": 19.0},
        ]
        metrics, _ = evaluate(records)
        self.assertAlmostEqual(metrics["by_domain"]["clean"]["known_macro_f1"], 1.0)
        self.assertAlmostEqual(metrics["by_domain"]["context"]["known_macro_f1"], 0.0)
        self.assertAlmostEqual(metrics["bias_diagnosis"]["macro_f1_drop_clean_to_context"], 1.0)
        self.assertAlmostEqual(metrics["by_domain"]["near-ood"]["unknown_false_accept_rate"], 1.0)
        self.assertAlmostEqual(metrics["by_domain"]["far-ood"]["unknown_false_accept_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
