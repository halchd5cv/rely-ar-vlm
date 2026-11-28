import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from product_vision import MODEL_DIR, ModelUnavailable, ProductClassifier
from research.data.collect_train import verify_disjoint
from research.data.context_identity import (
    build_source_groups,
    commons_source_key,
    context_cap_group,
    verify_required_disjoint,
)
from research.data.collect_context_test import load_combined_blacklists
from research.eval.compare import _extract_arrays, compare_runs
from research.eval.certify_far import assess
from research.eval.metrics import bootstrap_ci
from research.methods.gla_calibrator import fit_source_gla_calibrator, rcps_binomial_ucb
from server import service_classifier


class AuditTests(unittest.TestCase):
    def test_cluster_bootstrap_keeps_pairs_together(self):
        values = np.array([0., 1., 0., 1.])
        self.assertEqual(bootstrap_ci(np.mean, values, n_boot=30, groups=["x","x","y","y"]), (0.5, 0.5))

    def test_certification_rejects_development_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            hold, dev = root/"hold.csv", root/"dev.csv"
            header = "id,source,sha256,label,domain\n"
            hold.write_text(header + "a,original,aaa,other,near-ood\n")
            dev.write_text(header + "b,another,bbb,top,clean\n")
            (root/"run.json").write_text('{"calibration_mode":"fixed"}')
            (root/"predictions.jsonl").write_text(json.dumps(dict(
                id="a",sha256="aaa",label="other",domain="near-ood",decision="other")))
            self.assertFalse(assess(root,hold,[dev])["passes"])
            with self.assertRaises(ValueError):
                assess(root,hold,[hold])

    def test_missing_and_empty_test_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "test.csv"
            with self.assertRaises(FileNotFoundError):
                verify_disjoint([], p)
            p.write_text("id,source,sha256\n")
            with self.assertRaises(ValueError):
                verify_disjoint([], p)

    def test_context_blacklist_requires_manifest_and_complete_dhash_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "blacklist.csv"
            with self.assertRaises(FileNotFoundError):
                load_combined_blacklists([manifest], [root])
            manifest.write_text(
                "id,path,source,sha256\n"
                "a,images/a.jpg,https://commons.wikimedia.org/wiki/File:A.jpg,aaa\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_combined_blacklists([manifest], require_dhash=True)
            with self.assertRaises(FileNotFoundError):
                load_combined_blacklists([manifest], [root], require_dhash=True)

    def test_context_cap_and_source_groups_cover_unknown_crop_variants(self):
        rows = [
            dict(id="a", artist="", source="https://commons.wikimedia.org/wiki/File:Elizabeth_Freeman_150020v.jpg"),
            dict(id="b", artist="", source="https://commons.wikimedia.org/wiki/File:Elizabeth_Freeman_150020v_(cropped3to4ratio).jpg"),
            dict(id="c", artist="", source="https://commons.wikimedia.org/wiki/File:Elizabeth_Freeman_with_pearls_-_150020v_(cropped).jpg"),
        ]
        self.assertEqual(len({context_cap_group(row) for row in rows}), 1)
        self.assertEqual(commons_source_key(rows[0]["source"]), "accession:150020v")
        groups = build_source_groups(rows)
        self.assertEqual(len(set(groups.values())), 1)

    def test_evaluator_requires_training_manifest_and_normalized_source_disjointness(self):
        rows = [dict(id="test", source="https://commons.wikimedia.org/wiki/File:Example_150020v_(cropped).jpg", sha256="new")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing.csv"
            with self.assertRaises(FileNotFoundError):
                verify_required_disjoint(rows, [missing])
            training = root / "training.csv"
            training.write_text(
                "id,path,label,domain,source,sha256\n"
                "train,images/train.jpg,necklace,context,"
                "https://commons.wikimedia.org/wiki/File:Example_150020v.jpg,old\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                verify_required_disjoint(rows, [training])

    def test_risk_without_unknowns(self):
        with self.assertRaises(ValueError):
            rcps_binomial_ucb(0, 0)
        with self.assertRaises(ValueError):
            fit_source_gla_calibrator([[1, 0]], [0], ["a"], ["a", "b"])
        _, diag = fit_source_gla_calibrator([[1, 0], [1, 0]], [0, 0], ["a", "other"], ["a", "b"])
        self.assertTrue(diag["fallback"])
        self.assertFalse(diag["certified"])

    def test_paired_identity_and_conditional_confidence(self):
        row = dict(id="a", label="top", domain="clean", decision="other", sha256="a"*64,
                   cos=dict(top=0.01, pants=0, other=1))
        *_, confidence, top1, ood = _extract_arrays([row])
        self.assertAlmostEqual(confidence[0], 1/(1+np.exp(-1)))
        self.assertLess(ood[0], 0.01)
        with tempfile.TemporaryDirectory() as directory:
            a,b = [Path(directory)/name for name in ("a","b")]
            a.mkdir()
            b.mkdir()
            (a/"predictions.jsonl").write_text(json.dumps(row))
            for bad in ([row,row], [dict(row,id="b")], [dict(row,sha256="b"*64)], [dict(row,label="pants")]):
                (b/"predictions.jsonl").write_text("\n".join(map(json.dumps,bad)))
                with self.assertRaises(ValueError):
                    compare_runs(a,b)

    @unittest.skipUnless((MODEL_DIR/"vision_model_fp32.onnx").is_file(), "requires local FP32 model")
    def test_adapter_load_can_retry_and_factory_honors_override(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/"adapter.npz"
            clf = ProductClassifier(MODEL_DIR, mode="causal_adapter", adapter_path=p)
            for content in (None,b"corrupt",b"corrupt"):
                if content:
                    p.write_bytes(content)
                with self.assertRaises(ModelUnavailable):
                    clf.load()
                self.assertIsNone(clf.vision)
            installed = Path(__file__).resolve().parents[1]/"research/results/trained-causal-gla/causal_gla_adapter.npz"
            p.write_bytes(installed.read_bytes())
            clf.load()
            self.assertIsNotNone(clf.adapter)
        with patch.dict("os.environ", {"RELY_CLASSIFIER_MODE":"zeroshot"}):
            self.assertEqual(service_classifier().mode, "zeroshot")
