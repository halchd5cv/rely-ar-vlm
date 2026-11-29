import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from inference_contract import check_feature_contract, onnx_feature_contract, resolve_inference_gamma
from research.data.context_identity import load_source_groups
from research.data.collect_context_test import collect_context_test, load_combined_blacklists
from research.eval.eval_indep_context import source_cache_for_adapter

ROOT = Path(__file__).resolve().parents[1]


class EvidenceContractTests(unittest.TestCase):
    def test_frozen_groups_bind_images_and_merge_explicit_aliases(self):
        with (ROOT / 'research/data/manifests/rely-ctx-indep-final.csv').open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        mapping = ROOT / 'research/results/rely-ctx-indep-audit/source-groups.csv'
        groups = load_source_groups(rows, mapping)
        self.assertEqual(len(set(groups.values())), 172)
        self.assertEqual(groups['indep-v3-context-ring-015'], groups['indep-v3-context-ring-017'])
        rows[0]['sha256'] = 'wrong-image'
        with self.assertRaises(ValueError):
            load_source_groups(rows, mapping)

    def test_calibrated_adapter_never_resolves_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adapter = root / 'adapter.npz'
            np.savez(adapter, **{k: 1.0 for k in ('temperature', 'w_msp', 'tau_ood', 'min_margin', 'energy_temp')})
            with patch('research.eval.eval_indep_context.original_input', side_effect=AssertionError('cache accessed')):
                self.assertIsNone(source_cache_for_adapter(adapter, root, root / 'absent.pt'))
            np.savez(adapter, temperature=1.0)
            with self.assertRaises(FileNotFoundError):
                source_cache_for_adapter(adapter, root, root / 'absent.pt')

    def test_collector_defaults_blacklist_images_to_data_root(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # Stop before network; inspect arguments at the blacklist boundary.
            with patch('research.data.collect_context_test.load_combined_blacklists', side_effect=RuntimeError('stop')) as loader:
                with self.assertRaisesRegex(RuntimeError, 'stop'):
                    collect_context_test(root / 'new.csv', root, blacklist_manifests=[root / 'prior.csv'])
                self.assertEqual(loader.call_args.args, ([root / 'prior.csv'], [root]))
            with self.assertRaises(FileNotFoundError) as error:
                load_combined_blacklists([root / 'a.csv', root / 'b.csv'], [root])
            self.assertIn('a.csv', str(error.exception))
            self.assertIn('b.csv', str(error.exception))

    def test_contract_distinguishes_legacy_backend_and_preprocessing(self):
        contract = onnx_feature_contract(True, 'crop')
        weights = {'feature_contract': np.array(json.dumps(contract))}
        self.assertTrue(check_feature_contract(weights, contract))
        for actual in (onnx_feature_contract(False, 'crop'), onnx_feature_contract(True, 'pad')):
            with self.assertWarnsRegex(RuntimeWarning, 'mismatch'):
                self.assertFalse(check_feature_contract(weights, actual))
        with self.assertWarnsRegex(RuntimeWarning, 'Legacy'):
            self.assertFalse(check_feature_contract({}, contract))
        with self.assertRaises(ValueError):
            onnx_feature_contract(True, 'typo')

    def test_inference_gamma_keeps_explicit_zero_and_warns_on_inheritance(self):
        self.assertEqual(resolve_inference_gamma(0.8, 0.0), 0.0)
        self.assertEqual(resolve_inference_gamma(0.8, 0.4), 0.4)
        with self.assertWarnsRegex(RuntimeWarning, 'inheriting'):
            self.assertEqual(resolve_inference_gamma(0.8, None), 0.8)
