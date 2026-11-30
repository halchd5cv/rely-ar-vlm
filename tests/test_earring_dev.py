import json
from pathlib import Path
import tempfile
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from research.data.earring_dev import FIELDS, REVIEW_FIELDS, crop_geometry, prepare, sha256, write_csv
from research.eval.eval_earring_crops import frozen_predictions, read_diagnostic_image


class EarringDevelopmentTests(unittest.TestCase):
    def test_small_crop_loads_without_relaxing_service_upload_validation(self):
        from product_vision import read_image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'crop.png'
            Image.new('RGBA', (10, 10), (255, 0, 0, 0)).save(path)
            with path.open('rb') as stream:
                with self.assertRaisesRegex(ValueError, '24'):
                    read_image(SimpleNamespace(stream=stream))
            rgb = read_diagnostic_image(path)
            self.assertEqual(rgb.size, (10, 10))
            self.assertEqual(rgb.mode, 'RGB')
            self.assertEqual(rgb.getpixel((0, 0)), (255, 255, 255))
            bad = Path(tmp) / 'small.jpg'
            Image.new('RGB', (10, 10)).save(bad)
            with self.assertRaisesRegex(ValueError, 'PNG'):
                read_diagnostic_image(bad)

    def test_normal_input_retains_service_preprocessing(self):
        from product_vision import read_image, opaque_image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'normal.png'
            Image.new('RGBA', (500, 1222), (10, 80, 120, 128)).save(path)
            with path.open('rb') as stream:
                expected = opaque_image(read_image(SimpleNamespace(stream=stream)))
            actual = read_diagnostic_image(path)
            self.assertEqual(actual.size, expected.size)
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_small_crop_reaches_feature_extractor(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch required for extractor integration test')
        from research.eval import eval_patch_causal as ep
        sizes = []

        class Batch(dict):
            def to(self, device):
                return self

        def processor(**kwargs):
            if 'images' in kwargs:
                sizes.append(kwargs['images'].size)
                return Batch(pixel_values=torch.zeros(1, 3, 224, 224))
            return Batch(input_ids=torch.zeros(len(kwargs['text']), 1))

        model = SimpleNamespace(get_text_features=lambda **kw: torch.ones(len(kw['input_ids']), 4))
        model.to = lambda device: model
        model.eval = lambda: model
        fake = SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=lambda _: model),
                               AutoProcessor=SimpleNamespace(from_pretrained=lambda _: processor))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new('RGB', (10, 10)).save(root / 'crop.png')
            write_csv(root / 'input.csv', [{'id': 'tiny', 'path': str(root / 'crop.png')}], ['id', 'path'])
            with patch.dict(sys.modules, {'transformers': fake}), patch.object(torch.cuda, 'is_available', return_value=False), patch.object(ep, 'extract_clearclip_patch_features', return_value=(torch.ones(1, 4), torch.ones(1, 196, 4))):
                with self.assertRaisesRegex(ValueError, '24'):
                    ep.extract_cls_and_patches(root / 'input.csv', root, 'fake')
                result = ep.extract_cls_and_patches(root / 'input.csv', root, 'fake', image_loader=read_diagnostic_image)
            self.assertEqual(sizes, [(10, 10)])
            self.assertEqual(result[1].shape, (1, 4))
            self.assertEqual(result[2].shape, (1, 196, 4))

    def test_crop_contains_target_and_stays_square_at_boundary(self):
        self.assertEqual(crop_geometry((100, 200), (90, 0, 100, 20)), (60, 0, 100, 40))
        for bbox in [(0, 0, 0, 5), (-1, 0, 5, 5), (0, 0, 101, 5), (0, 0, float('nan'), 5)]:
            with self.assertRaises(ValueError):
                crop_geometry((100, 200), bbox)

    def test_review_gate_hash_binding_and_required_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / 'stage'
            stage.mkdir()
            Image.new('RGB', (100, 80), 'red').save(stage / 'source.jpg')
            row = dict(zip(FIELDS, ['a', 'source.jpg', 'earrings', 'earrings', 'context', 'CC0', 'creator', sha256(stage / 'source.jpg'), 'https://commons.wikimedia.org/wiki/File:a.jpg']))
            write_csv(stage / 'candidates.csv', [row], FIELDS)
            (stage / 'collection.json').write_text(json.dumps({'candidates_sha256': sha256(stage / 'candidates.csv')}))
            review = {**row, 'decision': 'pending'}
            write_csv(stage / 'review.csv', [review], FIELDS + REVIEW_FIELDS)
            with self.assertRaisesRegex(ValueError, 'Unfinished review'):
                prepare(stage, root / 'pairs', [])
            review.update(decision='keep', visibility='small', x0=40, y0=30, x1=44, y1=40, reviewer='test', reason='visible target')
            write_csv(stage / 'review.csv', [review], FIELDS + REVIEW_FIELDS)
            refs = [{'manifest': name, 'n': 1, 'dhash_covered': 0} for name in (
                'rely-train-hf-v1.csv', 'rely-train-dual-v2.csv', 'rely-diag-v2.csv', 'rely-ctx-indep-final.csv')]
            with patch('research.data.earring_dev.reference_index', return_value=(set(), set(), [], refs)):
                with self.assertRaisesRegex(ValueError, 'dHash coverage'):
                    prepare(stage, root / 'pairs', [])
                for ref in refs:
                    ref['dhash_covered'] = 1
                prepare(stage, root / 'pairs', [])
            self.assertEqual((root / 'pairs/images/a-original.jpg').read_bytes(), (stage / 'source.jpg').read_bytes())
            with Image.open(root / 'pairs/images/a-crop.png') as im:
                self.assertEqual(im.size, (20, 20))
            with patch('research.data.earring_dev.reference_index', return_value=(set(), set(), [], refs)):
                with self.assertRaises(FileExistsError):
                    prepare(stage, root / 'pairs', [])
            review['sha256'] = 'wrong'
            write_csv(stage / 'review.csv', [review], FIELDS + REVIEW_FIELDS)
            with self.assertRaisesRegex(ValueError, 'identity'):
                prepare(stage, root / 'changed', [])

    def test_frozen_rules_reject_low_score_small_margin_and_other(self):
        cos = np.array([[.4, .2, .1], [.194, .1, .05], [.4, .395, .1], [.1, .2, .4]])
        result = {'cos_global': cos, 'z_known': 100 * cos[:, :2], 'z_other': 100 * cos[:, 2]}
        weights = dict(temperature=1, w_msp=1, tau_ood=0, min_margin=0, energy_temp=1, gamma_zs=0)
        with patch('research.eval.eval_earring_crops.compute_patch_causal_logits', return_value=result):
            predictions, _ = frozen_predictions(None, None, None, None, ['earrings', 'top', 'other'], None, weights)
        self.assertEqual(predictions['native']['decision'], ['earrings', 'other', 'other', 'other'])
        self.assertEqual(predictions['patch-local']['decision'], ['earrings', 'earrings', 'earrings', 'top'])


if __name__ == '__main__':
    unittest.main()
