import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from research.data.earring_dev import FIELDS, REVIEW_FIELDS, crop_geometry, prepare, sha256, write_csv
from research.eval.eval_earring_crops import frozen_predictions


class EarringDevelopmentTests(unittest.TestCase):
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
