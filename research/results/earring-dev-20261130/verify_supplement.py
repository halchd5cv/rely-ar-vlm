"""Verify returned image/source bytes and measure local crop reconstruction differences."""
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import tarfile

import numpy as np
import PIL
from PIL import Image, features

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'verified-v1'
COMMIT = 'a76236bd36f9a7175acc9cd4b788ec358b8841e7'
SOURCES = ('research/data/earring_dev.py', 'research/eval/eval_earring_crops.py',
           'research/eval/eval_patch_causal.py', 'research/eval/run_baseline.py',
           'research/methods/patch_causal.py', 'research/methods/gla_calibrator.py',
           'product_vision.py')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    archive = OUT / 'earring-crop-supplement-v1.tar.gz'
    assert sha(archive.read_bytes()) == '93911bc2d6ed4a3bc56cf18a9091e75f94a3ddbb59235e13f3fda09336540d00'
    original = OUT / 'earring-crop-results-v1.tar.gz'
    assert sha(original.read_bytes()) == 'd25dcb571373e4267280a0ce9f46d56ee62a591786cda9fd6dfd75d909db77bc'
    with tarfile.open(original) as tf:
        pairs = json.load(tf.extractfile('earring-dev-pairs-v1/pairs.json'))
    assert len(pairs) == 25 and len({p['parent_id'] for p in pairs}) == 25
    prefix = 'earring-dev-pairs-v1/images/'
    expected = set(SOURCES) | {prefix + p['parent_id'] + suffix for p in pairs
                              for suffix in ('-original.jpg', '-crop.png')}
    images, sources = [], []
    total_error = total_channels = 0
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        assert len(members) == 58 and len({m.name for m in members}) == 58
        assert all(m.isfile() or (m.isdir() and m.name == prefix.rstrip('/')) for m in members)
        assert {m.name for m in members if m.isfile()} == expected
        for p in pairs:
            orig = tf.extractfile(prefix + p['parent_id'] + '-original.jpg').read()
            crop = tf.extractfile(prefix + p['parent_id'] + '-crop.png').read()
            assert sha(orig) == p['original_sha256'] and sha(crop) == p['crop_sha256']
            with Image.open(io.BytesIO(orig)) as im:
                assert im.size == (p['width'], p['height'])
                rebuilt = im.crop(p['crop_box'])
                encoded = io.BytesIO()
                rebuilt.save(encoded, format='PNG')
                a = np.asarray(rebuilt.convert('RGB')).astype(np.int16)
            with Image.open(io.BytesIO(crop)) as im:
                assert im.format == 'PNG'
                b = np.asarray(im.convert('RGB')).astype(np.int16)
            assert a.shape == b.shape
            diff = np.abs(a - b)
            total_error += int(diff.sum())
            total_channels += diff.size
            images.append({'id': p['parent_id'], 'original_sha256': sha(orig), 'crop_sha256': sha(crop),
                           'size': [b.shape[1], b.shape[0]],
                           'local_rebuilt_png_byte_equal': sha(encoded.getvalue()) == sha(crop),
                           'local_rebuilt_rgb_equal': bool(np.array_equal(a, b)),
                           'max_abs_channel_difference': int(diff.max()),
                           'mean_abs_channel_difference': float(diff.mean()),
                           'different_rgb_channel_values': int(np.count_nonzero(diff)),
                           'total_rgb_channel_values': int(diff.size)})
        for name in SOURCES:
            cloud = tf.extractfile(name).read()
            committed = subprocess.check_output(['git', 'show', COMMIT + ':' + name], cwd=ROOT)
            assert cloud == committed, name
            sources.append({'path': name, 'sha256': sha(cloud), 'matches_git_blob_exactly': True})
    result = {
        'supplement_sha256': sha(archive.read_bytes()), 'supplement_bytes': archive.stat().st_size,
        'original_result_sha256': sha(original.read_bytes()),
        'n_image_hashes_verified': 50, 'n_source_blobs_verified': len(sources),
        'source_reference_commit': COMMIT,
        'user_reported_cloud_state': {'git_head': COMMIT, 'git_status_short': [
            '?? research/data/manifests/rely-train-dual-v2.csv',
            '?? research/data/manifests/rely-train-hf-v1.csv'],
            'pillow': '13.0.0', 'jpeg': '6.2', 'zlib': '1.2.13'},
        'local_environment': {'python': platform.python_version(), 'pillow': PIL.__version__,
                              'jpeg': features.version_codec('jpg'), 'zlib': features.version_codec('zlib')},
        'n_local_rebuilt_rgb_equal': sum(r['local_rebuilt_rgb_equal'] for r in images),
        'max_abs_channel_difference': max(r['max_abs_channel_difference'] for r in images),
        'pixel_weighted_mean_abs_channel_difference': total_error / total_channels,
        'images': images, 'sources': sources,
        'limits': ['No model inference repeated; original reported metrics are unchanged.',
                   'Returned images match recorded input bytes; local JPEG-to-crop reconstruction differs.',
                   'Environment differences are observed, but their causal role is not isolated.',
                   'Seven returned source files match the reported commit; not a full runtime/dependency snapshot.',
                   'Git/environment terminal output is user-reported after the run; original git_commit remains unknown.',
                   'Weights and full training reference images are not present; previous verification limits remain.']}
    (OUT / 'supplement-verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('n_image_hashes_verified', 'n_source_blobs_verified',
        'n_local_rebuilt_rgb_equal', 'max_abs_channel_difference',
        'pixel_weighted_mean_abs_channel_difference')}, indent=2))


if __name__ == '__main__':
    main()
