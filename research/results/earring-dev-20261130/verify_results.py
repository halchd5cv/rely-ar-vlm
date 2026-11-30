"""Verify the returned archive and recompute paired development diagnostics, without inference."""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import platform
import sys
import tarfile

import numpy as np
import PIL
from PIL import Image, features

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from product_vision import PROMPTS
from research.methods.gla_calibrator import GLAConfig, predict_open_set
from research.data.earring_dev import crop_geometry

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / 'verified-v1/earring-crop-results-v1.tar.gz'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline='')))


def status(decision):
    return 'correct' if decision == 'earrings' else ('reject' if decision == 'other' else 'confusion')


def main():
    assert sha(ARCHIVE.read_bytes()) == 'd25dcb571373e4267280a0ce9f46d56ee62a591786cda9fd6dfd75d909db77bc'
    pair_prefix = 'earring-dev-pairs-v1/'
    run_prefix = 'runs/earring-dev-crops-v1/'
    expected = {pair_prefix + n for n in ('preparation.json', 'pairs.json', 'variants.csv')}
    expected |= {run_prefix + n for n in ('run.json', 'predictions.jsonl', 'summary.json')}
    with tarfile.open(ARCHIVE) as tf:
        members = tf.getmembers()
        assert len(members) == 6 and {m.name for m in members} == expected
        assert all(m.isfile() for m in members)
        raw = {m.name: tf.extractfile(m).read() for m in members}
    prep = json.loads(raw[pair_prefix + 'preparation.json'])
    pairs = json.loads(raw[pair_prefix + 'pairs.json'])
    variants = csv_rows(raw[pair_prefix + 'variants.csv'])
    run = json.loads(raw[run_prefix + 'run.json'])
    summary = json.loads(raw[run_prefix + 'summary.json'])
    preds = [json.loads(line) for line in raw[run_prefix + 'predictions.jsonl'].splitlines()]
    annotations = json.loads((HERE / 'annotations-v1/annotation.json').read_text(encoding='utf-8'))
    local = {r['id']: r for r in annotations['images']}
    candidates = {r['id']: r for r in csv_rows((HERE / 'candidates.csv').read_bytes())}
    reference_path = ROOT / 'research/results/rely-ctx-indep-audit/runs/patch-local-source-fixed/run.json'
    reference = json.loads(reference_path.read_bytes())
    assert len(pairs) == len(local) == 25 and len({p['parent_id'] for p in pairs}) == 25
    assert len(variants) == 50 and len({v['id'] for v in variants}) == 50
    assert len(preds) == 100
    assert prep['review_sha256'] == annotations['review_sha256'] == sha((HERE / 'annotations-v1/review.csv').read_bytes())
    assert prep['candidates_sha256'] == sha((HERE / 'candidates.csv').read_bytes())
    for name in ('pairs', 'variants'):
        assert prep[name + '_sha256'] == sha(raw[pair_prefix + name + ('.json' if name == 'pairs' else '.csv')])
    assert run['preparation_sha256'] == sha(raw[pair_prefix + 'preparation.json'])
    assert run['inputs'] == prep and prep['decisions'] == {'keep': 25, 'exclude': 5}
    assert prep['crop_expansion'] == 2
    assert run['adapter_sha256'] == reference['adapter_sha256']
    assert run['source_fixed'] == reference['source_fixed']
    assert run['reference_run_sha256'] == sha(reference_path.read_bytes())
    assert run['image_reader'] == 'service_preprocessing_with_small_generated_png_crops_allowed'
    refs = []
    historical = json.loads((HERE / 'collection.json').read_bytes())
    for r in prep['references']:
        path = ROOT / r['manifest']
        if path.is_file():
            b = path.read_bytes()
            match = 'exact' if sha(b) == r['sha256'] else 'CRLF_to_LF'
            assert sha(b if match == 'exact' else b.replace(b'\r\n', b'\n')) == r['sha256']
            assert len(csv_rows(b)) == r['n']
        else:
            old = next(x for x in historical['references'] if x['manifest'] == r['manifest'])
            assert old['sha256'] == r['sha256'] and old['n'] == r['n']
            match = 'matches_prior_verified_manifest_hash_only'
        if Path(r['manifest']).name in ('rely-diag-v2.csv', 'rely-train-hf-v1.csv', 'rely-train-dual-v2.csv', 'rely-ctx-indep-final.csv'):
            assert r['dhash_covered'] == r['n']
        refs.append({**r, 'local_manifest_match': match})
    hashes = {}
    crop_matches = []
    crop_match_ids = []
    with tarfile.open(HERE / 'earring-dev-annotated-v1.tar.gz') as tf:
        for p in pairs:
            key = p['parent_id']
            a, c = local[key], candidates[key]
            assert p['bbox'] == a['bbox'] and p['crop_box'] == a['crop_box']
            assert p['visibility'] == a['visibility'] and p['original_sha256'] == c['sha256']
            assert p['source'] == c['source'] and p['artist'] == c['artist']
            assert p['width'] == a['width'] and p['height'] == a['height']
            for field in ('bbox_area_fraction', 'short_side_px_at_resize224'):
                assert np.isclose(p[field], a[field])
            data = tf.extractfile('earring-dev-20261130-annotated-v1/' + c['path']).read()
            assert sha(data) == p['original_sha256']
            with Image.open(io.BytesIO(data)) as im:
                assert list(crop_geometry(im.size, p['bbox'])) == p['crop_box']
                out = io.BytesIO()
                im.crop(p['crop_box']).save(out, format='PNG')
            crop_matches.append(sha(out.getvalue()) == p['crop_sha256'])
            if crop_matches[-1]:
                crop_match_ids.append(key)
            for v in ('original', 'crop'):
                hashes[key + '-' + v] = p[v + '_sha256']
    for v in variants:
        assert hashes[v['id']] == v['sha256'] and v['label'] == 'earrings' and v['domain'] == 'context'
    indexed = {}
    cfg = GLAConfig(**run['source_fixed'])
    for r in preds:
        key = (r['method'], r['parent_id'], r['variant'])
        assert key not in indexed and r['method'] in ('native', 'patch-local') and r['variant'] in ('original', 'crop')
        assert r['sha256'] == hashes[r['parent_id'] + '-' + r['variant']]
        classes = r['score_classes']
        assert classes == (list(PROMPTS) if r['method'] == 'native' else [c for c in PROMPTS if c != 'other'])
        scores = np.asarray(r['scores'], dtype=np.float64)
        assert len(scores) == len(classes) and np.all(np.isfinite(scores))
        ear = classes.index('earrings')
        assert r['earring_rank'] == 1 + int(np.sum(scores > scores[ear]))
        assert np.isclose(r['earring_gap'], scores[ear] - np.max(np.delete(scores, ear)), atol=1e-7)
        if r['method'] == 'native':
            win, second = np.argsort(scores)[-2:][::-1]
            dec = 'other' if classes[win] == 'other' or scores[win] < .195 or scores[win] - scores[second] < .012 else classes[win]
        else:
            decisions, probs, knownness, _ = predict_open_set(scores[None, :], np.array([r['z_other']]), classes, config=cfg)
            dec = decisions[0]
            assert np.allclose(probs[0], r['probs'], atol=1e-7)
            assert np.isclose(knownness[0], r['knownness'], atol=1e-7)
        assert dec == r['decision'] and status(dec) == r['outcome']
        indexed[key] = r
    groups = {'all': list(local), 'clear': [k for k, a in local.items() if a['visibility'] == 'clear'],
              'small': [k for k, a in local.items() if a['visibility'] == 'small'],
              'without_015': [k for k in local if k != 'ear-dev-015']}
    breakdown, failures = {}, []
    for group, ids in groups.items():
        breakdown[group] = {}
        for method in ('native', 'patch-local'):
            counts = {v: Counter(indexed[method, k, v]['outcome'] for k in ids) for v in ('original', 'crop')}
            transitions = Counter(indexed[method, k, 'original']['outcome'] + '->' + indexed[method, k, 'crop']['outcome'] for k in ids)
            m = {'n_pairs': len(ids), 'counts': counts, 'transitions': transitions,
                 'recall': {v: counts[v]['correct'] / len(ids) for v in counts}}
            if group == 'all':
                assert m == summary[method]
            breakdown[group][method] = m
    assert summary == json.loads((HERE / 'terminal-summary.json').read_bytes())
    for method in ('native', 'patch-local'):
        for key in local:
            r = indexed[method, key, 'crop']
            if r['outcome'] != 'correct':
                failures.append({**r, 'visibility': local[key]['visibility']})
    sets = {m: {k for k in local if indexed[m, k, 'crop']['outcome'] == 'correct'} for m in ('native', 'patch-local')}
    overlap = {'both_correct': sorted(sets['native'] & sets['patch-local']),
               'native_only': sorted(sets['native'] - sets['patch-local']),
               'patch_only': sorted(sets['patch-local'] - sets['native']),
               'both_fail': sorted(set(local) - sets['native'] - sets['patch-local'])}
    result = {'archive_sha256': sha(ARCHIVE.read_bytes()), 'archive_bytes': ARCHIVE.stat().st_size,
              'n_predictions_verified': len(preds), 'n_original_hashes_verified': 25,
              'n_regenerated_crop_byte_matches': sum(crop_matches), 'references': refs,
              'regenerated_crop_byte_match_ids': crop_match_ids,
              'crop_image_verification': f'{sum(crop_matches)}/25 regenerated byte hashes match; actual cloud PNGs absent, decoded pixel equivalence not yet checked',
              'local_environment': {'python': platform.python_version(), 'pillow': PIL.__version__,
                                    'jpeg': features.version_codec('jpg'), 'zlib': features.version_codec('zlib')},
              'reported_git_commit': run['git_commit'], 'backbone_hashes_reported_not_locally_verified': run['backbone_files'],
              'breakdown': breakdown, 'crop_method_overlap': overlap, 'crop_failures': failures,
              'sample_015': [indexed[m, 'ear-dev-015', v] for m in ('native', 'patch-local') for v in ('original', 'crop')],
              'limits': ['decision/metrics recomputed from stored scores, no backbone inference repeated',
                         f'{25 - sum(crop_matches)} regenerated crop byte hashes differ; require cloud crop images before concluding pixel equivalence',
                         'weight/backbone bytes and cloud training-image dHash not locally rerun',
                         'git commit unknown; exact cloud source identity not established',
                         'no independent unknown data or frozen source-group inference']}
    (HERE / 'verified-v1/verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('n_predictions_verified', 'n_regenerated_crop_byte_matches', 'breakdown', 'crop_method_overlap')}, indent=2))
    for r in failures:
        print(r['method'], r['parent_id'], r['visibility'], r['decision'], 'rank', r['earring_rank'], 'gap', round(r['earring_gap'], 4), 'knownness', r.get('knownness'))


if __name__ == '__main__':
    main()
