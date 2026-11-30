"""Frozen B/16 native and patch-local oracle-crop development diagnosis; no fitting."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.data.earring_dev import read_csv, sha256
from research.methods.gla_calibrator import GLAConfig, predict_open_set
from research.methods.patch_causal import PatchCausalConfig, compute_patch_causal_logits


def read_diagnostic_image(path):
    """Allow generated small PNG crops; preserve the upload path for normal inputs."""
    from product_vision import opaque_image, read_image

    with Image.open(path) as src:
        if min(src.size) < 24:
            if src.format != 'PNG' or src.width * src.height > 24_000_000:
                raise ValueError('Small diagnostic inputs must be PNG crops within the pixel limit')
            rgba = ImageOps.exif_transpose(src).convert('RGBA')
            rgba.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            return opaque_image(rgba)
    with Path(path).open('rb') as stream:
        return opaque_image(read_image(SimpleNamespace(stream=stream)))


def frozen_predictions(cls, patches, texts, confounders, categories, offsets, weights):
    known = [c for c in categories if c != 'other']
    ki = [categories.index(c) for c in known]
    oi = categories.index('other')
    result = compute_patch_causal_logits(cls, patches, texts, confounders, offsets, ki, oi,
        config=PatchCausalConfig(alpha_loc=0.45, beta_conf=0, beta_bg=0, top_k=8, other_alpha_loc=0.45))
    cos = result['cos_global']
    native = []
    for values in cos:
        win, second = np.argsort(values)[-2:][::-1]
        category = categories[win]
        native.append('other' if category == 'other' or values[win] < 0.195 or values[win] - values[second] < 0.012 else category)
    zk, zo = result['z_known'], result['z_other']
    gamma = float(weights.get('gamma_zs', 0.5))
    if 'prior_zs' in weights and gamma != 0:
        zk = zk - gamma * np.log(np.clip(weights['prior_zs'], 1e-6, None))[None, :]
    cfg = GLAConfig(gamma=0, **{k: float(weights[k]) for k in (
        'temperature', 'w_msp', 'tau_ood', 'min_margin', 'energy_temp')})
    decisions, probs, knownness, _ = predict_open_set(zk, zo, known, config=cfg)
    return {'native': {'decision': native, 'scores': cos, 'score_classes': categories},
            'patch-local': {'decision': decisions.tolist(), 'scores': zk, 'score_classes': known,
                            'z_other': zo, 'probs': probs, 'knownness': knownness}}, cfg


def outcome(decision):
    return 'correct' if decision == 'earrings' else ('reject' if decision == 'other' else 'confusion')


def file_inventory(directory):
    hashes = {}
    for path in sorted(directory.rglob('*')):
        if path.is_file() and path.suffix in ('.json', '.txt', '.bin', '.safetensors'):
            digest = hashlib.sha256()
            with path.open('rb') as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
            hashes[path.relative_to(directory).as_posix()] = digest.hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs-dir', required=True, type=Path)
    parser.add_argument('--backbone', required=True, type=Path)
    parser.add_argument('--adapter', required=True, type=Path, help='Same frozen source calibration artifact as the 191-image run')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    prep = json.loads((args.pairs_dir / 'preparation.json').read_text(encoding='utf-8'))
    if prep['protocol'] != 'development_oracle_crop_only':
        raise ValueError('Expected reviewed development pairs')
    for filename in ('variants', 'pairs'):
        path = args.pairs_dir / (filename + ('.csv' if filename == 'variants' else '.json'))
        if sha256(path) != prep[filename + '_sha256']:
            raise ValueError('Prepared inputs changed')
    pairs = json.loads((args.pairs_dir / 'pairs.json').read_text(encoding='utf-8'))
    manifest = args.pairs_dir / 'variants.csv'
    rows_check = read_csv(manifest)
    expected = {p['parent_id'] + '-' + v: p[v + '_sha256'] for p in pairs for v in ('original', 'crop')}
    if len(expected) != 2 * len(pairs) or len(rows_check) != len(expected):
        raise ValueError('Invalid paired identities')
    if {r['id']: r['sha256'] for r in rows_check} != expected:
        raise ValueError('Variants do not match paired identities')
    for row in rows_check:
        if row['label'] != 'earrings' or sha256(args.pairs_dir / row['path']) != row['sha256']:
            raise ValueError('Pair image/label mismatch')
    reference_path = ROOT / 'research/results/rely-ctx-indep-audit/runs/patch-local-source-fixed/run.json'
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    if sha256(args.adapter) != reference['adapter_sha256']:
        raise ValueError('Use the frozen source-calibration artifact from the archived B/16 run')
    config = json.loads((args.backbone / 'config.json').read_text(encoding='utf-8'))['vision_config']
    if (config['patch_size'], config['image_size'], config['hidden_size'], config['num_hidden_layers']) != (16, 224, 768, 12):
        raise ValueError('Expected B/16 with 224px input')
    with np.load(args.adapter, allow_pickle=False) as f:
        weights = dict(f)
    # Import the GPU extractor only after all lightweight input checks pass.
    from research.eval.eval_patch_causal import CATEGORIES, OFFSETS, extract_cls_and_patches
    from research.eval.run_baseline import git_commit
    import torch
    import transformers
    rows, cls, patches, texts, conf, _ = extract_cls_and_patches(
        manifest, args.pairs_dir, str(args.backbone), image_loader=read_diagnostic_image)
    results, cfg = frozen_predictions(cls, patches, texts, conf, CATEGORIES, OFFSETS, weights)
    if cfg.__dict__ != reference['source_fixed']:
        raise ValueError('Source calibration differs from archive')
    records, summary = [], {}
    for method, result in results.items():
        counts, transitions = {}, Counter()
        for i, row in enumerate(rows):
            parent, variant = row['id'].rsplit('-', 1)
            scores, classes = result['scores'][i], result['score_classes']
            ei = classes.index('earrings')
            rec = {'parent_id': parent, 'variant': variant, 'sha256': row['sha256'], 'method': method,
                   'decision': result['decision'][i], 'outcome': outcome(result['decision'][i]),
                   'score_classes': classes, 'scores': scores.tolist(),
                   'earring_rank': int(1 + np.sum(scores > scores[ei])),
                   'earring_gap': float(scores[ei] - np.max(np.delete(scores, ei)))}
            if method == 'patch-local':
                rec.update(knownness=float(result['knownness'][i]), probs=result['probs'][i].tolist(),
                           z_other=float(result['z_other'][i]))
            records.append(rec)
            counts.setdefault(variant, Counter())[rec['outcome']] += 1
        indexed = {(r['parent_id'], r['variant']): r for r in records if r['method'] == method}
        for p in pairs:
            before, after = [indexed[p['parent_id'], v]['outcome'] for v in ('original', 'crop')]
            transitions[before + '->' + after] += 1
        summary[method] = {'n_pairs': len(pairs), 'counts': counts, 'transitions': transitions,
                           'recall': {v: c.get('correct', 0) / len(pairs) for v, c in counts.items()}}
    args.out.mkdir(parents=True)
    (args.out / 'predictions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (args.out / 'run.json').write_text(json.dumps({
        'created': datetime.now(timezone.utc).isoformat(), 'git_commit': git_commit(), 'command': sys.argv,
        'protocol': 'development_oracle_crop_only_no_fit', 'source_fixed': cfg.__dict__,
        'image_reader': 'service_preprocessing_with_small_generated_png_crops_allowed',
        'adapter_sha256': sha256(args.adapter), 'reference_run_sha256': sha256(reference_path),
        'preparation_sha256': sha256(args.pairs_dir / 'preparation.json'), 'inputs': prep,
        'backbone_files': file_inventory(args.backbone), 'torch': torch.__version__, 'transformers': transformers.__version__,
        'limits': ['earrings-only: no general Macro-F1, precision, FAR or risk certification',
                   'crop uses annotation and changes scale and background together',
                   'original 191-image backbone hash unavailable; same historical bytes not proven'],
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
