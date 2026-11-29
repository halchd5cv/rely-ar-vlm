"""Verify the returned B/32 split-repair archive without extracting or loading weights."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.eval.report import evaluate
from research.train.split import grouped_validation_ids, unique_calibration_ids


def main():
    archive, training_archive = map(Path, sys.argv[1:3])
    with tarfile.open(training_archive) as source:
        rows = list(csv.DictReader(io.TextIOWrapper(source.extractfile(
            'research/data/manifests/rely-train-hf-v1.csv'), encoding='utf-8')))
    by_id = {r['id']: r for r in rows}
    with (ROOT / 'research/data/manifests/rely-diag-v1.csv').open(encoding='utf-8') as f:
        manifest = {r['id']: r for r in csv.DictReader(f)}
    result = {'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'training': {}, 'evaluations': {}}
    with tarfile.open(archive) as tar:
        def raw(name):
            return tar.extractfile(name).read()
        def read(name):
            return json.loads(raw(name))
        batch = 'seeds-123-2026-6G7Ogw/'
        corrected = 's42-unique-calibration-vyq6vsy9/'
        for seed in (42, 123, 2026):
            train_dir = ('' if seed == 42 else batch) + f'b32-v2-s{seed}/'
            run = read(train_dir + 'run.json')
            held = set(run['held_out_ids'])
            assert held == grouped_validation_ids(rows, 0.2, seed)
            train_sha = {r['sha256'] for r in rows if r['id'] not in held}
            held_sha = {by_id[i]['sha256'] for i in held}
            assert not train_sha & held_sha
            selected = unique_calibration_ids(rows, held)
            for name, expected in run['output_sha256'].items():
                assert hashlib.sha256(raw(train_dir + name)).hexdigest() == expected
            diag = run['calibration_diagnostics']
            if seed == 42:
                calibration = read(corrected + 'calibration_fit.json')
                assert set(calibration['calibration_ids']) == selected
                assert calibration['input_adapter_sha256'] == run['output_sha256']['causal_gla_adapter.npz']
                assert calibration['output_adapter_sha256'] == hashlib.sha256(raw(corrected + 'causal_gla_adapter.npz')).hexdigest()
                diag = calibration['diagnostics']
            assert diag['n_source_unknown'] == sum(by_id[i]['label'] == 'other' for i in selected)
            result['training'][seed] = dict(held_rows=len(held), calibration_unique=len(selected),
                unknown_unique=diag['n_source_unknown'], overlap=0, cache_sha256=run['feature_cache_sha256'])
            for mode in ('fixed', 'oof5'):
                directory = (corrected + 'eval-fixed/' if mode == 'fixed' else 'eval-b32-v2-s42-oof5/') if seed == 42 else batch + f'eval-s{seed}-{mode}/'
                meta = read(directory + 'run.json')
                weight = corrected if seed == 42 and mode == 'fixed' else train_dir
                assert meta['adapter_sha256'] == hashlib.sha256(raw(weight + 'causal_gla_adapter.npz')).hexdigest()
                records = [json.loads(line) for line in raw(directory + 'predictions.jsonl').splitlines() if line]
                assert len(records) == len(manifest) == len({r['id'] for r in records})
                for row in records:
                    assert all(row[k] == manifest[row['id']][k] for k in ('sha256', 'label', 'domain'))
                metrics, _ = evaluate(records)
                stored = read(directory + 'metrics.json')
                paths = [('operating_point', 'known_macro_f1'), ('operating_point', 'unknown_false_accept_rate'),
                         ('threshold_free', 'ece_known_msp_15bins'), ('by_domain', 'context', 'known_macro_f1')]
                values = {}
                for path in paths:
                    a, b = metrics, stored
                    for key in path:
                        a, b = a[key], b[key]
                    assert abs(a-b) < 1e-5, (directory, path, a, b)
                    values['/'.join(path)] = a
                result['evaluations'][f'{seed}-{mode}'] = values
    result['macro_f1_summary'] = {}
    for mode in ('fixed', 'oof5'):
        values = [result['evaluations'][f'{seed}-{mode}']['operating_point/known_macro_f1'] for seed in (42, 123, 2026)]
        result['macro_f1_summary'][mode] = dict(mean=float(np.mean(values)), sample_std=float(np.std(values, ddof=1)))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
