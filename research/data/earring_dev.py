"""Stage earrings development candidates, then prepare reviewed original/crop pairs.

Candidates are NOT a frozen evaluation set. No model scores enter selection.
See docs/research/2026-11-30-earring-development.md for review and run protocol.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.data.collect_wikimedia import api_search, dhash64, fetch_candidate, near_duplicate
from research.data.collect_context_test import EXCLUDE_ART_RE
from research.data.context_identity import commons_source_key, context_cap_group

REFERENCES = [ROOT / 'research/data/manifests' / name for name in (
    'rely-diag-v1.csv', 'rely-diag-v2.csv', 'rely-train-hf-v1.csv',
    'rely-train-dual-v2.csv', 'rely-ctx-indep-v1.csv', 'rely-ctx-indep-v2.csv',
    'rely-ctx-indep-final.csv',
)]
QUERIES = [
    'filetype:bitmap "earring" "close up" -painting -drawing -museum',
    'filetype:bitmap "hoop earrings" woman -painting -drawing -museum',
    'filetype:bitmap "earrings" "profile" -painting -drawing -museum',
    'filetype:bitmap "earrings" singer concert -painting -drawing -museum',
    'filetype:bitmap "earrings" street -painting -drawing -museum',
    'filetype:bitmap "earrings" festival -painting -drawing -museum',
]
FIELDS = ['id', 'path', 'label', 'sub_label', 'domain', 'license', 'artist', 'sha256', 'source']
REVIEW_FIELDS = ['decision', 'visibility', 'x0', 'y0', 'x1', 'y1', 'reviewer', 'reason']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def reference_index(roots):
    """Report missing perceptual coverage explicitly; never equate it to a pass."""
    hashes, sources, dhashes, reports = set(), set(), [], []
    for manifest in REFERENCES:
        rows = read_csv(manifest)
        covered = 0
        for row in rows:
            hashes.add(row['sha256'])
            sources.add(commons_source_key(row['source']))
            path = next((r / row['path'] for r in roots if (r / row['path']).is_file()), None)
            if path is not None:
                if sha256(path) != row['sha256']:
                    raise ValueError(f'Reference image hash mismatch: {path}')
                with Image.open(path) as im:
                    dhashes.append(dhash64(ImageOps.exif_transpose(im).convert('RGB')))
                covered += 1
        reports.append({'manifest': manifest.relative_to(ROOT).as_posix(),
                        'sha256': sha256(manifest), 'n': len(rows), 'dhash_covered': covered})
    return hashes, sources, dhashes, reports


def collect(out, roots, target):
    if target < 1:
        raise ValueError('target must be positive')
    hashes, sources, dhashes, refs = reference_index(roots)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'images').mkdir()
    rows, events, artists, titles = [], [], Counter(), set()
    # Interleave query results so the first query cannot fill the entire pool.
    searches = [api_search(query, limit=40) for query in QUERIES]
    for rank in range(max(map(len, searches), default=0)):
        for query, pages in zip(QUERIES, searches):
            if rank >= len(pages) or len(rows) >= target:
                continue
            page = pages[rank]
            title = page.get('title', '')
            if title in titles:
                continue
            titles.add(title)
            event = {'query': query, 'rank': rank + 1, 'title': title}
            reason = 'title_filter' if EXCLUDE_ART_RE.search(title) else ''
            cand = None if reason else fetch_candidate(page, 'context')
            if not reason and cand is None:
                reason = 'license_size_decode_or_border_filter'
            if not reason:
                group = context_cap_group(cand)
                if cand['raw_sha'] in hashes or cand['jpg_sha'] in hashes:
                    reason = 'sha_overlap'
                elif commons_source_key(cand['source']) in sources:
                    reason = 'normalized_source_overlap'
                elif near_duplicate(cand['dhash'], dhashes):
                    reason = 'dhash_overlap_available_images'
                elif artists[group] >= 2:
                    reason = 'creator_cap'
            event['outcome'] = reason or 'candidate_pending_review'
            events.append(event)
            if reason:
                continue
            item_id = f'ear-dev-{len(rows) + 1:03d}'
            rel = f'images/{item_id}.jpg'
            (out / rel).write_bytes(cand['jpg_bytes'])
            with Image.open(io.BytesIO(cand['jpg_bytes'])) as im:
                width, height = im.size
            info = page['imageinfo'][0]
            rows.append(dict(zip(FIELDS, [item_id, rel, 'earrings', 'earrings', 'context',
                cand['lic'], cand['artist'], cand['jpg_sha'], cand['source']]),
                query=query, query_rank=rank + 1, width=width, height=height,
                commons_width=info['width'], commons_height=info['height'],
                download_url=info.get('thumburl') or info['url'], raw_sha256=cand['raw_sha'],
                decision='pending', visibility='', x0='', y0='', x1='', y1='', reviewer='', reason=''))
            hashes.update([cand['raw_sha'], cand['jpg_sha']])
            sources.add(commons_source_key(cand['source']))
            dhashes.append(cand['dhash'])
            artists[group] += 1
            print(f'{item_id}: {title}', flush=True)
        if len(rows) >= target:
            break
    extra = ['query', 'query_rank', 'width', 'height', 'commons_width', 'commons_height', 'download_url', 'raw_sha256']
    write_csv(out / 'candidates.csv', rows, FIELDS + extra)
    write_csv(out / 'review.csv', rows, FIELDS + extra + REVIEW_FIELDS)
    report = {'protocol': 'development_candidate_staging_only', 'target': target, 'collected': len(rows),
              'queries': QUERIES, 'references': refs, 'creator_cap': 2,
              'training_dhash_complete': all(r['dhash_covered'] == r['n'] for r in refs if 'train-' in r['manifest']),
              'candidates_sha256': sha256(out / 'candidates.csv'), 'events': events,
              'limitations': ['500px Commons thumbnail when available; not original full resolution',
                              'existing collector border/size/license filters apply',
                              'creator aliases and visibility require visual review']}
    (out / 'collection.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Wrote {len(rows)} candidates; training dHash complete: {report["training_dhash_complete"]}')


def crop_geometry(size, bbox):
    """Square of twice the target's longest side; translate at edges, never resize here."""
    w, h = size
    x0, y0, x1, y1 = bbox
    if not all(math.isfinite(v) for v in bbox) or not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('Bounding box must be finite and inside the image')
    if max(x1 - x0, y1 - y0) > min(w, h):
        raise ValueError('Target does not fit a square crop; review annotation')
    side = min(min(w, h), math.ceil(2 * max(x1 - x0, y1 - y0)))
    left = min(max(math.floor((x0 + x1 - side) / 2), 0), w - side)
    top = min(max(math.floor((y0 + y1 - side) / 2), 0), h - side)
    return (left, top, left + side, top + side)


def prepare(stage, out, roots):
    candidates = read_csv(stage / 'candidates.csv')
    reviews = read_csv(stage / 'review.csv')
    by_id = {r['id']: r for r in candidates}
    if len(by_id) != len(candidates) or len(reviews) != len(candidates) or len({r['id'] for r in reviews}) != len(reviews):
        raise ValueError('Review must cover every unique candidate exactly once')
    report = json.loads((stage / 'collection.json').read_text(encoding='utf-8'))
    if sha256(stage / 'candidates.csv') != report['candidates_sha256']:
        raise ValueError('Candidates changed after collection')
    kept = []
    for row in reviews:
        base = by_id.get(row['id'])
        if base is None or any(row[k] != base[k] for k in FIELDS):
            raise ValueError('Review identity does not match candidates')
        if row['decision'] not in ('keep', 'exclude', 'ungradable') or not row['reviewer'] or not row['reason']:
            raise ValueError(f'Unfinished review: {row["id"]}')
        if sha256(stage / row['path']) != row['sha256']:
            raise ValueError(f'Image hash mismatch: {row["id"]}')
        if row['decision'] == 'keep':
            if row['visibility'] not in ('clear', 'small', 'occluded'):
                raise ValueError('Keep requires clear/small/occluded visibility')
            with Image.open(stage / row['path']) as im:
                bbox = tuple(float(row[k]) for k in ('x0', 'y0', 'x1', 'y1'))
                box = crop_geometry(im.size, bbox)
            kept.append((row, bbox, box))
    if not kept:
        raise ValueError('No reviewed keep images')
    hashes, sources, dhashes, refs = reference_index(roots)
    required = ('rely-train-hf-v1.csv', 'rely-train-dual-v2.csv', 'rely-diag-v2.csv', 'rely-ctx-indep-final.csv')
    if any(r['dhash_covered'] != r['n'] for r in refs if Path(r['manifest']).name in required):
        raise ValueError('Full training, v2 and final-set dHash coverage required before freezing pairs')
    for row, _, _ in kept:
        with Image.open(stage / row['path']) as im:
            overlap = near_duplicate(dhash64(im), dhashes)
        if row['sha256'] in hashes or commons_source_key(row['source']) in sources or overlap:
            raise ValueError(f'Overlap with prior data: {row["id"]}')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'images').mkdir()
    variants, pairs = [], []
    for row, bbox, box in kept:
        orig = f'images/{row["id"]}-original.jpg'
        crop = f'images/{row["id"]}-crop.png'
        (out / orig).write_bytes((stage / row['path']).read_bytes())
        with Image.open(out / orig) as im:
            im.crop(box).save(out / crop)
            w, h = im.size
        for variant, path in [('original', orig), ('crop', crop)]:
            variants.append({**row, 'id': row['id'] + '-' + variant, 'path': path, 'sha256': sha256(out / path)})
        pairs.append({'parent_id': row['id'], 'original_sha256': row['sha256'], 'crop_sha256': sha256(out / crop),
                      'source': row['source'], 'artist': row['artist'], 'visibility': row['visibility'],
                      'width': w, 'height': h, 'bbox': bbox, 'crop_box': box,
                      'bbox_area_fraction': (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / (w * h),
                      # A scale proxy before center cropping, not actual visible pixels.
                      'short_side_px_at_resize224': min(bbox[2] - bbox[0], bbox[3] - bbox[1]) * 224 / min(w, h)})
    write_csv(out / 'variants.csv', variants, FIELDS)
    (out / 'pairs.json').write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'preparation.json').write_text(json.dumps({
        'protocol': 'development_oracle_crop_only', 'references': refs,
        'candidates_sha256': sha256(stage / 'candidates.csv'), 'review_sha256': sha256(stage / 'review.csv'),
        'variants_sha256': sha256(out / 'variants.csv'), 'pairs_sha256': sha256(out / 'pairs.json'),
        'decisions': dict(Counter(r['decision'] for r in reviews)), 'crop_expansion': 2.0,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Prepared {len(pairs)} reviewed pairs at {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['collect', 'prepare'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', type=Path)
    parser.add_argument('--reference-root', type=Path, action='append', default=[])
    parser.add_argument('--target', type=int, default=30)
    args = parser.parse_args()
    if args.action == 'collect':
        collect(args.out, args.reference_root, args.target)
    else:
        if args.stage is None:
            parser.error('prepare requires --stage')
        prepare(args.stage, args.out, args.reference_root)


if __name__ == '__main__':
    main()
