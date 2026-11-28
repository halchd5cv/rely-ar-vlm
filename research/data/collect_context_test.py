"""Collect an independent frozen Context test set from Wikimedia Commons.

Designed to resolve the Context sample scarcity in `rely-diag-v2` (where shoe and necklace
each had only 1 Context sample) without reusing any image, URL, or query from prior sets:
  1. Blacklists SHA-256, source URLs, and dHash (<= 4) across ALL prior manifests
     (rely-diag-v1, rely-diag-v2, rely-train-hf-v1, rely-train-dual-v2).
  2. Caps images per creator/artist (default: 2) to prevent multi-image book/shoot correlation.
  3. Uses disjoint Context-wearing queries across all 7 known product classes (default: 30/class).
  4. Never runs any classifier under test during collection; intended for subsequent manual
     visual audit via `research/data/audit_gallery.py`.

Usage (on machine with internet access, or AutoDL):
    python research/data/collect_context_test.py --data-root /root/autodl-tmp/datasets
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "data"))

from collect_train import load_test_blacklist
from collect_wikimedia import api_search, dhash64, fetch_candidate, near_duplicate

DEFAULT_BLACKLIST_MANIFESTS = [
    ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv",
    ROOT / "research" / "data" / "manifests" / "rely-diag-v2.csv",
    ROOT / "research" / "data" / "manifests" / "rely-train-hf-v1.csv",
    ROOT / "research" / "data" / "manifests" / "rely-train-dual-v2.csv",
]

# Disjoint Wikimedia queries targeting real-world wearing / in-situ Context scenes
CONTEXT_TEST_SPECS = [
    ("top", "top", "context", [
        'filetype:bitmap pedestrian wearing jacket coat street',
        'filetype:bitmap cyclist wearing jersey shirt',
        'filetype:bitmap student wearing sweater campus',
        'filetype:bitmap worker wearing t-shirt outdoor',
        'filetype:bitmap speaker wearing blazer shirt stage',
    ]),
    ("pants", "pants", "context", [
        'filetype:bitmap pedestrian wearing jeans street',
        'filetype:bitmap jogger wearing shorts park',
        'filetype:bitmap traveler wearing trousers station',
        'filetype:bitmap climber wearing pants outdoor',
        'filetype:bitmap dancer wearing trousers rehearsal',
    ]),
    ("shoe", "shoe", "context", [
        'filetype:bitmap pedestrian feet shoes sidewalk',
        'filetype:bitmap hiker boots trail mud',
        'filetype:bitmap dancer shoes floor stage',
        'filetype:bitmap commuter wearing sneakers train',
        'filetype:bitmap runner shoes track pavement',
    ]),
    ("earrings", "earrings", "context", [
        'filetype:bitmap woman portrait gold earrings',
        'filetype:bitmap model face silver earrings',
        'filetype:bitmap street portrait wearing earrings',
        'filetype:bitmap festival woman wearing earrings',
        'filetype:bitmap close up ear jewelry earring',
    ]),
    ("necklace", "necklace", "context", [
        'filetype:bitmap portrait woman wearing gold necklace',
        'filetype:bitmap woman collar pendant necklace',
        'filetype:bitmap portrait silver chain necklace',
        'filetype:bitmap street fashion wearing necklace',
        'filetype:bitmap performer wearing necklace stage',
    ]),
    ("ring", "ring", "context", [
        'filetype:bitmap hand holding cup wearing ring',
        'filetype:bitmap fingers wearing gold ring closeup',
        'filetype:bitmap pianist hands wearing ring',
        'filetype:bitmap person hand wearing silver ring',
        'filetype:bitmap couple hands wedding rings',
    ]),
    ("glasses", "glasses", "context", [
        'filetype:bitmap portrait professor wearing eyeglasses',
        'filetype:bitmap tourist wearing sunglasses street',
        'filetype:bitmap cyclist wearing sunglasses helmet',
        'filetype:bitmap journalist wearing glasses portrait',
        'filetype:bitmap barista wearing eyeglasses cafe',
    ]),
]


def load_combined_blacklists(manifest_paths, data_roots=None):
    """Merge SHA-256, source URLs, and optional dHashes from all prior manifests."""
    shas, sources, dhashes = set(), set(), []
    roots = [r for r in (data_roots or []) if r is not None]
    for m in manifest_paths:
        m_path = Path(m)
        if not m_path.exists():
            continue
        matched_root = None
        for dr in roots:
            matched_root = dr
            break
        s, src, dh = load_test_blacklist(m_path, matched_root)
        shas.update(s)
        sources.update(src)
        dhashes.extend(dh)
    return shas, sources, dhashes


def normalize_artist(artist):
    val = " ".join(str(artist or "").casefold().split())
    if not val or "unknown" in val:
        return None
    return val


def collect_context_test(
    manifest_path,
    data_root,
    blacklist_manifests=None,
    blacklist_data_roots=None,
    dataset_name="rely-ctx-indep-v1",
    target_per_class=30,
    max_per_artist=2,
    overwrite=False,
):
    """Collect independent Context images across 7 known classes with strict dedup & artist cap."""
    manifest_path = Path(manifest_path)
    if manifest_path.exists() and not overwrite:
        raise SystemExit(f"{manifest_path} already exists; pass --overwrite or bump version.")

    data_root = Path(data_root)
    dataset_dir = data_root / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    bl_paths = blacklist_manifests if blacklist_manifests is not None else DEFAULT_BLACKLIST_MANIFESTS
    seen_sha, seen_sources, seen_dhash = load_combined_blacklists(bl_paths, blacklist_data_roots)
    seen_titles = set()
    artist_counts = Counter()
    rows = []

    print(
        f"Loaded combined blacklist: {len(seen_sha)} shas, {len(seen_sources)} sources, {len(seen_dhash)} dHashes",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        for label, sub_label, domain, queries in CONTEXT_TEST_SPECS:
            collected = 0
            bucket_dir = dataset_dir / f"{domain}_{sub_label}"
            bucket_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[indep-ctx | {label:8}] target={target_per_class}", flush=True)

            for q in queries:
                if collected >= target_per_class:
                    break
                try:
                    pages = [p for p in api_search(q, limit=48) if p.get("title") not in seen_titles]
                except Exception as exc:
                    print(f"  search warning ({q[:36]}...): {exc}", flush=True)
                    time.sleep(2.5)
                    continue

                for start in range(0, len(pages), 6):
                    if collected >= target_per_class:
                        break
                    batch = pages[start:start + 6]
                    for cand in pool.map(lambda p: fetch_candidate(p, domain), batch):
                        if collected >= target_per_class:
                            break
                        if cand is None or cand["title"] in seen_titles or cand["source"] in seen_sources:
                            continue
                        if (
                            cand["raw_sha"] in seen_sha
                            or cand["jpg_sha"] in seen_sha
                            or near_duplicate(cand["dhash"], seen_dhash)
                        ):
                            continue
                        art_key = normalize_artist(cand.get("artist"))
                        if art_key is not None and artist_counts[art_key] >= max_per_artist:
                            continue

                        collected += 1
                        item_id = f"indep-{domain}-{sub_label}-{collected:03d}"
                        rel_path = f"{dataset_name}/{domain}_{sub_label}/{item_id}.jpg"
                        out_img = data_root / rel_path
                        out_img.write_bytes(cand["jpg_bytes"])

                        seen_titles.add(cand["title"])
                        seen_sources.add(cand["source"])
                        seen_sha.add(cand["raw_sha"])
                        seen_sha.add(cand["jpg_sha"])
                        seen_dhash.append(cand["dhash"])
                        if art_key is not None:
                            artist_counts[art_key] += 1

                        rows.append({
                            "id": item_id,
                            "path": rel_path,
                            "label": label,
                            "sub_label": sub_label,
                            "domain": domain,
                            "license": cand["license"],
                            "artist": cand["artist"],
                            "sha256": cand["jpg_sha"],
                            "source": cand["source"],
                        })
                        if collected % 10 == 0 or collected == target_per_class:
                            print(f"  {item_id} ({cand['license']}, artist={cand['artist'][:24]})", flush=True)

    fieldnames = ["id", "path", "label", "sub_label", "domain", "license", "artist", "sha256", "source"]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDone: {len(rows)} independent Context images written to {manifest_path}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "research" / "data" / "manifests" / "rely-ctx-indep-v1.csv",
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "research" / "data" / "raw")
    parser.add_argument("--dataset-name", default="rely-ctx-indep-v1")
    parser.add_argument("--target-per-class", type=int, default=30)
    parser.add_argument("--max-per-artist", type=int, default=2)
    parser.add_argument("--blacklist-data-root", type=Path, action="append", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    collect_context_test(
        args.manifest,
        args.data_root,
        blacklist_data_roots=args.blacklist_data_root,
        dataset_name=args.dataset_name,
        target_per_class=args.target_per_class,
        max_per_artist=args.max_per_artist,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
