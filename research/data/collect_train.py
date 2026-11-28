"""Collect an independent cross-source training dataset strictly disjoint from rely-diag-v1.

Leakage prevention guarantees:
1. Loads every SHA-256 and Wikimedia source URL from `rely-diag-v1.csv` as an exclusion blacklist.
2. Uses distinct search queries from `collect_wikimedia.py`.
3. Optionally loads test-set dHashes (if `--test-data-root` is given) to reject near-duplicates
   with Hamming distance <= 4.

Usage (on AutoDL or local machine):
    python research/data/collect_train.py --data-root /root/autodl-tmp/datasets
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import os
from pathlib import Path
import sys
import time

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "data"))

from collect_wikimedia import api_search, dhash64, fetch_candidate, near_duplicate

# Disjoint training queries (clean + context known classes + near-ood / far-ood)
TRAIN_SPECS = [
    ("top", "top", "clean", 40, [
        'filetype:bitmap polo shirt garment',
        'filetype:bitmap cardigan knitwear museum',
        'filetype:bitmap vest waistcoat costume',
        'filetype:bitmap sweatshirt pullover clothing',
    ]),
    ("top", "top", "context", 40, [
        'filetype:bitmap portrait wearing flannel shirt',
        'filetype:bitmap person wearing denim jacket city',
        'filetype:bitmap runner wearing tank top',
        'filetype:bitmap musician wearing hoodie stage',
    ]),
    ("pants", "pants", "clean", 40, [
        'filetype:bitmap chino trousers garment',
        'filetype:bitmap cargo pants clothing',
        'filetype:bitmap linen trousers museum',
        'filetype:bitmap athletic shorts garment',
    ]),
    ("pants", "pants", "context", 40, [
        'filetype:bitmap cyclist wearing shorts outdoor',
        'filetype:bitmap commuter wearing trousers street',
        'filetype:bitmap dancer wearing leggings studio',
        'filetype:bitmap tourist wearing jeans walking',
    ]),
    ("shoe", "shoe", "clean", 40, [
        'filetype:bitmap leather oxford shoe museum',
        'filetype:bitmap loafer footwear isolated',
        'filetype:bitmap sandal leather museum',
        'filetype:bitmap hiking boot footwear',
    ]),
    ("shoe", "shoe", "context", 40, [
        'filetype:bitmap marathon runner shoes road',
        'filetype:bitmap person wearing leather boots outdoor',
        'filetype:bitmap basketball sneakers court feet',
        'filetype:bitmap walking sandals beach feet',
    ]),
    ("earrings", "earrings", "clean", 40, [
        'filetype:bitmap hoop earrings jewelry',
        'filetype:bitmap silver earrings museum',
        'filetype:bitmap stud earring jewelry',
        'filetype:bitmap pearl earring museum',
    ]),
    ("earrings", "earrings", "context", 40, [
        'filetype:bitmap singer wearing hoop earrings portrait',
        'filetype:bitmap model wearing silver earrings closeup',
        'filetype:bitmap woman wearing pearl earrings smiling',
    ]),
    ("necklace", "necklace", "clean", 40, [
        'filetype:bitmap silver chain necklace jewelry',
        'filetype:bitmap gold locket pendant museum',
        'filetype:bitmap choker necklace jewelry',
        'filetype:bitmap beaded necklace artifact',
    ]),
    ("necklace", "necklace", "context", 40, [
        'filetype:bitmap woman wearing gold chain necklace portrait',
        'filetype:bitmap man wearing pendant necklace portrait',
        'filetype:bitmap person wearing silver necklace closeup',
    ]),
    ("ring", "ring", "clean", 40, [
        'filetype:bitmap diamond ring jewelry closeup',
        'filetype:bitmap silver band ring museum',
        'filetype:bitmap bronze ring artifact',
        'filetype:bitmap ruby sapphire ring museum',
    ]),
    ("ring", "ring", "context", 40, [
        'filetype:bitmap bride hand ring bouquet',
        'filetype:bitmap musician hand ring guitar',
        'filetype:bitmap hand wearing gold rings closeup',
    ]),
    ("glasses", "glasses", "clean", 40, [
        'filetype:bitmap aviator sunglasses isolated',
        'filetype:bitmap tortoiseshell eyeglasses frame',
        'filetype:bitmap round spectacles museum',
        'filetype:bitmap safety glasses eyewear',
    ]),
    ("glasses", "glasses", "context", 40, [
        'filetype:bitmap scientist wearing glasses lab',
        'filetype:bitmap pilot wearing sunglasses outdoor',
        'filetype:bitmap student reading wearing eyeglasses',
    ]),
    # Near-OOD for Energy Margin Regularization
    ("other", "hat", "near-ood", 35, ['filetype:bitmap beanie hat knit', 'filetype:bitmap cowboy hat museum']),
    ("other", "dress_skirt", "near-ood", 35, ['filetype:bitmap wedding dress museum', 'filetype:bitmap denim skirt clothing']),
    ("other", "wrist", "near-ood", 35, ['filetype:bitmap mechanical watch dial', 'filetype:bitmap gold bracelet museum']),
    ("other", "bag", "near-ood", 35, ['filetype:bitmap tote bag canvas', 'filetype:bitmap messenger bag leather']),
    ("other", "belt_scarf", "near-ood", 35, ['filetype:bitmap wool scarf plaid', 'filetype:bitmap necktie silk museum']),
    # Far-OOD
    ("other", "far_misc", "far-ood", 60, [
        'filetype:bitmap bicycle parked street',
        'filetype:bitmap espresso coffee cup table',
        'filetype:bitmap hardcover book desk',
        'filetype:bitmap acoustic guitar wood',
    ]),
]


def load_test_blacklist(test_manifest_path, test_data_root=None):
    """Return (sha_set, source_set, dhash_list) from frozen test manifest."""
    shas, sources, dhashes = set(), set(), []
    with Path(test_manifest_path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not all((row.get(k) or "").strip() for k in ("id", "source", "sha256")):
                raise ValueError(f"Incomplete leakage metadata in {test_manifest_path}")
            shas.add(row["sha256"].strip())
            sources.add(row["source"].strip())
            if test_data_root is not None:
                p = Path(test_data_root) / row["path"]
                with Image.open(p) as im:
                    dhashes.append(dhash64(ImageOps.exif_transpose(im).convert("RGB")))
    if not shas:
        raise ValueError(f"Empty test manifest: {test_manifest_path}")
    return shas, sources, dhashes


def verify_disjoint(train_rows, test_manifest_path):
    """Raise ValueError if any training row overlaps frozen test manifest by SHA-256 or source."""
    test_shas, test_sources, _ = load_test_blacklist(test_manifest_path)
    if any(not r.get("sha256") or not r.get("source") for r in train_rows):
        raise ValueError("Training samples must have both source and sha256")
    overlap_sha = [r["id"] for r in train_rows if r.get("sha256") in test_shas]
    overlap_src = [r["id"] for r in train_rows if r.get("source") in test_sources]
    if overlap_sha or overlap_src:
        raise ValueError(f"Test leakage detected! sha_overlap={overlap_sha[:5]}, source_overlap={overlap_src[:5]}")
    return True


def collect_train(manifest_path, data_root, test_manifest, test_data_root=None, dataset_name="rely-train-v1"):
    if manifest_path.exists():
        raise SystemExit(f"{manifest_path} already exists; bump version instead of overwriting.")
    dataset_dir = data_root / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    seen_sha, seen_sources, seen_dhash = load_test_blacklist(test_manifest, test_data_root)
    seen_titles = set()
    rows = []
    print(f"Loaded test blacklist: {len(seen_sha)} shas, {len(seen_sources)} sources, {len(seen_dhash)} dHashes", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for label, sub_label, domain, target, queries in TRAIN_SPECS:
            collected = 0
            bucket_dir = dataset_dir / f"{domain}_{sub_label}"
            bucket_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[train | {domain:8} | {label:8} ({sub_label})] target={target}", flush=True)

            for q in queries:
                if collected >= target:
                    break
                try:
                    pages = [p for p in api_search(q, limit=48) if p.get("title") not in seen_titles]
                except Exception as exc:
                    print(f"  search warning ({q[:36]}...): {exc}", flush=True)
                    time.sleep(2.5)
                    continue

                for start in range(0, len(pages), 6):
                    if collected >= target:
                        break
                    batch = pages[start:start + 6]
                    for cand in pool.map(lambda p: fetch_candidate(p, domain), batch):
                        if collected >= target:
                            break
                        if cand is None or cand["title"] in seen_titles or cand["source"] in seen_sources:
                            continue
                        if cand["raw_sha"] in seen_sha or cand["jpg_sha"] in seen_sha or near_duplicate(cand["dhash"], seen_dhash):
                            continue

                        idx = collected + 1
                        item_id = f"tr-{domain}-{sub_label}-{idx:03d}"
                        out_file = bucket_dir / f"{item_id}.jpg"
                        out_file.write_bytes(cand["jpg_bytes"])

                        seen_titles.add(cand["title"])
                        seen_sources.add(cand["source"])
                        seen_sha.add(cand["raw_sha"])
                        seen_sha.add(cand["jpg_sha"])
                        seen_dhash.append(cand["dhash"])
                        collected += 1

                        rows.append({
                            "id": item_id,
                            "path": f"{dataset_name}/{domain}_{sub_label}/{item_id}.jpg",
                            "label": label,
                            "sub_label": sub_label,
                            "domain": domain,
                            "license": cand["lic"],
                            "artist": cand["artist"],
                            "sha256": cand["jpg_sha"],
                            "source": cand["source"],
                        })
                time.sleep(0.4)
            print(f"  -> collected {collected}/{target}", flush=True)

    verify_disjoint(rows, test_manifest)
    fieldnames = ["id", "path", "label", "sub_label", "domain", "license", "artist", "sha256", "source"]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} disjoint training items to {manifest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-train-v1.csv")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", ROOT / "research" / "data" / "raw")))
    parser.add_argument("--test-manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv")
    parser.add_argument("--test-data-root", type=Path, default=None)
    parser.add_argument("--dataset-name", default="rely-train-v1")
    args = parser.parse_args()
    collect_train(args.manifest, args.data_root, args.test_manifest, args.test_data_root, args.dataset_name)


if __name__ == "__main__":
    main()
