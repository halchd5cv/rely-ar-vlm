"""Build dual-domain training manifest combining white-background HF catalog + real-world Fashionpedia context crops.

Reads a `detection-datasets/fashionpedia` Parquet shard (CVPR 2020 real-world wearing/street photos
with 46-class bounding boxes), extracts context-padded single-product wearing crops for:
  - Known classes (domain='context'): top, pants, shoe, glasses
  - Near-OOD classes (domain='near-ood'): dress, skirt, hat, watch, belt, bag, scarf

Deduplicates strictly against `rely-diag-v1.csv` (SHA-256 + optional dHash <= 4), and merges
with `rely-train-hf-v1.csv` (1,633 studio + Near-OOD samples, including earrings/necklace/ring)
into a unified dual-domain training manifest (`rely-train-dual-v2.csv`).

Usage (AutoDL GPU):
    python research/data/prepare_fashionpedia_context.py \
        --fashionpedia-parquet /root/autodl-tmp/datasets/train-00000-of-00007-fe108070118553c3.parquet \
        --base-manifest research/data/manifests/rely-train-hf-v1.csv \
        --test-manifest research/data/manifests/rely-diag-v1.csv \
        --data-root /root/autodl-tmp/datasets \
        --out-manifest research/data/manifests/rely-train-dual-v2.csv
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "data"))

from collect_train import load_test_blacklist, verify_disjoint
from collect_wikimedia import dhash64, near_duplicate

# Standard 0-indexed Fashionpedia 46-class category IDs -> (rely_label, sub_label, domain)
FASHIONPEDIA_CAT_MAP = {
    0: ("top", "shirt_blouse", "context"),
    1: ("top", "tshirt_sweatshirt", "context"),
    2: ("top", "sweater", "context"),
    3: ("top", "cardigan", "context"),
    4: ("top", "jacket", "context"),
    5: ("top", "vest", "context"),
    9: ("top", "coat", "context"),
    6: ("pants", "pants", "context"),
    7: ("pants", "shorts", "context"),
    23: ("shoe", "shoe", "context"),
    13: ("glasses", "glasses", "context"),
    # Real-world wearing Near-OOD distractors
    8: ("other", "skirt", "near-ood"),
    10: ("other", "dress", "near-ood"),
    14: ("other", "hat", "near-ood"),
    18: ("other", "watch", "near-ood"),
    19: ("other", "belt", "near-ood"),
    24: ("other", "bag_wallet", "near-ood"),
    25: ("other", "scarf", "near-ood"),
}

DEFAULT_CONTEXT_LIMITS = {
    "top": 160,
    "pants": 160,
    "shoe": 160,
    "glasses": 160,
    "other": 200,
}


def crop_with_context(im, bbox, pad_ratio=0.50):
    """Crop [x0, y0, x1, y1] with real wearing background padding on all sides."""
    w, h = im.size
    x0, y0, x1, y1 = [float(v) for v in bbox]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    # Keep crop near-square when padding so center-crop retains both product and real context
    side = max(bw, bh) * (1.0 + 2.0 * float(pad_ratio))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    nx0 = max(0, int(round(cx - 0.5 * side)))
    ny0 = max(0, int(round(cy - 0.5 * side)))
    nx1 = min(w, int(round(cx + 0.5 * side)))
    ny1 = min(h, int(round(cy + 0.5 * side)))
    if nx1 - nx0 < 32 or ny1 - ny0 < 32:
        return None
    return im.crop((nx0, ny0, nx1, ny1))


def prepare_fashionpedia_context(
    parquet_path,
    base_manifest,
    data_root,
    out_manifest,
    test_manifest,
    test_data_root=None,
    dataset_name="rely-train-fp-ctx-v1",
    limits=None,
    min_box_side=36,
    seed=42,
    overwrite=False,
):
    """Extract context-domain crops from Fashionpedia and merge with base studio manifest."""
    import pyarrow.parquet as pq

    out_manifest = Path(out_manifest)
    if out_manifest.exists() and not overwrite:
        raise SystemExit(f"{out_manifest} already exists; pass --overwrite or bump version.")
    data_root = Path(data_root)
    limits = dict(limits or DEFAULT_CONTEXT_LIMITS)
    rng = np.random.default_rng(seed)

    base_rows = []
    seen_shas, _, test_dhashes = load_test_blacklist(test_manifest, test_data_root)
    if base_manifest is not None:
        with Path(base_manifest).open(encoding="utf-8", newline="") as f:
            base_rows = list(csv.DictReader(f))
        if not base_rows:
            raise ValueError(f"Empty base manifest: {base_manifest}")
        for r in base_rows:
            if r.get("sha256"):
                seen_shas.add(r["sha256"].strip())

    pf = pq.ParquetFile(Path(parquet_path))
    counts = defaultdict(int)
    new_rows = []

    # Priority order: rarer accessories (glasses) first so they get first pick from each image
    label_priority = {"glasses": 0, "shoe": 1, "pants": 2, "top": 3, "other": 4}

    for rg_idx in range(pf.num_row_groups):
        if all(counts[k] >= limits[k] for k in limits):
            break
        tbl = pf.read_row_group(rg_idx, columns=["image_id", "image", "objects"])
        image_ids = tbl["image_id"].to_pylist()
        images_col = tbl["image"].to_pylist()
        objects_col = tbl["objects"].to_pylist()

        for img_id, img_dict, objs in zip(image_ids, images_col, objects_col):
            if all(counts[k] >= limits[k] for k in limits):
                break
            cats = objs.get("category") or []
            bboxes = objs.get("bbox") or []
            areas = objs.get("area") or [0] * len(cats)

            # Collect valid candidate boxes in this image whose label still needs samples
            cands = []
            for cat, bbox, area in zip(cats, bboxes, areas):
                if cat not in FASHIONPEDIA_CAT_MAP:
                    continue
                label, sub_label, domain = FASHIONPEDIA_CAT_MAP[cat]
                if counts[label] >= limits[label]:
                    continue
                bw, bh = float(bbox[2]) - float(bbox[0]), float(bbox[3]) - float(bbox[1])
                if min(bw, bh) < min_box_side:
                    continue
                cands.append((label_priority[label], -float(area), label, sub_label, domain, bbox))

            if not cands:
                continue
            cands.sort(key=lambda x: (x[0], x[1]))
            _, _, label, sub_label, domain, bbox = cands[0]

            try:
                im = Image.open(io.BytesIO(img_dict["bytes"])).convert("RGB")
            except Exception:
                continue

            pad = float(rng.uniform(0.35, 0.65))
            crop = crop_with_context(im, bbox, pad_ratio=pad)
            if crop is None:
                continue
            # Cap max edge at 512px to keep disk footprint small and feature extraction fast
            if max(crop.size) > 512:
                crop.thumbnail((512, 512), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=92)
            raw = buf.getvalue()
            sha = hashlib.sha256(raw).hexdigest()
            if sha in seen_shas:
                continue
            if test_dhashes and near_duplicate(dhash64(crop), test_dhashes):
                continue

            seen_shas.add(sha)
            counts[label] += 1
            item_id = f"fp-{domain}-{label}-{counts[label]:04d}"
            rel_path = f"{dataset_name}/{domain}_{label}/{item_id}.jpg"
            out_img = data_root / rel_path
            out_img.parent.mkdir(parents=True, exist_ok=True)
            out_img.write_bytes(raw)

            new_rows.append({
                "id": item_id,
                "path": rel_path,
                "label": label,
                "sub_label": sub_label,
                "domain": domain,
                "license": "Fashionpedia-CC",
                "artist": "fashionpedia",
                "sha256": sha,
                "source": f"hf://fashionpedia/{img_id}",
            })

    merged = base_rows + new_rows
    verify_disjoint(merged, test_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "path", "label", "sub_label", "domain", "license", "artist", "sha256", "source"]
    with out_manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged)

    print(
        f"Prepared Fashionpedia context: {dict(counts)} (new={len(new_rows)}, base={len(base_rows)}, merged={len(merged)})",
        flush=True,
    )
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fashionpedia-parquet", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-train-hf-v1.csv")
    parser.add_argument("--test-manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", "/root/autodl-tmp/datasets")))
    parser.add_argument("--test-data-root", type=Path, default=None)
    parser.add_argument("--out-manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-train-dual-v2.csv")
    parser.add_argument("--dataset-name", default="rely-train-fp-ctx-v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare_fashionpedia_context(
        args.fashionpedia_parquet,
        args.base_manifest,
        args.data_root,
        args.out_manifest,
        args.test_manifest,
        test_data_root=args.test_data_root,
        dataset_name=args.dataset_name,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
