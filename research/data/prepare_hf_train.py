"""Prepare the cross-source HuggingFace training split (ashraq/fashion-product-images-small).

Extracts a balanced known-class + Near-OOD subset from the first Parquet shard of
`ashraq/fashion-product-images-small`, deduplicated against `rely-diag-v1.csv` via
exact SHA-256 (and optional dHash <= 4 when `--test-data-root` is supplied).

Default quotas yield 1,633 disjoint training samples on shard 0:
    top: 200, pants: 200, shoe: 200, earrings: 200, necklace: 170, ring: 63, glasses: 200, other (near-ood): 400.

Usage:
    python research/data/prepare_hf_train.py \
        --parquet /root/autodl-tmp/datasets/fashion_part0.parquet \
        --data-root /root/autodl-tmp/datasets \
        --manifest research/data/manifests/rely-train-hf-v1.csv
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import os
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "data"))

from collect_train import load_test_blacklist, verify_disjoint
from collect_wikimedia import dhash64, near_duplicate

ARTICLE_TYPE_MAP = {
    **{k: ("top", "clean") for k in ("Tshirts", "Shirts", "Tops", "Sweatshirts", "Sweaters", "Jackets")},
    **{k: ("pants", "clean") for k in ("Jeans", "Trousers", "Shorts", "Track Pants", "Leggings")},
    **{k: ("shoe", "clean") for k in ("Casual Shoes", "Sports Shoes", "Heels", "Sandals", "Formal Shoes", "Boots")},
    "Earrings": ("earrings", "clean"),
    "Necklace and Chains": ("necklace", "clean"),
    "Pendant": ("necklace", "clean"),
    "Ring": ("ring", "clean"),
    "Sunglasses": ("glasses", "clean"),
    "Eyeglasses": ("glasses", "clean"),
    **{
        k: ("other", "near-ood")
        for k in ("Watches", "Handbags", "Backpacks", "Belts", "Caps", "Dresses", "Skirts", "Scarves", "Bracelet", "Wallets")
    },
}

DEFAULT_LIMITS = {
    "top": 200,
    "pants": 200,
    "shoe": 200,
    "earrings": 200,
    "necklace": 200,
    "ring": 200,
    "glasses": 200,
    "other": 400,
}


def prepare_hf_train(
    parquet_path,
    data_root,
    manifest_path,
    test_manifest,
    test_data_root=None,
    dataset_name="rely-train-hf-v1",
    limits=None,
    overwrite=False,
):
    """Extract disjoint training images and write frozen CSV manifest from HF Parquet shard."""
    import pyarrow.parquet as pq

    manifest_path = Path(manifest_path)
    if manifest_path.exists() and not overwrite:
        raise SystemExit(f"{manifest_path} already exists; pass --overwrite or bump version.")
    data_root = Path(data_root)
    limits = dict(limits or DEFAULT_LIMITS)

    test_shas, _, test_dhashes = load_test_blacklist(test_manifest, test_data_root)
    tbl = pq.read_table(Path(parquet_path), columns=["id", "articleType", "image"])

    counts = defaultdict(int)
    seen_shas = set(test_shas)
    rows = []

    for i in range(tbl.num_rows):
        article_type = tbl["articleType"][i].as_py()
        if article_type not in ARTICLE_TYPE_MAP:
            continue
        label, domain = ARTICLE_TYPE_MAP[article_type]
        if counts[label] >= limits[label]:
            continue

        img_dict = tbl["image"][i].as_py()
        im = Image.open(io.BytesIO(img_dict["bytes"])).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        raw = buf.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        if sha in seen_shas:
            continue
        if test_dhashes and near_duplicate(dhash64(im), test_dhashes):
            continue

        seen_shas.add(sha)
        counts[label] += 1
        item_id = f"hf-{label}-{counts[label]:04d}"
        rel_path = f"{dataset_name}/{label}/{item_id}.jpg"
        out_img = data_root / rel_path
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_img.write_bytes(raw)

        rows.append({
            "id": item_id,
            "path": rel_path,
            "label": label,
            "sub_label": article_type,
            "domain": domain,
            "license": "HF",
            "artist": "fashion-small",
            "sha256": sha,
            "source": f"hf://fashion/{tbl['id'][i].as_py()}",
        })
        if all(counts[k] >= limits[k] for k in limits):
            break

    verify_disjoint(rows, test_manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "path", "label", "sub_label", "domain", "license", "artist", "sha256", "source"]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("Prepared:", dict(counts), "total=", len(rows), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True, help="Path to fashion-product-images-small parquet shard")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", ROOT / "research" / "data" / "raw")))
    parser.add_argument("--manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-train-hf-v1.csv")
    parser.add_argument("--test-manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv")
    parser.add_argument("--test-data-root", type=Path, default=None)
    parser.add_argument("--dataset-name", default="rely-train-hf-v1")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare_hf_train(
        args.parquet,
        args.data_root,
        args.manifest,
        args.test_manifest,
        test_data_root=args.test_data_root,
        dataset_name=args.dataset_name,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
