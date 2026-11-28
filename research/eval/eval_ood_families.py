"""Frozen B/32 service on annotated Fashionpedia boxes, one crop per source image."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import sys

from PIL import Image
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/data")]
from prepare_fashionpedia_context import FASHIONPEDIA_CAT_MAP
from product_vision import MODEL_DIR, ProductClassifier, Unrecognized

# Names and Pascal VOC coordinates follow detection-datasets/fashionpedia's dataset card.
FAMILIES = {14: "hat", 24: "bag_wallet", 17: "glove", 22: "sock"}


def evaluate(parquet, output):
    shard = pq.ParquetFile(parquet)
    candidates = []
    for batch in shard.iter_batches(columns=["image_id", "objects"]):
        for row in batch.to_pylist():
            objects = row["objects"]
            boxes = list(zip(objects["category"], objects["bbox"], objects["bbox_id"]))
            known = [b for c,b,_ in boxes if c in FASHIONPEDIA_CAT_MAP and FASHIONPEDIA_CAT_MAP[c][0] != "other"]
            for category, box, box_id in boxes:
                if category not in FAMILIES:
                    continue
                x,y,r,b = map(round,box)
                if min(r-x,b-y) < 36:
                    continue
                overlap = [max(0,min(r,xx)-max(x,x0))*max(0,min(b,yy)-max(y,y0)) for x0,y0,xx,yy in known]
                if max(overlap,default=0) >= 0.1*(r-x)*(b-y):
                    continue
                rank = hashlib.sha256(f"42/{row['image_id']}/{box_id}".encode()).digest()
                candidates.append((rank,row["image_id"],box_id,category,(x,y,r,b)))
    chosen = {}
    counts = dict.fromkeys(FAMILIES, 0)
    for _, image_id, box_id, category, box in sorted(candidates):
        if image_id not in chosen and counts[category] < 32:
            chosen[image_id] = (box_id, category, box)
            counts[category] += 1
    classifier = ProductClassifier(MODEL_DIR, mode="causal_adapter", use_fp32=True,
                                   adapter_path=ROOT/"research/results/trained-causal-gla/causal_gla_adapter.npz")
    with io.StringIO(newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id","box_id","family","coverage","xyxy","decision"])
        for batch in shard.iter_batches(columns=["image_id","image"],batch_size=16):
            for i,image_id in enumerate(batch.column(0).to_pylist()):
                if image_id not in chosen:
                    continue
                box_id,category,box = chosen[image_id]
                with Image.open(io.BytesIO(batch.column(1)[i].as_py()["bytes"])) as photo:
                    crop = photo.convert("RGBA").crop(box)
                try:
                    decision = classifier(crop)
                except Unrecognized:
                    decision = "other"
                writer.writerow([image_id,box_id,FAMILIES[category],
                                 "covered" if category in (14,24) else "unlisted",box,decision])
        with output.open("x", encoding="utf-8", newline="") as target:
            target.write(stream.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    evaluate(args.parquet,args.output)
