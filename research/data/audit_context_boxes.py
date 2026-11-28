"""Measure annotated known-product overlap in Fashionpedia Near-OOD crops."""
import argparse
from collections import Counter
import json

import pyarrow.parquet as pq

from prepare_fashionpedia_context import FASHIONPEDIA_CAT_MAP


def audit(path):
    counts = Counter()
    pads = (0.0, 0.35, 0.5, 0.65)
    for batch in pq.ParquetFile(path).iter_batches(columns=["width", "height", "objects"]):
        for row in batch.to_pylist():
            objects = row["objects"]
            known, unknown = [], []
            for cat, box in zip(objects["category"], objects["bbox"]):
                if cat not in FASHIONPEDIA_CAT_MAP:
                    continue
                (unknown if FASHIONPEDIA_CAT_MAP[cat][0] == "other" else known).append(box)
            for x,y,r,b in unknown:
                if min(r-x, b-y) < 36:
                    continue
                counts["eligible_boxes"] += 1
                cx, cy = (r+x)/2, (b+y)/2
                for pad in pads:
                    half = max(r-x,b-y)*(0.5+pad)
                    left, right = max(0,round(cx-half)), min(row["width"],round(cx+half))
                    top, bottom = max(0,round(cy-half)), min(row["height"],round(cy+half))
                    area = (right-left)*(bottom-top)
                    intersections = (max(0,min(right,xx)-max(left,x0))*max(0,min(bottom,yy)-max(top,y0))
                                     for x0,y0,xx,yy in known)
                    if area > 0 and max(intersections, default=0) >= 0.1*area:
                        counts[f"known_box_covers_10pct_at_pad_{pad}"] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet")
    print(json.dumps(audit(parser.parse_args().parquet), indent=2))
