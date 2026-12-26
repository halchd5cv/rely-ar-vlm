"""Frozen V-STaR geometry transfer. Never uses text, answers, pixels or VLM outputs."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.visual_memory import c76_design, c79, post78_evidence as ev

SHA = "205b594291ebc0c32643171f67a240928c734452eccb0760c22f94586a076f0f"


def map_row(row, counts, *, drop_invalid=False):
    w, h, n = row["width"], row["height"], row["frame_count"]
    frames, boxes = [], []
    for b in row["bboxes"]:
        t = b["frame_index"]
        xy = [b[k] for k in ("xmin", "ymin", "xmax", "ymax")]
        bounded = [max(0, min(x, lim)) for x, lim in zip(xy, (w, h, w, h))]
        counts["boxes"] += 1
        counts["frame_outside"] += int(not 0 <= t < n)
        counts["box_outside"] += int(xy != bounded)
        if drop_invalid and (not 0 <= t < n or xy != bounded):
            continue
        frames.append(max(0, min(t, n - 1)))
        boxes.append(np.array(bounded) / [w, h, w, h])
    track = dict(frame_ids=frames, bounding_boxes=boxes, is_masked=[False]*len(frames))
    obj = ev.map_track(track, dict(resolution=[h, w], num_frames=n))
    # Split on ALL annotated slots, including boxes missing every lattice point.
    slots = sorted({round(t * 255 / (n - 1)) for t in frames})
    if len(slots) < 2:
        return obj, None
    cut = slots[len(slots)//2]
    halves = [obj._replace(cells={t: m for t, m in obj.cells.items() if (t < cut) == early})
              for early in (True, False)]
    return obj, halves


def evaluate_rows(rows, *, drop_invalid=False):
    videos, split, counts = defaultdict(list), defaultdict(list), Counter()
    for row in rows:
        obj, halves = map_row(row, counts, drop_invalid=drop_invalid)
        videos[row["vid"]].append([obj])
        if halves:
            split[row["vid"]].append(halves)
    policy = c79.frozen_distributions()
    scores, totals = ev.evaluate(videos, policy)
    both, sub = ev.evaluate(split, policy)
    counts.update(totals)
    counts.update(split_videos=sub["videos"], split_questions=sub["questions"])
    return {**{k: scores[k] for k in ("all", "edge", "center")}, "both_halves": both["all"]}, counts


def analyze(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected V-STaR annotation file")
    rows = json.loads(raw)
    scores, counts = evaluate_rows(rows)
    y = scores["all"]
    delta = np.column_stack([y["pair"] - y[k] for k in c79.CONTROLS])
    tests = dict(zip(c79.CONTROLS, ev.compare(delta)))
    for k, p in c76_design.holm_adjust({k: x["p"] for k, x in tests.items()}).items():
        tests[k]["holm"] = p
    passed = all(x["delta_pp"] > 0 and x["ci95_pp"][0] > 0 and x["holm"] < .05
                 for x in tests.values())
    # Sensitivity only. Retain every question even when some boxes are discarded.
    alt, alt_counts = evaluate_rows(rows, drop_invalid=True)
    return dict(sha256=SHA, metric="V-STaR geometry, video-equal percentages", counts=counts,
                pct=ev.describe(scores), pair_minus_control=tests, transfer_pass=passed,
                sensitivity_drop_invalid_boxes=dict(counts=alt_counts, pct=ev.describe(alt)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="V_STaR_test.json")
    print(json.dumps(analyze(parser.parse_args().annotations), indent=2, allow_nan=False))
