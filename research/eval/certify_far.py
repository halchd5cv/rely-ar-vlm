"""Evaluate a pre-frozen service rule on a separately collected certification set."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/data"), str(ROOT / "research/methods"), str(ROOT / "research/eval")]
from collect_train import verify_disjoint
from compare import _load
from gla_calibrator import rcps_binomial_ucb


def assess(run, manifest, development_manifests, target=0.06, delta=0.05):
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if meta.get("calibration_mode") != "fixed":
        raise ValueError("Requires predictions from a frozen fixed operating point")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for development in development_manifests:
        verify_disjoint(rows, development)
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated images in certification manifest")
    predictions = _load(run)
    if len(rows) != len(predictions) or {r["id"] for r in rows} != predictions.keys():
        raise ValueError("Certification manifest IDs differ from predictions")
    n = k = 0
    for r in rows:
        p = predictions[r["id"]]
        if any(p[key] != r[key] for key in ("sha256", "label", "domain")):
            raise ValueError(f"Prediction disagrees with certification manifest: {r['id']}")
        if r["label"] == "other":
            n += 1
            k += int(p["decision"] != "other")
    upper = rcps_binomial_ucb(k, n, delta)
    return dict(unknown=n, false_accepts=k, far=k/n, upper=upper, delta=delta,
                target=target, passes=upper <= target, adapter_sha256=meta.get("adapter_sha256"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--development", type=Path, nargs="+", required=True,
                        help="All prior training, tuning and model-selection manifests")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.manifest, args.development), indent=2))
