"""Recompute archived independent-set results with normalized source clusters."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "eval")]

from compare import compare_runs
from research.data.context_identity import load_source_groups
from report import evaluate


RUNS = [
    "fp32-zeroshot-native",
    "global-source-fixed",
    "patch-adapter-global-source-fixed",
    "patch-local-source-fixed",
    "joint-source-fixed",
]

PAIRS = [
    ("fp32-zeroshot-native", "patch-local-source-fixed"),
    ("fp32-zeroshot-native", "joint-source-fixed"),
    ("global-source-fixed", "patch-local-source-fixed"),
    ("global-source-fixed", "joint-source-fixed"),
    ("patch-local-source-fixed", "joint-source-fixed"),
]


def load_records(run_dir):
    lines = (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path(__file__).with_name("runs"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "research/data/manifests/rely-ctx-indep-final.csv",
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("corrected-recompute.json"))
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--source-groups", type=Path, default=Path(__file__).with_name("source-groups.csv"))
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    source_groups = load_source_groups(manifest_rows, args.source_groups)
    manifest_ids = {row["id"] for row in manifest_rows}
    if len(manifest_ids) != len(manifest_rows):
        raise ValueError("Manifest contains duplicate IDs")

    result = {
        "manifest": args.manifest.name,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "source_groups_sha256": hashlib.sha256(args.source_groups.read_bytes()).hexdigest(),
        "n": len(manifest_rows),
        "n_source_groups": len(set(source_groups.values())),
        "bootstrap_resamples": args.n_boot,
        "runs": {},
        "paired": {},
    }
    for name in RUNS:
        records = load_records(args.runs / name)
        record_ids = {row["id"] for row in records}
        if record_ids != manifest_ids or len(record_ids) != len(records):
            raise ValueError(f"{name} does not match the 191-row manifest exactly")
        expected = {row["id"]: row for row in manifest_rows}
        for record in records:
            if any(record[k] != expected[record["id"]][k] for k in ("sha256", "label", "domain")):
                raise ValueError(f"Prediction identity differs: {name}/{record['id']}")
        metrics, _ = evaluate(records)
        result["runs"][name] = {
            "macro_f1": metrics["operating_point"]["known_macro_f1"],
            "accept_accuracy": metrics["operating_point"]["known_accept_accuracy"],
            "false_reject_rate": metrics["operating_point"]["known_false_reject_rate"],
            "confusion_rate": metrics["operating_point"]["known_confusion_rate"],
            "ece": metrics["threshold_free"]["ece_known_msp_15bins"],
            "by_class_f1": {label: values["f1"] for label, values in metrics["by_class"].items()},
        }
    for base, candidate in PAIRS:
        key = f"{candidate}_vs_{base}"
        result["paired"][key] = {
            "plain": compare_runs(args.runs / base, args.runs / candidate, n_boot=args.n_boot),
            "by_source": compare_runs(
                args.runs / base,
                args.runs / candidate,
                n_boot=args.n_boot,
                source_groups=source_groups,
            ),
        }

    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "output": str(args.output),
        "n": result["n"],
        "n_source_groups": result["n_source_groups"],
        "runs": {name: values["macro_f1"] for name, values in result["runs"].items()},
        "paired": {
            name: {
                "plain": values["plain"]["delta_macro_f1"],
                "by_source": values["by_source"]["delta_macro_f1"],
            }
            for name, values in result["paired"].items()
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
