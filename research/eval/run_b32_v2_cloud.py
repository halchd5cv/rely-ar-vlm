"""Evaluate the frozen B/32 split-repaired adapters on the v2 diagnostic set.

This is a diagnostic evaluation, not the final independent 191-image test.
Fixed mode transfers the source-fitted operating point. OOF5 mode refits
calibration from target-domain folds and must be reported as a diagnostic.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "eval"))

from report import evaluate

DEFAULT_MANIFEST = ROOT / "research" / "data" / "manifests" / "rely-diag-v2.csv"
DEFAULT_RUNS_ROOT = Path("/root/autodl-tmp/runs/causal-gla-v2-sha-split-20261129-115531")
DEFAULT_DATA_ROOT = Path("/root/autodl-tmp/datasets")
DEFAULT_BACKBONE = Path("/root/autodl-tmp/hf_cache/clip-vit-base-patch32")
BATCH_DIR = "seeds-123-2026-6G7Ogw"
S42_CALIBRATED_DIR = "s42-unique-calibration-vyq6vsy9"
EXPECTED_ROWS = 341
EXPECTED_DOMAINS = {"clean": 138, "context": 69, "near-ood": 61, "far-ood": 73}
EXPECTED_ADAPTER_SHA256 = {
    42: "f8d8d8bfc8b979e8c7f919d5a7c77ef7f116f6eba8e7e58c45ac04432d50f200",
    123: "82e9b3f55f6ab33fbee1fc46a0c5ed0ae99b9db0d46f3ba52bbe76a2efb98496",
    2026: "354de87cb45330c728f5586af21ee998b6e61a21fc0067fd8e7c7ead05b1446f",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_path(runs_root, seed):
    runs_root = Path(runs_root)
    if seed == 42:
        return runs_root / S42_CALIBRATED_DIR / "causal_gla_adapter.npz"
    return runs_root / BATCH_DIR / f"b32-v2-s{seed}" / "causal_gla_adapter.npz"


def load_and_validate_manifest(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} v2 rows, found {len(rows)}")
    if len({row["id"] for row in rows}) != EXPECTED_ROWS:
        raise ValueError("v2 manifest contains duplicate IDs")
    if len({row["sha256"] for row in rows}) != EXPECTED_ROWS:
        raise ValueError("v2 manifest contains duplicate image SHA-256 values")
    counts = {}
    for row in rows:
        counts[row["domain"]] = counts.get(row["domain"], 0) + 1
    if counts != EXPECTED_DOMAINS:
        raise ValueError(f"Unexpected v2 domain counts: {counts}")
    return rows


def verify_inputs(rows, data_root, runs_root):
    data_root = Path(data_root)
    adapters = {}
    for seed, expected in EXPECTED_ADAPTER_SHA256.items():
        path = adapter_path(runs_root, seed)
        if not path.is_file():
            raise FileNotFoundError(f"Missing seed {seed} adapter: {path}")
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"Seed {seed} adapter hash mismatch: {actual} != {expected}")
        adapters[seed] = {"path": str(path), "sha256": actual}

    missing = []
    mismatched = []
    for index, row in enumerate(rows, 1):
        path = data_root / row["path"]
        if not path.is_file():
            missing.append(str(path))
        elif sha256(path) != row["sha256"]:
            mismatched.append(str(path))
        if index % 50 == 0 or index == len(rows):
            print(f"[v2 preflight {index}/{len(rows)}]", flush=True)
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing {len(missing)} v2 images; first paths:\n{preview}")
    if mismatched:
        preview = "\n".join(mismatched[:10])
        raise ValueError(f"{len(mismatched)} v2 images differ from the manifest; first paths:\n{preview}")
    return adapters


def verify_result(out_dir, rows, adapter_sha256):
    predictions_path = out_dir / "predictions.jsonl"
    metrics_path = out_dir / "metrics.json"
    run_path = out_dir / "run.json"
    for path in (predictions_path, metrics_path, run_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    records = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    by_id = {row["id"]: row for row in rows}
    if len(records) != EXPECTED_ROWS or {row["id"] for row in records} != set(by_id):
        raise ValueError(f"{out_dir} does not contain exactly the frozen v2 IDs")
    for record in records:
        expected = by_id[record["id"]]
        for key in ("sha256", "label", "domain"):
            if record[key] != expected[key]:
                raise ValueError(f"{out_dir}: {record['id']} has mismatched {key}")

    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run["adapter_sha256"] != adapter_sha256:
        raise ValueError(f"{out_dir}: adapter hash in run.json is wrong")

    recomputed, _ = evaluate(records)
    stored = json.loads(metrics_path.read_text(encoding="utf-8"))
    checks = (
        ("operating_point", "known_macro_f1"),
        ("operating_point", "unknown_false_accept_rate"),
        ("threshold_free", "ece_known_msp_15bins"),
        ("bias_diagnosis", "macro_f1_drop_clean_to_context"),
    )
    for keys in checks:
        left, right = recomputed, stored
        for key in keys:
            left, right = left[key], right[key]
        if abs(float(left) - float(right)) > 1e-5:
            raise ValueError(f"{out_dir}: stored metric {'/'.join(keys)} does not recompute")
    return recomputed


def flatten_metrics(seed, mode, metrics):
    near = metrics["by_domain"].get("near-ood", {})
    return {
        "seed": seed,
        "calibration": mode,
        "macro_f1": metrics["operating_point"]["known_macro_f1"],
        "clean_f1": metrics["by_domain"]["clean"]["known_macro_f1"],
        "context_f1": metrics["by_domain"]["context"]["known_macro_f1"],
        "clean_to_context_drop": metrics["bias_diagnosis"]["macro_f1_drop_clean_to_context"],
        "ood_far": metrics["operating_point"]["unknown_false_accept_rate"],
        "near_fpr95": near.get("fpr_at_95tpr_vs_all_known"),
        "known_ece": metrics["threshold_free"]["ece_known_msp_15bins"],
    }


def write_summary(out_root, manifest, results, adapters, backbone, data_root, manifest_rows):
    ordered = sorted(results, key=lambda item: (item["calibration"], item["seed"]))
    (out_root / "summary.json").write_text(
        json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_root / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)

    lines = [
        "# B/32 v2 diagnostic evaluation",
        "",
        "This is the v2 diagnostic set, not the frozen 191-image independent test.",
        "Fixed transfers the source operating point. OOF5 uses target labels and is diagnostic only.",
        "",
        "| Seed | Calibration | Macro-F1 | Clean | Context | Drop | OOD FAR | Near FPR95 | ECE |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ordered:
        lines.append(
            f"| {row['seed']} | {row['calibration']} | {row['macro_f1']:.4f} | "
            f"{row['clean_f1']:.4f} | {row['context_f1']:.4f} | "
            f"{row['clean_to_context_drop']:.4f} | {row['ood_far']:.4f} | "
            f"{row['near_fpr95']:.4f} | {row['known_ece']:.4f} |"
        )
    (out_root / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    provenance = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "manifest_rows": len(manifest_rows),
        "manifest_domains": EXPECTED_DOMAINS,
        "backbone": str(backbone),
        "data_root": str(data_root),
        "adapters": {str(seed): value for seed, value in sorted(adapters.items())},
        "protocol": {
            "lambda_zs": 1.0,
            "gamma_src_infer": 0.0,
            "calibration_modes": ["fixed", "oof5"],
        },
    }
    (out_root / "provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def build_archive(out_root, manifest):
    archive = out_root / "rely-b32-v2-results.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(out_root.iterdir()):
            if path == archive or path.name.startswith("eval-s"):
                continue
            tar.add(path, arcname=path.name)
        for path in sorted(out_root.glob("eval-s*-*")):
            tar.add(path, arcname=path.name)
        tar.add(manifest, arcname=manifest.name)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE)
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.backbone.is_dir():
        raise FileNotFoundError(f"Missing B/32 backbone: {args.backbone}")
    rows = load_and_validate_manifest(args.manifest)
    adapters = verify_inputs(rows, args.data_root, args.runs_root)
    if args.out_root is None:
        args.runs_root.parent.mkdir(parents=True, exist_ok=True)
        out_root = Path(tempfile.mkdtemp(
            prefix="b32-v2-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-",
            dir=args.runs_root.parent,
        ))
    else:
        out_root = args.out_root
        if out_root.exists() and any(out_root.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {out_root}")
        out_root.mkdir(parents=True, exist_ok=True)

    commands = []
    for seed in EXPECTED_ADAPTER_SHA256:
        for mode in ("fixed", "oof5"):
            commands.append([
                sys.executable,
                str(ROOT / "research" / "eval" / "eval_adapter.py"),
                "--adapter", adapters[seed]["path"],
                "--backbone", str(args.backbone),
                "--manifest", str(args.manifest),
                "--data-root", str(args.data_root),
                "--out", str(out_root / f"eval-s{seed}-{mode}"),
                "--lambda-zs", "1.0",
                "--gamma-src-infer", "0.0",
                "--calibration-mode", mode,
            ])

    if args.dry_run:
        print(f"OUTPUT={out_root}")
        for command in commands:
            print(" ".join(command))
        return

    print(f"OUTPUT={out_root}", flush=True)
    results = []
    for seed in EXPECTED_ADAPTER_SHA256:
        for mode in ("fixed", "oof5"):
            print(f"RUN seed={seed} mode={mode}", flush=True)
            command = commands.pop(0)
            subprocess.run(command, cwd=ROOT, check=True)
            out_dir = out_root / f"eval-s{seed}-{mode}"
            metrics = verify_result(out_dir, rows, adapters[seed]["sha256"])
            results.append(flatten_metrics(seed, mode, metrics))

    write_summary(
        out_root, args.manifest, results, adapters, args.backbone, args.data_root, rows
    )
    archive = build_archive(out_root, args.manifest)
    print(f"SUMMARY={out_root / 'SUMMARY.md'}", flush=True)
    print(f"RESULT_ARCHIVE={archive}", flush=True)
    print(f"ARCHIVE_SHA256={sha256(archive)}", flush=True)


if __name__ == "__main__":
    main()
