"""Replay the B/16 joint and external comparisons using the original AutoDL inputs."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def original_input(runs, directory, key, override):
    if override is not None:
        if not override.is_file():
            raise FileNotFoundError(override)
        return override.resolve()
    paths = set()
    for f in runs.rglob(f"{directory}/run.json"):
        meta = json.loads(f.read_text(encoding="utf-8"))
        if Path(meta.get("manifest", "")).stem != "rely-diag-v1":
            continue
        if "patch16" in str(meta.get("backbone", "")) and key in meta:
            candidate = Path(meta[key])
            if candidate.is_absolute() and candidate.is_file():
                paths.add(candidate)
    if len(paths) != 1:
        raise ValueError(f"Found {len(paths)} historical {key} candidates: {sorted(map(str, paths))}. "
                         f"Set --{key.replace('_', '-')} to the matching original file.")
    return paths.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, default=Path("/root/autodl-tmp"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--train-cache", type=Path)
    parser.add_argument("--backbone", type=Path)
    args = parser.parse_args()
    runs = args.storage
    adapter = original_input(runs, "fp32-patch-adapter-both-oof5", "adapter", args.adapter)
    cache = original_input(runs, "tip-adapter-f-oof5", "train_cache", args.train_cache)
    backbone = args.backbone or args.storage / "hf_cache/clip-vit-base-patch16"
    if not backbone.is_dir():
        raise FileNotFoundError(backbone)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Activate the AutoDL GPU environment before running this command")
    manifest = ROOT / "research/data/manifests/rely-diag-v2.csv"
    data = Path(os.getenv("RELY_DATA_ROOT", args.storage / "datasets"))
    # Use a new data root even if the server has only v1. The frozen v2 CSV selects the images.
    output = Path(tempfile.mkdtemp(prefix="rely-v2-" + datetime.now().strftime("%Y%m%d-"), dir=args.storage))
    image_root = output / "images"
    image_root.mkdir()
    source = data / "rely-diag-v2"
    if not source.is_dir():
        source = data / "rely-diag-v1"
    (image_root / "rely-diag-v2").symlink_to(source.resolve(), target_is_directory=True)
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            img = image_root / row["path"]
            if hashlib.sha256(img.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Image differs from frozen v2: {img}")
    # Earlier adapters may omit the source operating point. Fit it on source features only.
    import numpy as np
    with np.load(adapter) as weights:
        has_config = all(k in weights for k in ("temperature", "w_msp", "tau_ood", "min_margin", "energy_temp"))
    if not has_config:
        calibrated = output / "source-calibrated.npz"
        subprocess.run([sys.executable, str(ROOT/"research/train/calibrate_adapter_npz.py"),
                        "--adapter", str(adapter), "--train-features", str(cache),
                        "--out", str(calibrated)], check=True)
        adapter = calibrated
    print(f"Adapter: {adapter}\nCache: {cache}\nResults: {output}", flush=True)
    common = ["--backbone", str(backbone), "--manifest", str(manifest), "--data-root", str(image_root)]
    for script, extra, name in (
        ("eval_patch_causal.py", ["--adapter", str(adapter)], "patch"),
        ("eval_external_baselines.py", ["--train-cache", str(cache)], "external"),
    ):
        subprocess.run([sys.executable, str(ROOT/"research/eval"/script), *common, *extra,
                        "--out-root", str(output/name)], check=True)
    archive = output / "rely-v2-results.tar.gz"
    with tarfile.open(archive, "w:gz") as result:
        for name in ("patch", "external"):
            result.add(output/name, arcname=name)
        result.add(manifest, arcname=manifest.name)
        if (output / "calibration_fit.json").is_file():
            result.add(output / "calibration_fit.json", arcname="calibration_fit.json")
    print(f"RESULT_ARCHIVE={archive}", flush=True)


if __name__ == "__main__":
    main()
