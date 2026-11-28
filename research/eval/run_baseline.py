"""Run the production classifier on a frozen manifest and save raw predictions.

Only raw outputs are written here; report.py computes every metric from
predictions.jsonl, so results can be recomputed without the model.
Existing result folders are never overwritten.

    .venv\\Scripts\\python.exe research\\eval\\run_baseline.py research\\data\\manifests\\online-smoke-v0.csv
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnxruntime

from product_vision import MODEL_DIR, PROMPTS, ProductClassifier, Unrecognized, read_image

MODEL_FILES = ["vision_model_quantized.onnx", "text_model_quantized.onnx", "tokenizer.json"]
FP32_MODEL_FILES = ["vision_model_fp32.onnx", "text_embeds_fp32.npy"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    if not (ROOT / ".git" / "HEAD").is_file():
        revision = ROOT / "REVISION"
        return revision.read_text().strip() if revision.is_file() else "unknown"
    head = (ROOT / ".git" / "HEAD").read_text().strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    if (ROOT / ".git" / ref).exists():
        return (ROOT / ".git" / ref).read_text().strip()
    packed = ROOT / ".git" / "packed-refs"
    for line in packed.read_text().splitlines() if packed.exists() else []:
        if line.endswith(" " + ref):
            return line.split()[0]
    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", ROOT / "research" / "data" / "raw")))
    parser.add_argument("--out", type=Path, help="default: research/results/<manifest>-clip-b32-zeroshot")
    parser.add_argument("--fp32", action="store_true", help="Use FP32 slim ONNX + center-crop zero-shot baseline (no adapter)")
    args = parser.parse_args()
    default_suffix = "fp32-onnx-zeroshot" if args.fp32 else "clip-b32-zeroshot"
    out = args.out or ROOT / "research" / "results" / f"{args.manifest.stem}-{default_suffix}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already has results. Pick a new --out; old results stay untouched.")
    out.mkdir(parents=True, exist_ok=True)

    if args.fp32:
        classifier = ProductClassifier(MODEL_DIR, mode="zeroshot", preprocess="crop", use_fp32=True)
    else:
        classifier = ProductClassifier(MODEL_DIR)
    classifier.load()
    categories = list(PROMPTS)
    with args.manifest.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    with (out / "predictions.jsonl").open("w", encoding="utf-8") as sink:
        for idx, row in enumerate(rows, 1):
            path = ROOT / row["path"]
            if not path.exists():
                path = args.data_root / row["path"]
            with path.open("rb") as stream:
                image = read_image(SimpleNamespace(stream=stream))  # same preprocessing as uploads
            started = time.perf_counter()
            try:
                decision = classifier(image)
            except Unrecognized:
                decision = "other"
            latency = (time.perf_counter() - started) * 1000
            cos = classifier.scores(image)
            sink.write(json.dumps({
                "id": row["id"], "path": row["path"], "sha256": sha256(path),
                "label": row["label"], "sub_label": row.get("sub_label", row["label"]),
                "domain": row["domain"], "decision": decision,
                "cos": {c: round(float(v), 6) for c, v in zip(categories, cos)},
                "latency_ms": round(latency, 2),
            }, ensure_ascii=False) + "\n")
            if len(rows) <= 30 or idx % 25 == 0 or idx == len(rows):
                print(f"[{idx}/{len(rows)}] {row['id']:24} {row['label']:9} -> {decision}")

    active_files = FP32_MODEL_FILES if args.fp32 else MODEL_FILES
    model_desc = (
        "CLIP ViT-B/32 FP32 slim ONNX (center-crop), zero-shot precomputed text_embeds_fp32.npy"
        if args.fp32
        else "CLIP ViT-B/32 quantized ONNX, zero-shot prompts from product_vision.PROMPTS"
    )
    run = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "manifest": str(args.manifest.resolve().relative_to(ROOT)).replace("\\", "/"),
        "manifest_sha256": sha256(args.manifest),
        "model": model_desc,
        "preprocess": classifier.preprocess,
        "model_sha256": {name: sha256(MODEL_DIR / name) for name in active_files},
        "decision_rule": "reject if top group is 'other', top cos < 0.195, or top-second < 0.012",
        "python": platform.python_version(), "numpy": np.__version__, "onnxruntime": onnxruntime.__version__,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRaw predictions: {out / 'predictions.jsonl'}")


if __name__ == "__main__":
    main()
