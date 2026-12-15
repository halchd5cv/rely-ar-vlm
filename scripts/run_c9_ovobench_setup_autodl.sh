#!/usr/bin/env bash
# C9 Step 5: Non-destructive AutoDL disk audit & OVO-Bench metadata check
set -euo pipefail

echo "=== Disk Free (/root/autodl-tmp) ==="
df -h /root/autodl-tmp

echo ""
echo "=== Top Consumers in /root/autodl-tmp/outputs ==="
du -sh /root/autodl-tmp/outputs/* 2>/dev/null | sort -hr | head -n 20 || true

echo ""
echo "=== Top Consumers in /root/autodl-tmp/datasets ==="
du -sh /root/autodl-tmp/datasets/* 2>/dev/null | sort -hr | head -n 20 || true

echo ""
echo "=== OVO-Bench Metadata & Reachability Check (hf-mirror) ==="
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
OVO_META_DIR="/root/autodl-tmp/datasets/ovobench_meta"
mkdir -p "$OVO_META_DIR"
python - "$OVO_META_DIR" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

out = Path(sys.argv[1])
api = HfApi()
files = api.list_repo_files(repo_id="JoeLeelyf/OVO-Bench", repo_type="dataset")
print(f"Total files in JoeLeelyf/OVO-Bench: {len(files)}")
for f in files:
    if f.lower().endswith((".json", ".jsonl", ".md", ".yaml", ".txt")):
        p = hf_hub_download(repo_id="JoeLeelyf/OVO-Bench", repo_type="dataset", filename=f, local_dir=str(out))
        print("  Downloaded metadata:", p)
    elif any(k in f.lower() for k in ("zip", "tar", "mp4")):
        print("  Video archive listed (not auto-downloaded):", f)
PY
