"""Prepare de-identified images for a two-reader review of the same historical scenes."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = HERE.parent / "patch-reliability-20261202/historical-cases.csv"
MANIFEST = ROOT / "research/data/manifests/rely-ctx-indep-final.csv"


def order(tag, item):
    return hashlib.sha256(f"20261202-v1|{tag}|{item}".encode()).digest()


def controls(pool, tag, used_groups):
    """Balance represented labels first, then prefer a source not already selected."""
    picked = []
    counts = Counter()
    for _ in range(14):
        row = min(pool, key=lambda r: (counts[r["label"]], r["source_group"] in used_groups,
                                       order(tag, r["id"])))
        pool.remove(row)
        picked.append(row)
        counts[row["label"]] += 1
        used_groups.add(row["source_group"])
    return picked


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals", type=Path)
    parser.add_argument("work", type=Path, help="Private intermediate folder")
    args = parser.parse_args()
    manifest = {r["id"]: r for r in read_csv(MANIFEST)}
    rows = read_csv(CASES)
    if len(manifest) != 191 or len({r["id"] for r in rows}) != len(rows) or len(rows) != 191:
        raise ValueError("Expected 191 unique historical decisions and images")
    pools = {"new_wrong": [], "new_correct": [], "still_rejected": []}
    for r in rows:
        ref = manifest[r["id"]]
        if (r["sha256"], r["label"]) != (ref["sha256"], ref["label"]):
            raise ValueError(f"Manifest mismatch: {r['id']}")
        if r["native_decision"] == "other":
            outcome = r["patch_local_decision"]
            group = "still_rejected" if outcome == "other" else "new_correct" if outcome == r["label"] else "new_wrong"
            pools[group].append(dict(r, stratum=group))
    if [len(p) for p in pools.values()] != [29, 32, 76]:
        raise ValueError("Historical transition counts changed")
    selected = pools["new_wrong"].copy()
    used_groups = {r["source_group"] for r in selected}
    for tag in ("new_correct", "still_rejected"):
        selected.extend(controls(pools[tag], tag, used_groups))
    for role in ("A", "B"):
        for i, row in enumerate(sorted(selected, key=lambda r: order(role, r["id"])), 1):
            row[role] = f"{role}-{i:02}"

    args.work.mkdir(parents=True, exist_ok=True)
    images = []
    with tarfile.open(args.originals, "r:gz") as archive:
        for row in selected:
            ref = manifest[row["id"]]
            raw = archive.extractfile(ref["path"]).read()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Original image differs: {row['id']}")
            with Image.open(io.BytesIO(raw)) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
                name = row["A"] + ".png"
                clean.save(args.work / name)
                images.append(dict(A=row["A"], B=row["B"], file=name, width=clean.width, height=clean.height))
            row.update({k: ref[k] for k in ("artist", "source", "license")})
    key = HERE / "coordinator-key.csv"
    fields = ("A", "B", "id", "sha256", "source_group", "stratum", "label", "native_decision",
              "patch_local_decision", "artist", "source", "license")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(selected, key=lambda r: r["A"]))
    if key.exists() and key.read_text("utf-8") != buffer.getvalue().replace("\r\n", "\n"):
        raise ValueError("The existing frozen assignment differs")
    if not key.exists():
        key.write_bytes(buffer.getvalue().encode("utf-8"))
    (args.work / "images.json").write_text(json.dumps(images), encoding="utf-8")
    print("Verified", len(images), "distinct images in", len(used_groups), "source groups")
    for tag in pools:
        print(tag, dict(Counter(r["label"] for r in selected if r["stratum"] == tag)))


if __name__ == "__main__":
    main()
