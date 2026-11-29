"""Collect an independent frozen Context test set from Wikimedia Commons.

Designed to resolve the Context sample scarcity in `rely-diag-v2` (where shoe and necklace
each had only 1 Context sample) without reusing any image, URL, or query from prior sets:
  1. Blacklists SHA-256, source URLs, and dHash (<= 4) across ALL prior manifests
     (rely-diag-v1, rely-diag-v2, rely-train-hf-v1, rely-train-dual-v2).
  2. Caps images per creator/artist (default: 2) to prevent multi-image book/shoot correlation.
  3. Uses disjoint Context-wearing queries across all 7 known product classes (default: 30/class).
  4. Never runs any classifier under test during collection; intended for subsequent manual
     visual audit via `research/data/audit_gallery.py`.

Usage (on machine with internet access, or AutoDL):
    python research/data/collect_context_test.py --data-root /root/autodl-tmp/datasets --manifest research/data/manifests/rely-ctx-next.csv --dataset-name rely-ctx-next

Prepare external training manifests and all prior images first; see
research/data/manifests/CONTEXT_PROVENANCE.md. Repeat --blacklist-manifest to
replace the default manifest set, and --blacklist-data-root for extra image roots.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "data"))

from collect_train import load_test_blacklist
from collect_wikimedia import api_search, dhash64, fetch_candidate, near_duplicate
from context_identity import commons_source_key, context_cap_group

DEFAULT_BLACKLIST_MANIFESTS = [
    ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv",
    ROOT / "research" / "data" / "manifests" / "rely-diag-v2.csv",
    ROOT / "research" / "data" / "manifests" / "rely-train-hf-v1.csv",
    ROOT / "research" / "data" / "manifests" / "rely-train-dual-v2.csv",
    ROOT / "research" / "data" / "manifests" / "rely-ctx-indep-v1.csv",
    ROOT / "research" / "data" / "manifests" / "rely-ctx-indep-v2.csv",
]

# Reject classical paintings, drawings, museum artifacts, horse hooves, and non-photo scans
EXCLUDE_ART_RE = re.compile(
    r"(painting|oil[\s_]on|canvas|engraving|etching|lithograph|drawing|sketch|watercolor|"
    r"fresco|mosaic|sculpture|statue|bust|woodcut|miniature|manuscript|met[\s_]dt|walters|"
    r"rijksmuseum|louvre|horseshoe|farrier|hoof|horse[\s_]shoe|newspaper|gazette|page[\s_]\d+|"
    r"illustration|cartoon|caricature|poster|vintage[\s_]ad|catalog|1[5-8]\d\d|19[0-4]\d)",
    re.IGNORECASE,
)

# Real-world modern photography queries (explicitly excluding paintings/museums/horses)
CONTEXT_TEST_SPECS = [
    ("top", "top", "context", [
        'filetype:bitmap "t-shirt" photo -painting -drawing -museum',
        'filetype:bitmap hoodie street photo -painting -museum',
        'filetype:bitmap sweater person photo -painting -oil -museum',
        'filetype:bitmap jacket street fashion photo -painting -museum',
        'filetype:bitmap shirt festival crowd photo -painting -museum',
        'filetype:bitmap blouse woman smiling photo -painting -oil -museum',
    ]),
    ("pants", "pants", "context", [
        'filetype:bitmap jeans street walking photo -painting -museum',
        'filetype:bitmap shorts running park photo -painting -museum',
        'filetype:bitmap trousers commuter street photo -painting -museum',
        'filetype:bitmap denim jeans casual photo -painting -museum',
    ]),
    ("shoe", "shoe", "context", [
        'filetype:bitmap sneakers feet photo -painting -horse -horseshoe -museum',
        'filetype:bitmap "running shoes" feet photo -painting -horse -museum',
        'filetype:bitmap boots hiking trail feet photo -painting -horse -museum',
        'filetype:bitmap "converse" OR "nike" shoes feet photo -painting -museum',
        'filetype:bitmap sandals feet beach street photo -painting -museum',
        'filetype:bitmap leather shoes pavement feet photo -painting -horse -museum',
    ]),
    ("earrings", "earrings", "context", [
        'filetype:bitmap "wearing earrings" photo -painting -oil -portrait -museum -drawing',
        'filetype:bitmap "hoop earrings" woman photo -painting -oil -museum -drawing',
        'filetype:bitmap "earring" ear piercing closeup photo -painting -museum',
        'filetype:bitmap "drop earrings" woman smiling photo -painting -oil -museum',
        'filetype:bitmap actress earrings "red carpet" OR "premiere" OR "festival" photo -painting',
        'filetype:bitmap singer earrings microphone OR concert photo -painting',
    ]),
    ("necklace", "necklace", "context", [
        'filetype:bitmap "wearing a necklace" photo -painting -oil -museum -drawing',
        'filetype:bitmap actress necklace "red carpet" OR "premiere" OR "festival" photo -painting',
        'filetype:bitmap singer necklace concert OR stage photo -painting',
        'filetype:bitmap "pendant" neck woman photo -painting -oil -museum -drawing',
        'filetype:bitmap "pearl necklace" modern woman photo -painting -oil -museum',
    ]),
    ("ring", "ring", "context", [
        'filetype:bitmap bride groom hands "wedding ring" -painting -museum -box -pillow',
        'filetype:bitmap "engagement ring" finger hand -painting -museum -box -case',
        'filetype:bitmap "wedding band" finger hand -painting -museum -box',
        'filetype:bitmap "ring finger" hand closeup -painting -museum -boxing',
        'filetype:bitmap "wearing a ring" hand finger -painting -museum -boxing',
        'filetype:bitmap hands holding "wedding rings" -painting -museum -pillow',
        'filetype:bitmap diamond ring hand finger woman -painting -museum -box',
    ]),
    ("glasses", "glasses", "context", [
        'filetype:bitmap "wearing glasses" smiling photo -painting -oil -museum',
        'filetype:bitmap "wearing sunglasses" street photo -painting -museum',
        'filetype:bitmap eyeglasses speaker conference photo -painting -museum',
        'filetype:bitmap sunglasses tourist outdoor photo -painting -museum',
    ]),
]


def load_combined_blacklists(manifest_paths, data_roots=None, require_dhash=True):
    """Merge leakage metadata and require full dHash coverage when requested."""
    shas, sources, dhashes = set(), set(), []
    roots = [Path(r) for r in (data_roots or []) if r is not None]
    if require_dhash and not roots:
        raise ValueError("At least one blacklist data root is required for dHash checks")
    missing = [str(m) for m in manifest_paths if not Path(m).is_file()]
    if missing:
        raise FileNotFoundError("Required blacklist manifests are missing: " + ", ".join(missing))
    for m in manifest_paths:
        m_path = Path(m)
        if not m_path.exists():
            raise FileNotFoundError(f"Required blacklist manifest is missing: {m_path}")
        matched_root = None
        if require_dhash:
            failures = []
            for dr in roots:
                try:
                    s, src, dh = load_test_blacklist(m_path, dr)
                except FileNotFoundError as exc:
                    failures.append(str(exc))
                    continue
                matched_root = dr
                break
            if matched_root is None:
                raise FileNotFoundError(
                    f"No blacklist data root contains every image in {m_path}: {failures}"
                )
        else:
            s, src, dh = load_test_blacklist(m_path)
        shas.update(s)
        sources.update(src)
        dhashes.extend(dh)
        print(f"Blacklist {m_path}: {len(s)} hashes, {len(src)} sources, {len(dh)} dHashes", flush=True)
    return shas, sources, dhashes


def collect_context_test(
    manifest_path,
    data_root,
    blacklist_manifests=None,
    blacklist_data_roots=None,
    append_from=None,
    only_label=None,
    dataset_name="rely-ctx-indep-v2",
    target_per_class=30,
    max_per_artist=2,
    overwrite=False,
):
    """Collect independent Context images across 7 known classes with strict dedup, art filter & artist cap."""
    manifest_path = Path(manifest_path)
    if manifest_path.exists() and not overwrite:
        raise SystemExit(f"{manifest_path} already exists; pass --overwrite or bump version.")

    data_root = Path(data_root)
    dataset_dir = data_root / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    bl_paths = list(blacklist_manifests if blacklist_manifests is not None else DEFAULT_BLACKLIST_MANIFESTS)
    kept_rows = []
    existing_counts = Counter()
    artist_counts = Counter()
    if append_from is not None and Path(append_from).exists():
        bl_paths.append(Path(append_from))
        with Path(append_from).open(encoding="utf-8", newline="") as f:
            kept_rows = list(csv.DictReader(f))
        for r in kept_rows:
            existing_counts[r["label"]] += 1
            artist_counts[context_cap_group(r)] += 1

    seen_sha, seen_sources, seen_dhash = load_combined_blacklists(bl_paths, [data_root, *(blacklist_data_roots or [])])
    seen_titles = set()
    new_rows = []

    print(
        f"Loaded combined blacklist: {len(seen_sha)} shas, {len(seen_sources)} sources, {len(seen_dhash)} dHashes | "
        f"kept_from_prior={len(kept_rows)} {dict(existing_counts)}",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        for label, sub_label, domain, queries in CONTEXT_TEST_SPECS:
            if only_label and label != only_label:
                continue
            already = existing_counts[label]
            need = max(0, target_per_class - already)
            if need == 0:
                print(f"\n[indep-ctx | {label:8}] already={already} >= {target_per_class}, skip", flush=True)
                continue
            collected = 0
            bucket_dir = dataset_dir / f"{domain}_{sub_label}"
            bucket_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[indep-ctx | {label:8}] already={already}, need={need}", flush=True)

            for q in queries:
                if collected >= need:
                    break
                try:
                    pages = [
                        p for p in api_search(q, limit=48)
                        if p.get("title") not in seen_titles and not EXCLUDE_ART_RE.search(p.get("title", ""))
                    ]
                except Exception as exc:
                    print(f"  search warning ({q[:36]}...): {exc}", flush=True)
                    time.sleep(2.5)
                    continue

                for start in range(0, len(pages), 6):
                    if collected >= need:
                        break
                    batch = pages[start:start + 6]
                    for cand in pool.map(lambda p: fetch_candidate(p, domain), batch):
                        if collected >= need:
                            break
                        if cand is None or cand["title"] in seen_titles or cand["source"] in seen_sources:
                            continue
                        if EXCLUDE_ART_RE.search(cand["title"]) or EXCLUDE_ART_RE.search(cand.get("artist", "")):
                            continue
                        if (
                            cand["raw_sha"] in seen_sha
                            or cand["jpg_sha"] in seen_sha
                            or near_duplicate(cand["dhash"], seen_dhash)
                        ):
                            continue
                        art_key = context_cap_group(cand)
                        if artist_counts[art_key] >= max_per_artist:
                            continue

                        collected += 1
                        item_id = f"{dataset_name.replace('rely-ctx-', '')}-{domain}-{sub_label}-{collected:03d}"
                        rel_path = f"{dataset_name}/{domain}_{sub_label}/{item_id}.jpg"
                        out_img = data_root / rel_path
                        out_img.write_bytes(cand["jpg_bytes"])

                        seen_titles.add(cand["title"])
                        seen_sources.add(cand["source"])
                        seen_sha.add(cand["raw_sha"])
                        seen_sha.add(cand["jpg_sha"])
                        seen_dhash.append(cand["dhash"])
                        artist_counts[art_key] += 1

                        new_rows.append({
                            "id": item_id,
                            "path": rel_path,
                            "label": label,
                            "sub_label": sub_label,
                            "domain": domain,
                            "license": cand["lic"],
                            "artist": cand["artist"],
                            "sha256": cand["jpg_sha"],
                            "source": cand["source"],
                        })
                        if collected % 10 == 0 or collected == need:
                            print(f"  {item_id} ({cand['lic']}, artist={cand['artist'][:24]})", flush=True)

    fieldnames = ["id", "path", "label", "sub_label", "domain", "license", "artist", "sha256", "source"]
    all_rows = kept_rows + new_rows
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    if kept_rows:
        new_only_path = manifest_path.with_name(manifest_path.stem + "-new.csv")
        with new_only_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(new_rows)
        print(f"New-only manifest for visual audit: {new_only_path} (n={len(new_rows)})", flush=True)
    print(f"\nDone: kept={len(kept_rows)}, new={len(new_rows)}, total={len(all_rows)} -> {manifest_path}", flush=True)
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "research" / "data" / "manifests" / "rely-ctx-indep-v2.csv",
    )
    parser.add_argument("--append-from", type=Path, default=None, help="Existing audited keep manifest to preserve")
    parser.add_argument("--only-label", default=None, help="Only collect a single target label (e.g. ring)")
    parser.add_argument("--data-root", type=Path, default=ROOT / "research" / "data" / "raw")
    parser.add_argument("--dataset-name", default="rely-ctx-indep-v2")
    parser.add_argument("--target-per-class", type=int, default=30)
    parser.add_argument("--max-per-artist", type=int, default=2)
    parser.add_argument("--blacklist-manifest", type=Path, action="append", help="Repeat for each prior manifest; replaces the default list")
    parser.add_argument("--blacklist-data-root", type=Path, action="append", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    collect_context_test(
        args.manifest,
        args.data_root,
        blacklist_manifests=args.blacklist_manifest,
        blacklist_data_roots=args.blacklist_data_root,
        append_from=args.append_from,
        only_label=args.only_label,
        dataset_name=args.dataset_name,
        target_per_class=args.target_per_class,
        max_per_artist=args.max_per_artist,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
