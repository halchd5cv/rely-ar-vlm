"""Source identity and leakage checks for independent Context datasets."""
import csv
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


def normalize_artist(artist):
    """Normalize a Wikimedia artist field for conservative grouping."""
    val = " ".join(str(artist or "").casefold().split())
    return None if not val or "unknown" in val else val


def normalize_commons_source(source):
    """Normalize a Commons file title and discard crop-specific suffixes."""
    path = unquote(urlsplit(str(source or "")).path)
    title = path.rsplit("/", 1)[-1]
    if title.casefold().startswith("file:"):
        title = title[5:]
    title = re.sub(r"\.(?:jpe?g|png|gif|webp|tiff?|svg)$", "", title, flags=re.IGNORECASE)
    title = re.sub(r"\([^)]*\bcropp?ed[^)]*\)", "", title, flags=re.IGNORECASE)
    return " ".join(title.replace("_", " ").casefold().split())


def commons_source_key(source):
    """Return a stable accession or normalized-title key for a Commons source."""
    title = normalize_commons_source(source)
    if not title:
        return None
    accession = re.search(
        r"(?<![a-z0-9])(\d{6}[a-z]|\d{5}[-_]\d+)(?![a-z0-9])",
        title,
        flags=re.IGNORECASE,
    )
    return f"accession:{accession.group(1).replace('_', '-').casefold()}" if accession else f"title:{title}"


def context_cap_group(row):
    """Group creator-cap candidates; unknown authors fall back to source identity."""
    return normalize_artist(row.get("artist")) or commons_source_key(row.get("source")) or f"id:{row.get('id', '')}"


def build_source_groups(rows):
    """Cluster rows sharing a normalized creator or Commons source/accession."""
    parent = {row["id"]: row["id"] for row in rows}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    key_owner = {}
    for row in rows:
        keys = []
        artist = normalize_artist(row.get("artist"))
        source = commons_source_key(row.get("source"))
        if artist:
            keys.append(f"artist:{artist}")
        if source:
            keys.append(source)
        for key in keys:
            if key in key_owner:
                union(row["id"], key_owner[key])
            else:
                key_owner[key] = row["id"]
    return {row["id"]: find(row["id"]) for row in rows}


def verify_required_disjoint(rows, manifest_paths):
    """Reject exact or normalized same-source leakage against every required manifest."""
    from research.data.collect_train import verify_disjoint

    for manifest_path in manifest_paths:
        manifest_path = Path(manifest_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Required disjointness manifest is missing: {manifest_path}")
        verify_disjoint(rows, manifest_path)
        with manifest_path.open(encoding="utf-8", newline="") as handle:
            reference_rows = list(csv.DictReader(handle))
        reference_keys = {
            key for row in reference_rows
            if (key := commons_source_key(row.get("source"))) is not None
        }
        overlap = [
            row["id"] for row in rows
            if commons_source_key(row.get("source")) in reference_keys
        ]
        if overlap:
            raise ValueError(
                f"Normalized source leakage against {manifest_path}: {overlap[:5]}"
            )
    return True


def load_source_groups(rows, mapping_path):
    """Load frozen groups only when every ID and image hash matches the manifest."""
    with Path(mapping_path).open(encoding="utf-8", newline="") as handle:
        mapping = list(csv.DictReader(handle))
    expected = {row["id"]: row["sha256"] for row in rows}
    if len(expected) != len(rows) or len(mapping) != len(expected):
        raise ValueError("Source mapping must cover every unique manifest ID exactly once")
    groups = {}
    for row in mapping:
        key = row["id"]
        if key in groups or key not in expected or row["sha256"] != expected[key] or not row["source_group"]:
            raise ValueError(f"Invalid source mapping identity: {key}")
        groups[key] = row["source_group"]
    return groups
