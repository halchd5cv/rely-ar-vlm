"""Leakage-safe train/calibration splitting helpers."""


def unique_calibration_ids(rows, held_out):
    """Count each held-out image once; keep all duplicate IDs excluded from training."""
    seen = set()
    selected = set()
    for row in rows:
        if row["id"] in held_out and row["sha256"] not in seen:
            selected.add(row["id"])
            seen.add(row["sha256"])
    return selected


def grouped_validation_ids(rows, val_ratio, seed):
    """Stratify unique images while keeping duplicate SHA-256 rows together."""
    from sklearn.model_selection import StratifiedShuffleSplit

    groups = {}
    for row in rows:
        image_sha = row["sha256"].strip()
        stratum = row["label"] + "|" + row["domain"]
        if image_sha in groups and groups[image_sha][0] != stratum:
            raise ValueError(f"Duplicate image SHA-256 has conflicting label/domain: {image_sha}")
        groups.setdefault(image_sha, (stratum, []))[1].append(row["id"])

    image_groups = list(groups.values())
    strata = [stratum for stratum, _ in image_groups]
    split = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    _, validation = next(split.split(image_groups, strata))
    return {item_id for index in validation for item_id in image_groups[index][1]}
