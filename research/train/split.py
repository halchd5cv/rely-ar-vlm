"""Leakage-safe train/calibration splitting helpers."""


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
