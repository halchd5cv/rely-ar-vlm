"""Natural deletions from an already merged 3800-token sequence."""
import hashlib
import json

import numpy as np

from research.visual_memory import donor_controls as dc, replay_title as rt
from research.visual_memory.eval_position_controls import digest


TITLE = ("5iA7wZfxglE", "646-3")
EXCLUDED = {TITLE[0], "7tLtu3QT2OI"}
DEV_HASH = "b4eb74eba9ef0213fb77bb86256cc176e4cca31f7da46be0e873f1c607f20c11"
PARTNERS = {"e24": [str(i) for i in dc.SLOTS if i != dc.TARGET],
            "e25": ["mirror", "nearest", "random"]}
ARMS = {s: ["3800", "anchor", *(op+k for k in names for op in ("single_", "pair_"))]
        for s, names in PARTNERS.items()}


def select(groups, stage):
    if stage == "e24":
        v, q = TITLE
        case = [x for x in groups[v] if x["question_id"] == q]
        if len(case) != 1:
            raise ValueError("Expected 646-3")
        return {v: case}
    subset = {v: items for v, items in groups.items() if v not in EXCLUDED}
    if len(subset) != 30 or any(len(items) != 3 for items in subset.values()):
        raise ValueError("Expected 30 development videos with 3 questions each")
    return subset


def choose(kept, features, hw, video):
    """One common anchor per video. Never inspect questions or predictions."""
    area, width = int(np.prod(hw)), int(hw[1])
    t = kept // area
    mirror = kept + width - 1 - 2*(kept % width)
    eligible = (mirror != kept) & np.isin(mirror, kept) & (np.bincount(t)[t] >= 4)
    norms = np.linalg.norm(features, axis=1)
    if not eligible.any() or not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("No valid symmetric pair or invalid features")
    i = int(np.argmax(np.where(eligible, norms, -np.inf)))
    local = np.flatnonzero(t == t[i])
    unit = features[local] / norms[local, None]
    similarity = (unit * (features[i]/norms[i])).sum(axis=1)
    candidates = kept[local]
    remaining = (candidates != kept[i]) & (candidates != mirror[i])
    nearest = candidates[np.argmax(np.where(remaining, similarity, -np.inf))]
    seed = int.from_bytes(hashlib.sha256(video.encode()).digest()[:4], "little")
    random = np.random.default_rng(seed).choice(candidates[remaining & (candidates != nearest)])
    return dict(selected=np.array([kept[i], mirror[i], nearest, random]),
                norms=norms, eligible=eligible, local_slots=candidates, cosine=similarity)


def deletions(stage, kept, selected):
    anchor, *partners = selected
    if (len(selected) != len(PARTNERS[stage])+1 or len(set(selected)) != len(selected)
            or not np.isin(selected, kept).all()):
        raise ValueError("Invalid deletion plan")
    plan = {"3800": kept, "anchor": kept[kept != anchor]}
    for name, slot in zip(PARTNERS[stage], partners):
        plan["single_"+name] = kept[kept != slot]
        plan["pair_"+name] = plan["anchor"][plan["anchor"] != slot]
    return plan


def prepare(stage, kept, merged, hw, video):
    if stage == "e24":
        if tuple(hw) != (6, 10) or tuple(kept[kept//60 == 146]) != dc.SLOTS:
            raise ValueError("E22 grid mismatch")
        audit = dict(selected=np.array([dc.TARGET, *map(int, PARTNERS[stage])]))
    else:
        audit = choose(kept, merged[kept].float().cpu().numpy(), hw, video)
    plan = deletions(stage, kept, audit["selected"])
    return {a: (ids, merged) for a, ids in plan.items()}, audit


def verify(batch, stage, path):
    with np.load(path) as z:
        plan = deletions(stage, z["3800"], z["selected"])
        for a, ids in plan.items():
            if not np.array_equal(z[a], ids):
                raise ValueError("Saved deletion set differs from plan")
        for x in batch:
            key = f'{x["question_id"]}_{x["shift"]}'
            raw, slots = z["positions_"+key], z["slots_"+key]
            ids = plan[x["arm"]]
            keep = np.ones(raw.shape[-1], dtype=bool)
            keep[slots] = False
            keep[slots[ids]] = True
            if (x["kept_vis"], x["index_sha256"], x["position_sha256"]) != (
                    len(ids), digest(ids), digest(raw[:, :, keep])):
                raise ValueError("Unexpected token count, indices or positions")


def analyze(rows, stage):
    table = {}
    for r in rows:
        table.setdefault((r["video_id"], r["question_id"]), {}).setdefault(r["arm"], []).append(r)
    refs, cases, videos = [], {}, {}
    for (vid, q), groups in sorted(table.items()):
        for trials in groups.values():
            trials.sort(key=lambda x: x["shift"])
        refs.append((vid, q, rt.fingerprint(groups["3800"])))
        m = {k: np.array([x["gt_margin"] for x in trials]) for k, trials in groups.items()}
        losses = {k: m["3800"]-v for k, v in m.items()}
        cases[q] = dict(video=vid, margins={k: v.tolist() for k, v in m.items()}, pairs={})
        for k in PARTNERS[stage]:
            b, ab = "single_"+k, "pair_"+k
            # Positive excess loss means deleting both hurts more than additive single deletions.
            excess = losses[ab]-losses["anchor"]-losses[b]
            flip = (m["3800"] > 0) & (m["anchor"] > 0) & (m[b] > 0) & (m[ab] < 0)
            cases[q]["pairs"][k] = dict(excess=excess.tolist(), mean=float(excess.mean()),
                                        strict_flips=int(flip.sum()), positive=int((excess > 0).sum()))
            videos.setdefault(vid, {}).setdefault(k, []).append(float(excess.mean()))
    actual = refs[0][2] if stage == "e24" else hashlib.sha256(json.dumps(refs).encode()).hexdigest()
    report = dict(exact={"run43": actual == (rt.BASE if stage == "e24" else DEV_HASH)}, cases=cases)
    if stage == "e25":
        data = {k: np.array([np.mean(v[k]) for v in videos.values()]) for k in PARTNERS[stage]}
        data["mirror_minus_random"] = data["mirror"]-data["random"]
        data["mirror_minus_nearest"] = data["mirror"]-data["nearest"]
        draws = np.random.default_rng(55).integers(len(videos), size=(10000, len(videos)))
        report["video_order"] = list(videos)
        report["effects"] = {k: dict(values=x.tolist(), mean=float(x.mean()),
                                     ci95=np.quantile(x[draws].mean(1), [.025, .975]).tolist(),
                                     positive_videos=int((x > 0).sum())) for k, x in data.items()}
    return report
