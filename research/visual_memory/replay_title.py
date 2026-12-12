"""Run 51: same-input numerical replay, followed by fixed-index pixel controls."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from research.visual_memory import donor_controls as dc, replaceability, title_controls


# E16 and E17 per-arm SHA256 over shift, retained indices, positions and logits.
BASE = "f30b64384083d2951d51bf0b0f3df417f3f016ab8ee6d95ced7b047525b296e9"
FULL = "5c7956ef2594b4363c466dceff38e1c8f4b83f1dfe318b07c5b02de57d7b1dbb"
REF = {"3800": BASE, "full16": FULL, "full17": FULL,
       "equal16": "2e6fc018fa6a8dfac6fc997b4fe4d6f7327aab15f9bd00b2af687c34db65a5df",
       "equal17": "42b6f6105aa9649525876631627387167a802a600ac6b7f65f805caae67dd6eb"}

# E15 left-hand RGB panels. Coordinates are half-open on the 280 x 158 sample.
FRAME_HASH = {292: "8b35e5bb2e1b6c140490683b3017f3b8084c3801e01bfa8701a6799372f81e4c",
              293: "7625880717b601b90010ec6ed15208d626c7f5f395fd4fc010f8a62d339ff888"}
BOXES = {"title": (292, (27, 121, 253, 140)), "background": (292, (27, 19, 253, 38)),
         "adjacent": (293, (27, 121, 253, 140)), "ending": (292, (224, 121, 252, 140)),
         "ending_bg": (292, (224, 19, 252, 38)), "ending_adj": (293, (224, 121, 252, 140))}
STAGES = {"e19": title_controls.ARMS, "e17r": [*REF, *(a+"_repeat" for a in REF)],
          "e18": ["3800", "sham", *BOXES, "title_restore8808", "title_only8808"]}


def provenance():
    files = ("eval_run44.py", "replay_title.py", "title_controls.py", "replaceability.py", "donor_controls.py",
             "eval_position_controls.py", "eval_flip_interventions.py", "eval_native_videos.py")
    return dict(command=sys.argv, numpy=np.__version__, source_sha256={
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files})


def vectors(kept, features):
    """Run both original implementations on the very same merged feature rows."""
    edits, details = replaceability.interventions(kept, features, 60)
    index = {int(s): i for i, s in enumerate(kept)}
    grid = features[[index[s] for s in dc.SLOTS]]
    directions, cosine = dc.directions(grid)
    result = {"3800": features[index[dc.TARGET]]}
    for mode, arm, label in (("full", "rare", "full"), ("equal", "matched", "equal")):
        slots, values = edits[arm]
        result[label+"16"] = values[np.flatnonzero(slots == dc.TARGET).item()]
        result[label+"17"] = directions[dc.PAIRS.index((mode, dc.TARGET, dc.ORIGINAL))]
    if details["donor"][details["source"] == dc.TARGET].item() != dc.ORIGINAL:
        raise ValueError("E16 donor changed")
    return result, dict(grid_features=grid, grid_slots=dc.SLOTS, grid_cosine=cosine,
                        e16_cosine=details["cosine"][details["source"] // 60 == 146])


def replay(kept, merged):
    import torch
    values, audit = vectors(kept, merged[torch.as_tensor(kept, device=merged.device)].float().cpu().numpy())
    banks = {}
    for arm, vector in values.items():
        x = merged.clone()
        x[dc.TARGET] = torch.as_tensor(vector, device=x.device, dtype=x.dtype)
        audit[arm+"_before"] = vector
        audit[arm+"_after"] = x[dc.TARGET].float().cpu().numpy()
        banks[arm] = kept, x
    for arm in REF:
        banks[arm+"_repeat"] = banks[arm]
    return banks, audit


def make_masks(paths, out):
    from PIL import Image
    for name, (frame, rect) in BOXES.items():
        with Image.open(paths[frame]) as src:
            im = src.convert("RGB")
        if im.size != (280, 158) or hashlib.sha256(im.tobytes()).hexdigest() != FRAME_HASH[frame]:
            raise ValueError(f"Frame {frame} differs from the E15 review image")
        if name == "title":
            im.save(out / "sham.png")
        im.paste((0, 0, 0), rect)
        im.save(out / (name+".png"))


def occlude(items, model, processor, sub, kept, merged, encode, base, out, stage="e18"):
    import torch
    paths = items[0]["frame_paths"]
    if stage in ("e19", "e20"):
        names = title_controls.IMAGES if stage == "e19" else ("sham", "redraw", "mirror")
        title_controls.make_controls(paths[292], out, FRAME_HASH[292], names)
        boxes = {name: BOXES["title"] for name in names}
    else:
        make_masks(paths, out)
        boxes = {"sham": BOXES["title"], **BOXES}
    ids = torch.as_tensor(kept, device=merged.device, dtype=torch.long)
    banks = {"3800": (kept, merged)}
    recorded = BOXES if stage == "e18" else boxes
    audit = {"relative_slots": kept, "boxes": np.array([[f, *rect] for f, rect in recorded.values()]),
             "mask_names": list(recorded)}
    for name, (frame, _) in boxes.items():
        masked = list(paths)
        masked[frame] = str(out / (name+".png"))
        feats, grid, _ = encode([dict(items[0], frame_paths=masked)], model, processor, sub)
        if grid.tolist() != [[256, 12, 20]] or feats.shape != merged.shape:
            raise ValueError("Pixel control changed the visual grid")
        pooled, _, _ = base.merge_dropped_into_kept_intra_tgrid_torch(feats, ids, 256, merge_threshold=0.5)
        changed = merged.clone()
        changed[ids] = pooled.to(merged.dtype)
        banks[name] = kept, changed
        original = merged[ids].float()
        audit[name+"_relative"] = ((changed[ids].float()-original).norm(dim=1) /
                                    original.norm(dim=1)).cpu().numpy()
    if stage in ("e19", "e20"):
        return banks, audit
    # Rescue and transplant only the merged 8808 row, with all other rows fixed.
    title = banks["title"][1]
    for name, start, donor in (("title_restore8808", title, merged), ("title_only8808", merged, title)):
        x = start.clone()
        x[dc.TARGET] = donor[dc.TARGET]
        banks[name] = kept, x
    return banks, audit


def fingerprint(rows):
    data = sorted((r["shift"], r["index_sha256"], r["position_sha256"], r["option_logits"]) for r in rows)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def analyze(rows, stage, path):
    groups = {a: sorted([r for r in rows if r["arm"] == a], key=lambda r: r["shift"])
              for a in STAGES[stage]}
    hashes = {a: fingerprint(trials) for a, trials in groups.items()}
    if stage in ("e18", "e19"):
        baseline = np.array([r["gt_margin"] for r in groups["3800"]])
        cells = {}
        for a, trials in groups.items():
            loss = baseline - [r["gt_margin"] for r in trials]
            cells[a] = dict(predictions="".join(r["original_pred"] for r in trials),
                            loss=loss.tolist(), mean_loss=float(loss.mean()),
                            cd=[[r["option_logits"]["ABCD"[(j+s) % 4]] for j in (2, 3)]
                                for s, r in enumerate(trials)])
        report = dict(baseline_exact=hashes["3800"] == BASE, sham_exact=hashes["sham"] == BASE, cells=cells)
        if stage == "e19":
            report.update(title_exact=hashes["title"] == title_controls.TITLE_HASH,
                          restore_exact=hashes["restore_8808"] == title_controls.RESTORE_HASH,
                          **title_controls.compare(cells))
        return report
    exact = {a: hashes[a] == h for a, h in REF.items()}
    stable = {a: hashes[a] == hashes[a+"_repeat"] for a in REF}
    diffs = {}
    with np.load(path) as z:
        for mode in ("full", "equal"):
            for step in ("before", "after"):
                d = z[mode+"16_"+step] - z[mode+"17_"+step]
                diffs[mode+"_"+step] = dict(changed=int(np.count_nonzero(d)),
                                             max_abs=float(np.max(np.abs(d))))
    ready = (all(exact.values()) and all(stable.values()) and
             diffs["full_after"]["changed"] == 0 and diffs["equal_after"]["changed"] > 0)
    return dict(exact=exact, stable=stable, vector_differences=diffs, hashes=hashes, ready=ready)
