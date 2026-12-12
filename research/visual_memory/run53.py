"""E20 title feature exchanges and E21 repeated Fiji scoreboard evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from research.visual_memory import donor_controls as dc, replay_title as rt


CASES = {"e20": ("5iA7wZfxglE", "646-3"), "e21": ("7tLtu3QT2OI", "776-3")}
TITLE = {"3800": rt.BASE, "sham": rt.BASE,
         "redraw": "c4b2d946c7b6d81cd7f629b08286fa9cd7021473c8f1bc56fc5b4597358e0dc5",
         "mirror": "c94740640a8e2f5d2be412ebdd5d20368537f294020f67176de255152777c3a2"}
SCORE = {"full": "c6ed1eaf0530c2cfd2fe9063683a414b3daecdf0760c75caea30bd12c8150a13",
         "1900": "1401e88fbe53069159f8c7fb4ab42bdf5e87cbbf761664501dde81385b09473d",
         "3800": "91eb89a97eb28dc35e64a32f424b0ad20114ecac2d89d7a05e91d37ad7c882cb"}
HALF = (240, 241)
EARLY = tuple(range(206, 237))
LATE = (*range(242, 259), *range(261, 282))
REPEATS = EARLY + LATE
MASKS = {"sham": HALF + REPEATS, "half": HALF, "early": EARLY, "late": LATE,
         "repeat": REPEATS, "all": HALF + REPEATS, "other_team": HALF + REPEATS}
ARMS = {
    "e20": [*TITLE, *(f"{a}_{op}_{s}" for a in ("redraw", "mirror")
                     for op in ("only", "restore") for s in dc.SLOTS)],
    "e21": [f"{b}_{a}" for b in SCORE for a in
            ("base", *MASKS, "half_only", "half_restore", "all_restore")],
}


def exchange(start, donor, slot):
    result = start.clone()
    result[slot] = donor[slot]
    return result


def title_variants(banks):
    yield from banks.items()
    kept, clean = banks["3800"]
    if tuple(sorted(kept[kept // 60 == 146])) != dc.SLOTS:
        raise ValueError("E19 grid mismatch")
    for arm in ("redraw", "mirror"):
        edited = banks[arm][1]
        for op, start, donor in (("only", clean, edited), ("restore", edited, clean)):
            for slot in dc.SLOTS:
                yield f"{arm}_{op}_{slot}", (kept, exchange(start, donor, slot))


def score_box(frame, other=False):
    # Half-open rectangles in the original 280x149 samples. Other = NZ score.
    if frame in HALF:
        y = 142 if other else 134
        return 99, y, 109, y+7
    y = 17 if other else 10
    return 44, y, 53, y+6


def masked_paths(paths, name, tmp, *, other=False):
    result = list(paths)
    changed = []
    for frame in MASKS[name]:
        with Image.open(paths[frame]) as src:
            im = src.convert("RGB")
        if im.size != (280, 149):
            raise ValueError("Unexpected 776-3 dimensions")
        box = score_box(frame, other or name == "other_team")
        changed.append(int(np.any(np.asarray(im.crop(box)) != 0, axis=2).sum()) if name != "sham" else 0)
        if name != "sham":
            im.paste((0, 0, 0), box)
        path = tmp / f"{frame}.png"
        im.save(path)
        result[frame] = str(path)
    return result, changed


def review_sheet(paths, out):
    """Inspect all masked rows at 3x without changing the model inputs."""
    sheet = Image.new("RGB", (8*162, 9*108))
    draw = ImageDraw.Draw(sheet)
    for n, frame in enumerate(HALF + REPEATS):
        x, y = n%8*162, n//8*108
        left, top = (60, 120) if frame in HALF else (4, 0)
        with Image.open(paths[frame]) as src:
            crop = src.crop((left, top, left+54, top+29))
            sheet.paste(crop.resize((162, 87), Image.Resampling.NEAREST), (x, y+18))
        draw.text((x+4, y+2), str(frame), fill="white")
        for other, color in ((False, "orange"), (True, "cyan")):
            l, t, r, b = score_box(frame, other)
            draw.rectangle((x+3*(l-left), y+18+3*(t-top), x+3*(r-left)-1, y+17+3*(b-top)), outline=color)
    sheet.save(out / "score_regions.png")


def score_banks(items, model, processor, sub, banks, grid, encode, base, out):
    import torch
    paths = items[0]["frame_paths"]
    review_sheet(paths, out)
    clean = banks["full"][1]
    if len(clean) != 12800:
        raise ValueError("Expected the 776-3 grid")
    kept, merged = base._run_candidate_selection_and_merge(
        vis_feats=clean, timestamps=base._build_timestamps_from_grid(len(clean), grid),
        spatial_hw=(5, 10), num_tgrids=256, cap=1900)
    banks["1900"] = kept, merged
    # The half-time digit occupies row 4, column 3 of grid 120.
    slot = 120*50 + 4*10 + 3
    result, audit = {}, {}
    for b in SCORE:
        ids, features = banks[b]
        if slot not in ids or len(np.unique(ids)) != (12800 if b == "full" else int(b)):
            raise ValueError("Reference selection mismatch")
        result[b+"_base"] = ids, features
    for name, frames in MASKS.items():
        with TemporaryDirectory() as tmp:
            masked, counts = masked_paths(paths, name, Path(tmp))
            feats, grid, _ = encode([dict(items[0], frame_paths=masked)], model, processor, sub)
        if grid.tolist() != [[256, 10, 20]] or feats.shape != clean.shape:
            raise ValueError("Score intervention changed grid")
        audit[name+"_frames"] = frames
        audit[name+"_changed_pixels"] = counts
        audit[name+"_boxes"] = [score_box(f, name == "other_team") for f in frames]
        for b in SCORE:
            ids, original = banks[b]
            x = feats
            if b != "full":
                index = torch.as_tensor(ids, device=feats.device, dtype=torch.long)
                pooled, _, _ = base.merge_dropped_into_kept_intra_tgrid_torch(
                    feats, index, 256, merge_threshold=0.5)
                x = original.clone()
                x[index] = pooled.to(original.dtype)
            result[b+"_"+name] = ids, x
            if name in ("half", "all"):
                result[b+"_"+name+"_restore"] = ids, exchange(x, original, slot)
                if name == "half":
                    result[b+"_half_only"] = ids, exchange(original, x, slot)
    return result, audit


def analyze(rows, stage):
    table = {(r["arm"], r["shift"]): r for r in rows}
    groups = {a: [table[a, s] for s in range(4)] for a in ARMS[stage]}
    refs = TITLE if stage == "e20" else {b+"_"+k: h for b, h in SCORE.items() for k in ("base", "sham")}
    exact = {a: rt.fingerprint(groups[a]) == h for a, h in refs.items()}
    cells = {}
    for arm, trials in groups.items():
        baseline = "3800" if stage == "e20" else arm.split("_")[0]+"_base"
        if any((x["index_sha256"], x["position_sha256"]) != (y["index_sha256"], y["position_sha256"])
               for x, y in zip(groups[baseline], trials)):
            raise ValueError("Intervention changed slots or positions")
        loss = [x["gt_margin"]-y["gt_margin"] for x, y in zip(groups[baseline], trials)]
        cells[arm] = dict(predictions="".join(r["original_pred"] for r in trials),
                          margins=[r["gt_margin"] for r in trials], loss=loss, mean_loss=float(np.mean(loss)))
    def losses(a):
        return np.array(cells[a]["loss"])

    contrasts = {}
    if stage == "e20":
        for a in ("redraw", "mirror"):
            contrasts[a] = {s: dict(only=losses(f"{a}_only_{s}").tolist(),
                                    rescue=(losses(a)-losses(f"{a}_restore_{s}")).tolist())
                            for s in dc.SLOTS}
    else:
        for b in SCORE:
            half, repeat, both = (losses(b+"_"+k) for k in ("half", "repeat", "all"))
            contrasts[b] = dict(interaction=(both-half-repeat).tolist(),
                                vs_other_team=(both-losses(b+"_other_team")).tolist(),
                                half_rescue=(half-losses(b+"_half_restore")).tolist(),
                                all_rescue=(both-losses(b+"_all_restore")).tolist())
    return dict(exact=exact, cells=cells, contrasts=contrasts)
