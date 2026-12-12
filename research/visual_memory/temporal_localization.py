"""E14–E16: paired local replacement and rescue within the intact context."""
import hashlib
import json

import numpy as np


# E13 original slots, positions and logits for three anchors x four shifts.
REFERENCES = {
    "646-3": "bc69952e7ff076dcc39d041bf156802cb8d470b667afaed5d801302a8a9fa30d",
    "603-2": "e76cd56d8a2f1a7da0bd64ffc3adc84934fddf67f99d6e1994dac30bea091bd1",
    "850-1": "f44a1a6055afdefcde7ef137ec4c58a538f20dac28314790379a24b853a32443",
    "857-3": "8d5d5d64a74506e0912fa8c63d052d84679fa952c5230332e1da14f075ccc512",
}
ANCHORS = ("3800", "rare", "matched")
# E14 video_03: original and both only_4 arms, renamed as the E15 anchors.
FINE_REFERENCE = {"646-3": "a0b67b29bd6a3bfd1db1a6da18ed531034837e1bbe2e76690ea7d9ef216ea2a9"}
# E15 video_01, original plus rare_only_4 and matched_only_4.
SLOT_REFERENCE = {"646-3": "a839042847bc1186e027618f5d793d16674fd9c75d18b2bcf2e7d9e0ff088677"}
SLOTS = (8676, 8722, 8808, 8829)
DONORS = (8665, 8721, 8762, 8820)
ARMS = [*ANCHORS, *(f"{a}_{mode}_{i}" for a in ANCHORS[1:]
                    for mode in ("only", "restore") for i in range(8))]


def variants(banks, details, area, fine=False):
    """Yield one dense tensor at a time. Fine banks already restrict edits to grids 128–159."""
    for name in ANCHORS:
        yield name, banks[name]
    kept, original = banks["3800"]
    for arm in ANCHORS[1:]:
        changed = banks[arm][1]
        slots = details[arm + "_slots"]
        for i in range(8):
            segment = (slots // area - 128) // 4 if fine else slots // (32 * area)
            local = slots[segment == i]
            for mode, start, donor in (("only", original, changed), ("restore", changed, original)):
                values = start.clone()
                values[local.tolist()] = donor[local.tolist()]
                yield f"{arm}_{mode}_{i}", (kept, values)


def verify_anchors(rows, fine=False, subsets=False):
    anchors = sorted((r["arm"], r["shift"], r["index_sha256"], r["position_sha256"], r["option_logits"])
                     for r in rows if r["arm"] in ANCHORS)
    refs = SLOT_REFERENCE if subsets else FINE_REFERENCE if fine else REFERENCES
    if hashlib.sha256(json.dumps(anchors, sort_keys=True).encode()).hexdigest() != refs[rows[0]["question_id"]]:
        raise ValueError("Anchors differ from the preceding run; inspect logits and position/index hashes")


def subset_name(arm, mask):
    if mask == 0:
        return "3800"
    return arm if mask == 15 else f"{arm}_{mask:02d}"


SUBSET_ARMS = ["3800", *(subset_name(a, m) for a in ANCHORS[1:] for m in range(1, 16))]


def selected(mask):
    return [slot for i, slot in enumerate(SLOTS) if mask & (1 << i)]


def subset_variants(banks, details):
    """Each subset starts from the original. Never cascade donor substitutions."""
    donors = dict(zip(details["source"], details["donor"]))
    if (any(tuple(details[a + "_slots"]) != SLOTS for a in ANCHORS[1:]) or
            tuple(donors[s] for s in SLOTS) != DONORS):
        raise ValueError("E16 target or donor differs from E15")
    kept, original = banks["3800"]
    yield "3800", banks["3800"]
    for arm in ANCHORS[1:]:
        for mask in range(1, 16):
            slots = selected(mask)
            values = original.clone()
            values[slots] = banks[arm][1][slots]
            yield subset_name(arm, mask), (kept, values)


def subset_report(rows):
    table = {(r["arm"], r["shift"]): r for r in rows}
    report = {}
    for arm in ANCHORS[1:]:
        cells = []
        for mask in range(16):
            trials = [table[subset_name(arm, mask), s] for s in range(4)]
            # Undo cyclic option shifts: C = lensing, D = dark energy detection.
            cd = [[r["option_logits"]["ABCD"[(j+s) % 4]] for j in (2, 3)]
                  for s, r in enumerate(trials)]
            cells.append(dict(mask=mask, slots=selected(mask),
                              predictions="".join(r["original_pred"] for r in trials),
                              margins=[r["gt_margin"] for r in trials], cd_logits=cd))
        margins = np.array([cell["margins"] for cell in cells])
        effects, interactions = {}, {}
        for i, slot in enumerate(SLOTS):
            bit = 1 << i
            backgrounds = np.array([m for m in range(16) if not m & bit])
            # Positive = adding this replacement reduces the correct-answer margin.
            loss = margins[backgrounds] - margins[backgrounds | bit]
            effects[slot] = dict(backgrounds=backgrounds.tolist(), loss=loss.tolist(),
                                 mean_loss=float(loss.mean()), alone=float(loss[0].mean()),
                                 rescue=float(loss[-1].mean()))
            for j in range(i+1, 4):
                other = 1 << j
                b = backgrounds[(backgrounds & other) == 0]
                extra = (margins[b | other] - margins[b | other | bit]
                         - margins[b] + margins[b | bit])
                interactions[f"{slot}+{SLOTS[j]}"] = dict(
                    backgrounds=b.tolist(), extra_loss=extra.tolist(), mean=float(extra.mean()))
        report[arm] = dict(cells=cells, effects=effects, interactions=interactions)
    return report


def localize(rows, fine=False):
    result = {}
    for q in (FINE_REFERENCE if fine else REFERENCES):
        case = {(r["arm"], r["shift"]): r["gt_margin"] for r in rows if r["question_id"] == q}
        def margins(arm):
            return np.array([case[arm, s] for s in range(4)])

        original = margins("3800")
        result[q] = []
        for i in range(8):
            entry = {"sampled_frames": [256+8*i, 263+8*i] if fine else [64*i, 64*i+63]}
            for arm in ANCHORS[1:]:
                # Positive means replacement hurts. Reverse the sign for beneficial cases.
                only = original - margins(f"{arm}_only_{i}")
                restore = margins(f"{arm}_restore_{i}") - margins(arm)
                total = float((original - margins(arm)).mean())
                sign = np.sign(total)
                entry[arm] = dict(total=total, only=only.tolist(), restore=restore.tolist(),
                    supported=bool(abs(total) >= .5 and all(
                        (d * sign).mean() >= abs(total)/2 and (d * sign > 0).sum() >= 3
                        for d in (only, restore))))
            entry["candidate"] = (all(entry[a]["supported"] for a in ANCHORS[1:])
                                  and entry["rare"]["total"] * entry["matched"]["total"] > 0)
            result[q].append(entry)
    return result


def restrict_to_parent(slots, values, hw):
    if tuple(hw) != (6, 10):
        raise ValueError("Expected the E14 6x10 grid")
    mask = slots // (32 * 60) == 4
    return slots[mask], values[mask]


def review_pairs(details):
    slots = details["rare_slots"]
    donors = dict(zip(details["source"], details["donor"]))
    pairs = np.array([(s, donors[s]) for s in slots], dtype="<i8")
    if (not np.array_equal(slots, details["matched_slots"]) or
            hashlib.sha256(pairs.tobytes()).hexdigest() !=
            "eacafb3874e7dc87eb421177796352cf2201b0b8daafd223f7419d65e45d825a"):
        raise ValueError("Target or donor differs from E14 video_03")
    return {int(s // 60): (int(s), int(d)) for s, d in pairs}


def export_review(frame_paths, details, out):
    """One sheet per child window. Both sampled frames share the same merged grid."""
    from PIL import Image, ImageDraw
    pairs = review_pairs(details)
    with Image.open(frame_paths[256]) as im:
        w, h = im.size
    for first in range(256, 320, 8):
        sheet = Image.new("RGB", (2*w+8, 8*(h+24)), "#111827")
        draw = ImageDraw.Draw(sheet)
        for frame in range(first, first+8):
            y = (frame-first)*(h+24)
            with Image.open(frame_paths[frame]) as im:
                if im.size != (w, h):
                    raise ValueError("Inconsistent frame sizes")
                sheet.paste(im, (0, y+22))
                sheet.paste(im, (w+8, y+22))
            draw.text((4, y+3), f"Frame {frame}   Original", fill="white")
            if frame//2 not in pairs:
                draw.text((w+12, y+3), "No replacement", fill="white")
                continue
            for slot, label, color, offset in zip(pairs[frame//2], ("Target", "Donor"),
                                                   ("#ff7043", "#25e6ff"), (0, w//2)):
                row, col = divmod(slot % 60, 10)
                draw.text((w+12+offset, y+3), f"{label} {slot}", fill=color)
                draw.rectangle((w+8+col*w//10, y+22+row*h//6,
                                w+7+(col+1)*w//10, y+21+(row+1)*h//6), outline=color, width=2)
        sheet.save(out / f"frames_{first}_{first+7}.png")
