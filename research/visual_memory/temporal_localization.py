"""E14: paired local replacement and rescue within the intact E13 context."""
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
ARMS = [*ANCHORS, *(f"{a}_{mode}_{i}" for a in ANCHORS[1:]
                    for mode in ("only", "restore") for i in range(8))]


def variants(banks, details, area):
    """Yield one dense tensor at a time. Each segment spans 32 two-frame grids."""
    for name in ANCHORS:
        yield name, banks[name]
    kept, original = banks["3800"]
    for arm in ANCHORS[1:]:
        changed = banks[arm][1]
        slots = details[arm + "_slots"]
        for i in range(8):
            local = slots[slots // (32 * area) == i]
            for mode, start, donor in (("only", original, changed), ("restore", changed, original)):
                values = start.clone()
                values[local.tolist()] = donor[local.tolist()]
                yield f"{arm}_{mode}_{i}", (kept, values)


def verify_anchors(rows):
    anchors = sorted((r["arm"], r["shift"], r["index_sha256"], r["position_sha256"], r["option_logits"])
                     for r in rows if r["arm"] in ANCHORS)
    if hashlib.sha256(json.dumps(anchors, sort_keys=True).encode()).hexdigest() != REFERENCES[rows[0]["question_id"]]:
        raise ValueError("E14 anchors differ from E13; inspect logits and position/index hashes")


def localize(rows):
    result = {}
    for q in REFERENCES:
        case = {(r["arm"], r["shift"]): r["gt_margin"] for r in rows if r["question_id"] == q}
        def margins(arm):
            return np.array([case[arm, s] for s in range(4)])

        original = margins("3800")
        result[q] = []
        for i in range(8):
            entry = {"sampled_frames": [64*i, 64*i+63]}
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
