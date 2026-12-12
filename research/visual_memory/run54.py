"""E22 paired title features and E23 routing of early Fiji score evidence."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.visual_memory import run53 as prev


CASES = {"e22": prev.CASES["e20"], "e23": prev.CASES["e21"]}
TARGET, PARTNER = 8808, 8801
PARTNERS = {"mirror": [s for s in prev.dc.SLOTS if s != TARGET], "redraw": [PARTNER]}
SINGLES = [a for a in prev.ARMS["e20"] if a in prev.TITLE or a.startswith("mirror")
           or a.endswith(("_8801", "_8808"))]
PAIRS = {f"{edit}_{op}_pair_{slot}": (edit, op, slot)
         for edit, slots in PARTNERS.items() for op in ("only", "restore") for slot in slots}
COMMON = ("base", "early", "other")
COMPRESSED = ("fixed", "fixed_other", "kept", "dropped", "digit", "context", "raw_base", "raw_early")
ARMS = {"e22": [*SINGLES, *PAIRS],
        "e23": [f"{b}_{k}" for b in prev.SCORE for k in COMMON + (() if b == "full" else COMPRESSED)]}
REFS = {"e22": SINGLES, "e23": [f"{b}_{k}" for b in prev.SCORE for k in ("base", "early")]}
HASH = {"e22": "610131e68de9949f69d50f6c73f49e35f87b0d298e39f6b10ecfd8e378d1b67f",
        "e23": "200f1aab440af751201849c712322057c7dbcebc5c46c93a3370af6369543a76"}
DIGITS = np.unique(np.array(prev.EARLY)//2)*50 + 1


def title_variants(banks):
    for name, value in prev.title_variants(banks):
        if name in SINGLES:
            yield name, value
    ids, clean = banks["3800"]
    for name, (edit, op, slot) in PAIRS.items():
        start, donor = clean, banks[edit][1]
        if op == "restore":
            start, donor = donor, start
        x = start.clone()
        x[[TARGET, slot]] = donor[[TARGET, slot]]
        yield name, (ids, x)


def score_banks(items, model, processor, sub, banks, grid, encode, base, out):
    import torch
    paths = items[0]["frame_paths"]
    prev.review_sheet(paths, out)
    clean = banks["full"][1]
    if grid.tolist() != [[256, 10, 20]] or len(clean) != 12800:
        raise ValueError("Expected E21 score grid")
    banks["1900"] = base._run_candidate_selection_and_merge(
        vis_feats=clean, timestamps=base._build_timestamps_from_grid(len(clean), grid),
        spatial_hw=(5, 10), num_tgrids=256, cap=1900)
    result = {"full_base": banks["full"]}
    audit = dict(frames=prev.EARLY, digit_slots=DIGITS)
    for name in ("early", "other"):
        other = name == "other"
        with TemporaryDirectory() as tmp:
            masked, counts = prev.masked_paths(paths, "early", Path(tmp), other=other)
            x, g, _ = encode([dict(items[0], frame_paths=masked)], model, processor, sub)
        if g.tolist() != grid.tolist() or x.shape != clean.shape or min(counts) <= 0:
            raise ValueError("Score mask mismatch")
        audit[name+"_boxes"] = [prev.score_box(f, other) for f in prev.EARLY]
        audit[name+"_changed_pixels"] = counts
        audit[name+"_delta_norm"] = (x.float()-clean.float()).norm(dim=1).cpu().numpy()
        result["full_"+name] = banks["full"][0], x
    early, other_team = result["full_early"][1], result["full_other"][1]
    for b in ("1900", "3800"):
        ids, original = banks[b]
        if len(ids) != int(b) or not np.array_equal(ids, np.unique(ids)):
            raise ValueError("Expected sorted E21 indices")
        idx = torch.as_tensor(ids, device=clean.device, dtype=torch.long)
        result[b+"_base"] = ids, original
        result[b+"_raw_base"] = ids, clean
        result[b+"_raw_early"] = ids, early

        def pool(name, values, frozen=False):
            dest = torch.empty(len(clean), device=clean.device, dtype=torch.long)
            pooled, _, _ = base.merge_dropped_into_kept_intra_tgrid_torch(
                values, idx, 256, routing_feats=clean if frozen else None, destinations=dest)
            route = dest.cpu().numpy()
            if frozen:
                if not np.array_equal(route, audit[b+"_base_route"]):
                    raise ValueError("Frozen assignment drift")
            else:
                audit[b+"_"+name+"_route"] = route
            if name == "base":
                if not torch.equal(pooled, original[idx]):
                    raise ValueError("Clean merge replay mismatch")
                return
            merged = original.clone()
            merged[idx] = pooled
            result[b+"_"+name] = ids, merged

        pool("base", clean)
        pool("early", early)
        pool("other", other_team)
        pool("fixed", early, True)
        pool("fixed_other", other_team, True)
        for mask, inside, outside in ((idx, "kept", "dropped"), (DIGITS.tolist(), "digit", "context")):
            for start, donor, name in ((clean, early, inside), (early, clean, outside)):
                hybrid = start.clone()
                hybrid[mask] = donor[mask]
                pool(name, hybrid, True)
    return result, audit


def analyze(rows, stage):
    groups = {a: sorted([r for r in rows if r["arm"] == a], key=lambda r: r["shift"]) for a in ARMS[stage]}
    fingerprints = "".join(prev.rt.fingerprint(groups[a]) for a in sorted(REFS[stage]))
    exact = hashlib.sha256(fingerprints.encode()).hexdigest() == HASH[stage]
    cells, contrasts = {}, {}

    def margin(a):
        return np.array([r["gt_margin"] for r in groups[a]])

    for a, trials in groups.items():
        ref = "3800" if stage == "e22" else a.split("_")[0]+"_base"
        if any((x["index_sha256"], x["position_sha256"]) != (y["index_sha256"], y["position_sha256"])
               for x, y in zip(groups[ref], trials)):
            raise ValueError("Position or selection drift")
        cells[a] = dict(predictions="".join(r["original_pred"] for r in trials),
                        margins=margin(a).tolist(), mean_margin=float(margin(a).mean()))
    if stage == "e22":
        for a, (edit, op, slot) in PAIRS.items():
            start = "3800" if op == "only" else edit
            gain = margin(a)-margin(f"{edit}_{op}_{TARGET}")
            interaction = gain-(margin(f"{edit}_{op}_{slot}")-margin(start))
            contrasts[a] = dict(gain=gain.tolist(), interaction=interaction.tolist(),
                                residual=(margin(a)-margin(edit if op == "only" else "3800")).tolist())
    else:
        for b in prev.SCORE:
            def m(k):
                return margin(b+"_"+k)
            effects = dict(early=m("base")-m("early"), vs_other=m("other")-m("early"))
            if b != "full":
                effects.update(fixed=m("base")-m("fixed"), reroute=m("fixed")-m("early"),
                               fixed_vs_other=m("fixed_other")-m("fixed"), raw=m("raw_base")-m("raw_early"))
                for k in ("kept", "dropped", "digit", "context"):
                    effects[k] = m("base")-m(k)
            contrasts[b] = {k: v.tolist() for k, v in effects.items()}
    return dict(exact={"run53": exact}, cells=cells, contrasts=contrasts)
