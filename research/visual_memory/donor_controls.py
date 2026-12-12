"""E17: exhaust the retained grid for sampled frames 292–293 of 646-3."""
import hashlib
import json

import numpy as np


TARGET, ORIGINAL = 8808, 8762
SLOTS = (8762, 8764, 8766, 8771, 8779, 8780, 8784, 8787, 8792, 8798, 8801, 8808, 8813, 8814, 8816)
PAIRS = [("full", TARGET, j) for j in SLOTS if j != TARGET]
PAIRS += [("equal", i, j) for i in SLOTS for j in SLOTS if i != j]
ARMS = ["3800", *(f"{mode}_{i}_{j}" for mode, i, j in PAIRS)]


def directions(features):
    """Rows are the 15 merged vectors, ordered as SLOTS. Work in float32."""
    norms = np.linalg.norm(features, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid merged features")
    u = features / norms[:, None]
    similarity = u @ u.T
    np.fill_diagonal(similarity, -np.inf)
    # E16 matched used the smallest nearest-neighbor angle in this grid.
    c = similarity.max()
    if c >= 1 or similarity[SLOTS.index(TARGET)].argmax() != SLOTS.index(ORIGINAL):
        raise ValueError("Degenerate grid or different E16 nearest neighbor")
    vectors = []
    for mode, target, donor in PAIRS:
        i, j = SLOTS.index(target), SLOTS.index(donor)
        direction = u[j]
        if mode == "equal":
            # ||x'-x|| / ||x|| = sqrt(2-2c) for every ordered pair.
            tangent = u[j] - similarity[i, j] * u[i]
            tangent /= np.linalg.norm(tangent)
            direction = c * u[i] + np.sqrt(1 - c*c) * tangent
        vectors.append(norms[i] * direction)
    np.fill_diagonal(similarity, 1)
    return np.stack(vectors), similarity


def prepare(kept, merged, hw):
    import torch
    if tuple(hw) != (6, 10) or tuple(sorted(kept[kept // 60 == 146])) != SLOTS:
        raise ValueError("Expected E16 retained grid")
    values, cosine = directions(merged[list(SLOTS)].float().cpu().numpy())
    edits = torch.as_tensor(values, device=merged.device, dtype=merged.dtype)
    targets = [i for _, i, _ in PAIRS]
    x = merged[targets].float()
    relative = ((edits.float() - x).norm(dim=1) / x.norm(dim=1)).cpu().numpy()
    equal = relative[len(SLOTS)-1:]
    if not np.isfinite(relative).all() or np.max(np.abs(equal - 0.549253)) > .01:
        raise ValueError("E17 realized displacement differs from E16 matched")
    return edits, dict(grid_slots=SLOTS, cosine=cosine, edit_names=ARMS[1:],
                       targets=targets, donors=[j for _, _, j in PAIRS], relative=relative)


def variants(kept, original, edits):
    yield "3800", (kept, original)
    for name, (_, target, _), vector in zip(ARMS[1:], PAIRS, edits):
        changed = original.clone()
        changed[target] = vector
        yield name, (kept, changed)


def verify(rows):
    names = {"3800": "3800", "full_8808_8762": "rare_04", "equal_8808_8762": "matched_04"}
    anchors = sorted((names[r["arm"]], r["shift"], r["index_sha256"], r["position_sha256"],
                      r["option_logits"]) for r in rows if r["arm"] in names)
    if hashlib.sha256(json.dumps(anchors, sort_keys=True).encode()).hexdigest() != (
            "35fe32eb85a5b96bb440357d42e42f32669043fe6957a8d8b2ee6e6ab6933be4"):
        raise ValueError("Baseline or original donor does not reproduce E16")


def report(rows):
    table = {(r["arm"], r["shift"]): r for r in rows}
    baseline = np.array([table["3800", s]["gt_margin"] for s in range(4)])
    cells = {}
    for name in ARMS:
        trials = [table[name, s] for s in range(4)]
        loss = baseline - [r["gt_margin"] for r in trials]
        cells[name] = dict(predictions="".join(r["original_pred"] for r in trials),
                           loss=loss.tolist(), mean_loss=float(loss.mean()),
                           strong=bool(loss.mean() >= 1.5625 and (loss > 0).sum() >= 3))
    # Compare targets using the very same donor, excluding self-replacements.
    paired = {}
    for j in SLOTS:
        if j == TARGET:
            continue
        controls = [cells[f"equal_{i}_{j}"]["mean_loss"] for i in SLOTS if i not in (TARGET, j)]
        effect = cells[f"equal_{TARGET}_{j}"]["mean_loss"]
        paired[j] = dict(control_median=float(np.median(controls)), control_max=max(controls),
                         excess=float(effect - np.median(controls)))
    novel = [j for j in paired if j != ORIGINAL]
    counts = {mode: sum(cells[f"{mode}_{TARGET}_{j}"]["strong"] for j in novel)
              for mode in ("full", "equal")}
    joint = [j for j in novel if cells[f"full_{TARGET}_{j}"]["strong"] and
             cells[f"equal_{TARGET}_{j}"]["strong"] and paired[j]["excess"] >= 1.5625]
    counts["joint"] = len(joint)
    flips = [j for j in joint if all(cells[f"{mode}_{TARGET}_{j}"]["predictions"].count("C") >= 2
                                     for mode in ("full", "equal"))]
    return dict(cells=cells, same_donor=paired, strong_new_donors=counts,
                joint_donors=joint, joint_with_flips=flips, review_title=len(flips) >= 10)
