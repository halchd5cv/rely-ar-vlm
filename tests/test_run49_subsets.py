import json

import numpy as np
import pytest

from research.visual_memory.eval_run44 import ROOT
from research.visual_memory import temporal_localization as t


class Slots(np.ndarray):
    def clone(self):
        return self.copy()


def test_e15_subset_replay():
    path = ROOT / "cycle2_fine_localization_646_3_run48_e15/video_01.jsonl"
    names = {"3800": "3800", "rare_only_4": "rare", "matched_only_4": "matched"}
    rows = [dict(x, arm=names[x["arm"]]) for x in map(json.loads, path.read_bytes().splitlines())
            if x["arm"] in names]
    t.verify_anchors(rows, subsets=True)
    rows[0]["option_logits"]["A"] += 1
    with pytest.raises(ValueError):
        t.verify_anchors(rows, subsets=True)
    with np.load(path.with_suffix(".npz")) as z:
        details = dict(z)
    kept = details["3800"]
    original = np.zeros(15360).view(Slots)
    banks = {"3800": (kept, original)}
    for a in ("rare", "matched"):
        slots = details[a+"_slots"]
        idx = (slots // 60 >= 144) & (slots // 60 < 148)
        details[a+"_slots"] = slots[idx]
        x = original.clone()
        x[slots[idx]] = details[a+"_relative"][idx]
        banks[a] = kept, x
    results = dict(t.subset_variants(banks, details))
    assert list(results) == t.SUBSET_ARMS and len(results) == 31
    assert t.selected(4) == [8808] and t.selected(11) == [8676, 8722, 8829]
    for a in ("rare", "matched"):
        seen = set()
        for m in range(16):
            indices, x = results[t.subset_name(a, m)]
            assert indices is kept
            seen.add(tuple(np.flatnonzero(x)))
            assert set(np.flatnonzero(x)) <= set(t.SLOTS) <= set(kept)
            np.testing.assert_array_equal(x + results[t.subset_name(a, 15-m)][1], banks[a][1])
        assert len(seen) == 16
    details["donor"][details["source"] == 8808] += 1
    with pytest.raises(ValueError, match="donor"):
        dict(t.subset_variants(banks, details))


def test_marginal_and_interaction_signs():
    rows = []
    for arm in ("rare", "matched"):
        for m in range(int(arm == "matched"), 16):
            loss = 2 * bool(m & 4) + 3 * ((m & 5) == 5)
            for s in range(4):
                logits = {"ABCD"[(j+s) % 4]: v for j, v in enumerate((0, 1, 2, 6-loss))}
                rows.append(dict(arm=t.subset_name(arm, m), shift=s, gt_margin=4-loss,
                                 original_pred="D" if loss < 4 else "C", option_logits=logits))
    report = t.subset_report(rows)
    json.dumps(report, allow_nan=False)
    for case in report.values():
        assert case["cells"][4]["cd_logits"] == [[2, 4]] * 4
        assert case["cells"][5]["predictions"] == "CCCC"
        effect = case["effects"][8808]
        assert (effect["alone"], effect["rescue"], effect["mean_loss"]) == (2, 5, 3.5)
        assert case["interactions"]["8676+8808"]["mean"] == 3
        assert case["interactions"]["8722+8808"]["mean"] == 0
