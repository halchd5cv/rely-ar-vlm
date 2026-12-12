import json

import numpy as np
import pytest

from research.visual_memory import donor_controls as dc
from research.visual_memory.eval_run44 import ROOT
from research.visual_memory.replaceability import interventions


def test_e16_reference():
    path = ROOT / "cycle2_slot_interactions_646_3_run49_e16/video_01.jsonl"
    names = {"3800": "3800", "rare_04": "full_8808_8762", "matched_04": "equal_8808_8762"}
    rows = [dict(r, arm=names[r["arm"]]) for r in map(json.loads, path.read_bytes().splitlines())
            if r["arm"] in names]
    dc.verify(rows)
    with pytest.raises(ValueError, match="E16"):
        dc.verify(rows[:-1])
    with np.load(path.with_suffix(".npz")) as z:
        assert tuple(z["3800"][z["3800"] // 60 == 146]) == dc.SLOTS
        c = z["cosine"][z["source"] // 60 == 146].max()
        assert abs(np.sqrt(2-2*c) - z["matched_relative"][2]) < .001


def test_all_directions_match_norm_and_e16():
    # Common component for controls, weaker overlap with the target.
    x = np.eye(15, 16, dtype=np.float32)
    x[:, -1] = 2
    i = dc.SLOTS.index(dc.TARGET)
    x[i, -1] = .2
    x[i, 0] = .3
    edits, sim = dc.directions(x)
    reference, _ = interventions(np.array(dc.SLOTS), x, 60)
    for mode, a in (("full", "rare"), ("equal", "matched")):
        assert reference[a][0].tolist() == [dc.TARGET]
        idx = dc.PAIRS.index((mode, dc.TARGET, dc.ORIGINAL))
        np.testing.assert_allclose(edits[idx], reference[a][1][0], atol=1e-6)
    assert len(set(dc.PAIRS)) == len(edits) == 224
    for (mode, target, donor), y in zip(dc.PAIRS, edits):
        assert target != donor
        j = dc.SLOTS.index(target)
        np.testing.assert_allclose(np.linalg.norm(y), np.linalg.norm(x[j]), rtol=1e-6)
        expected = .8 if mode == "equal" else sim[j, dc.SLOTS.index(donor)]
        assert np.dot(x[j], y) / np.dot(x[j], x[j]) == pytest.approx(expected, abs=1e-6)


def test_exclude_original_donor_and_separate_position_from_direction():
    def run(position_specific):
        rows = []
        for name in dc.ARMS:
            affected = "_8808_" in name if position_specific else name.endswith("_8762")
            for shift in range(4):
                rows.append(dict(arm=name, shift=shift, original_pred="C" if affected else "D",
                                 gt_margin=2 - 3*affected))
        result = dc.report(rows)
        json.dumps(result, allow_nan=False)
        return result

    position = run(True)
    assert position["strong_new_donors"] == dict(full=13, equal=13, joint=13)
    assert position["same_donor"][8762]["excess"] == 3
    assert position["review_title"] and dc.ORIGINAL not in position["joint_with_flips"]
    donor = run(False)
    assert donor["strong_new_donors"] == dict(full=0, equal=0, joint=0)
    assert donor["same_donor"][8762]["excess"] == 0
    assert not donor["review_title"]
