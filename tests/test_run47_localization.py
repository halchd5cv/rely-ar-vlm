import json

import numpy as np
import pytest

from research.visual_memory.eval_run44 import ROOT
from research.visual_memory.temporal_localization import ARMS, REFERENCES, localize, variants, verify_anchors
from research.visual_memory.temporal_localization import export_review, restrict_to_parent, review_pairs


class Slots(np.ndarray):
    def clone(self):
        return self.copy()


def test_e13_replay():
    seen = set()
    for path in ROOT.glob("cycle2_replaceability_dev29_run46_e13/video_*.jsonl"):
        rows = [r for r in map(json.loads, path.read_bytes().splitlines()) if r["question_id"] in REFERENCES]
        if not rows:
            continue
        seen.add(rows[0]["question_id"])
        verify_anchors(rows)
        rows[0]["index_sha256"] = "mismatch"
        with pytest.raises(ValueError):
            verify_anchors(rows)
        with np.load(path.with_suffix(".npz")) as z:
            area = z["grid"][0, 1:].prod() // 4
            original = np.zeros(256*area).view(Slots)
            banks = {"3800": (z["3800"], original)}
            for a in ("rare", "matched"):
                x = original.copy()
                x[z[a+"_slots"]] = z[a+"_relative"]
                banks[a] = z["3800"], x
            result = dict(variants(banks, z, area))
            assert set(result) == set(ARMS) and len(result) == 35
            for a in ("rare", "matched"):
                for i in range(8):
                    only = result[f"{a}_only_{i}"][1]
                    restore = result[f"{a}_restore_{i}"][1]
                    assert set(np.flatnonzero(only) // (32*area)) == {i}
                    np.testing.assert_array_equal(only + restore, banks[a][1])
    assert seen == set(REFERENCES)


def test_both_directions_required():
    rows = [dict(question_id=q, arm=a, shift=s,
                 gt_margin=float(a == "3800" or "_restore_2" in a or
                                 ("_only_" in a and not a.endswith(("_2", "_3")))))
            for q in REFERENCES for a in ARMS for s in range(4)]
    for case in localize(rows).values():
        assert [r["sampled_frames"] for r in case if r["candidate"]] == [[128, 191]]


def test_e15_parent_replay_and_review(tmp_path):
    from PIL import Image
    path = ROOT / "cycle2_temporal_localization_dev4_run47_e14/video_03.jsonl"
    names = {"3800": "3800", "rare_only_4": "rare", "matched_only_4": "matched"}
    anchors = [dict(r, arm=names[r["arm"]]) for r in map(json.loads, path.read_bytes().splitlines())
               if r["arm"] in names]
    verify_anchors(anchors, fine=True)
    with np.load(path.with_suffix(".npz")) as z:
        details = dict(z)
    original = np.zeros(15360).view(Slots)
    banks = {"3800": (details["3800"], original)}
    for a in ("rare", "matched"):
        slots, edits = restrict_to_parent(details[a+"_slots"], details[a+"_relative"], (6, 10))
        details[a+"_slots"] = slots
        x = original.copy()
        x[slots] = edits
        banks[a] = details["3800"], x
    result = dict(variants(banks, details, 60, fine=True))
    assert set(result) == set(ARMS)
    for a in ("rare", "matched"):
        for i in range(8):
            only = result[f"{a}_only_{i}"][1]
            assert set(np.flatnonzero(only) // 240) == {32+i}
            assert np.count_nonzero(only) == (3 if i == 7 else 4)
            np.testing.assert_array_equal(only + result[f"{a}_restore_{i}"][1], banks[a][1])
    src = tmp_path / "mock.png"
    Image.new("RGB", (280, 158), "white").save(src)
    export_review([src]*512, details, tmp_path)
    assert len(list(tmp_path.glob("frames_*.png"))) == 8
    with Image.open(tmp_path / "frames_256_263.png") as sheet:
        assert sheet.getpixel((224, 74)) == (255, 255, 255)
        assert sheet.getpixel((288+224, 74)) == (255, 112, 67)
        assert sheet.getpixel((288+28, 153)) == (37, 230, 255)
    with Image.open(tmp_path / "frames_312_319.png") as sheet:
        assert np.all(np.asarray(sheet)[386:544, 288:] == 255)
    details["donor"][details["source"] == 7708] += 1
    with pytest.raises(ValueError, match="donor"):
        review_pairs(details)


def test_e15_fine_ranges():
    rows = [dict(question_id="646-3", arm=a, shift=s,
                 gt_margin=float(a == "3800" or "_restore_7" in a or
                                 ("_only_" in a and not a.endswith("_7"))))
            for a in ARMS for s in range(4)]
    case = localize(rows, fine=True)["646-3"]
    assert case[0]["sampled_frames"] == [256, 263]
    assert [r["sampled_frames"] for r in case if r["candidate"]] == [[312, 319]]
