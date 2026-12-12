import json

import numpy as np
import pytest

from research.visual_memory.eval_run44 import ROOT
from research.visual_memory.temporal_localization import ARMS, REFERENCES, localize, variants, verify_anchors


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
