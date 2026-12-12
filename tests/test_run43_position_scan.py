import numpy as np
import pytest

from research.visual_memory.eval_position_controls import RUN43_ARMS, scan_variants, summarize


def test_scan_isolates_marker_time_and_suffix():
    pos = np.array([[[14, 15, 15, 57, 25, 26, 27]],
                    [[14, 15, 16, 17, 25, 26, 27]],
                    [[14, 16, 17, 18, 25, 26, 27]]])
    visual = np.array([False, True, True, True, False, False, False])
    keep = np.ones(7, dtype=bool)
    keep[2] = False
    variants = dict(scan_variants(pos, visual, keep, "A"))
    assert {v[0, 0, 4] for v in variants.values()} == {25, 33, 41, 50, 58, 66, 90, 122}
    np.testing.assert_array_equal(variants["text"][:, :, :5], pos[:, :, :5])
    np.testing.assert_array_equal(variants["text"][:, :, 5:], variants["3"][:, :, 5:])
    np.testing.assert_array_equal(variants["3"][:, :, 4:], pos[:, :, 4:] + 33)
    np.testing.assert_array_equal(variants["time2"][1:], pos[1:])
    assert variants["time2"][0, 0].tolist() == [14, 15, 15, 99, 25, 26, 27]
    pos[0, 0, 3] = 15
    with pytest.raises(ValueError, match="coordinates"):
        scan_variants(pos, visual, keep, "A")


def test_run43_paired_interaction_and_completeness():
    keys = [(str(i // 3), str(i)) for i in range(96)]
    rows = [dict(video_id=v, question_id=q, arm=a, shift=s,
                 correct=int(a == "A3" and s < 2), original_pred="A")
            for v, q in keys for a in RUN43_ARMS for s in range(4)]
    assert len(rows) == 6912
    report = summarize(rows, keys, True)
    assert report["paired"]["(A3-A1)-(B3-B1)"]["video_bootstrap_95"] == [.5, .5]
    assert report["paired"]["A3-Atext"]["delta"] == .5
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[1:], keys, True)
