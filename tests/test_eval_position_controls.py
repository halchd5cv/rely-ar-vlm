import numpy as np
import pytest

from research.visual_memory.eval_position_controls import ARMS, base, position_variants, references, summarize


@pytest.mark.parametrize("drop", [False, True])
def test_position_factorial_matches_run41(drop):
    pos = np.array([[[0, 1, 1, 7, 7, 13, 13, 14, 15]],
                    [[0, 1, 2, 1, 2, 1, 2, 14, 15]],
                    [[0, 2, 1, 2, 1, 2, 1, 14, 15]]])
    visual = np.array([False] + [True]*6 + [False]*2)
    keep = np.ones(9, dtype=bool)
    if drop:
        keep[3:5] = False
    orig, time, post, both = [v[:, :, keep] for _, v in position_variants(pos, visual, keep)]
    np.testing.assert_array_equal(orig, pos[:, :, keep])
    np.testing.assert_array_equal(both, base.compact_visual_position_ids(pos, visual, keep))
    np.testing.assert_array_equal(time[:, :, -2:], orig[:, :, -2:])
    np.testing.assert_array_equal(time[:, :, :-2], both[:, :, :-2])
    np.testing.assert_array_equal(post[:, :, :-2], orig[:, :, :-2])
    np.testing.assert_array_equal(post[:, :, -2:], both[:, :, -2:])
    assert post[0, 0, -2] == (3 if drop else 4)
    assert time[0, 0, -3] == (2 if drop else 3)


def test_dev32_pairs_and_missing_rows():
    refs = references()
    assert set(refs["A1"]) == set(refs["B1"])
    rows = []
    for (vid, qid), full in refs["A1"].items():
        for arm in ARMS:
            x = refs[arm[0]+"1"][vid, qid]
            for shift in range(4):
                rows.append(dict(video_id=vid, question_id=qid, shift=shift, arm=arm,
                                 correct=x["correct"], original_pred=x["pred"]))
    assert len(rows) == 3072
    report = summarize(rows, refs["A1"])
    assert report["arms"]["A1"]["original_correct"] == 45
    assert report["arms"]["B1"]["original_correct"] == 52
    assert report["paired"]["B4-B1"]["video_bootstrap_95"] == [0, 0]
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[:-1], refs["A1"])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + rows[:1], refs["A1"])
