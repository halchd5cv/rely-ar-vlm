import json
import numpy as np
import pytest

from research.visual_memory.eval_run44 import (
    positions, evidence_indices, replacements, heldout, TARGETS, HISTORY, BLIND,
)
from research.visual_memory.eval_position_controls import references


def test_axes_marker_and_transfer():
    raw = np.array([[[0, 15, 57, 25, 26, 27]], [[0, 15, 17, 25, 26, 27]], [[0, 15, 19, 25, 26, 27]]])
    visual = np.array([False, True, True, False, False, False])
    out = positions(raw, visual, "e9")
    for pos in out.values():
        np.testing.assert_array_equal(pos[:, :, :4], raw[:, :, :4])
    np.testing.assert_array_equal(out["T"] + out["HW"] - raw, out["THW"])
    assert out["W"][:, 0, 4].tolist() == [26, 26, 59]
    assert out["H"][:, 0, 4].tolist() == [26, 59, 26]
    with pytest.raises(ValueError, match="duplicates"):
        positions(raw, visual, "e10")
    raw[0, 0, 2] = 36
    assert positions(raw, visual, "e10")["adaptive"][:, 0, 4].tolist() == [38]*3


def test_replacement_preserves_budget_and_shared_removals():
    cells = evidence_indices([[1, 2, 0, 0, .5, .5]], (2, 2), grids=4)
    assert cells.tolist() == [0, 4]
    kept = np.array([0, 2, 6, 8])
    banks = replacements(kept, cells, 16)
    assert set(cells) <= set(banks["restore"])
    for name, idx in banks.items():
        assert len(set(idx)) == len(kept)
        assert set(kept) - set(idx) == set(kept) - set(banks["restore"])
        if name != "restore":
            assert 4 not in idx
    with pytest.raises(ValueError):
        replacements(kept, [0], 16)
    with pytest.raises(ValueError):
        evidence_indices([], (6, 10))


def test_no_history_or_blind_reuse(tmp_path):
    assert all((vid, q) in references()["A1"] for q, vid in TARGETS.items())
    for source in [HISTORY, BLIND]:
        vid = json.loads(source.read_text(encoding="utf8").splitlines()[0])["video_id"]
        p = tmp_path / "rows.jsonl"
        p.write_text(json.dumps(dict(video_id=vid, question_id="q", duration="long",
                                     answer="A", question="Which?", options=list("abcd"),
                                     frame_paths=[str(source)])))
        with pytest.raises(ValueError, match="Historical video"):
            heldout(p)
