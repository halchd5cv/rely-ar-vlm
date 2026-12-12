import json
import numpy as np
import pytest

from research.visual_memory.eval_run44 import (
    positions, evidence_indices, replacements, heldout, TARGETS, HISTORY, BLIND,
    matched_replacements, matched_scores, MATCHED, ROOT, digest,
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


@pytest.mark.parametrize("qid,number,count", [("883-1", 13, 16), ("779-2", 11, 56), ("700-2", 8, 27)])
def test_matched_replay(qid, number, count):
    path = ROOT / "cycle2_position_scan_dev32_run43" / f"video_{number:02}.jsonl"
    rows = [r for r in map(json.loads, path.read_text().splitlines()) if r["question_id"] == qid]
    regions = json.loads((ROOT / "cycle2_evidence_dev3_run44_e11/regions.json").read_text())
    with np.load(path.with_suffix(".npz")) as audit:
        c, d = audit["C"], audit["D"]
        hw = audit["grid"][0, 1:] // 2
    for arm, idx in [("C1", c), ("D1", d)]:
        assert {r["index_sha256"] for r in rows if r["arm"] == arm} == {digest(np.sort(idx))}
    evidence = evidence_indices(regions[qid], hw)
    area = int(np.prod(hw))
    banks = matched_replacements(c, d, evidence, area)
    removed = set(c) - set(banks["region0"])
    assert len(removed) == count and removed.isdisjoint(set(d) | set(evidence))
    for a, b in MATCHED:
        for arm in (a, b):
            assert len(set(banks[arm])) == len(banks[arm]) == 3800
            assert set(c) - set(banks[arm]) == removed
            assert set(banks[arm]) - set(c) <= set(d)
        assert set(banks[a]) - set(c) <= set(evidence)
        assert (set(banks[b]) - set(c)).isdisjoint(evidence)
        np.testing.assert_array_equal(banks[a] // area, banks[b] // area)


def test_matched_scores():
    rows = [dict(question_id=q, arm=arm, correct=int(arm.startswith("region") and shift < 2),
                 gt_margin=1 if arm.startswith("region") else -2)
            for q in TARGETS for shift in range(4)
            for arm in ["3800", *(a for pair in MATCHED for a in pair)]]
    case = matched_scores(rows)["883-1"]
    assert case["correct"]["region_minus_outside"] == .5
    assert case["gt_margin"]["region_minus_3800"] == 3
    with pytest.raises(ValueError, match="Infeasible"):
        matched_replacements([0], [1, 2], [1], 2)
