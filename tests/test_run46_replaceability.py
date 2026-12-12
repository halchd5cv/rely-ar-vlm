import numpy as np
import pytest

from research.visual_memory.eval_run44 import ROOT
from research.visual_memory.replaceability import ARMS, effects, interventions


def test_known_neighbors():
    x = np.array([[1., 0], [3., 4], [-2., 0], [1., 1]])
    edits, audit = interventions(np.arange(4), x, 3)
    assert audit["donor"].tolist() == [1, 0, 1]
    assert edits["rare"][0].tolist() == [2]
    np.testing.assert_allclose(edits["rare"][1], [[1.2, 1.6]])
    np.testing.assert_allclose(edits["matched"][1], [[-1.2, 1.6]])
    with pytest.raises(ValueError, match="informative"):
        interventions(np.arange(4), np.ones_like(x), 4)


def test_e12_slots_with_synthetic_features():
    paths = sorted((ROOT / "cycle2_spatial_coverage_dev29_run45_e12").glob("video_*.npz"))
    assert len(paths) == 29
    rng = np.random.default_rng(13)
    total = 0
    for path in paths:
        with np.load(path) as z:
            kept = z["3800"]
            area = np.prod(z["grid"][0, 1:]) // 4
        x = rng.normal(size=(3800, 16)).astype(np.float32)
        edits, audit = interventions(kept, x, area)
        assert (audit["source"] != audit["donor"]).all()
        np.testing.assert_array_equal(audit["source"] // area, audit["donor"] // area)
        times = np.flatnonzero(np.bincount(kept // area) >= 3)
        total += len(times)
        relative = {}
        for arm, (slots, values) in edits.items():
            np.testing.assert_array_equal(slots // area, times)
            old = x[np.searchsorted(kept, slots)]
            norms = np.linalg.norm(old, axis=1)
            np.testing.assert_allclose(np.linalg.norm(values, axis=1), norms, rtol=1e-5)
            relative[arm] = np.linalg.norm(values-old, axis=1) / norms
        assert (relative["rare"] > relative["similar"]).all()
        np.testing.assert_allclose(relative["matched"], relative["similar"], atol=2e-6)
    assert total == 7422


def test_video_weight_and_damage_sign():
    rows = [dict(video_id=v, arm=a, correct=int(a != "rare" or v == "b"),
                 gt_margin=-int(a == "matched")) for v in ("a", "b", "b") for a in ARMS]
    result = effects(rows)
    assert result["correct"]["similar-rare"]["delta"] == .5
    assert result["gt_margin"]["similar-matched"]["delta"] == 1
