import json

import numpy as np
from PIL import Image

from research.visual_memory import replay_title as rt
from research.visual_memory.eval_run44 import ROOT


def test_historical_gate(tmp_path):
    rows = []
    for folder, names in (
        ("cycle2_slot_interactions_646_3_run49_e16",
         {"3800": "3800", "rare_04": "full16", "matched_04": "equal16"}),
        ("cycle2_donor_controls_646_3_run50_e17",
         {"full_8808_8762": "full17", "equal_8808_8762": "equal17"}),
    ):
        for row in map(json.loads, (ROOT / folder / "video_01.jsonl").read_bytes().splitlines()):
            if row["arm"] in names:
                for suffix in ("", "_repeat"):
                    rows.append(dict(row, arm=names[row["arm"]]+suffix))
    assert len(rows) == 40
    path = tmp_path / "audit.npz"
    arrays = {a+"_"+step: np.array([int(a == "equal16")]) for a in rt.REF for step in ("before", "after")}
    np.savez(path, **arrays)
    assert rt.analyze(rows, "e17r", path)["ready"]
    arrays["equal16_after"] = arrays["equal17_after"]
    np.savez(path, **arrays)
    assert not rt.analyze(rows, "e17r", path)["ready"]
    rows[-1]["index_sha256"] = "different"
    assert not rt.analyze(rows, "e17r", path)["stable"]["equal17"]


def test_replay_vectors():
    x = np.eye(15, 16, dtype=np.float32)
    x[:, -1] = 2
    i = rt.dc.SLOTS.index(8808)
    x[i, -1], x[i, 0] = .2, .3
    values, audit = rt.vectors(np.array(rt.dc.SLOTS), x)
    assert set(values) == set(rt.REF)
    np.testing.assert_array_equal(values["3800"], x[i])
    np.testing.assert_allclose(values["full16"], values["full17"])
    np.testing.assert_allclose(values["equal16"], values["equal17"], atol=1e-6)
    assert audit["grid_features"].shape == (15, 16)


def test_title_shift_alignment():
    path = ROOT / "cycle2_slot_interactions_646_3_run49_e16/video_01.jsonl"
    source = list(map(json.loads, path.read_bytes().splitlines()))
    rows = [dict(r, arm=a) for a in rt.STAGES["e18"] for r in source
            if r["arm"] == ("rare_04" if a == "title" else "3800")]
    result = rt.analyze(rows, "e18", None)
    assert result["baseline_exact"] and result["sham_exact"]
    assert result["cells"]["title"]["mean_loss"] == 3.125
    assert result["cells"]["title"]["predictions"] == "DCCC"
    assert np.mean(result["cells"]["title"]["cd"], axis=0).tolist() == [25.5625, 24.65625]


def test_e15_pixels_and_controls(tmp_path):
    sheet = ROOT / "cycle2_fine_localization_646_3_run48_e15/frames_288_295.png"
    paths = [None]*512
    with Image.open(sheet) as im:
        for i, y in ((292, 750), (293, 932)):
            paths[i] = tmp_path / f"{i}.png"
            im.crop((0, y, 280, y+158)).save(paths[i])
    rt.make_masks(paths, tmp_path)
    with Image.open(tmp_path / "sham.png") as sham, Image.open(paths[292]) as original:
        np.testing.assert_array_equal(sham, original)
    for name, (frame, (x0, y0, x1, y1)) in rt.BOXES.items():
        with Image.open(paths[frame]) as im:
            expected = np.array(im)
        assert (x1-x0)*(y1-y0) == (28 if name.startswith("ending") else 226)*19
        expected[y0:y1, x0:x1] = 0
        with Image.open(tmp_path / (name+".png")) as im:
            np.testing.assert_array_equal(im, expected)
    with Image.open(tmp_path / "title.png") as im:
        assert np.array(im)[124:137].max() < 100
