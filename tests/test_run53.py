import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from research.visual_memory import run53 as r
from research.visual_memory.eval_run44 import ROOT
from research.visual_memory.eval_native_videos import _build_timestamps_from_grid


TITLE = ROOT / "cycle2_title_controls_run52/e19"
SCORE = ROOT / "cycle2_position_scan_dev32_run43"


class Slots(np.ndarray):
    device = "cpu"

    def clone(self):
        return self.copy()

    def to(self, dtype):
        return self.astype(dtype)


def test_title_exchange_and_reference():
    kept = np.load(TITLE / "video_01.npz")["3800"]
    banks = {a: (kept, np.full(15360, i).view(Slots)) for i, a in enumerate(r.TITLE)}
    inputs = dict(r.title_variants(banks))
    assert list(inputs) == r.ARMS["e20"] and len(inputs) == 64
    for a in ("redraw", "mirror"):
        for slot in r.dc.SLOTS:
            only = inputs[f"{a}_only_{slot}"][1]
            restore = inputs[f"{a}_restore_{slot}"][1]
            assert np.flatnonzero(only).tolist() == [slot]
            np.testing.assert_array_equal(only + restore, banks[a][1])
    history = list(map(json.loads, (TITLE / "video_01.jsonl").read_text().splitlines()))
    rows = [dict(x, arm=a) for a in inputs for x in history
            if x["arm"] == (a if a in banks else "3800")]
    report = r.analyze(rows, "e20")
    assert len(rows) == 256 and all(report["exact"].values())
    assert np.mean(report["contrasts"]["redraw"][8808]["rescue"]) == 3.28125
    json.dumps(report)


def test_score_reference_and_position_guard():
    history = list(map(json.loads, (SCORE / "video_31.jsonl").read_text().splitlines()))
    refs = {"full": "A1", "1900": "B1", "3800": "C1"}
    rows = [dict(x, arm=a) for a in r.ARMS["e21"] for x in history
            if x["question_id"] == "776-3" and x["arm"] == refs[a.split("_")[0]]]
    for row in rows:
        if row["arm"] == "full_all":
            row["gt_margin"] -= 2
    report = r.analyze(rows, "e21")
    assert len(rows) == 132 and all(report["exact"].values())
    assert report["contrasts"]["full"]["all_rescue"] == [2]*4
    assert report["contrasts"]["full"]["interaction"] == [2]*4
    rows[-1]["position_sha256"] = "different"
    with pytest.raises(ValueError, match="positions"):
        r.analyze(rows, "e21")


def test_score_masks_and_fixed_selection(tmp_path, monkeypatch):
    paths = [None]*512
    for i in r.MASKS["all"]:
        paths[i] = tmp_path / f"src{i}.png"
        with Image.open(TITLE.parent / "ocr_preview" / f"7tLtu3QT2OI_{i//32*32:03}.jpg") as im:
            x, y = i%4*280, i%32//4*167+18
            im.crop((x, y, x+280, y+149)).save(paths[i])
    z = np.load(SCORE / "video_31.npz")
    feats = np.zeros(12800).view(Slots)
    banks = {"full": (np.arange(12800), feats), "3800": (z["C"], feats)}
    names = iter(r.MASKS)

    def encode(items, *_):
        name = next(names)
        for i in r.MASKS["all"]:
            with Image.open(paths[i]) as src, Image.open(items[0]["frame_paths"][i]) as actual:
                if i in r.MASKS[name] and name != "sham":
                    src.paste((0, 0, 0), r.score_box(i, name == "other_team"))
                assert src.tobytes() == actual.tobytes()
        return feats + int(name != "sham"), z["grid"], None

    def select(**kwargs):
        np.testing.assert_array_equal(kwargs["timestamps"], np.repeat(np.arange(256), 50))
        return z["kept_indices"], feats

    base = SimpleNamespace(_build_timestamps_from_grid=_build_timestamps_from_grid,
                           _run_candidate_selection_and_merge=select,
                           merge_dropped_into_kept_intra_tgrid_torch=lambda f, ids, *a, **kw: (f[ids], None, None))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(as_tensor=lambda ids, **kw: ids, long=int))
    result, audit = r.score_banks([dict(frame_paths=paths)], None, None, None, banks,
                                  z["grid"], encode, base, tmp_path)
    assert set(result) == set(r.ARMS["e21"])
    assert len(set(audit["all_frames"])) == 71 and min(audit["all_changed_pixels"]) > 0
    for b in r.SCORE:
        assert np.flatnonzero(result[b+"_half_only"][1]).tolist() == [6043]
        assert result[b+"_all_restore"][1][6043] == 0
