import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from research.visual_memory import run54 as r, eval_native_videos as native
from research.visual_memory.eval_position_controls import ROOT, summarize


HISTORY = ROOT / "cycle2_title_score_run53"


def test_title_pairs():
    class Slots(np.ndarray):
        def clone(self):
            return self.copy()

    ids = np.load(HISTORY / "e20/video_01.npz")["3800"]
    banks = {k: (ids, np.full(15360, i).view(Slots)) for i, k in enumerate(r.prev.TITLE)}
    arms = dict(r.title_variants(banks))
    assert list(arms) == r.ARMS["e22"] and len(arms) == 68
    for name, (edit, op, slot) in r.PAIRS.items():
        start, donor = banks["3800"][1], banks[edit][1]
        if op == "restore":
            start, donor = donor, start
        x = arms[name][1]
        assert set(np.flatnonzero(x != start)) == {slot, 8808}
        assert x[slot] == donor[slot] and x[8808] == donor[8808]


@pytest.mark.parametrize("stage,prior", [("e22", "e20"), ("e23", "e21")])
def test_reference_and_contrasts(stage, prior):
    history = list(map(json.loads, (HISTORY / prior / "video_01.jsonl").read_text().splitlines()))
    rows = []
    for arm in r.ARMS[stage]:
        source = arm
        if arm not in r.REFS[stage]:
            source = arm.split("_")[0] + "_base" if stage == "e23" else (
                "3800" if "_restore_" in arm else arm.split("_")[0])
        rows.extend(dict(x, arm=arm) for x in history if x["arm"] == source)
    summarize(rows, [r.CASES[stage]], arms=r.ARMS[stage], comparisons=[])
    report = r.analyze(rows, stage)
    assert report["exact"]["run53"]
    json.dumps(report)
    if stage == "e22":
        pair = report["contrasts"]["mirror_only_pair_8801"]
        assert np.mean(pair["gain"]) == 2.15625
        assert np.mean(pair["interaction"]) == 2.03125
        assert pair["residual"] == [0]*4
    else:
        assert len(rows) == 100
        assert np.mean(report["contrasts"]["1900"]["reroute"]) == 0.40625
    rows[0]["option_logits"] = {}
    assert not r.analyze(rows, stage)["exact"]["run53"]
    rows[-1]["position_sha256"] = "wrong"
    with pytest.raises(ValueError, match="drift"):
        r.analyze(rows, stage)


def test_score_routing(tmp_path):
    torch = pytest.importorskip("torch")
    prior = np.load(HISTORY / "e21/video_01.npz")
    clean = torch.zeros(12800, 2)
    clean[:, 0] = 1
    early = clean.clone()
    early[r.DIGITS.tolist()] = torch.tensor([0., 1.])
    grid = torch.tensor([[256, 10, 20]])
    frame = tmp_path / "src.png"
    Image.new("RGB", (280, 149), "white").save(frame)
    items = [dict(frame_paths=[str(frame)]*512)]

    def encode(batch, *_):
        with Image.open(batch[0]["frame_paths"][206]) as im:
            return (early if im.getpixel((44, 10)) == (0, 0, 0) else clean), grid, None

    base = SimpleNamespace(
        _build_timestamps_from_grid=native._build_timestamps_from_grid,
        _run_candidate_selection_and_merge=lambda **kw: (prior["1900_base"], clean),
        merge_dropped_into_kept_intra_tgrid_torch=native.merge_dropped_into_kept_intra_tgrid_torch)
    banks = {"full": (np.arange(12800), clean), "3800": (prior["3800_base"], clean)}
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        out, audit = r.score_banks(items, None, None, None, banks, grid, encode, base, tmp_path)
    finally:
        torch.set_num_threads(old)
    assert set(out) == set(r.ARMS["e23"])
    assert (audit["1900_base_route"][r.DIGITS] >= 0).all()
    assert (audit["1900_early_route"][r.DIGITS] == -1).all()
    assert not torch.equal(out["1900_fixed"][1], clean)
    for arm in ("digit", "dropped"):
        assert torch.equal(out["1900_"+arm][1], out["1900_fixed"][1])
    for arm in ("context", "kept", "early"):
        assert torch.equal(out["1900_"+arm][1], clean)
