import json

import numpy as np
from PIL import Image

from research.visual_memory import replay_title as rt, title_controls as tc
from research.visual_memory.eval_run44 import ROOT


E18 = ROOT / "cycle2_replay_title_646_3_run51/e18"


def test_controls_preserve_pixels(tmp_path):
    tc.make_controls(E18 / "sham.png", tmp_path, rt.FRAME_HASH[292])
    with Image.open(E18 / "sham.png") as im:
        original = np.array(im)
    seen = set()
    for name in tc.IMAGES:
        with Image.open(tmp_path / (name + ".png")) as im:
            frame = np.array(im)
        seen.add(frame.tobytes())
        patch = np.s_[121:140, 27:253]
        if name != "title":
            assert sorted(map(bytes, frame[patch].reshape(-1, 3))) == sorted(
                map(bytes, original[patch].reshape(-1, 3)))
        if name in ("title", "sham"):
            with Image.open(E18 / (name+".png")) as ref:
                np.testing.assert_array_equal(frame, ref)
        frame[patch] = original[patch]
        np.testing.assert_array_equal(frame, original)
    assert len(seen) == 11
    assert " ".join(w[::-1] for w in tc.TITLES["redraw"].split()) == tc.TITLES["reversed"]


def test_e18_references_and_rescue_isolation():
    class Slots(np.ndarray):
        def clone(self):
            return self.copy()

    with np.load(E18 / "video_01.npz") as z:
        kept = z["3800"]
        original = np.zeros(15360).view(Slots)
        title = original.clone()
        title[z["relative_slots"]] = z["title_relative"]
    banks = {a: (kept, title if a == "title" else original) for a in ["3800", *tc.IMAGES]}
    outputs = dict(tc.variants(banks))
    assert list(outputs) == tc.ARMS and len(outputs) == 27
    for slot in tc.SLOTS:
        changed = outputs[f"restore_{slot}"][1]
        assert np.flatnonzero(changed != title).tolist() == [slot]
        assert changed[slot] == 0
    reference = list(map(json.loads, (E18 / "video_01.jsonl").read_bytes().splitlines()))
    names = {"title": "title", "sham": "sham", "restore_8808": "title_restore8808"}
    rows = [dict(r, arm=a) for a in tc.ARMS for r in reference if r["arm"] == names.get(a, "3800")]
    report = rt.analyze(rows, "e19", None)
    assert all(report[k+"_exact"] for k in ("baseline", "sham", "title", "restore"))
    assert report["mean_rescue"][8808] == 2.65625
    json.dumps(report, allow_nan=False)


def test_ocr_inventory_no_labels(tmp_path):
    groups = {}
    for path in ROOT.glob("cycle2_position_scan_dev32_run43/video_*.jsonl"):
        for r in map(json.loads, path.read_bytes().splitlines()):
            if r["task_type"] == "OCR Problems":
                groups.setdefault(r["video_id"], {})[r["question_id"]] = r
    image = tmp_path / "sample.png"
    Image.new("RGB", (32, 16)).save(image)
    cases = {v: [dict(r, question="question", options=["option"], frame_paths=[image]*512)
                 for r in items.values()] for v, items in groups.items()}
    tc.preview_ocr(cases, tmp_path)
    prompts = json.loads((tmp_path / "prompts.json").read_text())
    assert len(prompts) == 2 and sum(map(len, prompts.values())) == 3
    assert all(set(x) == {"question_id", "question", "options"} for p in prompts.values() for x in p)
    assert len(list(tmp_path.glob("*.jpg"))) == 32
