import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import eval_run44 as ev, run55 as r


SCAN = ev.ROOT / "cycle2_position_scan_dev32_run43"


def test_archived_selection_and_references():
    groups = {}
    for path in SCAN.glob("video_*.jsonl"):
        records = [x for x in map(json.loads, path.read_text().splitlines()) if x["arm"] == "C1"]
        vid = records[0]["video_id"]
        groups[vid] = [x for x in records if x["shift"] == 0]
        if vid in r.EXCLUDED:
            continue
        with np.load(path.with_suffix(".npz")) as z:
            kept = z["C"]
            hw = z["grid"][0, 1:]//2
        features = np.random.default_rng(5).normal(size=(3800, 8))
        result = r.choose(kept, features, hw, vid)
        a, b, near, random = result["selected"]
        assert a//hw[1] == b//hw[1] and (a+b)%hw[1] == hw[1]-1
        assert len({a, b, near, random}) == 4
        assert len(set(result["selected"]//np.prod(hw))) == 1
        assert np.array_equal(result["selected"], r.choose(kept, features, hw, vid)["selected"])
        candidates = dict(zip(result["local_slots"], result["cosine"]))
        assert candidates[near] == max(v for k, v in candidates.items() if k not in (a, b))
    for stage, count in (("e24", 120), ("e25", 2880)):
        subset = r.select(groups, stage)
        keys = [(v, x["question_id"]) for v, items in subset.items() for x in items]
        batch = []
        for path in SCAN.glob("video_*.jsonl"):
            for x in map(json.loads, path.read_text().splitlines()):
                if x["arm"] == "C1" and (x["video_id"], x["question_id"]) in keys:
                    batch.extend(dict(x, arm=a) for a in r.ARMS[stage])
        assert len(batch) == count
        ev.summarize(batch, keys, arms=r.ARMS[stage], comparisons=[])
        report = r.analyze(batch, stage)
        assert report["exact"]["run43"]
        json.dumps(report)
        if stage == "e25":
            assert report["effects"]["mirror_minus_random"]["ci95"] == [0, 0]
        batch[0]["option_logits"] = {}
        assert not r.analyze(batch, stage)["exact"]["run43"]


def test_excess_sign_and_zero_margin():
    rows = [dict(video_id=r.TITLE[0], question_id=r.TITLE[1], arm=a, shift=i,
                 index_sha256="", position_sha256="", option_logits={},
                 gt_margin=(-1 if a == "pair_8801" else 0 if a == "anchor" and i == 3 else 1))
            for a in r.ARMS["e24"] for i in range(4)]
    pair = r.analyze(rows, "e24")["cases"]["646-3"]["pairs"]["8801"]
    assert pair["excess"] == [2, 2, 2, 1] and pair["strict_flips"] == 3


@pytest.mark.parametrize("stage", ["e24", "e25"])
def test_prefill_masks_and_audit(stage, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    with np.load(ev.ROOT / "cycle2_pair_routing_run54/e22/video_01.npz") as z:
        kept = z["3800"]
    feats = torch.ones(15360, 3)
    grid = torch.tensor([[256, 12, 20]])
    monkeypatch.setattr(ev, "encode_video", lambda *args: (feats, grid, None))
    monkeypatch.setattr(ev.base, "_run_candidate_selection_and_merge", lambda **kw: (kept, feats))
    monkeypatch.setattr(ev.base, "_build_prompt_ids_from_video_meta", lambda **kw:
                        torch.tensor([[1]+[2]*15360+[3]+[4]*len(kw["prompt_text"])]))
    monkeypatch.setattr(ev.base, "_compute_video_rope_position_ids", lambda *args, **kw:
                        torch.arange(kw["input_ids"].shape[1]).reshape(1, 1, -1).repeat(3, 1, 1))
    seen = []

    def prefill(**kw):
        assert kw["vis_embeds"] is feats and not kw["compact_pos"]
        mask = kw["keep_mask"].numpy()
        seen.append(np.flatnonzero(mask[1:15361]))
        return dict(A=1., B=2., C=3., D=4.), 0.

    monkeypatch.setattr(ev.base, "_run_lm_prefill_with_vis_embeds", prefill)
    model = SimpleNamespace(device="cpu", config=SimpleNamespace(video_token_id=2))
    proc = SimpleNamespace(tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _: 3))
    items = [dict(video_id=r.TITLE[0], question_id=f"646-{i}", question="test"*i,
                  options=["A. a", "B. b", "C. c", "D. d"], answer="D", task_type="test")
             for i in ([3] if stage == "e24" else [1, 2, 3])]
    path = tmp_path / "audit.npz"
    batch = list(ev.evaluate(items, model, proc, {"get_rope_index": None}, stage, {}, {}, path))
    r.verify(batch, stage, path)
    assert len(batch) == len(items)*4*len(r.ARMS[stage])
    with np.load(path) as z:
        for row, ids in zip(batch, seen):
            assert np.array_equal(ids, z[row["arm"]])
            assert len(ids) == 3800 - (0 if row["arm"] == "3800" else 2 if row["arm"].startswith("pair_") else 1)
        if stage == "e24":
            assert np.setdiff1d(kept, z["pair_8801"]).tolist() == [8801, 8808]
    batch[-1]["position_sha256"] = "bad"
    with pytest.raises(ValueError, match="positions"):
        r.verify(batch, stage, path)
