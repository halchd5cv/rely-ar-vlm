import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c11_local_merge as c


def test_original_archive():
    grid, idx = c.frozen_indices()
    assert grid.tolist() == [[256, 12, 20]]
    assert len({v.tobytes() for v in idx.values()}) == 7
    for k in c.REGIONS:
        assert not np.intersect1d(np.setdiff1d(idx[k], idx["base"]), idx["outside"]).size


@pytest.mark.parametrize("match", [True, False])
def test_cpu_replay(monkeypatch, tmp_path, match):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    grid = torch.tensor([[256, 12, 20]])
    feats = torch.randn(15360, 16, generator=torch.Generator().manual_seed(55)).bfloat16()
    items = [dict(question_id=f"883-{i}", question="why", answer=letter,
                  options=["A. a", "B. b", "C. c", "D. d"]) for i, letter in enumerate("ADB", 1)]
    monkeypatch.setattr(c, "encode_video", lambda *args: (feats, grid, None))
    monkeypatch.setattr(c.base, "_build_prompt_ids_from_video_meta",
                        lambda **kw: torch.tensor([[1]+[9]*len(feats)+[10, 11]]))
    monkeypatch.setattr(c.base, "_compute_video_rope_position_ids",
                        lambda *a, **kw: torch.arange(15363).repeat(3, 1, 1))
    _, idx = c.frozen_indices()
    seen = []
    arms = ["full", "base_merge"] * 8
    all_names = ["full"] + [k+"_"+s for k in idx for s in ("raw", "merge")]
    arms += [k for k in all_names if k not in arms] * 8 + all_names * 16

    def forward(input_ids, vis_embeds, position_ids, **kw):
        i = len(seen)
        arm = arms[i]
        seen.append(arm)
        if i < 16:
            shift, mode = divmod(i // 2, 2)
        elif i < 120:
            shift, mode = divmod((i-16) // 13, 2)
        else:
            shift, mode = divmod(((i-120) // 15) % 8, 2)
        assert position_ids[0, 0, -1] == 15362 + 33*mode
        assert len(vis_embeds) + 3 == input_ids.shape[1] == position_ids.shape[2]
        if arm != "full":
            slots = idx[arm.split("_")[0]]
            np.testing.assert_array_equal(position_ids[0, 0, 1:-2].numpy(), slots+1)
            if arm.endswith("raw"):
                assert torch.equal(vis_embeds, feats[slots])
        # Only one raw seed improves, so its leave-one-out minimum is zero.
        good = arm == "full" or not match or arm == "region0_raw" or (
            arm.startswith("region") and arm.endswith("merge"))
        logits = np.roll([float(good), float(not good), -1., -2.], shift)
        return dict(zip("ABCD", logits)), 0.

    monkeypatch.setattr(c.base, "_run_lm_prefill_with_vis_embeds", forward)
    result = c.evaluate(items, SimpleNamespace(config=SimpleNamespace(video_token_id=9)),
                        SimpleNamespace(tokenizer=None), {"get_rope_index": None}, {}, tmp_path)
    rows = [json.loads(x) for x in (tmp_path / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == len(seen) == (360 if match else 16)
    if not match:
        assert result["status"] == "anchor_mismatch"
        return
    assert result["region_gate"] == {"raw": False, "merge": True}
    assert len(result["held_comparisons"]) == 84
    assert all(r["pred"] == "A" for r in rows if r["arm"] == "full")
    assert all(r["correct"] == 0 for r in rows if r["question"] == "883-2")
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    for r in rows:
        if r["shift"] == 0:
            r["correct"] = 1-r["correct"]
            r["margin"] *= -1
    assert c.summarize(rows) == result
    with pytest.raises(ValueError, match="Duplicate"):
        c.summarize(rows + rows[:1])
