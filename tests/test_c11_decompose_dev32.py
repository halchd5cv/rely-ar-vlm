import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c11_decompose_dev32 as d32


def _make_dev32_raw_pos(num_tgrids: int = 256, hw: int = 240):
    total_vis = num_tgrids * hw
    visual = np.zeros(total_vis + 3, dtype=bool)
    visual[1 : 1 + total_vis] = True
    pos = np.zeros((3, 1, total_vis + 3), dtype=np.int64)
    # 43 unique temporal coordinates (15..57) like Qwen2.5-VL dev32
    t_grid = 15 + (np.arange(num_tgrids) * 43) // num_tgrids
    pos[0, 0, 1 : 1 + total_vis] = np.repeat(t_grid, hw)
    pos[1, 0, 1 : 1 + total_vis] = np.tile(np.arange(hw) // 20, num_tgrids)
    pos[2, 0, 1 : 1 + total_vis] = np.tile(np.arange(hw) % 20, num_tgrids)
    pos[:, 0, 0] = 0
    pos[:, 0, -2:] = [25, 26]
    return pos, visual


@pytest.mark.parametrize("hw", [240, 200])
def test_position_variants_distinct_hashes(hw):
    raw_pos, visual = _make_dev32_raw_pos(256, hw)
    total_vis = 256 * hw
    kept = np.linspace(0, total_vis - 1, num=1900, dtype=np.int64)
    keep = ~visual
    keep[1 + kept] = True

    p_orig = d32.build_position_variant(raw_pos, visual, keep, "orig", "keep")
    p_t33 = d32.build_position_variant(raw_pos, visual, keep, "T33", "keep")
    p_tpack = d32.build_position_variant(raw_pos, visual, keep, "T33", "tpack")
    p_1d = d32.build_position_variant(raw_pos, visual, keep, "T33", "1d")

    hashes = {d32.sha256_bytes(x.tobytes()) for x in (p_orig, p_t33, p_tpack, p_1d)}
    assert len(hashes) == 4
    # tpack preserves spatial (H, W) and post-text T33 suffix
    np.testing.assert_array_equal(p_tpack[1:, :, :], p_t33[1:, :, :])
    np.testing.assert_array_equal(p_tpack[:, :, -2:], p_t33[:, :, -2:])
    # 1d collapses all 3 axes to contiguous sequence
    np.testing.assert_array_equal(p_1d[0, 0, 1:-2], p_1d[1, 0, 1:-2])
    np.testing.assert_array_equal(p_1d[0, 0, 1:-2], p_1d[2, 0, 1:-2])
    assert p_1d[0, 0, -2] == p_1d[0, 0, -3] + 1


def test_883_slot_swap_content_vs_coordinate():
    torch = pytest.importorskip("torch")
    feats = torch.arange(15360 * 4, dtype=torch.float32).reshape(15360, 4)
    idx_r0 = np.sort(np.concatenate([np.arange(0, 3799), [1113]]))
    # ensure 1113 is present and 1244 is absent
    idx_r0 = np.sort(np.setdiff1d(np.arange(3801), [1244]))[:3800]
    assert 1113 in idx_r0 and 1244 not in idx_r0
    specs = d32.build_883_slot_swap_specs(feats, idx_r0)
    idx_add, f_add = specs["slot_add1244_drop1113"]
    idx_f1244_p1113, f_f1244_p1113 = specs["slot_feat1244_pos1113"]
    idx_f1113_p1244, f_f1113_p1244 = specs["slot_feat1113_pos1244"]

    np.testing.assert_array_equal(idx_f1244_p1113, idx_r0)
    np.testing.assert_array_equal(idx_f1113_p1244, idx_add)
    assert torch.equal(f_f1244_p1113[np.flatnonzero(idx_r0 == 1113)[0]], feats[1244])
    assert torch.equal(f_f1113_p1244[np.flatnonzero(idx_add == 1244)[0]], feats[1113])
    assert not torch.equal(f_add, f_f1113_p1244)


def test_evaluate_video_and_checkpoint_resume(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    grid = torch.tensor([[256, 12, 20]])
    feats = torch.randn(15360, 8, generator=torch.Generator().manual_seed(7)).bfloat16()
    items = [
        {
            "video_id": "v1",
            "question_id": f"v1-{i}",
            "question": "q",
            "answer": "A",
            "options": ["A. a", "B. b", "C. c", "D. d"],
        }
        for i in range(1, 4)
    ]
    monkeypatch.setattr(d32, "encode_video", lambda *a, **kw: (feats, grid, None))
    monkeypatch.setattr(d32.base, "_build_timestamps_from_grid", lambda n, g: np.arange(n, dtype=float))
    monkeypatch.setattr(d32.base, "_infer_post_merge_hw", lambda n, g: (6, 10))
    monkeypatch.setattr(
        d32.base,
        "_run_candidate_selection_and_merge",
        lambda **kw: (np.linspace(0, 15359, kw["cap"], dtype=np.int64), feats),
    )
    # Encode the location of option "a" in the last mock text token.
    monkeypatch.setattr(d32.base, "build_mcqa_prompt", lambda q, opts: next(
        i for i, opt in enumerate(opts) if opt.endswith(". a")))
    monkeypatch.setattr(
        d32.base,
        "_build_prompt_ids_from_video_meta",
        lambda **kw: torch.tensor([[1] + [9] * 15360 + [10, kw["prompt_text"]]]),
    )
    raw_pos, _ = _make_dev32_raw_pos(256, 60)
    monkeypatch.setattr(
        d32.base,
        "_compute_video_rope_position_ids",
        lambda *a, **kw: torch.as_tensor(raw_pos),
    )

    calls = []

    def fake_prefill(input_ids, vis_embeds, position_ids, **kw):
        assert len(vis_embeds) == int((input_ids[0] == 9).sum())
        calls.append(len(vis_embeds))
        good = len(vis_embeds) == 15360
        logits = [float(good), float(not good), -1.0, -2.0]
        return dict(zip("ABCD", np.roll(logits, int(input_ids[0,-1])))), 1.0

    monkeypatch.setattr(d32.base, "_run_lm_prefill_with_vis_embeds", fake_prefill)
    sub = {"get_rope_index": None}
    model = SimpleNamespace(config=SimpleNamespace(video_token_id=9))
    proc = SimpleNamespace(tokenizer=None)
    rows = d32.evaluate_video(1, "v1", items, model, proc, sub, {}, [1900], tmp_path, run_883_swap=False)
    # 3 questions * 4 shifts * 2 modes * 5 arms (full, raw_1900, merge_1900, d_tpack_1900, d_1d_1900) = 120
    assert len(rows) == 120
    assert len(calls) == 120

    # Resume should skip GPU calls completely
    rows2 = d32.evaluate_video(1, "v1", items, model, proc, sub, {}, [1900], tmp_path, run_883_swap=False)
    assert len(rows2) == 120 and len(calls) == 120

    summary = d32.summarize(rows, [1900])
    assert summary["arms"]["full__orig"]["all4"]["acc_pct"] == 100.0
    assert summary["contrasts"]["del_1900_orig__all4"]["delta_pp"] == -100.0
