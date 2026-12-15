from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c9_common3300 as c


@pytest.mark.parametrize("paired,backend", [(True, "sdpa"), (False, "eager")])
def test_model_backend_matches_checkpoint(monkeypatch, tmp_path, paired, backend):
    import json
    import sys
    torch = pytest.importorskip("torch")
    manifest = tmp_path / "manifest"
    manifest.write_bytes(b"dev32")
    out = tmp_path / "out"
    monkeypatch.setattr(c.a1, "DEV32_MANIFEST_SHA256", c.hashlib.sha256(b"dev32").hexdigest())
    monkeypatch.setattr(c, "load_dev32", lambda _: {})
    monkeypatch.setattr(c.base, "_resolve_qwen_vl_submodules", lambda _: {})
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    loaded = []
    def load_model(name, **kwargs):
        loaded.append(kwargs["attn_implementation"])
        return SimpleNamespace(eval=lambda: None)
    processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *a, **kw: [1]))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        __version__="test", AutoModelForImageTextToText=SimpleNamespace(from_pretrained=load_model),
        AutoProcessor=SimpleNamespace(from_pretrained=lambda _: processor)))
    monkeypatch.setattr(sys, "argv", ["c9", "--manifest", str(manifest), "--model-name", "test",
                                      "--out-dir", str(out), "--teacher", "orig"] + (["--paired"] if paired else []))
    c.main()
    config = out / "run.json"
    meta = json.loads(config.read_text())
    assert loaded == [backend] and meta["attention"] == backend
    meta["attention"] = "eager" if paired else "sdpa"
    config.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Changed configuration"):
        c.main()


def test_winners_keep_ties_and_use_gold_margin():
    z = np.array([[4,3,1,0], [2,1,1,0], [8,9,0,0]])
    assert c.winners(z, "A").tolist() == [0, 1]
    assert c.winners(z, "B").tolist() == [2]


def test_paired_replay_and_corrupt_resume(monkeypatch):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    feats = torch.randn(15360, 16).bfloat16()
    grid = torch.tensor([[256,12,20]])
    items = [dict(video_id="v", question_id=str(i), question="why",
                  options=["A. a","B. b","C. c","D. d"], answer="A") for i in range(3)]
    model = SimpleNamespace(config=SimpleNamespace(video_token_id=9))
    monkeypatch.setattr(c, "encode_video", lambda *args: (feats, grid, None))
    monkeypatch.setattr(c.base, "_run_candidate_selection_and_merge",
                        lambda **kw: (c.a1.uniform_indices(len(feats), kw["cap"]), feats))
    monkeypatch.setattr(c.base, "_build_prompt_ids_from_video_meta",
                        lambda **kw: torch.tensor([[1]+[9]*len(feats)+[10,11]]))
    seen = []
    def forward(input_ids, vis_embeds, position_ids, **kw):
        n = len(vis_embeds)
        assert input_ids.shape[1] == position_ids.shape[-1] == n+3
        seen.append(n)
        return dict(A=1., B=0., C=0., D=0.), None
    monkeypatch.setattr(c.base, "_run_lm_prefill_with_vis_embeds", forward)
    z = c.evaluate_video(items, model, SimpleNamespace(tokenizer=None), {"get_rope_index":None}, {}, "orig", paired=True)
    c.validate_record(z, items, True)
    assert seen.count(3300) == seen.count(15360) == 12
    assert seen.count(3800) == 24 + 16*12
    assert not z["selected_credit"].any()
    with pytest.raises(ValueError):
        c.validate_record(z, items[::-1], True)
    z["common_3300"][0] += 1
    with pytest.raises(ValueError):
        c.validate_record(z, items, True)
    z["common_3300"][0] -= 1
    z["screen"][0,0,0] = np.nan
    with pytest.raises(ValueError):
        c.validate_record(z, items, True)
