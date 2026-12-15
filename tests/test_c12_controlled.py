from types import SimpleNamespace as NS

import numpy as np
import pytest

from research.visual_memory import c12_paired_dev32 as run
from research.visual_memory.c12_statistics import holm, analyze


def test_holm():
    np.testing.assert_allclose(holm([.03, .001, .02]), [.04, .003, .04])


def test_final_budget():
    engine = NS(_cache_get_seq_len=lambda cache, i: cache[i])
    vmc = NS(kv_budget_per_layer=2, _compress_kv_cache=lambda **kw: (
        [1, 3], [NS(numel=lambda: 1), NS(numel=lambda: 3)], None))
    args = (vmc, dict(language_model=None, embed_tokens=None), [4, 5], [None]*2, 9, None, engine)
    assert run.finish_cache(*args)[2] == [1, 3]
    vmc.kv_budget_per_layer = 1
    with pytest.raises(ValueError, match="budget"):
        run.finish_cache(*args)


def test_paired_cpu(monkeypatch, tmp_path):
    t = pytest.importorskip("torch")
    from research.visual_memory import eval_fluxmem, eval_stc
    monkeypatch.setattr(t.cuda, "synchronize", lambda: None)
    n = 4000
    cfg = NS(video_token_id=9, vision_start_token_id=2, vision_end_token_id=10)
    ids = t.tensor([[1, 2]+[9]*n+[10, 11, 12]])
    pos = np.tile(np.arange(n+5), (3,1,1))
    pos[1:,0,2:-3] %= 8
    mask = ids[0].numpy() == 9
    for mode in run.MODES:
        base = run.apply_teacher_positions(pos, mask, mode)
        for kind in ("visual_1d", "no_hw"):
            a = run.build_position_variant(pos, mask, np.ones_like(mask), mode, kind)
            np.testing.assert_array_equal(a[:,:,~mask], base[:,:,~mask])
            if kind == "no_hw":
                np.testing.assert_array_equal(a[0], base[0])
                assert not a[1:,:,mask].any()
            else:
                np.testing.assert_array_equal(a[1,:,mask], a[0,:,mask])
    specs = [(str(q), s, ids, pos, "A") for q in range(3) for s in range(4)]
    feats = t.arange(n).reshape(n,1)
    vis, coords = run.capped_flux(feats[None], feats.T[None])
    assert vis.shape[1] == 1900 and t.equal(vis[0,:,0], coords[0,0])
    assert run.capped_flux(vis[:,:8], coords[:,:,:8])[0].shape[1] == 8
    model = NS(config=cfg, device="cpu", get_video_features=lambda *args: feats)
    sub = dict(embed_tokens=lambda x: x.unsqueeze(-1).bfloat16())
    monkeypatch.setattr(run.base, "_run_candidate_selection_and_merge",
                        lambda **kw: (np.arange(kw["cap"]), kw["vis_feats"]))
    monkeypatch.setattr(run, "_prefill_from_embeds", lambda *a: (dict(zip("ABCD",range(4))),0))
    monkeypatch.setattr(eval_stc, "STCEngine", lambda **kw: NS(
        encode_video_with_cacher=lambda **kw: (feats, None),
        prune_visual_tokens_torch=lambda *a, **kw: t.arange(1900)))

    flux = NS(_otsu_threshold=lambda x: x.sum())
    def stream(**kw):
        assert flux._otsu_threshold(t.tensor([1., 2.])).item() == 3.
        assert kw["input_ids"][0,-1] == 10
        return kw["hidden_states"], None, kw["position_ids"], None, None

    flux.process_memory_streaming = stream
    monkeypatch.setattr(eval_fluxmem, "_load_fluxmem_class",
                        lambda path: lambda **kw: flux)

    def stub(vmc, sub, prefix, emb, p, config, start, end, prompts, *rest):
        assert prefix.shape[1] == end+1 and prefix[0,-1] == 10
        return [run._record_row("v", q, m, s, "videomemcomp", ans, dict(zip("ABCD", range(4))),
                                1, n, raw) for q,s,_,raw,ans in prompts for m in run.MODES], dict(
                                    video_id="v", arm="videomemcomp", write_ms=1, resident_bytes=1)

    monkeypatch.setattr(run, "_run_videomemcomp_video", stub)
    rows, stats = [], []
    for method in run.DEFAULT_METHODS:
        records, stat = run.run_method(method, model, sub, None, t.tensor([[10,40,40]]),
                                       None, specs, None, "v", None)
        rows.extend(records)
        stats.append(dict(stat, peak_allocated_bytes=1, peak_increment_bytes=1))
    assert len(rows) == 264
    assert run.summarize(rows, stats, run.DEFAULT_METHODS)["videos"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        run.summarize(rows[:-1]+rows[:1], stats, run.DEFAULT_METHODS)
    analyze([dict(row, video_id=str(i)) for i in range(32) for row in rows], tmp_path)
    assert len((tmp_path/"adjusted.csv").read_text().splitlines()) == 129
