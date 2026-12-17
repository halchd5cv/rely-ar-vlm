from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c33_binding as c


@pytest.mark.parametrize("q", [c.DIVE, c.RUGBY])
def test_matched_factorial(q):
    size = c.HEIGHT[q] * 10
    idx = np.arange(3500) // 14 * size + np.arange(3500) % 14
    times, A, B = c.regions(q)
    a = {t * size + j for t in times for j in A}
    b = {t * size + j for t in times for j in B}
    for seed in c.SEEDS:
        arms = c.plan(q, idx, seed)
        for name, (pos, src) in arms.items():
            np.testing.assert_array_equal(pos // size, idx // size)
            np.testing.assert_array_equal(np.sort(src), pos)
            outside = ~np.isin(pos // size, times)
            np.testing.assert_array_equal(pos[outside], idx[outside])
            if name != "mismatch":
                np.testing.assert_array_equal(pos, src)
        p = {k: set(v[0]) for k, v in arms.items()}
        assert p["ab"] == p["mismatch"]
        assert p["a"] - p["none"] == p["ab"] - p["b"] == a
        assert p["b"] - p["none"] == p["ab"] - p["a"] == b
        assert not (p["sham"] | p["none"]) & (a | b)
        assert len(p["sham"] - p["none"]) == len(a | b)
        pos, src = arms["mismatch"]
        assert set(pos[pos != src]) == (a if q == c.DIVE else b)
        np.testing.assert_array_equal(pos % size, src % size)
        np.testing.assert_array_equal(c.plan(q, idx, seed)["ab"][0], arms["ab"][0])


@pytest.mark.parametrize("q", [c.DIVE, c.RUGBY])
def test_synthetic_replay(q):
    logits = np.eye(4).tolist()
    refs = [dict(position_hash="slot", logits=row, answer="A") for row in logits]
    ref = dict(anchors=dict(full=refs))
    scores = dict(full=dict(logits=logits, positions=["slot"] * 4))
    assert not any(c.replay(q, scores, "A", ref).values())
    assert c.metric(logits, "A") == dict(pred="AAAA", correct=4, gap=1.0, strict=4)
    scores["full"]["positions"][0] = "changed"
    with pytest.raises(ValueError):
        c.replay(q, scores, "A", ref)


def test_interaction_and_ties():
    scores = {k: {"gap": v} for k, v in dict(ab=5, a=3, b=2, none=1, sham=2, mismatch=4).items()}
    assert c.contrasts(scores) == dict(
        interaction=1, over_single=2, over_sham=3, over_mismatch=1, over_none=4
    )
    assert c.metric(np.zeros((4, 4)), "A")["strict"] == 0
    with pytest.raises(ValueError):
        c.metric(np.zeros((3, 4)), "A")


def test_cpu_scoring_path(monkeypatch):
    torch = pytest.importorskip("torch")
    tid = 42
    proc = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda *a, **kw: [1, 2, 3]),
        apply_chat_template=lambda *a, **kw: "prompt",
    )
    model = SimpleNamespace(config=SimpleNamespace(video_token_id=tid))
    monkeypatch.setattr(
        c.b.base, "_build_prompt_ids_from_video_meta", lambda **kw: torch.tensor([[1, 42, 42, 42, 2, 3]])
    )
    monkeypatch.setattr(
        c.b.base, "_compute_video_rope_position_ids", lambda *args, **kw: torch.arange(6).repeat(3, 1, 1)
    )

    def lm(**kw):
        assert kw["position_ids"].shape[-1] == kw["inputs_embeds"].shape[1]
        return SimpleNamespace(last_hidden_state=kw["inputs_embeds"])

    sub = dict(
        get_rope_index=None,
        embed_tokens=lambda ids: torch.zeros(1, ids.shape[1], 4),
        language_model=lm,
        lm_head=lambda x: x,
    )
    pos = np.array([0, 2])
    empty = np.array([], int)
    results = c.score(
        dict(options=list("abcd"), answer="B", question="Which?"),
        model,
        proc,
        sub,
        dict(zip("ABCD", range(4))),
        torch.zeros(3, 4),
        None,
        None,
        dict(text=(empty, empty), ab=(pos, pos), mismatch=(pos, pos[::-1].copy())),
    )
    assert results["ab"]["positions"] == results["mismatch"]["positions"]
    assert results["text"]["correct"] == 1
