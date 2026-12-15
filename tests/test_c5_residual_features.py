from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c5_residual_features as gpu

torch = pytest.importorskip("torch")


def test_reconstruction_uses_cosine_not_feature_scale():
    x = torch.tensor([[1., 0.], [0., 1.]])
    memory = torch.tensor([[7., 7.], [0., 2.], [2., 0.]])
    estimate, gap = gpu.reconstruct(x, memory)
    assert torch.equal(estimate, 2*x)
    assert gap == 0


def test_teacher_forcing_starts_at_vision_end_and_preserves_positions():
    prefix = torch.zeros(1, 4)
    suffix = torch.eye(4)[:3]
    pos = torch.arange(9).expand(3, 1, 9)
    target = torch.tensor([1, 2])

    def lm(inputs_embeds, position_ids, **kwargs):
        assert position_ids.shape == (3, 2, 6)
        assert position_ids[0, 0].tolist() == [0, 2, 4, 6, 7, 8]
        assert torch.equal(inputs_embeds[0, -3:], suffix)
        return SimpleNamespace(last_hidden_state=inputs_embeds)

    sub = dict(language_model=lm, lm_head=lambda h: h.roll(1, dims=2)*10)
    _, ll = gpu.score(sub, (prefix, suffix, pos, target), np.array([1, 3]), torch.zeros(2, 2, 4))
    assert (ll > -0.001).all()


def test_extract_and_validate_without_choices_or_labels(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    grid = torch.tensor([[256, 12, 20]])
    feats = torch.randn(15360, 16).bfloat16()
    model = SimpleNamespace(config=SimpleNamespace(video_token_id=9))
    processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda s, **kw: [2, int(s)+3]))
    monkeypatch.setattr(gpu, "encode_video", lambda *args, **kw: (feats, grid, None))
    monkeypatch.setattr(gpu.base, "_run_candidate_selection_and_merge",
                        lambda **kw: (gpu.c3.a1.uniform_indices(len(feats), 1900), feats))
    monkeypatch.setattr(gpu.base, "_build_prompt_ids_from_video_meta",
                        lambda **kw: torch.tensor([[1] + [9]*len(feats) + [10, 11, 12]]))
    def lm(inputs_embeds, **kwargs):
        assert inputs_embeds.shape[1] == 504
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))
    sub = dict(embed_tokens=torch.nn.Embedding(16, 16).bfloat16(), language_model=lm,
               get_rope_index=None, lm_head=lambda h: h)
    rows = [dict(video_id=str(i//3), question_id=str(i), question=str(i)) for i in range(6)]
    with torch.inference_mode():
        rec = gpu.extract(rows[:3], rows[3:], model, processor, sub)
    path = tmp_path / "test.npz"
    np.savez_compressed(path, **rec)
    with np.load(path) as z:
        gpu.validate(z, rows[:3], rows[3:])
        assert not {"answers", "logits", "options"}.intersection(z.files)
    with pytest.raises(ValueError):
        gpu.validate(rec, rows[:3][::-1], rows[3:])
    rec["focal"][0, 0] += 1
    with pytest.raises(ValueError):
        gpu.validate(rec, rows[:3], rows[3:])
    rec["focal"][0, 0] -= 1
    rec["scores"][1, 0, 4] = np.nan
    with pytest.raises(ValueError):
        gpu.validate(rec, rows[:3], rows[3:])
