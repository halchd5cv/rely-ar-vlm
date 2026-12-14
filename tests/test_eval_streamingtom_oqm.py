import json

import numpy as np
import pytest

from research.visual_memory import eval_streamingtom_oqm as oqm


def test_quantize_dequantize_4bit_roundtrip_and_compression():
    rng = np.random.default_rng(42)
    x = rng.normal(loc=0.0, scale=1.0, size=(1, 4, 64, 128)).astype(np.float32)
    packed, scales, mins, seq_len = oqm.quantize_group_4bit_np(x, group_size=16, bits=4)
    assert seq_len == 64
    assert packed.dtype == np.uint8 and packed.shape == (1, 4, 32, 128)

    # Check exact group_size=16 4-bit + bf16 scale/min ratio: (0.5 + 2*2/16) / 2 = 3/8 = 0.375
    raw_bf16_bytes = x.size * 2
    packed_bytes = packed.nbytes + (scales.size + mins.size) * 2
    assert packed_bytes == raw_bf16_bytes * 3 // 8

    recon = oqm.dequantize_group_4bit_np(packed, scales, mins, seq_len, group_size=16, bits=4)
    assert recon.shape == x.shape
    max_err = float(np.max(np.abs(recon - x)))
    assert max_err < 0.35
    cos = float(np.sum(recon * x) / (np.linalg.norm(recon) * np.linalg.norm(x)))
    assert cos > 0.995


def test_score_groups_gqa_and_chronological_topk():
    # 28 query heads, 4 kv heads (GQA=7), L_q=3, D=8, G=10
    rng = np.random.default_rng(7)
    gk = rng.normal(size=(10, 4, 8)).astype(np.float32)
    # Construct q aligned strongly with group 7 across all heads
    q = np.zeros((1, 28, 3, 8), dtype=np.float32)
    for kv_h in range(4):
        q[0, kv_h * 7 : (kv_h + 1) * 7, :, :] = gk[7, kv_h]
    scores = oqm.score_groups_gqa_np(q, gk)
    assert scores.shape == (10,)
    assert int(np.argmax(scores)) == 7

    top3 = oqm.select_topk_groups_np(scores, 3)
    assert len(top3) == 3 and 7 in top3
    assert np.all(np.diff(top3) > 0)


def test_summarize_oqm_contrasts_and_overhead():
    budgets = (1900,)
    arms = oqm.build_oqm_arms(budgets, include_bf16=True)
    keys = [("v1", "q1"), ("v2", "q1")]
    rows = []
    for vid, qid in keys:
        for arm in arms:
            corr = 1 if "causal" in arm else 0
            kv_b = 10_000_000 if "4bit" in arm else 32_000_000
            for s in range(4):
                rows.append(
                    {
                        "video_id": vid,
                        "question_id": qid,
                        "arm": arm,
                        "shift": s,
                        "correct": corr,
                        "original_pred": "A" if corr else "B",
                        "kept_vis": 1888,
                        "write_ms": 1500.0,
                        "neutral_ms": 0.0,
                        "read_ms": 95.0,
                        "kv_bytes": kv_b,
                        "group_key_bytes": 2_000_000,
                    }
                )
    report = oqm.summarize_oqm(rows, keys, budgets=budgets, include_bf16=True, seed=55, n_boot=200)
    json.dumps(report)
    c1900 = report["oqm_contrasts"]["1900"]
    assert c1900["oqm_4bit_causal_1900_minus_raw_1900"]["delta"] == pytest.approx(1.0)
    assert c1900["oqm_4bit_raw_1900_minus_bf16_1900"]["delta"] == pytest.approx(0.0)
    assert report["overhead"]["oqm_4bit_raw_1900"]["kept_vis"] == 1888


def test_bf16_stream_never_reads_quantized_history(monkeypatch):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")

    class Cache:
        def update(self, k, v, layer_idx):
            self.k = k

    def forward(layer, h, past_key_values, **kwargs):
        past_key_values.k = h.unsqueeze(1)
        return h

    original = oqm.TorchQuantizedKVBank.get_windowed_kv
    windows = []

    def window(bank, layer):
        windows.append(bank.enable_quantization)
        return original(bank, layer)

    monkeypatch.setattr(oqm.TorchQuantizedKVBank, "get_windowed_kv", window)
    monkeypatch.setattr(oqm.vmc, "_cache_create", lambda cfg: Cache())
    monkeypatch.setattr(oqm.vmc, "_cache_get_layer_kv", lambda c, l: (c.k, c.k))
    monkeypatch.setattr(oqm.vmc, "_cache_get_seq_len", lambda c, l: c.k.shape[2])
    monkeypatch.setattr(oqm.vmc.VideoMemCompEngine, "_call_decoder_layer", staticmethod(forward))
    monkeypatch.setattr(oqm.base, "_build_prompt_ids_from_video_meta",
                        lambda **kw: torch.tensor([[1] + [9] * 32 + [2, 3]]))
    monkeypatch.setattr(oqm.base, "_compute_video_rope_position_ids",
                        lambda *a, **kw: torch.arange(35).expand(3, 1, -1))
    lm = SimpleNamespace(layers=[None], config=None, rotary_emb=lambda h, p: None)
    sub = dict(language_model=lm, get_rope_index=None,
               embed_tokens=lambda ids: torch.zeros((1, 35, 16), dtype=torch.bfloat16))
    x = torch.randn(32, 16).bfloat16()
    for quantized in (True, False):
        bank, _, _ = oqm.stream_write_video_kv(
            sub=sub, processor=SimpleNamespace(tokenizer=None), feats=x,
            grid=torch.tensor([[8, 4, 4]]), seconds=None, tid=9,
            chunk_tgrids=4, sliding_window_size=16, quantized=quantized)
        if not quantized:
            assert torch.equal(bank.chunks_fp[0][1][0][0, 0], x[16:])
    assert windows == [True, True, False, False]
