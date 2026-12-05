"""Unit and end-to-end dry-run tests for Direction 3 visual memory compression."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import numpy as np

from research.visual_memory import (
    AttentionTopKPruner,
    DeconfoundedMemoryCompressor,
    FullMemoryBaseline,
    MemoryTokenBatch,
    SimilarityMergePruner,
    UniformTemporalPruner,
    compute_auabc,
    compute_pareto_summary,
    estimate_prefill_flops_reduction,
    exact_mcnemar_pvalue,
    grouped_paired_bootstrap,
)
from research.visual_memory.run_cloud_eval import main as run_eval_main


def _make_cluttered_batch() -> tuple[MemoryTokenBatch, np.ndarray]:
    """Builds a small deterministic batch with static high-attention background
    at t=0,1,2 and a changed foreground evidence token at t=2."""
    rng = np.random.default_rng(7)
    dim = 16
    bg = np.zeros(dim, dtype=np.float32)
    bg[0] = 1.0

    query = np.zeros(dim, dtype=np.float32)
    query[1] = 1.0

    # 9 tokens across 3 timestamps:
    # t=0: bg0 (0), bg1 (1), noise (2)
    # t=1: bg0 (3), bg1 (4), noise (5)
    # t=2: bg0 (6), bg1 (7), EVIDENCE (8)
    tokens = np.zeros((9, dim), dtype=np.float32)
    timestamps = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.float32)
    attn = np.array([0.95, 0.90, 0.20, 0.96, 0.92, 0.25, 0.97, 0.93, 0.55], dtype=np.float32)
    action = np.array([0.05, 0.05, 0.10, 0.05, 0.05, 0.10, 0.05, 0.05, 0.98], dtype=np.float32)
    is_ev = np.array([False, False, False, False, False, False, False, False, True])

    for i in (0, 1, 3, 4, 6, 7):
        tokens[i] = bg + 0.01 * rng.normal(size=dim).astype(np.float32)
    for i in (2, 5):
        v = rng.normal(size=dim).astype(np.float32)
        v[1] = 0.0
        tokens[i] = v
    tokens[8] = query.copy()

    batch = MemoryTokenBatch(
        tokens=tokens,
        timestamps=timestamps,
        attention_scores=attn,
        action_weights=action,
        is_evidence=is_ev,
    )
    return batch, query


def test_budget_adherence_all_compressors() -> None:
    batch, query = _make_cluttered_batch()
    full_res = FullMemoryBaseline().compress(batch, query_embedding=query)
    assert full_res.kept_count == 9
    assert full_res.compression_ratio == 0.0

    pruners = [
        UniformTemporalPruner(),
        AttentionTopKPruner(),
        SimilarityMergePruner(merge_threshold=0.90),
        DeconfoundedMemoryCompressor(),
    ]
    for budget in (0, 1, 3, 5, 20):
        expected_cap = min(budget, batch.tokens.shape[0])
        for pruner in pruners:
            res = pruner.compress(batch, query_embedding=query, budget=budget)
            assert res.kept_count <= expected_cap
            assert res.compressed_tokens.shape[0] == res.kept_count
            assert np.all(np.diff(res.kept_indices) > 0)


def test_deconfounded_suppresses_static_background_and_keeps_evidence() -> None:
    batch, query = _make_cluttered_batch()
    # AttentionTopK is fooled by static background attention sinks (indices 0,1,3,4,6,7)
    attn_res = AttentionTopKPruner().compress(batch, query_embedding=query, budget=3)
    assert 8 not in attn_res.kept_indices

    # DeconfoundedMemoryCompressor suppresses repeated static background at t=1,2 and keeps idx 8
    ours_res = DeconfoundedMemoryCompressor(use_uncertainty_recall=False).compress(
        batch, query_embedding=query, budget=3
    )
    assert 8 in ours_res.kept_indices
    assert ours_res.evidence_recall == 1.0
    # Redundant later background tokens (3, 4, 6, 7) must score lower than t=0 anchor or evidence
    assert ours_res.scores[6] < ours_res.scores[8]
    assert ours_res.scores[7] < ours_res.scores[8]


def test_all_four_ablation_switches_change_behavior() -> None:
    batch, query = _make_cluttered_batch()
    full = DeconfoundedMemoryCompressor(uncertainty_threshold=0.01)

    no_rel = DeconfoundedMemoryCompressor(use_query_relevance=False, uncertainty_threshold=0.01)
    no_red = DeconfoundedMemoryCompressor(use_redundancy_suppression=False, uncertainty_threshold=0.01)
    no_act = DeconfoundedMemoryCompressor(use_action_grounding=False, uncertainty_threshold=0.01)
    no_rec = DeconfoundedMemoryCompressor(use_uncertainty_recall=False, uncertainty_threshold=0.01)

    res_full = full.compress(batch, query_embedding=query, budget=4)
    res_no_rel = no_rel.compress(batch, query_embedding=query, budget=4)
    res_no_red = no_red.compress(batch, query_embedding=query, budget=4)
    res_no_act = no_act.compress(batch, query_embedding=query, budget=4)
    res_no_rec = no_rec.compress(batch, query_embedding=query, budget=4)

    # Disabling query relevance removes query score component
    assert not np.allclose(res_full.scores, res_no_rel.scores)
    # Disabling redundancy suppression removes penalty on repeated static background (idx 6, 7)
    assert res_no_red.scores[6] > res_full.scores[6]
    # Disabling action grounding changes scores where action != attention (idx 8)
    assert not np.allclose(res_full.scores, res_no_act.scores)
    # Uncertainty recall gate triggers on low threshold (or high external_uncertainty) when enabled
    assert res_full.recall_triggered is True
    assert res_no_rec.recall_triggered is False
    res_ext = DeconfoundedMemoryCompressor(uncertainty_threshold=0.95).compress(
        batch, query_embedding=query, budget=4, external_uncertainty=0.99
    )
    assert res_ext.recall_triggered is True


def test_uncertainty_recall_gate_saves_budget_when_confident() -> None:
    batch, query = _make_cluttered_batch()
    # Very high uncertainty threshold -> confident -> no secondary recall triggered -> kept < budget
    comp = DeconfoundedMemoryCompressor(
        use_uncertainty_recall=True,
        uncertainty_threshold=0.9999,
        recall_budget_fraction=0.25,
    )
    res = comp.compress(batch, query_embedding=query, budget=4)
    assert res.recall_triggered is False
    assert res.kept_count == 3  # main_budget = 4 - 1


def test_metrics_pareto_auabc_bootstrap_and_mcnemar() -> None:
    records = [
        {"method": "A", "accuracy": 0.80, "compression_ratio": 0.80, "speedup": 2.5},
        {"method": "B", "accuracy": 0.70, "compression_ratio": 0.80, "speedup": 2.2},
        {"method": "C", "accuracy": 0.85, "compression_ratio": 0.00, "speedup": 1.0},
    ]
    pareto = compute_pareto_summary(records)
    by_name = {r["method"]: r["is_pareto_optimal"] for r in pareto}
    assert by_name["A"] is True
    assert by_name["B"] is False  # strictly dominated by A
    assert by_name["C"] is True   # highest accuracy

    auabc = compute_auabc([0.1, 0.3, 0.5], [0.6, 0.8, 0.8])
    assert abs(auabc - 0.75) < 1e-6

    flops_red = estimate_prefill_flops_reduction(100, 20)
    assert abs(flops_red - 0.96) < 1e-6

    groups = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    a = [1, 1, 1, 1, 1, 1, 1, 1, 0, 1]
    b = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    bs = grouped_paired_bootstrap(groups, a, b, n_boot=500, seed=123)
    assert bs["mean_delta"] > 0.5
    assert bs["ci_low"] > 0.0

    mc = exact_mcnemar_pvalue(a, b)
    assert mc["n10_a_only"] == 7.0
    assert mc["n01_b_only"] == 0.0
    assert mc["p_value"] < 0.05


def test_dry_run_cli_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "dryrun_out"
    rc = run_eval_main(["--mode", "dry-run", "--out-dir", str(out_dir), "--num-episodes", "20"])
    assert rc == 0
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "RESULTS.md"
    assert summary_path.exists()
    assert report_path.exists()

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["num_episodes"] == 20
    by_method = {m["method"]: m for m in data["methods"]}
    assert "DeconfoundedMemoryCompressor" in by_method
    ours = by_method["DeconfoundedMemoryCompressor"]
    attn = by_method["AttentionTopKPruner"]
    assert ours["accuracy"] >= attn["accuracy"]
    assert ours["evidence_recall"] > attn["evidence_recall"]
    assert ours["is_pareto_optimal"] is True


def test_cloud_vlm_mrope_slicing_and_motion_helpers() -> None:
    from research.visual_memory.cloud_vlm import (
        build_keep_mask_from_visual_indices,
        build_mcqa_prompt,
        compute_frame_motion_weights,
        extract_option_choice,
        slice_multimodal_inputs_np,
    )
    from research.visual_memory.prepare_videomme import normalize_videomme_row

    prompt = build_mcqa_prompt("What color is the shirt?", ["Red", "B. Blue", "Green", "Yellow"])
    assert "A. Red" in prompt
    assert "B. Blue" in prompt
    assert "B. B. Blue" not in prompt

    # Sequence of 8 tokens: [text, vis0, vis1, vis2, vis3, text, text, text]
    visual_mask = np.array([False, True, True, True, True, False, False, False])
    keep_mask = build_keep_mask_from_visual_indices(visual_mask, np.array([1, 3]))
    assert keep_mask.tolist() == [True, False, True, False, True, True, True, True]

    embeds = np.arange(8 * 4, dtype=np.float32).reshape(1, 8, 4)
    attn_mask = np.ones((1, 8), dtype=np.int64)
    pos_3d = np.arange(3 * 8, dtype=np.int64).reshape(3, 1, 8)

    s_emb, s_att, s_pos = slice_multimodal_inputs_np(embeds, attn_mask, pos_3d, keep_mask)
    assert s_emb.shape == (1, 6, 4)
    assert s_att.shape == (1, 6)
    assert s_pos.shape == (3, 1, 6)
    # Kept visual position_ids correspond to indices 2 and 4 in original sequence
    assert s_pos[0, 0].tolist() == [0, 2, 4, 5, 6, 7]

    # Motion weights: frame 1 repeats frame 0 (low motion), frame 2 flips sign (high motion)
    f0 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    f1 = f0.copy()
    f2 = -f0
    vis_seq = np.concatenate([f0, f1, f2], axis=0)
    ts = np.array([0, 0, 1, 1, 2, 2], dtype=np.float32)
    motion = compute_frame_motion_weights(vis_seq, ts)
    assert np.all(motion[4:6] > motion[2:4])

    choice, ent = extract_option_choice({"A": 1.0, "B": 8.0, "C": 1.0, "D": 1.0})
    assert choice == "B"
    assert ent < 0.15

    row = normalize_videomme_row(
        {
            "question_id": "001-1",
            "videoID": "vid001",
            "duration": "Long",
            "question": "Who?",
            "options": ["A. Alice", "B. Bob", "C. Carol", "D. Dave"],
            "answer": "b",
        },
        frame_paths=["f0.jpg", "f1.jpg"],
    )
    assert row["video_id"] == "vid001"
    assert row["duration"] == "long"
    assert row["answer"] == "B"
    assert len(row["frame_paths"]) == 2


def test_unwrap_visual_features_transformers_v5_objects() -> None:
    from types import SimpleNamespace
    from research.visual_memory.cloud_vlm import _unwrap_visual_features

    p1 = np.ones((2, 4), dtype=np.float32)
    p2 = np.zeros((3, 4), dtype=np.float32)
    pooled_obj = SimpleNamespace(pooler_output=(p1, p2), last_hidden_state=None)
    unwrapped = _unwrap_visual_features(pooled_obj)
    assert unwrapped.shape == (5, 4)

    hidden_obj = SimpleNamespace(pooler_output=None, last_hidden_state=np.ones((1, 6, 4), dtype=np.float32))
    unwrapped2 = _unwrap_visual_features(hidden_obj)
    assert unwrapped2.shape == (6, 4)

    direct = np.ones((4, 4), dtype=np.float32)
    assert _unwrap_visual_features(direct).shape == (4, 4)


def test_compute_rope_position_ids_v4_and_v5_signatures() -> None:
    from research.visual_memory.cloud_vlm import _compute_rope_position_ids

    input_ids = np.zeros((1, 5), dtype=np.int64)
    attn_mask = np.ones((1, 5), dtype=np.int64)
    vis_mask = np.array([False, True, True, False, False])

    # Transformers 4.x signature (no mm_token_type_ids parameter)
    def rope_v4(input_ids, image_grid_thw=None, attention_mask=None):
        return (np.zeros((3, 1, input_ids.shape[1]), dtype=np.int64), None)

    pos_v4 = _compute_rope_position_ids(
        rope_v4, input_ids=input_ids, attention_mask=attn_mask, image_grid_thw=None, visual_mask=vis_mask
    )
    assert pos_v4.shape == (3, 1, 5)

    # Transformers 5.x signature (requires mm_token_type_ids)
    def rope_v5(input_ids, mm_token_type_ids, image_grid_thw=None, attention_mask=None):
        assert mm_token_type_ids.tolist() == [[0, 1, 1, 0, 0]]
        return (np.ones((3, 1, input_ids.shape[1]), dtype=np.int64), None)

    pos_v5 = _compute_rope_position_ids(
        rope_v5, input_ids=input_ids, attention_mask=attn_mask, image_grid_thw=None, visual_mask=vis_mask
    )
    assert pos_v5.shape == (3, 1, 5)


def test_temporal_coverage_prevents_frame_starvation() -> None:
    # 4 frames x 3 tokens = 12 tokens; frame 0 has bursty highest attention/action scores
    dim = 8
    tokens = np.eye(12, dim, dtype=np.float32)
    timestamps = np.repeat(np.arange(4, dtype=np.float32), 3)
    attn = np.array([0.99, 0.98, 0.97] + [0.1] * 9, dtype=np.float32)
    action = np.array([0.99, 0.98, 0.97] + [0.1] * 9, dtype=np.float32)
    query = tokens[0].copy()
    batch = MemoryTokenBatch(tokens=tokens, timestamps=timestamps, attention_scores=attn, action_weights=action)

    flat = DeconfoundedMemoryCompressor(
        use_temporal_coverage=False, use_uncertainty_recall=False
    ).compress(batch, query_embedding=query, budget=4)
    # Flat mode concentrates on frame 0 and can starve later frames
    assert np.unique(timestamps[flat.kept_indices]).size < 4

    covered = DeconfoundedMemoryCompressor(
        use_temporal_coverage=True, min_tokens_per_frame=1, use_uncertainty_recall=False
    ).compress(batch, query_embedding=query, budget=4)
    assert covered.kept_count == 4
    assert np.unique(timestamps[covered.kept_indices]).size == 4

    # Budget < num_frames selects uniformly spaced frames
    sub = DeconfoundedMemoryCompressor(
        use_temporal_coverage=True, min_tokens_per_frame=1, use_uncertainty_recall=False
    ).compress(batch, query_embedding=query, budget=2)
    assert sub.kept_count == 2
    assert sub.kept_indices.tolist() == [0, 9] or np.unique(timestamps[sub.kept_indices]).size == 2


def test_defer_recall_to_external_vlm_entropy() -> None:
    batch, query = _make_cluttered_batch()
    comp = DeconfoundedMemoryCompressor(
        use_uncertainty_recall=True,
        defer_recall_to_external=True,
        uncertainty_threshold=0.55,
        recall_budget_fraction=0.25,
    )
    # Pass 1: no external_uncertainty -> no recall triggered -> keeps main_budget (3 < 4)
    res1 = comp.compress(batch, query_embedding=query, budget=4)
    assert res1.recall_triggered is False
    assert res1.kept_count == 3

    # Pass 2: external VLM entropy exceeds 0.55 -> triggers recall -> keeps full budget 4
    res2 = comp.compress(batch, query_embedding=query, budget=4, external_uncertainty=0.80)
    assert res2.recall_triggered is True
    assert res2.kept_count == 4


def test_extract_shallow_layer_hidden_short_circuits() -> None:
    from research.visual_memory.cloud_vlm import _extract_shallow_layer_hidden

    class _DummyTensor:
        def __init__(self, val: float) -> None:
            self.arr = np.full((1, 4, 3), val, dtype=np.float32)
            self.ndim = 3

        def detach(self):
            return self

    class _DummyLayer:
        def __init__(self, idx: int, calls: list[int]) -> None:
            self.idx = idx
            self.calls = calls
            self.hooks: list = []

        def register_forward_hook(self, fn):
            self.hooks.append(fn)

            class _Handle:
                def __init__(self, hooks, fn):
                    self.hooks = hooks
                    self.fn = fn

                def remove(self):
                    if self.fn in self.hooks:
                        self.hooks.remove(self.fn)

            return _Handle(self.hooks, fn)

        def __call__(self, x):
            self.calls.append(self.idx)
            out = _DummyTensor(float(self.idx + 10))
            for h in list(self.hooks):
                h(self, (x,), out)
            return out

    class _DummyLM:
        def __init__(self) -> None:
            self.calls: list[int] = []
            self.layers = [_DummyLayer(i, self.calls) for i in range(5)]

        def __call__(self, inputs_embeds, attention_mask=None, position_ids=None, use_cache=False):
            x = inputs_embeds
            for layer in self.layers:
                x = layer(x)
            return x

    lm = _DummyLM()
    emb = _DummyTensor(0.0)
    out = _extract_shallow_layer_hidden(lm, emb, None, None, probe_layer=2)
    assert np.allclose(out.arr, 12.0)
    # Layers 0, 1, 2 ran; layers 3, 4 short-circuited and never executed; hook removed.
    assert lm.calls == [0, 1, 2]
    assert lm.layers[2].hooks == []


def test_structured_frame_budget_skips_duplicates_and_concentrates_keyframes() -> None:
    rng = np.random.default_rng(99)
    dim = 16
    tokens_per_frame = 20
    num_frames = 8  # 160 tokens total

    bg = np.zeros(dim, dtype=np.float32)
    bg[0] = 1.0
    query = np.zeros(dim, dtype=np.float32)
    query[1] = 1.0
    alt_ctx = np.zeros(dim, dtype=np.float32)
    alt_ctx[2] = 1.0

    # Frames:
    # 0: initial bg
    # 1, 2: static duplicates of frame 0 (cos >= 0.96)
    # 3: changed non-key context scene (alt_ctx)
    # 4, 5: static duplicates of frame 3
    # 6: KEYFRAME with strong query match in patches + distinct content
    # 7: changed non-key context scene
    tokens = np.zeros((num_frames * tokens_per_frame, dim), dtype=np.float32)
    timestamps = np.repeat(np.arange(num_frames, dtype=np.float32), tokens_per_frame)
    attn = np.full(num_frames * tokens_per_frame, 0.3, dtype=np.float32)
    action = np.full(num_frames * tokens_per_frame, 0.2, dtype=np.float32)

    for f in range(num_frames):
        s, e = f * tokens_per_frame, (f + 1) * tokens_per_frame
        if f in (0, 1, 2):
            base = bg
        elif f in (3, 4, 5):
            base = alt_ctx
        elif f == 6:
            base = query
            attn[s : s + 3] = 0.95
            action[s : s + 3] = 0.98
        else:
            base = np.zeros(dim, dtype=np.float32)
            base[3] = 1.0
        tokens[s:e] = base + 0.005 * rng.normal(size=(tokens_per_frame, dim)).astype(np.float32)

    batch = MemoryTokenBatch(
        tokens=tokens, timestamps=timestamps, attention_scores=attn, action_weights=action
    )
    comp = DeconfoundedMemoryCompressor(
        use_structured_frame_budget=True,
        use_uncertainty_recall=False,
        keyframe_fraction=0.25,
        keyframe_budget_share=0.65,
        frame_redundancy_threshold=0.96,
    )

    for budget in (1, 5, 16, 40, 200):
        res = comp.compress(batch, query_embedding=query, budget=budget)
        assert res.kept_count <= min(budget, tokens.shape[0])
        assert np.unique(res.kept_indices).size == res.kept_count

    res40 = comp.compress(batch, query_embedding=query, budget=40)
    kept_ts = timestamps[res40.kept_indices]
    # Keyframe 6 receives far more tokens than static duplicate frames 1, 2, 4, 5 (which are skipped)
    count_kf6 = int(np.sum(kept_ts == 6))
    count_dup = int(np.sum(np.isin(kept_ts, [1, 2, 4, 5])))
    assert count_dup == 0
    assert count_kf6 >= 10
    # Surviving novel context frame 7 retains >= 2 tokens with spatial spread
    idx_f7 = res40.kept_indices[kept_ts == 7]
    assert idx_f7.size >= 2
    assert int(idx_f7[-1] - idx_f7[0]) >= tokens_per_frame // 2


def test_proportional_skeleton_and_gqa_cross_attention() -> None:
    from research.visual_memory.cloud_vlm import _compute_gqa_cross_attention_np

    # 1. GQA attention: 4 Q heads, 2 KV heads, head_dim=4 -> Q=(2, 16), K=(3, 8)
    q_txt = np.zeros((2, 16), dtype=np.float32)
    q_txt[:, 0::4] = 3.0
    k_vis = np.zeros((3, 8), dtype=np.float32)
    k_vis[1, 0::4] = 3.0  # Token 1 aligns with every head
    k_vis[0, 1::4] = 1.0
    k_vis[2, 2::4] = 1.0
    gqa_scores = _compute_gqa_cross_attention_np(q_txt, k_vis, num_heads=4, num_kv_heads=2)
    assert gqa_scores.shape == (3,)
    assert int(np.argmax(gqa_scores)) == 1
    assert gqa_scores[1] > 0.8

    # 2. Proportional skeleton + query_attention_scores override
    rng = np.random.default_rng(11)
    dim = 12
    n_frames = 10
    tpf = 10
    tokens = rng.normal(size=(n_frames * tpf, dim)).astype(np.float32)
    timestamps = np.repeat(np.arange(n_frames, dtype=np.float32), tpf)
    attn = np.full(n_frames * tpf, 0.2, dtype=np.float32)
    q_attn = np.full(n_frames * tpf, 0.05, dtype=np.float32)
    q_attn[50:55] = 0.99  # High cross-modal relevance peak in frame 5

    batch = MemoryTokenBatch(
        tokens=tokens,
        timestamps=timestamps,
        attention_scores=attn,
        query_attention_scores=q_attn,
    )
    comp = DeconfoundedMemoryCompressor(
        use_proportional_skeleton=True,
        skeleton_budget_share=0.40,
        use_uncertainty_recall=False,
    )
    res = comp.compress(batch, query_embedding=None, budget=25)
    assert res.kept_count == 25
    assert np.unique(res.kept_indices).size == 25
    # 40% skeleton (10 tokens) spans all 10 frames; remaining 15 tokens capture frame 5 peak
    assert np.unique(timestamps[res.kept_indices]).size == 10
    assert np.all(np.isin(np.arange(50, 55), res.kept_indices))


def test_precomputed_novelty_parity_and_similarity_merge() -> None:
    batch, query = _make_cluttered_batch()
    comp = DeconfoundedMemoryCompressor(use_proportional_skeleton=True, use_uncertainty_recall=False)
    nov, max_sim = comp._compute_temporal_novelty(batch)

    batch_pre = MemoryTokenBatch(
        tokens=batch.tokens,
        timestamps=batch.timestamps,
        attention_scores=batch.attention_scores,
        action_weights=batch.action_weights,
        temporal_novelty=nov,
        max_prior_sim=max_sim,
    )
    res_raw = comp.compress(batch, query_embedding=query, budget=4)
    res_pre = comp.compress(batch_pre, query_embedding=query, budget=4)
    assert np.array_equal(res_raw.kept_indices, res_pre.kept_indices)
    assert np.allclose(res_raw.scores, res_pre.scores)

    # SimilarityMergePruner merges static background clones (0,1,3,4,6,7) into <= 2 centroids
    merged_res = SimilarityMergePruner(merge_threshold=0.90).compress(batch, budget=4)
    assert merged_res.kept_count <= 4
    assert merged_res.compressed_tokens.shape[0] == merged_res.kept_count


def test_prepare_videomme_exclude_manifest_zero_overlap(tmp_path: Path) -> None:
    from research.visual_memory.prepare_videomme import build_manifest

    frames_dir = tmp_path / "frames"
    for vid in ("vid_dev", "vid_test"):
        (tmp_path / f"{vid}.mp4").write_bytes(b"dummy-video")
        vdir = frames_dir / f"{vid}_f2_s280"
        vdir.mkdir(parents=True)
        for i in range(2):
            (vdir / f"frame_{i:03d}.jpg").write_bytes(b"dummy")

    meta_path = tmp_path / "meta.jsonl"
    meta_rows = [
        {
            "question_id": "q1",
            "videoID": "vid_dev",
            "duration": "long",
            "question": "Q dev?",
            "options": ["A. 1", "B. 2", "C. 3", "D. 4"],
            "answer": "A",
        },
        {
            "question_id": "q2",
            "videoID": "vid_test",
            "duration": "long",
            "question": "Q test?",
            "options": ["A. 1", "B. 2", "C. 3", "D. 4"],
            "answer": "B",
        },
    ]
    meta_path.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")

    dev_manifest = tmp_path / "dev.jsonl"
    dev_manifest.write_text(json.dumps({"video_id": "vid_dev"}) + "\n", encoding="utf-8")

    out_manifest = tmp_path / "test_unseen.jsonl"
    count = build_manifest(
        video_dir=tmp_path,
        frames_dir=frames_dir,
        out_manifest=out_manifest,
        parquet_path=meta_path,
        duration="all",
        num_frames=2,
        exclude_manifests=[dev_manifest],
    )
    assert count == 1
    out_rows = [json.loads(line) for line in out_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["video_id"] for r in out_rows] == ["vid_test"]


def test_exact_recall_prefix_plan_preserves_causal_order() -> None:
    from research.visual_memory.cloud_vlm import compute_exact_recall_prefix_plan

    # Sequence len 10: [text0, vis0..vis5 (idx 1..6), text7, text8, text9]
    # Pass1 kept vis [0, 3, 5] -> pos [1, 4, 6] + texts [0, 7, 8, 9]
    p1 = np.array([True, True, False, False, True, False, True, True, True, True], dtype=bool)
    # Pass2 recalls vis 1 (pos 2) -> pos [1, 2, 4, 6] + texts [0, 7, 8, 9]
    p2 = np.array([True, True, True, False, True, False, True, True, True, True], dtype=bool)

    shared_len, trim_len, suffix_mask = compute_exact_recall_prefix_plan(p1, p2)
    # Common prefix before pos 2 is [pos 0, pos 1] -> length 2
    assert shared_len == 2
    # Pass1 had 7 tokens -> trim 5 suffix tokens ([4, 6, 7, 8, 9])
    assert trim_len == 5
    # Suffix runs [pos 2, pos 4, pos 6, pos 7, pos 8, pos 9] in exact original order
    assert np.flatnonzero(suffix_mask).tolist() == [2, 4, 6, 7, 8, 9]


def test_in_flight_layer_pruning_matches_expected_slice() -> None:
    from research.visual_memory.cloud_vlm import _extract_shallow_layer_hidden, _run_layers_from_probe

    class _DummyArr:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.ndim = arr.ndim
            self.shape = arr.shape

        def __getitem__(self, item):
            return _DummyArr(self.arr[item])

        def detach(self):
            return self

    class _DummyLayer:
        def __init__(self, idx: int, calls: list[tuple[int, int]]) -> None:
            self.idx = idx
            self.calls = calls
            self.hooks: list = []

        def register_forward_hook(self, fn):
            self.hooks.append(fn)

            class _Handle:
                def __init__(self, hooks, fn):
                    self.hooks = hooks
                    self.fn = fn

                def remove(self):
                    if self.fn in self.hooks:
                        self.hooks.remove(self.fn)

            return _Handle(self.hooks, fn)

        def __call__(self, x, position_ids=None, use_cache=True):
            self.calls.append((self.idx, int(x.shape[1])))
            out = _DummyArr(x.arr + float(self.idx + 1))
            for h in list(self.hooks):
                h(self, (x,), out)
            return out

    class _DummyLM:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []
            self.layers = [_DummyLayer(i, self.calls) for i in range(6)]

        def __call__(self, inputs_embeds, attention_mask=None, position_ids=None, use_cache=False):
            x = inputs_embeds
            for layer in self.layers:
                x = layer(x)
            return x

    lm = _DummyLM()
    emb = _DummyArr(np.zeros((1, 8, 4), dtype=np.float32))
    probe_h = _extract_shallow_layer_hidden(lm, emb, None, None, probe_layer=2)
    assert lm.calls == [(0, 8), (1, 8), (2, 8)]

    lm.calls.clear()
    keep_mask = np.array([True, False, True, False, False, True, True, True])
    sliced_h = probe_h[:, keep_mask, :]
    sliced_pos = np.arange(8, dtype=np.int64)[None, keep_mask]

    def _lm_head(h):
        return h.arr

    logits, _ = _run_layers_from_probe(lm, _lm_head, sliced_h, sliced_pos, start_layer=3, use_cache=False)
    # Layers 3, 4, 5 ran strictly on sliced length 5; layers 0..2 were never re-executed.
    assert lm.calls == [(3, 5), (4, 5), (5, 5)]
    assert logits.shape == (4,)
    assert np.allclose(logits, 1.0 + 2.0 + 3.0 + 4.0 + 5.0 + 6.0)


def test_prepare_videomme_parquet_ndarray_cache_isolation_and_validation(tmp_path: Path) -> None:
    import pytest

    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from PIL import Image
    from research.visual_memory.prepare_videomme import build_manifest, extract_uniform_frames

    # 1. Cache isolation across (num_frames, frame_size)
    cache_root = tmp_path / "cache_test"
    for nf, sz in ((4, 32), (2, 16)):
        sub = cache_root / f"f{nf}_s{sz}"
        sub.mkdir(parents=True)
        for i in range(nf):
            Image.new("RGB", (sz, sz), color=(i * 40, 0, 0)).save(sub / f"frame_{i:03d}.jpg")
    out_4 = extract_uniform_frames(tmp_path / "unused.mp4", cache_root, num_frames=4, frame_size=32)
    out_2 = extract_uniform_frames(tmp_path / "unused.mp4", cache_root, num_frames=2, frame_size=16)
    assert len(out_4) == 4 and len(out_2) == 2
    assert Image.open(out_2[0]).size == (16, 16)

    # 2. Parquet with np.ndarray options, dual ID exclusion, missing video, bad/dup QA, stratified sampling
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    frames_dir = tmp_path / "frames"
    for vid in ("v_excl", "v_s1", "v_s2", "v_l1"):
        (video_dir / f"{vid}.mp4").write_bytes(b"mp4")
        fdir = frames_dir / f"{vid}_f2_s32"
        fdir.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (32, 32)).save(fdir / f"frame_{i:03d}.jpg")
    # Put orphan cache without video file in video_dir -> must be rejected
    orphan_dir = frames_dir / "v_orphan_f2_s32"
    orphan_dir.mkdir(parents=True)
    for i in range(2):
        Image.new("RGB", (32, 32)).save(orphan_dir / f"frame_{i:03d}.jpg")

    df = pd.DataFrame(
        [
            {"videoID": "v_excl", "video_id": "alias_excl", "question_id": "q0", "duration": "short", "domain": "Knowledge", "question": "Q?", "options": np.array(["A. 1", "B. 2", "C. 3", "D. 4"]), "answer": "A"},
            {"videoID": "v_orphan", "video_id": "v_orphan", "question_id": "q_orp", "duration": "short", "domain": "Knowledge", "question": "Q?", "options": np.array(["A. 1", "B. 2", "C. 3", "D. 4"]), "answer": "A"},
            {"videoID": "v_s1", "video_id": "v_s1", "question_id": "q1", "duration": "short", "domain": "Knowledge", "question": "Q1?", "options": np.array(["A. 1", "B. 2", "C. 3", "D. 4"]), "answer": "B"},
            {"videoID": "v_s1", "video_id": "v_s1", "question_id": "q1", "duration": "short", "domain": "Knowledge", "question": "Q1 dup?", "options": np.array(["A. 1", "B. 2", "C. 3", "D. 4"]), "answer": "B"},
            {"videoID": "v_s1", "video_id": "v_s1", "question_id": "q_bad", "duration": "short", "domain": "Knowledge", "question": "Bad?", "options": np.array(["A. 1", "B. 2"]), "answer": "C"},
            {"videoID": "v_s2", "video_id": "v_s2", "question_id": "q2", "duration": "short", "domain": "Knowledge", "question": "Q2?", "options": np.array(["A. 1", "B. 2", "C. 3", "D. 4"]), "answer": "C"},
            {"videoID": "v_l1", "video_id": "v_l1", "question_id": "q3", "duration": "long", "domain": "Life Record", "question": "Q3?", "options": np.array(["A. 1", "B. 2", "C. 3", "D. 4"]), "answer": "D"},
        ]
    )
    pq_path = tmp_path / "meta.parquet"
    df.to_parquet(pq_path, index=False)

    excl_manifest = tmp_path / "excl.jsonl"
    excl_manifest.write_text(json.dumps({"video_id": "v_excl"}) + "\n", encoding="utf-8")

    out_manifest = tmp_path / "out.jsonl"
    count = build_manifest(
        video_dir=video_dir,
        frames_dir=frames_dir,
        out_manifest=out_manifest,
        parquet_path=pq_path,
        duration="all",
        max_videos=2,
        num_frames=2,
        frame_size=32,
        exclude_manifests=[excl_manifest],
        stratify=True,
        seed=42,
    )
    assert count == 2
    rows = [json.loads(l) for l in out_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    vids = {r["video_id"] for r in rows}
    assert "v_excl" not in vids and "v_orphan" not in vids
    assert "v_l1" in vids  # Stratified sampling preserves the long/Life Record bucket


def test_grouped_paired_bootstrap_unequal_groups_and_sign_flip_pvalue() -> None:
    # 3 independent groups all +1 -> exact 2-sided sign-flip p-value must be 2 / 2^3 = 0.25 (not 0.0)
    res3 = grouped_paired_bootstrap([0, 1, 2], [1, 1, 1], [0, 0, 0], n_boot=500, seed=42)
    assert abs(res3["p_value"] - 0.25) < 1e-6

    # Unequal group sizes: group A has 3 items (+1), group B has 1 item (-1) -> observed mean_delta = +0.5
    res_unequal = grouped_paired_bootstrap(
        ["A", "A", "A", "B"],
        [1, 1, 1, 0],
        [0, 0, 0, 1],
        n_boot=200,
        seed=7,
    )
    assert abs(res_unequal["mean_delta"] - 0.5) < 1e-6


def test_extract_option_choice_rejects_nan_and_dry_run_respects_budget_grid(tmp_path: Path) -> None:
    import pytest
    from research.visual_memory.cloud_vlm import extract_option_choice

    with pytest.raises(ValueError, match="Non-finite"):
        extract_option_choice({"A": float("nan"), "B": 1.0, "C": 0.5, "D": 0.2})

    out_dir = tmp_path / "custom_grid"
    rc = run_eval_main(
        ["--mode", "dry-run", "--out-dir", str(out_dir), "--num-episodes", "10", "--budget-grid", "0.1,0.4"]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["budget_ratios"] == [0.1, 0.4]


def test_zero_copy_precomputed_scores_exact_parity() -> None:
    batch, query = _make_cluttered_batch()
    comp = DeconfoundedMemoryCompressor(
        use_temporal_coverage=True,
        min_tokens_per_frame=1,
        defer_recall_to_external=True,
        uncertainty_threshold=0.78,
    )
    nov, max_sim = comp._compute_temporal_novelty(batch)

    # Precompute 1D query cosine similarity exactly as GPU path does
    v_norm = batch.tokens / np.maximum(np.linalg.norm(batch.tokens, axis=1, keepdims=True), 1e-8)
    q_norm = query / max(float(np.linalg.norm(query)), 1e-8)
    q_cos = np.dot(v_norm, q_norm).astype(np.float32)

    dummy_batch = MemoryTokenBatch(
        tokens=np.zeros((batch.tokens.shape[0], 1), dtype=np.float32),
        timestamps=batch.timestamps,
        attention_scores=batch.attention_scores,
        action_weights=batch.action_weights,
        query_attention_scores=q_cos,
        temporal_novelty=nov,
        max_prior_sim=max_sim,
    )

    res_full = comp.compress(batch, query_embedding=query, budget=4)
    res_zero = comp.compress(dummy_batch, query_embedding=None, budget=4)
    assert np.array_equal(res_full.kept_indices, res_zero.kept_indices)
    assert np.allclose(res_full.scores, res_zero.scores)

    # Pass-2 recall parity with external_uncertainty
    res_full2 = comp.compress(batch, query_embedding=query, budget=4, external_uncertainty=0.95)
    res_zero2 = comp.compress(dummy_batch, query_embedding=None, budget=4, external_uncertainty=0.95)
    assert np.array_equal(res_full2.kept_indices, res_zero2.kept_indices)
    assert res_full2.recall_triggered == res_zero2.recall_triggered == True


def test_zero_probe_registry_and_question_only_mask() -> None:
    from research.visual_memory.cloud_vlm import _build_cloud_registry, extract_question_only_mask_np

    reg = _build_cloud_registry(
        [
            "Deconfounded_ZeroProbe",
            "Deconfounded_ZeroProbe_Append",
            "Deconfounded_ZeroProbe_SinglePass",
        ]
    )
    for name, comp in reg.items():
        assert comp.use_query_relevance is False, name

    batch, _ = _make_cluttered_batch()
    nov, max_sim = reg["Deconfounded_ZeroProbe"]._compute_temporal_novelty(batch)
    dummy = MemoryTokenBatch(
        tokens=np.zeros((batch.tokens.shape[0], 1), dtype=np.float32),
        timestamps=batch.timestamps,
        attention_scores=np.linspace(0.1, 0.9, batch.tokens.shape[0], dtype=np.float32),
        action_weights=batch.action_weights,
        temporal_novelty=nov,
        max_prior_sim=max_sim,
    )
    res_single = reg["Deconfounded_ZeroProbe_SinglePass"].compress(dummy, budget=4)
    assert res_single.kept_count == 4
    assert res_single.recall_triggered is False

    # Token IDs: [vis0, vis1, prompt10, prompt11, q20, q21, q22, opt30, opt31]
    token_ids = np.array([1, 2, 10, 11, 20, 21, 22, 30, 31], dtype=np.int64)
    mask = extract_question_only_mask_np(token_ids, [20, 21, 22], last_vis=1)
    assert np.flatnonzero(mask).tolist() == [4, 5, 6]

    # Fallback to full tail if question subsequence not found
    fb_mask = extract_question_only_mask_np(token_ids, [99, 100], last_vis=1)
    assert np.flatnonzero(fb_mask).tolist() == [2, 3, 4, 5, 6, 7, 8]


def test_prepare_videomme_rejects_empty_question_null_option_and_validates_loaded_manifest(tmp_path: Path) -> None:
    import pytest
    from PIL import Image
    from research.visual_memory.prepare_videomme import (
        build_manifest,
        normalize_videomme_row,
        validate_manifest_items,
    )

    # Null option must coerce to "", not "None"
    norm = normalize_videomme_row(
        {
            "question_id": "q_null",
            "videoID": "v1",
            "question": "   ",
            "options": ["A. 1", None, "C. 3", "D. 4"],
            "answer": "A",
        },
        frame_paths=["f0.jpg"],
    )
    assert norm["options"] == ["A. 1", "", "C. 3", "D. 4"]
    assert norm["question"] == ""

    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    frames_dir = tmp_path / "frames"
    (video_dir / "v_ok.mp4").write_bytes(b"mp4")
    fdir = frames_dir / "v_ok_f2_s32"
    fdir.mkdir(parents=True)
    for i in range(2):
        Image.new("RGB", (32, 32)).save(fdir / f"frame_{i:03d}.jpg")

    meta_path = tmp_path / "meta.jsonl"
    rows = [
        {"question_id": "q_empty_q", "videoID": "v_ok", "duration": "short", "question": "  ", "options": ["A. 1", "B. 2", "C. 3", "D. 4"], "answer": "A"},
        {"question_id": "q_null_opt", "videoID": "v_ok", "duration": "short", "question": "Valid?", "options": ["A. 1", None, "C. 3", "D. 4"], "answer": "A"},
        {"question_id": "q_num_opt", "videoID": "v_ok", "duration": "short", "question": "Numeric?", "options": ["A. 1", 17, "C. 3", "D. 4"], "answer": "B"},
        {"question_id": "q_good", "videoID": "v_ok", "duration": "short", "question": "Good?", "options": ["A. 1", "B. 2", "C. 3", "D. 4"], "answer": "B"},
    ]
    meta_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_manifest = tmp_path / "out.jsonl"
    assert build_manifest(video_dir=video_dir, frames_dir=frames_dir, out_manifest=out_manifest, parquet_path=meta_path, duration="all", num_frames=2, frame_size=32) == 1

    # Load-side validator normalizes alias fields and enforces duration, numeric options, and existing frame files
    valid_item = json.loads(out_manifest.read_text(encoding="utf-8").strip())
    validate_manifest_items([valid_item], require_frames=True)

    alias_item = {
        "videoID": "v_ok",
        "id": "q_alias",
        "duration": " SHORT ",
        "question": "Alias?",
        "options": ["A. 1", "B. 2", "C. 3", "D. 4"],
        "answer": " b ",
        "frame_paths": valid_item["frame_paths"],
    }
    normalized = validate_manifest_items([alias_item], require_frames=True)
    assert normalized[0]["video_id"] == "v_ok"
    assert normalized[0]["question_id"] == "q_alias"
    assert normalized[0]["answer"] == "B"
    assert normalized[0]["duration"] == "short"

    with pytest.raises(ValueError, match="Duplicate QA key"):
        validate_manifest_items([valid_item, valid_item], require_frames=True)
    with pytest.raises(ValueError, match="Invalid QA item"):
        validate_manifest_items([dict(valid_item, options=["A. 1", None, "C. 3", "D. 4"])], require_frames=True)
    with pytest.raises(ValueError, match="Invalid QA item"):
        validate_manifest_items([dict(valid_item, options=["A. 1", 17, "C. 3", "D. 4"])], require_frames=True)
    with pytest.raises(ValueError, match="Invalid duration"):
        validate_manifest_items([dict(valid_item, duration="")], require_frames=True)
    with pytest.raises(ValueError, match="Invalid duration"):
        validate_manifest_items([dict(valid_item, duration="extra")], require_frames=True)
    with pytest.raises(ValueError, match="frame_paths"):
        validate_manifest_items([dict(valid_item, frame_paths=[])], require_frames=True)
    with pytest.raises(ValueError, match="Missing frame file"):
        validate_manifest_items([dict(valid_item, frame_paths=[str(tmp_path / "does_not_exist.jpg")])], require_frames=True)


def test_cloud_vlm_json_sanitization_budget_keys_and_pass1_internal_flag() -> None:
    import pytest
    from research.visual_memory.cloud_vlm import _sanitize_json_value, _validate_budgets

    sanitized = _sanitize_json_value({"a": float("nan"), "nested": [1.0, float("inf")]})
    assert sanitized == {"a": None, "nested": [1.0, None]}
    dumped = json.dumps(sanitized, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped

    # Cached FullMemoryBaseline records with NaN logits sanitize cleanly under allow_nan=False
    cached_full = {
        "method": "FullMemoryBaseline",
        "budget_ratio": 0.1,
        "option_logits": {"A": float("nan"), "B": 1.25, "C": float("-inf"), "D": 0.5},
        "non_finite_logits": True,
    }
    rec_reuse = dict(cached_full, budget_ratio=0.2)
    dumped_reuse = json.dumps(_sanitize_json_value(rec_reuse), ensure_ascii=False, allow_nan=False)
    assert json.loads(dumped_reuse)["option_logits"] == {"A": None, "B": 1.25, "C": None, "D": 0.5}

    _validate_budgets((0.201, 0.204), 0.201)
    assert f"{0.201:g}" != f"{0.204:g}"
    _validate_budgets((0.20000001, 0.20000002), 0.20000001)
    assert str(0.20000001) != str(0.20000002)
    with pytest.raises(ValueError):
        _validate_budgets((0.0, 0.2), 0.2)
    with pytest.raises(ValueError):
        _validate_budgets((0.2, 1.2), 0.2)

    # Verify external Pass-2 recall leaves Pass-1 internal flag False when defer_recall_to_external=True
    batch, query = _make_cluttered_batch()
    comp = DeconfoundedMemoryCompressor(defer_recall_to_external=True, uncertainty_threshold=0.78)
    res1 = comp.compress(batch, query_embedding=query, budget=4)
    pass1_internal = bool(res1.recall_triggered)
    res2 = comp.compress(batch, query_embedding=query, budget=4, external_uncertainty=0.95)
    assert pass1_internal is False
    assert res2.recall_triggered is True


def test_monte_carlo_permutation_pvalue_nonzero_and_dryrun_full_auabc_none(tmp_path: Path) -> None:
    # m=20 (>16) all-positive groups must return (0 + 1) / (10000 + 1) > 0, never 0.0
    g = list(range(20))
    res20 = grouped_paired_bootstrap(g, [1] * 20, [0] * 20, n_boot=200, seed=42)
    assert res20["p_value"] > 0.0
    assert abs(res20["p_value"] - (1.0 / 10001.0)) < 1e-6

    out_dir = tmp_path / "dry_full_auabc"
    rc = run_eval_main(["--mode", "dry-run", "--out-dir", str(out_dir), "--num-episodes", "10"])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    by_m = {m["method"]: m for m in summary["methods"]}
    assert by_m["FullMemoryBaseline"]["auabc"] is None
    assert "`FullMemoryBaseline`" in (out_dir / "RESULTS.md").read_text(encoding="utf-8")

    # Single-budget AUABC must return None and dry-run must reject invalid budget grids
    assert compute_auabc([0.2], [0.55]) is None
    assert compute_auabc([0.2, 0.2], [0.50, 0.60]) is None
    assert isinstance(compute_auabc([0.1, 0.2, 0.3, 0.5], [0.4, 0.5, 0.55, 0.6]), float)

    single_dir = tmp_path / "dry_single_budget"
    rc_single = run_eval_main([
        "--mode", "dry-run", "--out-dir", str(single_dir),
        "--budget-grid", "0.2", "--budget-ratio", "0.2", "--num-episodes", "10",
    ])
    assert rc_single == 0
    single_summary = json.loads((single_dir / "summary.json").read_text(encoding="utf-8"))
    assert all(m["auabc"] is None for m in single_summary["methods"])
    single_md_section1 = (single_dir / "RESULTS.md").read_text(encoding="utf-8").split("## 2.")[0]
    single_md_lines = [line for line in single_md_section1.splitlines() if line.startswith("| `")]
    assert len(single_md_lines) == len(single_summary["methods"])
    assert all(line.split("|")[7].strip() == "-" for line in single_md_lines)

    import pytest
    with pytest.raises(ValueError):
        run_eval_main(["--mode", "dry-run", "--out-dir", str(tmp_path / "bad_dry"), "--budget-grid", "0.0,0.2"])


def test_compare_runs_order_invariance_and_strict_integrity_checks(tmp_path: Path) -> None:
    import pytest
    from research.visual_memory.compare_runs import compare_prediction_files

    rows_a = [
        {"video_id": "v1", "question_id": "q1", "method": "MethodA", "budget_ratio": 0.2, "answer": "A", "pred": "A", "correct": 1.0},
        {"video_id": "v1", "question_id": "q2", "method": "MethodA", "budget_ratio": 0.2, "answer": "B", "pred": "B", "correct": 1.0},
        {"video_id": "v2", "question_id": "q3", "method": "MethodA", "budget_ratio": 0.2, "answer": "C", "pred": "A", "correct": 0.0},
    ]
    rows_b = [
        {"video_id": "v2", "question_id": "q3", "method": "MethodB", "budget_ratio": 0.2, "answer": "C", "pred": "A", "correct": 0.0},
        {"video_id": "v1", "question_id": "q1", "method": "MethodB", "budget_ratio": 0.2, "answer": "A", "pred": "B", "correct": 0.0},
        {"video_id": "v1", "question_id": "q2", "method": "MethodB", "budget_ratio": 0.2, "answer": "B", "pred": "B", "correct": 1.0},
    ]
    pa = tmp_path / "a.jsonl"
    pb = tmp_path / "b.jsonl"
    pa.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
    pb.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")

    rep = compare_prediction_files(pa, "MethodA", [(pb, "MethodB")], budget_ratio=0.2)
    comp = rep["comparisons"]["MethodA_vs_MethodB"]
    assert comp["mcnemar"]["n10_a_only"] == 1.0
    assert comp["mcnemar"]["n01_b_only"] == 0.0

    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text(json.dumps(dict(rows_b[0], correct=1)), encoding="utf-8")
    with pytest.raises(ValueError, match="Incorrect stored score.*q3"):
        compare_prediction_files(pa, "MethodA", [(corrupt, "MethodB")])

    # Invalid budget_ratio must be rejected, and non_finite_logits rows validate stored score
    for bad_b in (0.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="Invalid requested budget"):
            compare_prediction_files(pa, "MethodA", [(pb, "MethodB")], budget_ratio=bad_b)

    nan_ok = tmp_path / "nan_ok.jsonl"
    nan_ok.write_text(
        "\n".join([
            json.dumps({"video_id": "v1", "question_id": "q1", "method": "MethodB", "budget_ratio": 0.2, "answer": "A", "pred": "INVALID", "non_finite_logits": True, "correct": 0}),
            json.dumps(rows_b[2]),
            json.dumps(rows_b[0]),
        ]) + "\n",
        encoding="utf-8",
    )
    rep_nan = compare_prediction_files(pa, "MethodA", [(nan_ok, "MethodB")], budget_ratio=0.2)
    assert rep_nan["comparisons"]["MethodA_vs_MethodB"]["baseline_correct"] == 1

    nan_bad = tmp_path / "nan_bad.jsonl"
    nan_bad.write_text(
        json.dumps({"video_id": "v1", "question_id": "q1", "method": "MethodB", "budget_ratio": 0.2, "answer": "A", "pred": "INVALID", "non_finite_logits": True, "correct": 1}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incorrect stored score.*q1"):
        compare_prediction_files(pa, "MethodA", [(nan_bad, "MethodB")], budget_ratio=0.2)

    # Missing question raises ValueError (no silent intersection)
    pb_missing = tmp_path / "b_missing.jsonl"
    pb_missing.write_text("\n".join(json.dumps(r) for r in rows_b[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Question key mismatch"):
        compare_prediction_files(pa, "MethodA", [(pb_missing, "MethodB")], budget_ratio=0.2)

    # Answer mismatch raises ValueError
    rows_bad_ans = [dict(r) for r in rows_b]
    rows_bad_ans[0]["answer"] = "D"
    pb_bad = tmp_path / "b_bad.jsonl"
    pb_bad.write_text("\n".join(json.dumps(r) for r in rows_bad_ans) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ground-truth answer mismatch"):
        compare_prediction_files(pa, "MethodA", [(pb_bad, "MethodB")], budget_ratio=0.2)


def test_measure_kv_cache_bytes_handles_v4_v5_and_tuple_caches() -> None:
    from types import SimpleNamespace
    from research.visual_memory.cloud_vlm import _measure_kv_cache_bytes

    assert _measure_kv_cache_bytes(None) == (0, 0)

    # Transformers 5.x style: DynamicCache.layers with .keys and .values (some empty shallow layers)
    k_arr = np.zeros((1, 4, 10, 8), dtype=np.float32)  # 1280 bytes
    v_arr = np.zeros((1, 4, 10, 8), dtype=np.float32)  # 1280 bytes
    v5_cache = SimpleNamespace(
        layers=[
            SimpleNamespace(keys=None, values=None),
            SimpleNamespace(keys=k_arr, values=v_arr),
            SimpleNamespace(keys=k_arr, values=v_arr),
        ]
    )
    assert _measure_kv_cache_bytes(v5_cache) == (5120, 2)

    # Transformers 4.x style: .key_cache / .value_cache lists
    v4_cache = SimpleNamespace(key_cache=[k_arr], value_cache=[v_arr])
    assert _measure_kv_cache_bytes(v4_cache) == (2560, 1)

    # Legacy tuple-of-tuples
    assert _measure_kv_cache_bytes(((k_arr, v_arr), (k_arr, v_arr))) == (5120, 2)


def test_verify_gpu_parity_summary_aggregation() -> None:
    from research.visual_memory.verify_gpu_parity import PARITY_COMPARISONS, summarize_parity_records

    recs = [
        {"comparison": "l2_inflight_prefix_vs_recompute", "max_abs_diff": 0.01, "mean_abs_diff": 0.005, "answer_match": True},
        {"comparison": "l2_inflight_prefix_vs_recompute", "max_abs_diff": 0.03, "mean_abs_diff": 0.015, "answer_match": True},
        {"comparison": "l2_append_vs_recompute", "max_abs_diff": 0.40, "mean_abs_diff": 0.20, "answer_match": False},
    ]
    agg = summarize_parity_records(recs, atol=0.05)
    by_c = {r["comparison"]: r for r in agg["comparisons"]}
    assert by_c["l2_inflight_prefix_vs_recompute"]["max_abs_diff"] == 0.03
    assert by_c["l2_inflight_prefix_vs_recompute"]["within_atol_rate"] == 1.0
    assert by_c["l2_inflight_prefix_vs_recompute"]["answer_match_rate"] == 1.0
    assert by_c["l2_append_vs_recompute"]["within_atol_rate"] == 0.0
    assert "`l2_inflight_prefix_vs_recompute`" in agg["markdown"]
    assert "|ΔLogit|" not in agg["markdown"]

    # Missing comparison groups or count < expected_count (2) must mark incomplete and fail overall acceptance
    assert by_c["native_vs_custom_full"]["status"] == "incomplete"
    assert by_c["l2_inflight_prefix_vs_recompute"]["status"] == "passed"
    assert by_c["l2_append_vs_recompute"]["status"] == "incomplete"
    assert agg["passed"] is False

    # All 3 strict comparisons passing + l2_append exceeding atol still passes overall
    all_pass_recs = [
        {"comparison": c, "max_abs_diff": 0.40 if c == "l2_append_vs_recompute" else 0.01, "mean_abs_diff": 0.01, "answer_match": c != "l2_append_vs_recompute"}
        for c in PARITY_COMPARISONS
    ]
    agg_pass = summarize_parity_records(all_pass_recs, atol=0.05, expected_count=1)
    assert agg_pass["passed"] is True
    assert {r["comparison"]: r["status"] for r in agg_pass["comparisons"]} == {
        "native_vs_custom_full": "passed",
        "l0_prefix_vs_recompute": "passed",
        "l2_inflight_prefix_vs_recompute": "passed",
        "l2_append_vs_recompute": "approximation",
    }

    # Strict comparison exceeding atol or containing NaN must fail
    fail_atol = [
        {"comparison": c, "max_abs_diff": 0.20 if c == "l0_prefix_vs_recompute" else 0.01, "mean_abs_diff": 0.01, "answer_match": True}
        for c in PARITY_COMPARISONS
    ]
    agg_fail_atol = summarize_parity_records(fail_atol, atol=0.05, expected_count=1)
    assert agg_fail_atol["passed"] is False
    assert {r["comparison"]: r["status"] for r in agg_fail_atol["comparisons"]}["l0_prefix_vs_recompute"] == "failed"

    fail_nan = [
        {"comparison": c, "max_abs_diff": float("nan") if c == "native_vs_custom_full" else 0.01, "mean_abs_diff": 0.01, "answer_match": True}
        for c in PARITY_COMPARISONS
    ]
    agg_fail_nan = summarize_parity_records(fail_nan, atol=0.05, expected_count=1)
    assert agg_fail_nan["passed"] is False
    assert {r["comparison"]: r["status"] for r in agg_fail_nan["comparisons"]}["native_vs_custom_full"] == "failed"


def test_verify_gpu_parity_stratified_selection() -> None:
    from research.visual_memory.verify_gpu_parity import _select_stratified_items

    items = [
        {"question_id": f"s{i}", "duration": "short"} for i in range(5)
    ] + [
        {"question_id": f"m{i}", "duration": "medium"} for i in range(4)
    ] + [
        {"question_id": f"l{i}", "duration": "long"} for i in range(3)
    ]
    picked = _select_stratified_items(items, 9)
    assert [x["question_id"] for x in picked] == ["s0", "m0", "l0", "s1", "m1", "l1", "s2", "m2", "l2"]
    assert _select_stratified_items(items, 0) == []


def test_path0_gate_audit_synthetic_and_cli(tmp_path: Path) -> None:
    from research.visual_memory.run_path0_diagnostics import main as path0_main

    main_rows = []
    abl_rows = []
    # 4 questions across 2 videos: 2 triggered (1 W->R, 1 R->W), 2 non-triggered
    specs = [
        ("v1", "q1", "A", "B", "A", 0.85, True, 0, 1),   # W->R
        ("v1", "q2", "B", "B", "C", 0.92, True, 1, 0),   # R->W
        ("v2", "q3", "C", "C", "C", 0.30, False, 1, 1),  # non-trig ok
        ("v2", "q4", "D", "A", "A", 0.60, False, 0, 0),  # non-trig wrong
    ]
    for vid, qid, ans, p1, p2, ent, trig, p1_ok, p2_ok in specs:
        main_rows.append(
            {
                "video_id": vid, "question_id": qid, "method": "DeconfoundedMemoryCompressor",
                "budget_ratio": 0.2, "answer": ans, "pass1_pred": p1, "pred": p2,
                "correct": p2_ok, "pass1_entropy": ent, "external_pass2_triggered": trig,
            }
        )
        main_rows.append(
            {
                "video_id": vid, "question_id": qid, "method": "Deconfounded_AppendRecall",
                "budget_ratio": 0.2, "answer": ans, "pass1_pred": p1, "pred": p2,
                "correct": p2_ok, "pass1_entropy": ent, "external_pass2_triggered": trig,
            }
        )
        for m in ("Ablation_wo_UncRecall", "Ablation_Fixed15", "Ablation_RandomRecall"):
            abl_rows.append(
                {
                    "video_id": vid, "question_id": qid, "method": m,
                    "budget_ratio": 0.2, "answer": ans, "pass1_pred": p1, "pred": p1,
                    "correct": p1_ok, "pass1_entropy": ent, "external_pass2_triggered": False,
                }
            )

    p_main = tmp_path / "main.jsonl"
    p_abl = tmp_path / "abl.jsonl"
    p_main.write_text("\n".join(json.dumps(r) for r in main_rows) + "\n", encoding="utf-8")
    p_abl.write_text("\n".join(json.dumps(r) for r in abl_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "gate_out"
    rc = path0_main([
        "--tasks", "gate_audit",
        "--run7-main", str(p_main),
        "--run7-ablation", str(p_abl),
        "--out-dir", str(out_dir),
        "--n-seeds", "5",
    ])
    assert rc == 0
    report = json.loads((out_dir / "gate_audit.json").read_text(encoding="utf-8"))
    assert report["strict_l2"]["triggered"] == 2
    assert report["strict_l2"]["wrong_to_right"] == 1
    assert report["strict_l2"]["right_to_wrong"] == 1
    assert report["strict_l2"]["net_gain"] == 0
    assert report["matched_k_random_simulation"]["matched_k"] == 2
    assert (out_dir / "GATE_AUDIT.md").is_file()


def test_prepare_videomme_include_manifest_whitelist(tmp_path: Path) -> None:
    from PIL import Image
    from research.visual_memory.prepare_videomme import build_manifest

    video_dir = tmp_path / "videos"
    frames_dir = tmp_path / "frames"
    video_dir.mkdir()
    for vid in ("v_keep", "v_drop"):
        (video_dir / f"{vid}.mp4").write_bytes(b"mp4")
        fdir = frames_dir / f"{vid}_f2_s32"
        fdir.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (32, 32)).save(fdir / f"frame_{i:03d}.jpg")

    meta_path = tmp_path / "meta.jsonl"
    rows = [
        {"question_id": "q1", "videoID": "v_keep", "duration": "long", "question": "Q1?", "options": ["A", "B", "C", "D"], "answer": "A"},
        {"question_id": "q2", "videoID": "v_drop", "duration": "long", "question": "Q2?", "options": ["A", "B", "C", "D"], "answer": "B"},
    ]
    meta_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    inc_path = tmp_path / "include.jsonl"
    inc_path.write_text(json.dumps({"videoID": "v_keep", "video_id": "v_drop"}) + "\n", encoding="utf-8")

    out_manifest = tmp_path / "included.jsonl"
    written = build_manifest(
        video_dir=video_dir,
        frames_dir=frames_dir,
        out_manifest=out_manifest,
        parquet_path=meta_path,
        duration="long",
        num_frames=2,
        frame_size=32,
        include_manifests=[inc_path],
    )
    assert written == 1
    out_rows = [json.loads(l) for l in out_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["video_id"] for r in out_rows] == ["v_keep"]


def test_streaming_zero_probe_budget_and_strict_prefix_causality() -> None:
    from research.visual_memory.run_probes import select_streaming_zero_probe

    rng = np.random.default_rng(123)
    # 6 frames x 4 tokens = 24 tokens
    vis_a = rng.normal(size=(24, 16)).astype(np.float32)
    ts = np.repeat(np.arange(6, dtype=np.float32), 4)

    kept = select_streaming_zero_probe(vis_a, ts, budget=6)
    assert kept.shape == (6,)
    assert np.all(np.diff(kept) > 0)
    assert int(kept.min()) >= 0 and int(kept.max()) < 24

    # Compare actual intermediate buffers from complete runs with different suffixes.
    from unittest.mock import patch
    from research.visual_memory import run_probes

    evict = run_probes._evict_streaming_buffer_np
    def prefix_trace(features):
        trace = []
        def capture(indices, units, scores, frames, budget, **kwargs):
            state = evict(indices, units, scores, frames, budget, **kwargs)
            if frames.max() <= 2:
                trace.append(tuple(arr.copy() for arr in state))
            return state
        with patch.object(run_probes, "_evict_streaming_buffer_np", capture):
            select_streaming_zero_probe(features, ts, budget=6)
        return trace

    vis_b = vis_a.copy()
    vis_b[12:] = rng.normal(size=(12, 16)).astype(np.float32)
    original, perturbed = prefix_trace(vis_a), prefix_trace(vis_b)
    assert len(original) == len(perturbed) == 2
    for state_a, state_b in zip(original, perturbed):
        for arr_a, arr_b in zip(state_a, state_b):
            np.testing.assert_array_equal(arr_a, arr_b)

    # 10-frame identical static video (20 tokens/frame, budget=40): frame 0 must NOT hog half the buffer,
    # and every frame 0..9 must retain >= 1 anchor token.
    static_vis = np.tile(np.array([[1.0] + [0.0] * 15], dtype=np.float32), (200, 1))
    static_ts = np.repeat(np.arange(10, dtype=np.float32), 20)
    kept_static = select_streaming_zero_probe(static_vis, static_ts, budget=40)
    assert kept_static.shape == (40,)
    counts_per_frame = np.bincount(static_ts[kept_static].astype(int), minlength=10)
    assert int(counts_per_frame[0]) < 10
    assert np.all(counts_per_frame >= 1)

    # Torch tensor path (when torch is installed, e.g. on AutoDL) must match NumPy path identically
    try:
        import torch

        assert np.array_equal(kept, select_streaming_zero_probe(torch.from_numpy(vis_a), ts, budget=6))
        assert np.array_equal(kept_static, select_streaming_zero_probe(torch.from_numpy(static_vis), static_ts, budget=40))
    except ImportError:
        pass


def test_probe2_adaptive_summary_and_wallclock_formula() -> None:
    from research.visual_memory.run_probes import summarize_probe2_adaptive

    # 4 questions across 2 videos; low=16f, ref=48f, high=128f
    # q1, q2 have high entropy >= 0.85 and flip 0->1 at 128f
    # q3, q4 have low entropy < 0.85 and stay 1 at 16f
    records_by_frames = {
        16: [
            {"video_id": "v1", "question_id": "q1", "answer": "A", "pred": "B", "correct": 0, "vlm_entropy": 0.90, "wall_ms": 100.0},
            {"video_id": "v1", "question_id": "q2", "answer": "A", "pred": "B", "correct": 0, "vlm_entropy": 0.88, "wall_ms": 100.0},
            {"video_id": "v2", "question_id": "q3", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.30, "wall_ms": 100.0},
            {"video_id": "v2", "question_id": "q4", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.40, "wall_ms": 100.0},
        ],
        48: [
            {"video_id": "v1", "question_id": "q1", "answer": "A", "pred": "B", "correct": 0, "vlm_entropy": 0.60, "wall_ms": 300.0},
            {"video_id": "v1", "question_id": "q2", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.50, "wall_ms": 300.0},
            {"video_id": "v2", "question_id": "q3", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.25, "wall_ms": 300.0},
            {"video_id": "v2", "question_id": "q4", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.30, "wall_ms": 300.0},
        ],
        128: [
            {"video_id": "v1", "question_id": "q1", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.20, "wall_ms": 700.0},
            {"video_id": "v1", "question_id": "q2", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.20, "wall_ms": 700.0},
            {"video_id": "v2", "question_id": "q3", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.20, "wall_ms": 700.0},
            {"video_id": "v2", "question_id": "q4", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.20, "wall_ms": 700.0},
        ],
    }
    res = summarize_probe2_adaptive(
        records_by_frames,
        thresholds=(0.85,),
        pairs=((16, 128),),
        ref_frames=(48,),
        n_seeds=10,
        seed=42,
    )
    sp = {r["num_frames"]: r for r in res["single_pass"]}
    assert sp[16]["accuracy"] == 0.5
    assert sp[48]["accuracy"] == 0.75
    assert sp[128]["accuracy"] == 1.0

    ad = res["adaptive"][0]
    assert ad["triggered"] == 2
    assert ad["accuracy"] == 1.0
    assert ad["wrong_to_right"] == 2 and ad["right_to_wrong"] == 0
    # mean_wall_ms = mean([100+700, 100+700, 100, 100]) = 450.0
    assert abs(ad["mean_wall_ms"] - 450.0) < 1e-6
    assert abs(ad["avg_frames"] - (16.0 + 0.5 * 128.0)) < 1e-6
    assert ad["vs_single_pass"]["48f"]["wall_diff_ms"] == 150.0


def test_probe2_resolution_summary_and_wallclock_formula() -> None:
    from research.visual_memory.run_probes import summarize_probe2_resolution

    records_by_res = {
        280: [
            {"video_id": "v1", "question_id": "q1", "answer": "A", "pred": "B", "correct": 0, "vlm_entropy": 0.90, "wall_ms": 200.0, "visual_tokens": 1920},
            {"video_id": "v1", "question_id": "q2", "answer": "A", "pred": "B", "correct": 0, "vlm_entropy": 0.88, "wall_ms": 200.0, "visual_tokens": 1920},
            {"video_id": "v2", "question_id": "q3", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.30, "wall_ms": 200.0, "visual_tokens": 1920},
            {"video_id": "v2", "question_id": "q4", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.40, "wall_ms": 200.0, "visual_tokens": 1920},
        ],
        392: [
            {"video_id": "v1", "question_id": "q1", "answer": "A", "pred": "B", "correct": 0, "vlm_entropy": 0.60, "wall_ms": 450.0, "visual_tokens": 3840},
            {"video_id": "v1", "question_id": "q2", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.50, "wall_ms": 450.0, "visual_tokens": 3840},
            {"video_id": "v2", "question_id": "q3", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.25, "wall_ms": 450.0, "visual_tokens": 3840},
            {"video_id": "v2", "question_id": "q4", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.30, "wall_ms": 450.0, "visual_tokens": 3840},
        ],
        560: [
            {"video_id": "v1", "question_id": "q1", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.20, "wall_ms": 900.0, "visual_tokens": 7680},
            {"video_id": "v1", "question_id": "q2", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.20, "wall_ms": 900.0, "visual_tokens": 7680},
            {"video_id": "v2", "question_id": "q3", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.20, "wall_ms": 900.0, "visual_tokens": 7680},
            {"video_id": "v2", "question_id": "q4", "answer": "A", "pred": "A", "correct": 1, "vlm_entropy": 0.20, "wall_ms": 900.0, "visual_tokens": 7680},
        ],
    }
    res = summarize_probe2_resolution(
        records_by_res,
        thresholds=(0.85,),
        low_res=280,
        high_res=560,
        ref_res=(392, 560),
        n_seeds=10,
        seed=42,
    )
    sp = {r["frame_size"]: r for r in res["single_pass"]}
    assert sp[280]["accuracy"] == 0.5
    assert sp[392]["accuracy"] == 0.75
    assert sp[560]["accuracy"] == 1.0

    ad = res["adaptive"][0]
    assert ad["route"] == "280px->560px"
    assert ad["triggered"] == 2
    assert ad["accuracy"] == 1.0
    assert ad["wrong_to_right"] == 2 and ad["right_to_wrong"] == 0
    # mean_wall_ms = mean([200+900, 200+900, 200, 200]) = 650.0
    assert abs(ad["mean_wall_ms"] - 650.0) < 1e-6
    assert abs(ad["mean_total_vis_tokens"] - 5760.0) < 1e-6
    assert ad["vs_single_pass"]["392px"]["wall_diff_ms"] == 200.0
    assert ad["vs_single_pass"]["560px"]["wall_diff_ms"] == -250.0


def test_probe_pair_integrity():
    import pytest
    from research.visual_memory.run_probes import summarize_probe2_adaptive

    a = dict(video_id="v", question_id="q1", pred="A", answer="A", correct=1, wall_ms=1, vlm_entropy=0.2)
    b = dict(a, question_id="q2")
    for changed, message in [
        ([a], "mismatched question"),
        ([a, b, b], "duplicate"),
        ([dict(a, pred="B"), b], "stored score"),
        ([dict(a, answer="B", pred="B"), b], "conflicting answer"),
    ]:
        with pytest.raises(ValueError, match=message):
            summarize_probe2_adaptive({16: [a, b], 32: changed})
    assert summarize_probe2_adaptive({16: [a, b], 32: [b, a]}, pairs=())["num_questions"] == 2


def test_streaming_balance_boundary_ablations_and_online_buffer() -> None:
    from research.visual_memory.run_probes import StreamingVisualMemoryBuffer, select_streaming_zero_probe

    static_vis = np.tile(np.array([[1.0] + [0.0] * 15], dtype=np.float32), (200, 1))
    static_ts = np.repeat(np.arange(10, dtype=np.float32), 20)

    # Default (decay=1.0, balanced tie-break): neither head nor tail frames dominate.
    kept = select_streaming_zero_probe(static_vis, static_ts, budget=40)
    counts = np.bincount(static_ts[kept].astype(int), minlength=10)
    assert counts.min() >= 3 and counts.max() <= 5

    # Legacy configuration reproduces the documented tail-domination (#47) for the ablation.
    legacy = select_streaming_zero_probe(static_vis, static_ts, budget=40, decay=0.98, balanced_tie_break=False)
    legacy_counts = np.bincount(static_ts[legacy].astype(int), minlength=10)
    assert legacy_counts[-2:].sum() > 25

    # capacity < number of frames: exactly `budget` unique tokens from distinct frames.
    rng = np.random.default_rng(7)
    vis = rng.normal(size=(40, 8)).astype(np.float32)
    ts = np.repeat(np.arange(10, dtype=np.float32), 4)
    small = select_streaming_zero_probe(vis, ts, budget=6)
    assert small.shape == (6,) and np.all(np.diff(small) > 0)
    assert np.unique(ts[small]).size == 6

    # Each single-variable switch keeps the budget invariant.
    for kw in (
        {"use_intra_frame_dedup": False},
        {"use_frame_anchor": False},
        {"use_neutral_frame0": False},
        {"decay": 0.98, "balanced_tie_break": False},
    ):
        out = select_streaming_zero_probe(vis, ts, budget=12, **kw)
        assert out.shape == (12,) and np.all(np.diff(out) > 0), kw

    # Online buffer: bounded after every frame and strictly prefix-causal, incl. kept raw features.
    seq_a = rng.normal(size=(6, 4, 8)).astype(np.float32)
    seq_b = seq_a.copy()
    seq_b[3:] = rng.normal(size=(3, 4, 8)).astype(np.float32)
    buf_a, buf_b = StreamingVisualMemoryBuffer(capacity=6), StreamingVisualMemoryBuffer(capacity=6)
    for fid in range(6):
        buf_a.ingest_frame(seq_a[fid], fid, store_features=True)
        buf_b.ingest_frame(seq_b[fid], fid, store_features=True)
        assert buf_a.size <= 6 and buf_b.size <= 6
        if fid < 3:
            for name in ("buf_indices", "buf_scores", "buf_frames", "buf_slots", "buf_features"):
                np.testing.assert_array_equal(getattr(buf_a, name), getattr(buf_b, name))
    # Kept features correspond exactly to the original rows of the kept global indices.
    flat_a = seq_a.reshape(-1, 8)
    np.testing.assert_array_equal(buf_a.get_features(), flat_a[buf_a.buf_indices])

    with pytest.raises(ValueError, match="store_features"):
        buf_a.ingest_frame(seq_a[0], 6)
    small_static = select_streaming_zero_probe(static_vis, static_ts, budget=6)
    np.testing.assert_array_equal(static_ts[small_static], np.arange(6))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_streaming_torch_parity(device):
    from research.visual_memory.run_probes import select_streaming_zero_probe

    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    vis = np.random.default_rng(7).normal(size=(40, 8)).astype(np.float32)
    ts = np.repeat(np.arange(10), 4)
    static_vis = np.tile(np.array([[1., 0.]], dtype=np.float32), (200, 1))
    static_ts = np.repeat(np.arange(10), 20)
    for features, stamps, budget in ((vis, ts, 6), (static_vis, static_ts, 40), (vis, ts, 12)):
        for kw in ({}, {"decay": 0.98, "balanced_tie_break": False}, {"use_frame_anchor": False}):
            np.testing.assert_array_equal(
                select_streaming_zero_probe(features, stamps, budget, **kw),
                select_streaming_zero_probe(torch.from_numpy(features).to(device), stamps, budget, **kw),
            )


def test_probe1_summary_with_full_baseline_and_streaming_ablations() -> None:
    from research.visual_memory.run_probes import summarize_probe1_results

    def rows(method, budget, preds, extra=None):
        out = []
        for i, pred in enumerate(preds):
            r = {
                "video_id": f"v{i // 2}", "question_id": f"q{i}", "method": method, "budget_ratio": budget,
                "answer": "A", "pred": pred, "correct": int(pred == "A"), "wall_ms": 10.0,
                "kept_visual_tokens": 5, "kv_mib": 1.0,
            }
            r.update(extra or {})
            out.append(r)
        return out

    preds = ["A", "A", "B", "A"]
    core = []
    for b in (0.125, 0.25):
        core += rows("UniformTemporalPruner", b, ["A", "B", "B", "A"])
        core += rows("StreamingZeroProbe", b, preds, {"select_ms": 4.0, "decode_ms": 6.0})
        core += rows("FastV", b, ["B", "A", "B", "A"], {"fastv_attn_fallback": False})
    with pytest.raises(ValueError, match="FastV"):
        summarize_probe1_results([r for r in core if r["method"] != "FastV"], budgets=(0.125, 0.25))
    legacy = summarize_probe1_results(core, budgets=(0.125, 0.25))
    assert not any(c["comparison"].endswith("FullMemoryBaseline") for c in legacy["comparisons"])

    extra = rows("FullMemoryBaseline", 1.0, ["A", "A", "A", "A"])
    for b in (0.125, 0.25):
        extra += rows("Streaming_wo_Anchor", b, ["A", "B", "B", "A"])
    full = summarize_probe1_results(core + extra, budgets=(0.125, 0.25))
    names = {c["comparison"] for c in full["comparisons"]}
    assert {"StreamingZeroProbe_vs_FullMemoryBaseline", "StreamingZeroProbe_vs_Streaming_wo_Anchor"} <= names
    zp = [r for r in full["per_budget"] if r["method"] == "StreamingZeroProbe"][0]
    assert zp["mean_select_ms"] == 4.0 and zp["mean_decode_ms"] == 6.0


def test_chunked_vision_prefix_ids_and_online_cli_flags() -> None:
    from research.visual_memory.cloud_vlm import build_keep_mask_from_visual_indices
    from research.visual_memory.run_probes import _build_chunked_vision_prefix_ids, parse_args

    # Prefix=[10, 11], 3 frames with [2, 3, 2] visual tokens; vs=100, img=101, ve=102; suffix=[20, 21]
    prefix = _build_chunked_vision_prefix_ids([10, 11], [2, 3, 2], vision_start_id=100, image_token_id=101, vision_end_id=102)
    assert prefix == [10, 11, 100, 101, 101, 102, 100, 101, 101, 101, 102, 100, 101, 101, 102]
    full_ids = np.array(prefix + [20, 21], dtype=np.int64)
    vmask = full_ids == 101
    assert int(vmask.sum()) == 7

    kept_idx = np.array([0, 3, 6], dtype=np.int64)
    k_mask = build_keep_mask_from_visual_indices(vmask, kept_idx)
    kept_ids = full_ids[k_mask]
    assert int(np.sum(kept_ids == 101)) == 3
    assert kept_ids[:2].tolist() == [10, 11] and kept_ids[-2:].tolist() == [20, 21]

    args = parse_args([
        "--probe", "1", "--manifest", "m.jsonl", "--model", "qwen", "--out-dir", "out",
        "--stream-chunk-frames", "8", "--fixed-capacities", "1900", "--include-online-full",
    ])
    assert args.stream_chunk_frames == 8 and args.fixed_capacities == "1900" and args.include_online_full is True

def test_online_probe_isolated_settings_cache_and_full_oom(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from research.visual_memory import run_probes as probes

    torch = pytest.importorskip("torch")
    frames = []
    for index in range(2):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (8, 8)).save(path)
        frames.append(str(path))
    rows = [dict(video_id="v", question_id=str(i), duration="long", frame_paths=frames,
                 question="Which?", options=list("ABCD"), answer="A") for i in range(2)]
    manifest = tmp_path / "input.jsonl"
    def save():
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    save()

    class Inputs(dict):
        def to(self, device):
            return Inputs({k: v.to(device) for k, v in self.items()})

    class Processor:
        tokenizer = property(lambda self: self)

        def encode(self, text, add_special_tokens):
            return [0] if text == "prefix" else [0, 4]

        def convert_tokens_to_ids(self, token):
            return {"<|vision_start|>": 1, "<|vision_end|>": 3}[token]

        def apply_chat_template(self, messages, **kwargs):
            return "prefix" + messages[0]["content"][-1]["text"]

        def image_processor(self, images, return_tensors):
            return Inputs(pixel_values=torch.ones(len(images), 4),
                          image_grid_thw=torch.ones(len(images), 3, dtype=torch.long))

        def __call__(self, text, images, **kwargs):
            result = self.image_processor(images, "pt")
            ids = torch.tensor([[0] + [1, 2, 3] * len(images) + [4]])
            return Inputs(result, input_ids=ids, attention_mask=torch.ones_like(ids))

    def language_model(inputs_embeds, **kwargs):
        return SimpleNamespace(last_hidden_state=inputs_embeds)

    model = torch.nn.Linear(4, 4)
    model.device = torch.device("cpu")
    model.config = SimpleNamespace()
    calls = []
    def encode(pixels, grid):
        calls.append(len(pixels))
        if calls.count(2) == 1 and len(pixels) == 2:
            raise torch.cuda.OutOfMemoryError("synthetic Full request")
        return pixels

    model.get_image_features = encode
    submods = dict(embed_tokens=torch.nn.Embedding(5, 4), language_model=language_model,
                   lm_head=torch.nn.Identity(), get_rope_index=None)
    monkeypatch.setattr(probes, "_load_qwen_model", lambda *args: (Processor(), model, submods,
                        dict(zip("ABCD", range(4))), 2, 1))
    args = dict(manifest_path=manifest, model_name="fixture", out_dir=tmp_path / "out",
                chunk_frames=1, include_full=True)
    summary = probes.run_probe1_streaming_online(**args, budget_grid=(0.5, 1.0))
    assert [r["oom_count"] for r in summary["rows"]] == [0, 0, 1]
    assert calls == [1, 1, 1, 1, 2, 2]
    pred = [json.loads(l) for l in (args["out_dir"] / "probe1_online_predictions.jsonl").read_text().splitlines()]
    assert [r["cache_hit"] for r in pred] == [False, True, False, True, False, False]
    assert pred[3]["option_logits"] == pred[5]["option_logits"]
    assert pred[0]["decoder_tokens"] + 1 == pred[2]["decoder_tokens"]
    for capacities in ([0], [1, 1]):
        with pytest.raises(ValueError, match="fixed_capacities"):
            probes.run_probe1_streaming_online(**args, fixed_capacities=capacities)
    rows[1]["frame_paths"] = frames[::-1]
    save()
    with pytest.raises(ValueError, match="Conflicting ordered frames"):
        probes.run_probe1_streaming_online(**args)
