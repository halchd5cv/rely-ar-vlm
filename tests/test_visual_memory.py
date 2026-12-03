"""Unit and end-to-end dry-run tests for Direction 3 visual memory compression."""

from __future__ import annotations

import json
from pathlib import Path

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
