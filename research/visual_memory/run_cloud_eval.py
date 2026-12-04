"""Unified evaluation CLI for Direction 3: dry-run simulation and cloud VLM hooks.

Usage:
    # Local zero-GPU verification across 30 independent long-horizon trajectories:
    .venv\\Scripts\\python.exe research\\visual_memory\\run_cloud_eval.py \\
        --mode dry-run --out-dir research\\results\\visual_memory_dryrun

    # Cloud GPU evaluation on real VLM checkpoints (lazy torch/transformers import):
    python research/visual_memory/run_cloud_eval.py \\
        --mode cloud --model Qwen/Qwen2.5-VL-7B-Instruct \\
        --benchmark videomme --budget-ratio 0.2 --data-root /root/autodl-tmp/datasets
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Allow running directly via `python research/visual_memory/run_cloud_eval.py`.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.compressor import (  # noqa: E402
    AttentionTopKPruner,
    DeconfoundedMemoryCompressor,
    FullMemoryBaseline,
    MemoryTokenBatch,
    SimilarityMergePruner,
    UniformTemporalPruner,
)
from research.visual_memory.metrics import (  # noqa: E402
    compute_auabc,
    compute_pareto_summary,
    estimate_prefill_flops_reduction,
    exact_mcnemar_pvalue,
    grouped_paired_bootstrap,
)


@dataclass
class SimulatedEpisode:
    """Synthetic long-horizon trajectory with static background clutter + sparse evidence."""

    episode_id: str
    group_id: str
    batch: MemoryTokenBatch
    query_embedding: np.ndarray
    target_evidence_proto: np.ndarray
    decoy_proto: np.ndarray


def generate_synthetic_episodes(
    num_episodes: int = 30,
    num_groups: int = 15,
    steps: int = 16,
    tokens_per_step: int = 12,
    dim: int = 64,
    seed: int = 2026,
) -> list[SimulatedEpisode]:
    """Generates deterministic long-horizon episodes mimicking GUI/Video clutter.

    Each episode contains:
      - Persistent static UI/background tokens repeated across steps with high
        forward attention sinks (misleading AttentionTopKPruner).
      - Sparse changing evidence tokens on 2 key timestamps matching the query and
        carrying higher action/region grounding weights.
      - An irrelevant decoy object appearing with medium attention on another step.
    """
    rng = np.random.default_rng(seed)
    episodes: list[SimulatedEpisode] = []

    for idx in range(num_episodes):
        group_id = f"traj-{idx % num_groups:02d}"
        static_bg = rng.normal(size=(4, dim)).astype(np.float32)
        target_proto = rng.normal(size=(dim,)).astype(np.float32)
        target_proto /= np.linalg.norm(target_proto)
        decoy_proto = rng.normal(size=(dim,)).astype(np.float32)
        decoy_proto /= np.linalg.norm(decoy_proto)

        # Query is aligned with target_proto plus slight domain shift noise.
        query = target_proto + 0.12 * rng.normal(size=(dim,)).astype(np.float32)
        query /= np.linalg.norm(query)

        ev_steps = sorted(rng.choice(np.arange(1, steps), size=2, replace=False).tolist())
        decoy_step = int(rng.choice([s for s in range(steps) if s not in ev_steps]))

        tokens_list: list[np.ndarray] = []
        ts_list: list[float] = []
        attn_list: list[float] = []
        act_list: list[float] = []
        ev_list: list[bool] = []

        for step in range(steps):
            for t_idx in range(tokens_per_step):
                if t_idx < 7:
                    # Static repetitive background/chrome tokens with attention sink bias.
                    base = static_bg[t_idx % 4]
                    vec = base + 0.02 * rng.normal(size=(dim,)).astype(np.float32)
                    attn = float(rng.uniform(0.65, 0.98))
                    act = float(rng.uniform(0.02, 0.15))
                    is_ev = False
                elif step in ev_steps and t_idx in (7, 8):
                    # Sparse ground-truth evidence tokens (e.g. receipt amount / key frame).
                    vec = target_proto + 0.08 * rng.normal(size=(dim,)).astype(np.float32)
                    attn = float(rng.uniform(0.45, 0.72))
                    act = float(rng.uniform(0.80, 0.99))
                    is_ev = True
                elif step == decoy_step and t_idx == 9:
                    # Visual decoy with distracting attention.
                    vec = decoy_proto + 0.05 * rng.normal(size=(dim,)).astype(np.float32)
                    attn = float(rng.uniform(0.75, 0.92))
                    act = float(rng.uniform(0.15, 0.35))
                    is_ev = False
                else:
                    # Benign transient mid-ground clutter.
                    vec = rng.normal(size=(dim,)).astype(np.float32)
                    attn = float(rng.uniform(0.10, 0.45))
                    act = float(rng.uniform(0.05, 0.30))
                    is_ev = False

                tokens_list.append(vec)
                ts_list.append(float(step))
                attn_list.append(attn)
                act_list.append(act)
                ev_list.append(is_ev)

        batch = MemoryTokenBatch(
            tokens=np.stack(tokens_list, axis=0),
            timestamps=np.asarray(ts_list, dtype=np.float32),
            attention_scores=np.asarray(attn_list, dtype=np.float32),
            action_weights=np.asarray(act_list, dtype=np.float32),
            token_ids=np.arange(len(tokens_list), dtype=np.int64),
            is_evidence=np.asarray(ev_list, dtype=bool),
        )
        episodes.append(
            SimulatedEpisode(
                episode_id=f"ep-{idx:03d}",
                group_id=group_id,
                batch=batch,
                query_embedding=query,
                target_evidence_proto=target_proto,
                decoy_proto=decoy_proto,
            )
        )
    return episodes


def _evaluate_episode_success(
    ep: SimulatedEpisode,
    compressed_tokens: np.ndarray,
) -> float:
    """Simulates downstream VLM reader success under attention dilution.

    A reader succeeds when compressed tokens preserve sufficient signal aligned
    with the query/evidence prototype relative to background & decoy noise.
    """
    if compressed_tokens.shape[0] == 0:
        return 0.0
    norms = np.linalg.norm(compressed_tokens, axis=1, keepdims=True)
    unit = compressed_tokens / np.maximum(norms, 1e-8)
    q_sims = np.dot(unit, ep.query_embedding)
    weights = np.exp((q_sims - np.max(q_sims)) / 0.12)
    weights /= np.maximum(np.sum(weights), 1e-12)
    pooled = np.sum(unit * weights[:, None], axis=0)
    pooled /= max(float(np.linalg.norm(pooled)), 1e-8)

    target_score = float(np.dot(pooled, ep.target_evidence_proto))
    decoy_score = float(np.dot(pooled, ep.decoy_proto))
    # Mild context dilution penalty when excessive redundant tokens remain.
    dilution = 0.0012 * compressed_tokens.shape[0]
    margin = target_score - max(decoy_score, 0.15) - dilution
    return 1.0 if margin > 0.22 else 0.0


def build_method_registry() -> dict[str, Any]:
    """Returns all baseline and ablation compressors in standard evaluation order."""
    return {
        "FullMemoryBaseline": FullMemoryBaseline(),
        "UniformTemporalPruner": UniformTemporalPruner(),
        "AttentionTopKPruner": AttentionTopKPruner(),
        "SimilarityMergePruner": SimilarityMergePruner(merge_threshold=0.90),
        "DeconfoundedMemoryCompressor": DeconfoundedMemoryCompressor(),
        "Ablation_wo_QueryRel": DeconfoundedMemoryCompressor(use_query_relevance=False),
        "Ablation_wo_Redundancy": DeconfoundedMemoryCompressor(use_redundancy_suppression=False),
        "Ablation_wo_ActionPrior": DeconfoundedMemoryCompressor(use_action_grounding=False),
        "Ablation_wo_UncRecall": DeconfoundedMemoryCompressor(use_uncertainty_recall=False),
    }


def run_dry_run(
    out_dir: Path,
    budget_ratios: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50),
    primary_ratio: float = 0.20,
    num_episodes: int = 30,
) -> dict[str, Any]:
    """Runs deterministic multi-budget dry-run benchmark and writes summary artifacts."""
    from research.visual_memory.cloud_vlm import _validate_budgets

    _validate_budgets(budget_ratios, primary_ratio)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = generate_synthetic_episodes(num_episodes=num_episodes)
    registry = build_method_registry()

    per_method_curves: dict[str, dict[float, list[float]]] = {
        name: {r: [] for r in budget_ratios} for name in registry
    }
    primary_records: list[dict[str, Any]] = []
    primary_outcomes: dict[str, list[float]] = {}
    group_ids = [ep.group_id for ep in episodes]

    for name, compressor in registry.items():
        for ratio in budget_ratios:
            for ep in episodes:
                n_tokens = ep.batch.tokens.shape[0]
                budget = max(1, int(round(n_tokens * ratio)))
                res = compressor.compress(
                    ep.batch,
                    query_embedding=ep.query_embedding,
                    budget=budget,
                )
                sr = _evaluate_episode_success(ep, res.compressed_tokens)
                per_method_curves[name][ratio].append(sr)

        # Evaluate detailed 3D metrics at primary_ratio
        srs: list[float] = []
        recalls: list[float] = []
        comp_ratios: list[float] = []
        kv_savings: list[float] = []
        flops_reds: list[float] = []
        recall_flags: list[bool] = []
        elapsed_ms: list[float] = []

        for ep in episodes:
            n_tokens = ep.batch.tokens.shape[0]
            budget = max(1, int(round(n_tokens * primary_ratio)))
            t0 = time.perf_counter()
            res = compressor.compress(
                ep.batch,
                query_embedding=ep.query_embedding,
                budget=budget,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            elapsed_ms.append(dt_ms)
            srs.append(_evaluate_episode_success(ep, res.compressed_tokens))
            recalls.append(res.evidence_recall if res.evidence_recall is not None else 0.0)
            comp_ratios.append(res.compression_ratio)
            kv_savings.append(res.kv_saving_ratio)
            flops_reds.append(estimate_prefill_flops_reduction(res.original_count, res.kept_count))
            recall_flags.append(res.recall_triggered)

        primary_outcomes[name] = srs
        auabc: float | None
        if name == "FullMemoryBaseline":
            auabc = None
        else:
            auabc = compute_auabc(
                list(budget_ratios),
                [float(np.mean(per_method_curves[name][r])) for r in budget_ratios],
            )
        mean_comp = float(np.mean(comp_ratios))
        # Effective speedup model: quadratic prefill + linear decode savings bounded cleanly.
        kept_frac = max(1.0 - mean_comp, 0.05)
        est_speedup = float(1.0 / (0.25 + 0.75 * kept_frac))
        primary_records.append(
            {
                "method": name,
                "budget_ratio": primary_ratio,
                "accuracy": float(np.mean(srs)),
                "evidence_recall": float(np.mean(recalls)),
                "compression_ratio": mean_comp,
                "kv_saving_ratio": float(np.mean(kv_savings)),
                "prefill_flops_reduction": float(np.mean(flops_reds)),
                "speedup": est_speedup,
                "auabc": auabc,
                "recall_trigger_rate": float(np.mean(recall_flags)),
                "compressor_overhead_ms": float(np.mean(elapsed_ms)),
            }
        )

    pareto_records = compute_pareto_summary(primary_records)

    # Paired statistical tests against key baselines at primary_ratio
    stats_comparisons: dict[str, Any] = {}
    ours = primary_outcomes["DeconfoundedMemoryCompressor"]
    for baseline_name in [
        "FullMemoryBaseline",
        "UniformTemporalPruner",
        "AttentionTopKPruner",
        "SimilarityMergePruner",
    ]:
        base = primary_outcomes[baseline_name]
        stats_comparisons[f"Deconfounded_vs_{baseline_name}"] = {
            "bootstrap": grouped_paired_bootstrap(group_ids, ours, base, n_boot=2000, seed=42),
            "mcnemar": exact_mcnemar_pvalue([x > 0.5 for x in ours], [x > 0.5 for x in base]),
        }

    summary = {
        "mode": "dry-run",
        "num_episodes": num_episodes,
        "primary_budget_ratio": primary_ratio,
        "budget_ratios": list(budget_ratios),
        "methods": pareto_records,
        "paired_statistics": stats_comparisons,
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    md_lines = [
        "# Visual Memory Compression Dry-Run Benchmark Report",
        "",
        f"- Episodes: `{num_episodes}` (grouped across `{len(set(group_ids))}` trajectories)",
        f"- Primary Budget Ratio: `{primary_ratio:.0%}`",
        f"- Multi-Budget AUABC Grid: `{list(budget_ratios)}`",
        "",
        "## 1. Main Comparison & Ablations (Primary Budget)",
        "",
        "| Method | Success Rate ↑ | Evidence Recall ↑ | Token Comp. ↑ | FLOPs Red. ↑ | Est. Speedup ↑ | AUABC ↑ | Pareto |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in pareto_records:
        star = "YES" if r["is_pareto_optimal"] else "-"
        auabc_str = "-" if r["auabc"] is None else f"{r['auabc']:.3f}"
        md_lines.append(
            f"| `{r['method']}` | {r['accuracy']:.3f} | {r['evidence_recall']:.3f} | "
            f"{r['compression_ratio']:.1%} | {r['prefill_flops_reduction']:.1%} | "
            f"{r['speedup']:.2f}x | {auabc_str} | {star} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Trajectory-Grouped Paired Significance (vs Baselines)",
            "",
            "| Comparison | Mean ΔSR | 95% Bootstrap CI | McNemar p-value |",
            "|---|---:|---|---:|",
        ]
    )
    for cname, cval in stats_comparisons.items():
        bs = cval["bootstrap"]
        mc = cval["mcnemar"]
        md_lines.append(
            f"| `{cname}` | {bs['mean_delta']:+.3f} | "
            f"[{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}] | {mc['p_value']:.4f} |"
        )

    (out_dir / "RESULTS.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def run_cloud_eval(args: argparse.Namespace) -> None:
    """Cloud GPU execution entry point dispatching by benchmark."""
    if args.benchmark != "videomme":
        raise NotImplementedError(
            f"Benchmark '{args.benchmark}' is not wired yet; currently supported: 'videomme'."
        )

    from research.visual_memory.cloud_vlm import run_videomme_cloud_eval

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else Path(args.data_root) / "videomme_long.jsonl"
    )
    budget_grid = tuple(float(x.strip()) for x in args.budget_grid.split(",") if x.strip())
    method_names = [x.strip() for x in args.methods.split(",") if x.strip()] if args.methods else None

    summary = run_videomme_cloud_eval(
        manifest_path=manifest_path,
        model_name=args.model,
        out_dir=Path(args.out_dir),
        budget_ratios=budget_grid,
        primary_ratio=float(args.budget_ratio),
        max_samples=args.max_samples,
        method_names=method_names,
        dtype_name=args.dtype,
        probe_layer=int(args.probe_layer),
        use_gqa_attn=bool(args.use_gqa_attn),
        in_flight_prune=bool(args.in_flight_prune),
        question_only_query=bool(args.question_only_query),
    )
    print(
        f"[cloud] Completed {summary['num_questions']} questions across "
        f"{summary['num_videos']} videos -> {Path(args.out_dir) / 'RESULTS.md'}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direction 3 Visual Memory Compression Evaluator")
    parser.add_argument("--mode", choices=["dry-run", "cloud"], default="dry-run")
    parser.add_argument("--out-dir", type=str, default="research/results/visual_memory_dryrun")
    parser.add_argument("--budget-ratio", type=float, default=0.20)
    parser.add_argument("--budget-grid", type=str, default="0.10,0.20,0.30,0.50")
    parser.add_argument("--num-episodes", type=int, default=30)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--benchmark", choices=["memu", "videomme", "herbench"], default="videomme")
    parser.add_argument("--data-root", type=str, default="D:/datasets")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--methods", type=str, default=None, help="Comma-separated method names")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--probe-layer", type=int, default=2, help="Shallow LLM layer for cross-modal alignment")
    parser.add_argument("--use-gqa-attn", action="store_true", help="Use pre-RoPE GQA Q@K instead of residual cosine")
    parser.add_argument(
        "--in-flight-prune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prune in-flight after probe_layer (use --no-in-flight-prune for Layer-0 reslice)",
    )
    parser.add_argument(
        "--question-only-query",
        action="store_true",
        help="Pool shallow query representation over question stem tokens only (exclude prompt/options)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "dry-run":
        budget_grid = tuple(float(x.strip()) for x in args.budget_grid.split(",") if x.strip())
        summary = run_dry_run(
            out_dir=Path(args.out_dir),
            budget_ratios=budget_grid,
            primary_ratio=float(args.budget_ratio),
            num_episodes=int(args.num_episodes),
        )
        print(
            f"[dry-run] Completed {summary['num_episodes']} episodes -> "
            f"{Path(args.out_dir) / 'RESULTS.md'}"
        )
        return 0
    run_cloud_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
