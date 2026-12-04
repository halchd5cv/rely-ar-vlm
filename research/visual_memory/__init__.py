"""Budgeted deconfounded visual memory compression for long-horizon multimodal agents."""

from .compressor import (
    AttentionTopKPruner,
    CompressionResult,
    DeconfoundedMemoryCompressor,
    FullMemoryBaseline,
    MemoryTokenBatch,
    SimilarityMergePruner,
    UniformTemporalPruner,
)
from .metrics import (
    compute_auabc,
    compute_pareto_summary,
    estimate_prefill_flops_reduction,
    estimate_total_kv_saving,
    exact_mcnemar_pvalue,
    grouped_paired_bootstrap,
)

__all__ = [
    "AttentionTopKPruner",
    "CompressionResult",
    "DeconfoundedMemoryCompressor",
    "FullMemoryBaseline",
    "MemoryTokenBatch",
    "SimilarityMergePruner",
    "UniformTemporalPruner",
    "compute_auabc",
    "compute_pareto_summary",
    "estimate_prefill_flops_reduction",
    "estimate_total_kv_saving",
    "exact_mcnemar_pvalue",
    "grouped_paired_bootstrap",
]
