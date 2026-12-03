"""Visual memory compression baselines and DeconfoundedMemoryCompressor.

All algorithms operate purely on NumPy arrays so ablations and unit tests run
deterministically without GPU/PyTorch dependencies, while remaining directly
compatible with hidden-state / ViT token tensors extracted from VLMs on cloud GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class MemoryTokenBatch:
    """Container for historical visual memory tokens in a long-horizon episode.

    Attributes:
        tokens: Visual token embeddings of shape ``(N, D)``.
        timestamps: Step/frame index for each token of shape ``(N,)``.
        attention_scores: Forward attention saliency prior of shape ``(N,)``.
        action_weights: Optional action/region grounding prior of shape ``(N,)``.
        token_ids: Optional original token identifiers of shape ``(N,)``.
        is_evidence: Optional boolean mask of ground-truth evidence tokens ``(N,)``.
    """

    tokens: np.ndarray
    timestamps: np.ndarray
    attention_scores: np.ndarray
    action_weights: Optional[np.ndarray] = None
    token_ids: Optional[np.ndarray] = None
    is_evidence: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.tokens = np.asarray(self.tokens, dtype=np.float32)
        if self.tokens.ndim != 2:
            raise ValueError(f"tokens must be 2D (N, D), got shape {self.tokens.shape}")
        n = self.tokens.shape[0]
        self.timestamps = np.asarray(self.timestamps, dtype=np.float32)
        self.attention_scores = np.asarray(self.attention_scores, dtype=np.float32)
        if self.timestamps.shape != (n,) or self.attention_scores.shape != (n,):
            raise ValueError("timestamps and attention_scores must have shape (N,)")
        if self.action_weights is not None:
            self.action_weights = np.asarray(self.action_weights, dtype=np.float32)
            if self.action_weights.shape != (n,):
                raise ValueError("action_weights must have shape (N,)")
        if self.token_ids is not None:
            self.token_ids = np.asarray(self.token_ids, dtype=np.int64)
            if self.token_ids.shape != (n,):
                raise ValueError("token_ids must have shape (N,)")
        if self.is_evidence is not None:
            self.is_evidence = np.asarray(self.is_evidence, dtype=bool)
            if self.is_evidence.shape != (n,):
                raise ValueError("is_evidence must have shape (N,)")


@dataclass
class CompressionResult:
    """Standardized output returned by every visual memory compressor."""

    kept_indices: np.ndarray
    compressed_tokens: np.ndarray
    kept_count: int
    original_count: int
    compression_ratio: float
    kv_saving_ratio: float
    recall_triggered: bool
    scores: np.ndarray
    evidence_recall: Optional[float] = None


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise L2 normalization with zero-vector guard."""
    if x.ndim == 1:
        norm = float(np.linalg.norm(x))
        return x / max(norm, eps)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def _minmax_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max scales a 1D array into ``[0, 1]``; returns zeros if constant."""
    if x.size == 0:
        return x.astype(np.float32)
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    span = x_max - x_min
    if span < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - x_min) / span).astype(np.float32)


def _resolve_budget(original_count: int, budget: int) -> int:
    """Clamps integer budget into ``[0, original_count]``."""
    if budget < 0:
        raise ValueError(f"budget must be non-negative, got {budget}")
    return min(int(budget), int(original_count))


def _build_result(
    batch: MemoryTokenBatch,
    kept_indices: np.ndarray,
    scores: np.ndarray,
    compressed_tokens: Optional[np.ndarray] = None,
    recall_triggered: bool = False,
) -> CompressionResult:
    """Packages sorted selection indices and computes compression/recall stats."""
    n = batch.tokens.shape[0]
    order = np.argsort(kept_indices, kind="stable")
    sorted_idx = kept_indices[order].astype(np.int64)
    if compressed_tokens is None:
        out_tokens = batch.tokens[sorted_idx]
    else:
        out_tokens = compressed_tokens[order].astype(np.float32)

    kept_count = int(sorted_idx.shape[0])
    comp_ratio = (1.0 - kept_count / n) if n > 0 else 0.0
    ev_recall: Optional[float] = None
    if batch.is_evidence is not None:
        total_ev = int(np.sum(batch.is_evidence))
        if total_ev > 0:
            ev_recall = float(np.sum(batch.is_evidence[sorted_idx]) / total_ev)
        else:
            ev_recall = 1.0

    return CompressionResult(
        kept_indices=sorted_idx,
        compressed_tokens=out_tokens,
        kept_count=kept_count,
        original_count=n,
        compression_ratio=float(comp_ratio),
        kv_saving_ratio=float(comp_ratio),
        recall_triggered=bool(recall_triggered),
        scores=scores.astype(np.float32),
        evidence_recall=ev_recall,
    )


class FullMemoryBaseline:
    """Uncompressed upper-bound baseline retaining all historical visual tokens."""

    name = "FullMemoryBaseline"

    def compress(
        self,
        batch: MemoryTokenBatch,
        query_embedding: Optional[np.ndarray] = None,
        budget: Optional[int] = None,
    ) -> CompressionResult:
        del query_embedding, budget
        n = batch.tokens.shape[0]
        indices = np.arange(n, dtype=np.int64)
        scores = np.ones(n, dtype=np.float32)
        return _build_result(batch, indices, scores)


class UniformTemporalPruner:
    """Budgeted uniform temporal sampling baseline."""

    name = "UniformTemporalPruner"

    def compress(
        self,
        batch: MemoryTokenBatch,
        query_embedding: Optional[np.ndarray] = None,
        budget: int = 32,
    ) -> CompressionResult:
        del query_embedding
        n = batch.tokens.shape[0]
        k = _resolve_budget(n, budget)
        scores = np.zeros(n, dtype=np.float32)
        if k == 0 or n == 0:
            return _build_result(batch, np.empty(0, dtype=np.int64), scores)

        time_order = np.argsort(batch.timestamps, kind="stable")
        positions = np.linspace(0, n - 1, num=k, dtype=np.int64)
        # Ensure uniqueness even if floating rounding ever collided.
        positions = np.unique(positions)
        selected = time_order[positions]
        scores[selected] = 1.0
        return _build_result(batch, selected, scores)


class AttentionTopKPruner:
    """FastV-style static attention top-K pruner."""

    name = "AttentionTopKPruner"

    def compress(
        self,
        batch: MemoryTokenBatch,
        query_embedding: Optional[np.ndarray] = None,
        budget: int = 32,
    ) -> CompressionResult:
        del query_embedding
        n = batch.tokens.shape[0]
        k = _resolve_budget(n, budget)
        scores = batch.attention_scores.copy()
        if k == 0 or n == 0:
            return _build_result(batch, np.empty(0, dtype=np.int64), scores)
        selected = np.argsort(-scores, kind="stable")[:k]
        return _build_result(batch, selected, scores)


class SimilarityMergePruner:
    """VisionZip/SimIgnore-style cosine redundancy filtering and centroid merging.

    Tokens with cosine similarity ``>= merge_threshold`` to an already-kept anchor
    are merged into that anchor's running centroid rather than consuming extra budget.
    """

    name = "SimilarityMergePruner"

    def __init__(self, merge_threshold: float = 0.90) -> None:
        self.merge_threshold = float(merge_threshold)

    def compress(
        self,
        batch: MemoryTokenBatch,
        query_embedding: Optional[np.ndarray] = None,
        budget: int = 32,
    ) -> CompressionResult:
        del query_embedding
        n = batch.tokens.shape[0]
        k = _resolve_budget(n, budget)
        scores = batch.attention_scores.copy()
        if k == 0 or n == 0:
            return _build_result(batch, np.empty(0, dtype=np.int64), scores)

        norm_tokens = _l2_normalize(batch.tokens)
        # Rank candidates by attention saliency so informative anchors form first.
        order = np.argsort(-scores, kind="stable")
        anchor_indices: list[int] = []
        anchor_vecs: list[np.ndarray] = []
        cluster_sums: list[np.ndarray] = []
        cluster_counts: list[int] = []

        for idx in order:
            vec = norm_tokens[idx]
            if not anchor_vecs:
                anchor_indices.append(int(idx))
                anchor_vecs.append(vec)
                cluster_sums.append(batch.tokens[idx].copy())
                cluster_counts.append(1)
                continue

            sims = np.dot(np.stack(anchor_vecs, axis=0), vec)
            best_pos = int(np.argmax(sims))
            if float(sims[best_pos]) >= self.merge_threshold:
                cluster_sums[best_pos] = cluster_sums[best_pos] + batch.tokens[idx]
                cluster_counts[best_pos] += 1
                anchor_vecs[best_pos] = _l2_normalize(cluster_sums[best_pos])
            elif len(anchor_indices) < k:
                anchor_indices.append(int(idx))
                anchor_vecs.append(vec)
                cluster_sums.append(batch.tokens[idx].copy())
                cluster_counts.append(1)

        merged = np.stack(
            [s / max(c, 1) for s, c in zip(cluster_sums, cluster_counts)],
            axis=0,
        ).astype(np.float32)
        return _build_result(
            batch,
            np.asarray(anchor_indices, dtype=np.int64),
            scores,
            compressed_tokens=merged,
        )


class DeconfoundedMemoryCompressor:
    """Budgeted deconfounded visual memory compressor with uncertainty-triggered recall.

    Mathematical Formulation:
        For each candidate token ``x_i`` at timestamp ``t_i`` and query ``q``:

        1. Query Semantic Relevance:
           ``r_i = cos(x_i, q)``, normalized to ``r_tilde_i in [0, 1]``.
        2. Spatiotemporal Redundancy Suppression (De-confounding):
           ``rho_i = max_{j: t_j < t_i} cos(x_i, x_j)`` (0 for earliest step),
           ``v_i = 1 - rho_i``, normalized to ``v_tilde_i in [0, 1]``.
           Tokens exceeding ``redundancy_threshold`` receive an explicit penalty
           ``redundancy_penalty`` so static repetitive UI/background clutter cannot
           crowd out sparse task evidence.
        3. Action / Local Grounding Prior:
           ``a_raw_i = lambda_act * action_weights_i + (1 - lambda_act) * attention_scores_i``,
           normalized to ``a_tilde_i in [0, 1]``.
        4. Composite Deconfounded Score:
           ``s_i = w_rel * r_tilde_i + w_nov * v_tilde_i + w_act * a_tilde_i``
           (weights zeroed when the corresponding ablation switch is disabled).
        5. Uncertainty-Triggered Bounded Recall Gate:
           Select ``B_main = B - B_recall`` tokens first. Compute normalized Shannon
           entropy ``H(p)`` over ``softmax(r_main / temperature)``. If
           ``H(p) > uncertainty_threshold`` (indicating diffuse / ambiguous evidence),
           allocate up to ``B_recall`` extra tokens from the pruned pool ranked by
           ``0.5 * r_tilde + 0.5 * v_tilde`` while guaranteeing ``kept_count <= B``.
    """

    name = "DeconfoundedMemoryCompressor"

    def __init__(
        self,
        *,
        use_query_relevance: bool = True,
        use_redundancy_suppression: bool = True,
        use_action_grounding: bool = True,
        use_uncertainty_recall: bool = True,
        use_temporal_coverage: bool = True,
        min_tokens_per_frame: int = 1,
        defer_recall_to_external: bool = False,
        alpha_rel: float = 0.45,
        alpha_nov: float = 0.35,
        alpha_act: float = 0.20,
        lambda_act: float = 0.70,
        redundancy_threshold: float = 0.90,
        redundancy_penalty: float = 0.50,
        uncertainty_threshold: float = 0.85,
        recall_budget_fraction: float = 0.25,
        temperature: float = 0.15,
    ) -> None:
        self.use_query_relevance = bool(use_query_relevance)
        self.use_redundancy_suppression = bool(use_redundancy_suppression)
        self.use_action_grounding = bool(use_action_grounding)
        self.use_uncertainty_recall = bool(use_uncertainty_recall)
        self.use_temporal_coverage = bool(use_temporal_coverage)
        self.min_tokens_per_frame = max(int(min_tokens_per_frame), 0)
        self.defer_recall_to_external = bool(defer_recall_to_external)
        self.alpha_rel = float(alpha_rel)
        self.alpha_nov = float(alpha_nov)
        self.alpha_act = float(alpha_act)
        self.lambda_act = float(lambda_act)
        self.redundancy_threshold = float(redundancy_threshold)
        self.redundancy_penalty = float(redundancy_penalty)
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.recall_budget_fraction = float(recall_budget_fraction)
        self.temperature = max(float(temperature), 1e-4)

    @staticmethod
    def _select_with_temporal_coverage(
        scores: np.ndarray,
        timestamps: np.ndarray,
        budget: int,
        min_per_frame: int = 1,
    ) -> np.ndarray:
        """Two-tier temporal-spatial selection: frame skeleton + keyframe focus.

        Guarantees full temporal span coverage first so bursty high-scoring frames
        cannot starve the rest of the video/trajectory, then allocates remaining
        budget globally to the highest-scoring keyframe tokens.
        """
        n = scores.shape[0]
        if budget <= 0 or n == 0:
            return np.empty(0, dtype=np.int64)
        if budget >= n:
            return np.arange(n, dtype=np.int64)

        unique_ts = np.unique(timestamps)
        num_frames = unique_ts.size
        if num_frames <= 1 or min_per_frame <= 0:
            return np.argsort(-scores, kind="stable")[:budget]

        chosen: list[int] = []
        chosen_mask = np.zeros(n, dtype=bool)

        if budget < num_frames:
            frame_positions = np.unique(np.linspace(0, num_frames - 1, num=budget, dtype=np.int64))
            for fp in frame_positions:
                f_idx = np.flatnonzero(timestamps == unique_ts[fp])
                best_local = int(f_idx[int(np.argmax(scores[f_idx]))])
                chosen.append(best_local)
                chosen_mask[best_local] = True
        else:
            per_frame = max(1, min(min_per_frame, budget // num_frames))
            for t_val in unique_ts:
                f_idx = np.flatnonzero(timestamps == t_val)
                order = np.argsort(-scores[f_idx], kind="stable")[:per_frame]
                for idx in f_idx[order]:
                    i_int = int(idx)
                    if not chosen_mask[i_int]:
                        chosen.append(i_int)
                        chosen_mask[i_int] = True

        rem = budget - len(chosen)
        if rem > 0:
            unselected = np.flatnonzero(~chosen_mask)
            extra_order = np.argsort(-scores[unselected], kind="stable")[:rem]
            chosen.extend(int(x) for x in unselected[extra_order])

        return np.asarray(chosen[:budget], dtype=np.int64)

    def _compute_temporal_novelty(self, batch: MemoryTokenBatch) -> tuple[np.ndarray, np.ndarray]:
        """Returns (novelty_1_minus_rho, max_prior_cosine_similarity)."""
        n = batch.tokens.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

        norm_tokens = _l2_normalize(batch.tokens)
        sim_matrix = np.dot(norm_tokens, norm_tokens.T)
        # Strict causal mask: only compare against tokens from strictly earlier timestamps.
        prior_mask = batch.timestamps[:, None] > batch.timestamps[None, :]
        max_prior_sim = np.zeros(n, dtype=np.float32)
        has_prior = np.any(prior_mask, axis=1)
        if np.any(has_prior):
            masked_sims = np.where(prior_mask[has_prior], sim_matrix[has_prior], -1.0)
            max_prior_sim[has_prior] = np.maximum(np.max(masked_sims, axis=1), 0.0)

        novelty = (1.0 - max_prior_sim).astype(np.float32)
        return novelty, max_prior_sim

    @staticmethod
    def _normalized_entropy(logits: np.ndarray, temperature: float) -> float:
        """Computes normalized Shannon entropy in [0, 1] over selected logits."""
        if logits.size <= 1:
            return 0.0
        scaled = (logits - np.max(logits)) / temperature
        probs = np.exp(scaled)
        probs = probs / np.maximum(np.sum(probs), 1e-12)
        probs = np.clip(probs, 1e-12, 1.0)
        entropy = float(-np.sum(probs * np.log(probs)))
        return float(entropy / np.log(logits.size))

    def compress(
        self,
        batch: MemoryTokenBatch,
        query_embedding: Optional[np.ndarray] = None,
        budget: int = 32,
        external_uncertainty: Optional[float] = None,
    ) -> CompressionResult:
        n = batch.tokens.shape[0]
        k = _resolve_budget(n, budget)
        if k == 0 or n == 0:
            return _build_result(batch, np.empty(0, dtype=np.int64), np.zeros(n, dtype=np.float32))

        norm_tokens = _l2_normalize(batch.tokens)

        # 1. Query semantic relevance
        if self.use_query_relevance and query_embedding is not None:
            q_norm = _l2_normalize(np.asarray(query_embedding, dtype=np.float32).reshape(-1))
            raw_rel = np.dot(norm_tokens, q_norm).astype(np.float32)
            r_tilde = _minmax_normalize(raw_rel)
        else:
            raw_rel = np.zeros(n, dtype=np.float32)
            r_tilde = np.zeros(n, dtype=np.float32)

        # 2. Spatiotemporal redundancy suppression (de-confounding static background)
        if self.use_redundancy_suppression:
            raw_nov, max_prior_sim = self._compute_temporal_novelty(batch)
            v_tilde = _minmax_normalize(raw_nov)
        else:
            max_prior_sim = np.zeros(n, dtype=np.float32)
            v_tilde = np.zeros(n, dtype=np.float32)

        # 3. Action / local region grounding weight
        if self.use_action_grounding:
            act_prior = (
                batch.action_weights
                if batch.action_weights is not None
                else batch.attention_scores
            )
            a_raw = self.lambda_act * act_prior + (1.0 - self.lambda_act) * batch.attention_scores
            a_tilde = _minmax_normalize(a_raw)
        else:
            a_tilde = np.zeros(n, dtype=np.float32)

        w_rel = self.alpha_rel if self.use_query_relevance else 0.0
        w_nov = self.alpha_nov if self.use_redundancy_suppression else 0.0
        w_act = self.alpha_act if self.use_action_grounding else 0.0
        scores = (w_rel * r_tilde + w_nov * v_tilde + w_act * a_tilde).astype(np.float32)

        # Fallback if all ablation switches except redundancy are off so ties remain deterministic.
        if w_rel + w_nov + w_act == 0.0:
            scores = _minmax_normalize(batch.attention_scores)

        if self.use_redundancy_suppression:
            redundant_mask = max_prior_sim >= self.redundancy_threshold
            scores = np.where(redundant_mask, scores - self.redundancy_penalty, scores)

        # 4. Budget allocation + Uncertainty-triggered secondary recall
        recall_triggered = False
        if self.use_uncertainty_recall and k >= 2 and n > k:
            recall_budget = min(
                max(1, int(np.floor(k * self.recall_budget_fraction))),
                k - 1,
            )
            main_budget = k - recall_budget
            if self.use_temporal_coverage:
                main_indices = self._select_with_temporal_coverage(
                    scores, batch.timestamps, main_budget, self.min_tokens_per_frame
                )
            else:
                main_indices = np.argsort(-scores, kind="stable")[:main_budget]

            selected_mask = np.zeros(n, dtype=bool)
            selected_mask[main_indices] = True
            candidate_pool = np.flatnonzero(~selected_mask)

            if self.defer_recall_to_external:
                uncertainty = float(external_uncertainty) if external_uncertainty is not None else 0.0
            else:
                entropy_input = raw_rel[main_indices] if self.use_query_relevance else scores[main_indices]
                uncertainty = self._normalized_entropy(entropy_input, self.temperature)
                if external_uncertainty is not None:
                    uncertainty = max(uncertainty, float(external_uncertainty))

            if uncertainty > self.uncertainty_threshold and candidate_pool.size > 0:
                recall_triggered = True
                recall_scores = 0.5 * r_tilde[candidate_pool] + 0.5 * v_tilde[candidate_pool]
                recall_order = np.argsort(-recall_scores, kind="stable")[:recall_budget]
                selected = np.concatenate([main_indices, candidate_pool[recall_order]])
            else:
                selected = main_indices
        else:
            if self.use_temporal_coverage:
                selected = self._select_with_temporal_coverage(
                    scores, batch.timestamps, k, self.min_tokens_per_frame
                )
            else:
                selected = np.argsort(-scores, kind="stable")[:k]

        return _build_result(
            batch,
            selected,
            scores,
            recall_triggered=recall_triggered,
        )
