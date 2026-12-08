"""Probe 1 (StreamingZeroProbe @ 128f) and Probe 2 (Calibrated Frame Re-sampling).

Implements the two decisive Go/No-Go probes on existing videos (zero new holdout
videos consumed) to choose between Paper Story A+ (streaming online memory) and
Paper Story C+ (confidence-calibrated adaptive re-sampling):

  - Probe 1 (``--probe 1``): Compares strict-causal bounded-buffer
    ``StreamingZeroProbe`` (O(budget) state, zero future lookahead, zero text)
    against ``UniformTemporalPruner`` and layer-2 ``FastV`` under aggressive
    compression budgets (e.g., 12.5% and 25% on 128-frame long videos).
  - Probe 2 (``--probe 2``): Evaluates single-pass accuracy and wall-clock time
    across a frame-count ladder (e.g., 16, 32, 48, 64, 128 frames), then tests
    whether entropy-gated re-sampling (16f/32f -> 128f) beats matched-cost
    single-pass Uniform (48f/64f) and matched-K random re-sampling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import (  # noqa: E402
    _compute_rope_position_ids,
    _extract_shallow_layer_probe,
    _infer_visual_timestamps_checked,
    _measure_kv_cache_bytes,
    _run_layers_from_probe,
    _sanitize_json_value,
    _unwrap_visual_features,
    build_keep_mask_from_visual_indices,
    build_mcqa_prompt,
)
from research.visual_memory.compressor import MemoryTokenBatch, UniformTemporalPruner  # noqa: E402
from research.visual_memory.metrics import exact_mcnemar_pvalue, grouped_paired_bootstrap  # noqa: E402
from research.visual_memory.prepare_videomme import _resize_long_edge, validate_manifest_items  # noqa: E402
from research.visual_memory.run_path0_diagnostics import _load_qwen_model, _score_option_logits  # noqa: E402


def _evict_streaming_buffer_np(
    buf_indices: np.ndarray,
    buf_units: np.ndarray,
    buf_scores: np.ndarray,
    buf_frames: np.ndarray,
    budget: int,
    *,
    buf_slots: np.ndarray | None = None,
    buf_features: np.ndarray | None = None,
    use_frame_anchor: bool = True,
    balanced_tie_break: bool = True,
) -> tuple[Any, ...]:
    """Evicts excess buffer items, optionally protecting per-frame anchors and slot balance."""
    sec_key = buf_slots if (balanced_tie_break and buf_slots is not None) else -buf_frames
    rank = np.lexsort((buf_indices, sec_key, -buf_scores))
    if use_frame_anchor:
        seen_frames: set[int] = set()
        anchors: list[int] = []
        rest: list[int] = []
        for pos in rank:
            fid = int(buf_frames[pos])
            if fid not in seen_frames:
                seen_frames.add(fid)
                anchors.append(int(pos))
            else:
                rest.append(int(pos))
        keep_pos = np.array((anchors + rest)[:budget], dtype=np.int64)
    else:
        keep_pos = np.asarray(rank[:budget], dtype=np.int64)
    keep_pos = keep_pos[np.argsort(buf_indices[keep_pos])]
    out = [buf_indices[keep_pos], buf_units[keep_pos], buf_scores[keep_pos], buf_frames[keep_pos]]
    if buf_slots is not None:
        out.append(buf_slots[keep_pos])
    if buf_features is not None:
        out.append(buf_features[keep_pos])
    return tuple(out)


def _evict_keep_pos_torch(
    buf_indices: Any,
    buf_scores: Any,
    buf_frames: Any,
    buf_slots: Any,
    budget: int,
    max_frame_id: int,
    *,
    use_frame_anchor: bool = True,
    balanced_tie_break: bool = True,
) -> Any:
    """Zero-CPU-sync GPU eviction preserving optional per-frame top-1 anchors."""
    import torch

    length = int(buf_indices.numel())
    device = buf_indices.device
    order = torch.argsort(buf_indices, stable=True)
    if balanced_tie_break:
        order = order[torch.argsort(buf_slots[order], stable=True)]
    else:
        order = order[torch.argsort(-buf_frames[order], stable=True)]
    order = order[torch.argsort(-buf_scores[order], stable=True)]

    if use_frame_anchor:
        rank_pos = torch.arange(length, device=device, dtype=torch.long)
        min_rank = torch.full((max_frame_id + 1,), length, device=device, dtype=torch.long)
        min_rank.scatter_reduce_(0, buf_frames[order], rank_pos, reduce="amin", include_self=True)
        is_anchor = rank_pos == min_rank[buf_frames[order]]
        order = order[torch.argsort((~is_anchor).to(torch.int8), stable=True)]

    keep_pos = order[:budget]
    return keep_pos[torch.argsort(buf_indices[keep_pos], stable=True)]


def _compute_spatial_block_ids_np(h: int, w: int, block_size: int) -> tuple[np.ndarray, int]:
    """Maps row-major ``(h, w)`` grid positions to ``block_size x block_size`` block IDs."""
    b = int(block_size)
    if h <= 0 or w <= 0:
        raise ValueError(f"spatial_grid_hw dimensions must be positive, got {(h, w)}")
    if b <= 0:
        raise ValueError(f"block_size must be positive, got {b}")
    num_bx = (w + b - 1) // b
    num_by = (h + b - 1) // b
    ys = np.arange(h, dtype=np.int64)[:, None]
    xs = np.arange(w, dtype=np.int64)[None, :]
    block_ids = ((ys // b) * num_bx + (xs // b)).reshape(-1)
    return block_ids, int(num_by * num_bx)


class StreamingVisualMemoryBuffer:
    """Strict-causal bounded visual memory buffer supporting frame-by-frame online ingestion.

    Maintains at most ``capacity`` tokens (and optionally their raw features) at every
    step, with zero access to future frames or text queries. Supports both NumPy arrays
    and PyTorch tensors (pure-GPU eviction with zero host synchronization).
    """

    def __init__(
        self,
        capacity: int,
        *,
        decay: float = 1.0,
        use_intra_frame_dedup: bool = True,
        use_frame_anchor: bool = True,
        use_neutral_frame0: bool = True,
        balanced_tie_break: bool = True,
        spatial_block_size: int = 0,
        spatial_grid_hw: tuple[int, int] | None = None,
        intra_frame_dedup_order: str = "forward",
        record_raw_scores: bool = False,
        query_weight: float = 0.0,
    ) -> None:
        if int(spatial_block_size) < 0:
            raise ValueError(f"spatial_block_size must be >= 0, got {spatial_block_size}")
        if intra_frame_dedup_order not in ("forward", "reverse", "symmetric"):
            raise ValueError(
                f"intra_frame_dedup_order must be 'forward', 'reverse', or 'symmetric', got {intra_frame_dedup_order!r}"
            )
        if not (0.0 <= float(query_weight) <= 1.0):
            raise ValueError(f"query_weight must be in [0.0, 1.0], got {query_weight}")
        self.capacity = int(capacity)
        self.decay = float(decay)
        self.use_intra_frame_dedup = bool(use_intra_frame_dedup)
        self.use_frame_anchor = bool(use_frame_anchor)
        self.use_neutral_frame0 = bool(use_neutral_frame0)
        self.balanced_tie_break = bool(balanced_tie_break)
        self.spatial_block_size = int(spatial_block_size)
        self.intra_frame_dedup_order = str(intra_frame_dedup_order)
        self.record_raw_scores = bool(record_raw_scores)
        self.query_weight = float(query_weight)
        self._raw_score_chunks: list[tuple[np.ndarray, np.ndarray]] = []
        if spatial_grid_hw is not None:
            gh, gw = int(spatial_grid_hw[0]), int(spatial_grid_hw[1])
            if gh <= 0 or gw <= 0:
                raise ValueError(f"spatial_grid_hw dimensions must be positive, got {spatial_grid_hw}")
            self.spatial_grid_hw: tuple[int, int] | None = (gh, gw)
        else:
            self.spatial_grid_hw = None
        self._block_ids_np: np.ndarray | None = None
        self._block_ids_torch: Any = None
        self._num_spatial_blocks: int = 0
        if self.spatial_block_size > 0 and self.spatial_grid_hw is not None:
            self._block_ids_np, self._num_spatial_blocks = _compute_spatial_block_ids_np(
                self.spatial_grid_hw[0], self.spatial_grid_hw[1], self.spatial_block_size
            )

        self._is_torch: bool | None = None
        self._dim: int | None = None
        self._total_seen = 0
        self._max_frame_id = -1
        self._running_sum: Any = None
        self._prev_unit: Any = None
        self.buf_indices: Any = None
        self.buf_units: Any = None
        self.buf_scores: Any = None
        self.buf_frames: Any = None
        self.buf_slots: Any = None
        self.buf_features: Any = None

    @property
    def size(self) -> int:
        if self.buf_indices is None:
            return 0
        return int(self.buf_indices.numel()) if self._is_torch else int(self.buf_indices.size)

    def _init_torch_state(self, frame_features: Any, store_features: bool) -> None:
        import torch

        device = frame_features.device
        dim = int(frame_features.shape[1])
        self._is_torch = True
        self._dim = dim
        self._running_sum = torch.zeros(dim, device=device, dtype=torch.float64)
        self.buf_indices = torch.empty(0, device=device, dtype=torch.long)
        self.buf_units = torch.empty((0, dim), device=device, dtype=torch.float32)
        self.buf_scores = torch.empty(0, device=device, dtype=torch.float32)
        self.buf_frames = torch.empty(0, device=device, dtype=torch.long)
        self.buf_slots = torch.empty(0, device=device, dtype=torch.long)
        if store_features:
            self.buf_features = torch.empty((0, dim), device=device, dtype=frame_features.dtype)

    def _init_numpy_state(self, frame_features: np.ndarray, store_features: bool) -> None:
        dim = int(frame_features.shape[1])
        self._is_torch = False
        self._dim = dim
        self._running_sum = np.zeros(dim, dtype=np.float64)
        self.buf_indices = np.empty(0, dtype=np.int64)
        self.buf_units = np.empty((0, dim), dtype=np.float32)
        self.buf_scores = np.empty(0, dtype=np.float32)
        self.buf_frames = np.empty(0, dtype=np.int64)
        self.buf_slots = np.empty(0, dtype=np.int64)
        if store_features:
            self.buf_features = np.empty((0, dim), dtype=frame_features.dtype)

    def ingest_frame(
        self,
        frame_features: Any,
        frame_id: int,
        token_indices: Any = None,
        *,
        store_features: bool = False,
        query_relevance: Any = None,
    ) -> None:
        """Ingests one frame's visual tokens and evicts excess entries within capacity."""
        is_torch = hasattr(frame_features, "detach") and hasattr(frame_features, "device")
        m = int(frame_features.shape[0])
        if m == 0:
            return
        if self._is_torch is not None and store_features != (self.buf_features is not None):
            raise ValueError("store_features must stay constant within a buffer")
        fid = int(frame_id)
        if fid < 0:
            raise ValueError(f"frame_id must be non-negative, got {fid}")
        self._max_frame_id = max(self._max_frame_id, fid)

        if self.capacity <= 0:
            self._total_seen += m
            return

        if is_torch:
            import torch

            if self._is_torch is None:
                self._init_torch_state(frame_features, store_features=store_features)
            device = frame_features.device
            if token_indices is None:
                cur_idx = torch.arange(self._total_seen, self._total_seen + m, device=device, dtype=torch.long)
            else:
                cur_idx = torch.as_tensor(token_indices, device=device, dtype=torch.long)
            self._total_seen += m

            cur_f = frame_features.float()
            cur_unit = cur_f / torch.clamp(torch.linalg.norm(cur_f, dim=1, keepdim=True), min=1e-8)

            self._running_sum = self._running_sum + torch.sum(cur_unit.double(), dim=0)
            mu_norm = torch.clamp(torch.linalg.norm(self._running_sum), min=1e-8)
            mu_hat = (self._running_sum / mu_norm).float()
            distinct = torch.clamp(0.5 * (1.0 - torch.matmul(cur_unit, mu_hat)), 0.0, 1.0)

            if self._prev_unit is None:
                init_motion = 0.0 if self.use_neutral_frame0 else 0.5
                motion = torch.full((m,), init_motion, device=device, dtype=torch.float32)
            elif m == int(self._prev_unit.shape[0]):
                cos_sim = torch.clamp(torch.sum(cur_unit * self._prev_unit, dim=1), -1.0, 1.0)
                motion = torch.clamp(0.5 * (1.0 - cos_sim), 0.0, 1.0)
            else:
                prev_mean = torch.mean(self._prev_unit, dim=0)
                prev_mean = prev_mean / torch.clamp(torch.linalg.norm(prev_mean), min=1e-8)
                cos_sim = torch.clamp(torch.matmul(cur_unit, prev_mean), -1.0, 1.0)
                motion = torch.clamp(0.5 * (1.0 - cos_sim), 0.0, 1.0)

            has_buf = self.buf_units.shape[0] > 0
            if has_buf:
                buf_len = int(self.buf_units.shape[0])
                if buf_len <= 2048:
                    buf_sim = torch.clamp(torch.max(torch.matmul(cur_unit, self.buf_units.transpose(0, 1)), dim=1).values, min=0.0)
                else:
                    buf_sim = torch.zeros(m, device=device, dtype=torch.float32)
                    for st in range(0, buf_len, 2048):
                        blk = torch.matmul(cur_unit, self.buf_units[st : st + 2048].transpose(0, 1))
                        buf_sim = torch.maximum(buf_sim, torch.clamp(torch.max(blk, dim=1).values, min=0.0))
            else:
                buf_sim = torch.zeros(m, device=device, dtype=torch.float32)

            max_sim = torch.zeros(m, device=device, dtype=torch.float32)
            if self.use_intra_frame_dedup:
                within_sim = torch.matmul(cur_unit, cur_unit.transpose(0, 1))
                if self.intra_frame_dedup_order == "reverse":
                    causal_mask = torch.triu(torch.ones((m, m), device=device, dtype=torch.bool), diagonal=1)
                elif self.intra_frame_dedup_order == "symmetric":
                    base_nov = 1.0 - torch.clamp(buf_sim, 0.0, 1.0)
                    base_prio = 0.45 * base_nov + 0.30 * motion + 0.25 * distinct
                    prio_order = torch.argsort(cur_idx, stable=True)
                    prio_order = prio_order[torch.argsort(-base_prio[prio_order], stable=True)]
                    rank = torch.empty(m, device=device, dtype=torch.long)
                    rank[prio_order] = torch.arange(m, device=device, dtype=torch.long)
                    causal_mask = rank.unsqueeze(0) < rank.unsqueeze(1)
                else:
                    causal_mask = torch.tril(torch.ones((m, m), device=device, dtype=torch.bool), diagonal=-1)
                within_masked = torch.where(causal_mask, within_sim, torch.full_like(within_sim, -1.0))
                has_within = torch.any(causal_mask, dim=1)
                max_sim = torch.clamp(within_masked.amax(dim=1), min=0.0)
            else:
                has_within = torch.zeros(m, device=device, dtype=torch.bool)

            if has_buf:
                max_sim = torch.maximum(max_sim, buf_sim)
                novelty = 1.0 - torch.clamp(max_sim, 0.0, 1.0)
            else:
                first_nov = 0.5 if self.use_neutral_frame0 else 1.0
                novelty = torch.where(
                    ~has_within,
                    torch.full((m,), first_nov, device=device, dtype=torch.float32),
                    1.0 - torch.clamp(max_sim, 0.0, 1.0),
                )

            scores = 0.45 * novelty + 0.30 * motion + 0.25 * distinct
            if self.query_weight > 0.0 and query_relevance is not None:
                q_rel = torch.clamp(
                    torch.as_tensor(query_relevance, device=device, dtype=torch.float32).reshape(-1),
                    0.0,
                    1.0,
                )
                if int(q_rel.numel()) != m:
                    raise ValueError(f"query_relevance length ({int(q_rel.numel())}) != frame token count ({m})")
                scores = (1.0 - self.query_weight) * scores + self.query_weight * q_rel
            if self.record_raw_scores:
                self._raw_score_chunks.append(
                    (
                        cur_idx.detach().cpu().numpy().astype(np.int64),
                        scores.detach().cpu().numpy().astype(np.float32),
                    )
                )
            order_f = torch.argsort(cur_idx, stable=True)
            order_f = order_f[torch.argsort(-scores[order_f], stable=True)]
            if self.spatial_block_size > 0:
                if self.spatial_grid_hw is None:
                    raise ValueError("spatial_grid_hw must be provided when spatial_block_size > 0")
                exp_m = int(self.spatial_grid_hw[0]) * int(self.spatial_grid_hw[1])
                if m != exp_m:
                    raise ValueError(f"Frame token count m={m} does not match spatial_grid_hw={self.spatial_grid_hw}")
                if self._block_ids_torch is None or self._block_ids_torch.device != device:
                    self._block_ids_torch = torch.as_tensor(self._block_ids_np, device=device, dtype=torch.long)
                rank_in_f = torch.arange(m, device=device, dtype=torch.long)
                min_block_rank = torch.full((self._num_spatial_blocks,), m, device=device, dtype=torch.long)
                ordered_bids = self._block_ids_torch[order_f]
                min_block_rank.scatter_reduce_(0, ordered_bids, rank_in_f, reduce="amin", include_self=True)
                is_block_rep = torch.zeros(m, device=device, dtype=torch.bool)
                is_block_rep[order_f] = rank_in_f == min_block_rank[ordered_bids]
                # Tier separation: block representatives in [2.0, 3.0], intra-block extras in [0.0, 1.0].
                scores = scores + is_block_rep.to(torch.float32) * 2.0
                order_f = torch.argsort(cur_idx, stable=True)
                order_f = order_f[torch.argsort(-scores[order_f], stable=True)]
            cur_slots = torch.empty(m, device=device, dtype=torch.long)
            cur_slots[order_f] = torch.arange(m, device=device, dtype=torch.long)

            if self.decay != 1.0 and self.buf_scores.numel() > 0:
                self.buf_scores = self.buf_scores * self.decay

            cur_frames = torch.full((m,), fid, device=device, dtype=torch.long)
            self.buf_indices = torch.cat([self.buf_indices, cur_idx], dim=0)
            self.buf_units = torch.cat([self.buf_units, cur_unit], dim=0)
            self.buf_scores = torch.cat([self.buf_scores, scores], dim=0)
            self.buf_frames = torch.cat([self.buf_frames, cur_frames], dim=0)
            self.buf_slots = torch.cat([self.buf_slots, cur_slots], dim=0)
            if store_features:
                if self.buf_features is None:
                    self.buf_features = frame_features.detach().clone()
                else:
                    self.buf_features = torch.cat([self.buf_features, frame_features.detach()], dim=0)

            if int(self.buf_indices.numel()) > self.capacity:
                keep_t = _evict_keep_pos_torch(
                    self.buf_indices,
                    self.buf_scores,
                    self.buf_frames,
                    self.buf_slots,
                    budget=self.capacity,
                    max_frame_id=self._max_frame_id,
                    use_frame_anchor=self.use_frame_anchor,
                    balanced_tie_break=self.balanced_tie_break,
                )
                self.buf_indices = self.buf_indices[keep_t]
                self.buf_units = self.buf_units[keep_t]
                self.buf_scores = self.buf_scores[keep_t]
                self.buf_frames = self.buf_frames[keep_t]
                self.buf_slots = self.buf_slots[keep_t]
                if self.buf_features is not None:
                    self.buf_features = self.buf_features[keep_t]

            self._prev_unit = cur_unit
            return

        # NumPy path
        feats_arr = np.asarray(frame_features)
        if self._is_torch is None:
            self._init_numpy_state(feats_arr, store_features=store_features)
        if token_indices is None:
            cur_idx_np = np.arange(self._total_seen, self._total_seen + m, dtype=np.int64)
        else:
            cur_idx_np = np.asarray(token_indices, dtype=np.int64)
        self._total_seen += m

        cur_f_np = feats_arr.astype(np.float32, copy=False)
        norms = np.linalg.norm(cur_f_np, axis=1, keepdims=True)
        cur_unit_np = (cur_f_np / np.maximum(norms, 1e-8)).astype(np.float32)

        self._running_sum += np.sum(cur_unit_np, axis=0, dtype=np.float64)
        mu_norm = max(float(np.linalg.norm(self._running_sum)), 1e-8)
        mu_hat_np = (self._running_sum / mu_norm).astype(np.float32)
        distinct_np = np.clip(0.5 * (1.0 - (cur_unit_np @ mu_hat_np)), 0.0, 1.0).astype(np.float32)

        if self._prev_unit is None:
            init_motion = 0.0 if self.use_neutral_frame0 else 0.5
            motion_np = np.full(m, init_motion, dtype=np.float32)
        elif m == self._prev_unit.shape[0]:
            cos_sim = np.sum(cur_unit_np * self._prev_unit, axis=1)
            motion_np = np.clip(0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0)), 0.0, 1.0).astype(np.float32)
        else:
            prev_mean = np.mean(self._prev_unit, axis=0)
            prev_mean /= max(float(np.linalg.norm(prev_mean)), 1e-8)
            cos_sim = cur_unit_np @ prev_mean
            motion_np = np.clip(0.5 * (1.0 - np.clip(cos_sim, -1.0, 1.0)), 0.0, 1.0).astype(np.float32)

        has_buf_np = self.buf_units.shape[0] > 0
        if has_buf_np:
            buf_sim_np = np.clip(np.max(cur_unit_np @ self.buf_units.T, axis=1), 0.0, 1.0).astype(np.float32)
        else:
            buf_sim_np = np.zeros(m, dtype=np.float32)

        max_sim_np = np.zeros(m, dtype=np.float32)
        if self.use_intra_frame_dedup:
            within_sim = cur_unit_np @ cur_unit_np.T
            if self.intra_frame_dedup_order == "reverse":
                causal_mask = np.triu(np.ones((m, m), dtype=bool), k=1)
            elif self.intra_frame_dedup_order == "symmetric":
                base_nov_np = (1.0 - np.clip(buf_sim_np, 0.0, 1.0)).astype(np.float32)
                base_prio_np = (0.45 * base_nov_np + 0.30 * motion_np + 0.25 * distinct_np).astype(np.float32)
                prio_order_np = np.lexsort((cur_idx_np, -base_prio_np))
                rank_np = np.empty(m, dtype=np.int64)
                rank_np[prio_order_np] = np.arange(m, dtype=np.int64)
                causal_mask = rank_np[None, :] < rank_np[:, None]
            else:
                causal_mask = np.tril(np.ones((m, m), dtype=bool), k=-1)
            within_masked = np.where(causal_mask, within_sim, -1.0)
            has_within = np.any(causal_mask, axis=1)
            if np.any(has_within):
                max_sim_np[has_within] = np.clip(np.max(within_masked[has_within], axis=1), 0.0, 1.0)
        else:
            has_within = np.zeros(m, dtype=bool)

        if has_buf_np:
            max_sim_np = np.maximum(max_sim_np, buf_sim_np)
            novelty_np = (1.0 - np.clip(max_sim_np, 0.0, 1.0)).astype(np.float32)
        else:
            first_nov = 0.5 if self.use_neutral_frame0 else 1.0
            novelty_np = np.where(
                ~has_within,
                first_nov,
                1.0 - np.clip(max_sim_np, 0.0, 1.0),
            ).astype(np.float32)

        scores_np = (0.45 * novelty_np + 0.30 * motion_np + 0.25 * distinct_np).astype(np.float32)
        if self.query_weight > 0.0 and query_relevance is not None:
            q_rel_np = np.clip(np.asarray(query_relevance, dtype=np.float32).reshape(-1), 0.0, 1.0)
            if int(q_rel_np.size) != m:
                raise ValueError(f"query_relevance length ({int(q_rel_np.size)}) != frame token count ({m})")
            scores_np = ((1.0 - self.query_weight) * scores_np + self.query_weight * q_rel_np).astype(np.float32)
        if self.record_raw_scores:
            self._raw_score_chunks.append((cur_idx_np.copy(), scores_np.copy()))
        order_f = np.lexsort((cur_idx_np, -scores_np))
        if self.spatial_block_size > 0:
            if self.spatial_grid_hw is None:
                raise ValueError("spatial_grid_hw must be provided when spatial_block_size > 0")
            exp_m = int(self.spatial_grid_hw[0]) * int(self.spatial_grid_hw[1])
            if m != exp_m:
                raise ValueError(f"Frame token count m={m} does not match spatial_grid_hw={self.spatial_grid_hw}")
            assert self._block_ids_np is not None
            is_block_rep_np = np.zeros(m, dtype=bool)
            seen_blocks = np.zeros(self._num_spatial_blocks, dtype=bool)
            for pos in order_f:
                bid = int(self._block_ids_np[pos])
                if not seen_blocks[bid]:
                    seen_blocks[bid] = True
                    is_block_rep_np[pos] = True
            scores_np = (scores_np + is_block_rep_np.astype(np.float32) * 2.0).astype(np.float32)
            order_f = np.lexsort((cur_idx_np, -scores_np))
        cur_slots_np = np.empty(m, dtype=np.int64)
        cur_slots_np[order_f] = np.arange(m, dtype=np.int64)

        if self.decay != 1.0 and self.buf_scores.size > 0:
            self.buf_scores = (self.buf_scores * self.decay).astype(np.float32)

        cur_frames_np = np.full(m, fid, dtype=np.int64)
        self.buf_indices = np.concatenate([self.buf_indices, cur_idx_np], axis=0)
        self.buf_units = np.concatenate([self.buf_units, cur_unit_np], axis=0)
        self.buf_scores = np.concatenate([self.buf_scores, scores_np], axis=0)
        self.buf_frames = np.concatenate([self.buf_frames, cur_frames_np], axis=0)
        self.buf_slots = np.concatenate([self.buf_slots, cur_slots_np], axis=0)
        if store_features:
            if self.buf_features is None:
                self.buf_features = feats_arr.copy()
            else:
                self.buf_features = np.concatenate([self.buf_features, feats_arr], axis=0)

        if self.buf_indices.size > self.capacity:
            evicted = _evict_streaming_buffer_np(
                self.buf_indices,
                self.buf_units,
                self.buf_scores,
                self.buf_frames,
                self.capacity,
                buf_slots=self.buf_slots,
                buf_features=self.buf_features,
                use_frame_anchor=self.use_frame_anchor,
                balanced_tie_break=self.balanced_tie_break,
            )
            self.buf_indices, self.buf_units, self.buf_scores, self.buf_frames, self.buf_slots = evicted[:5]
            if store_features:
                self.buf_features = evicted[5]

        self._prev_unit = cur_unit_np

    def get_indices(self) -> np.ndarray:
        if self.buf_indices is None or self.size == 0:
            return np.empty(0, dtype=np.int64)
        if self._is_torch:
            return np.sort(self.buf_indices.detach().cpu().numpy().astype(np.int64))
        return np.sort(self.buf_indices.astype(np.int64))

    def get_features(self) -> Any:
        return self.buf_features

    def get_raw_scores(self) -> np.ndarray:
        """Returns pre-boost per-token scores ordered by original token index."""
        if not self._raw_score_chunks or self._total_seen <= 0:
            return np.empty(0, dtype=np.float32)
        out = np.zeros(self._total_seen, dtype=np.float32)
        for idx_arr, score_arr in self._raw_score_chunks:
            out[idx_arr] = score_arr
        return out


def _run_streaming_selection(
    vis_tokens: Any,
    timestamps: Sequence[float] | np.ndarray,
    budget: int,
    decay: float = 1.0,
    *,
    use_intra_frame_dedup: bool = True,
    use_frame_anchor: bool = True,
    use_neutral_frame0: bool = True,
    balanced_tie_break: bool = True,
    spatial_block_size: int = 0,
    spatial_grid_hw: tuple[int, int] | None = None,
    intra_frame_dedup_order: str = "forward",
    record_raw_scores: bool = False,
    query_relevance: Any = None,
    query_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    n = int(vis_tokens.shape[0])
    if n == 0 or budget <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    if budget >= n and not record_raw_scores:
        return np.arange(n, dtype=np.int64), np.empty(0, dtype=np.float32)

    ts_np = np.asarray(timestamps, dtype=np.float32)
    is_torch = hasattr(vis_tokens, "detach") and hasattr(vis_tokens, "device")
    q_rel_all: Any = None
    if query_relevance is not None and float(query_weight) > 0.0:
        if is_torch:
            import torch

            q_rel_all = torch.as_tensor(query_relevance, device=vis_tokens.device, dtype=torch.float32).reshape(-1)
            if int(q_rel_all.numel()) != n:
                raise ValueError(f"query_relevance length ({int(q_rel_all.numel())}) != vis_tokens count ({n})")
        else:
            q_rel_all = np.asarray(query_relevance, dtype=np.float32).reshape(-1)
            if int(q_rel_all.size) != n:
                raise ValueError(f"query_relevance length ({int(q_rel_all.size)}) != vis_tokens count ({n})")

    buf = StreamingVisualMemoryBuffer(
        capacity=budget,
        decay=decay,
        use_intra_frame_dedup=use_intra_frame_dedup,
        use_frame_anchor=use_frame_anchor,
        use_neutral_frame0=use_neutral_frame0,
        balanced_tie_break=balanced_tie_break,
        spatial_block_size=spatial_block_size,
        spatial_grid_hw=spatial_grid_hw,
        intra_frame_dedup_order=intra_frame_dedup_order,
        record_raw_scores=record_raw_scores,
        query_weight=query_weight,
    )

    is_non_decreasing = bool(np.all(np.diff(ts_np) >= 0)) if n > 1 else True
    if is_non_decreasing:
        _, first_idx, counts = np.unique(ts_np, return_index=True, return_counts=True)
        order = np.argsort(first_idx)
        first_idx = first_idx[order]
        counts = counts[order]
        if is_torch:
            import torch

            all_idx = torch.arange(n, device=vis_tokens.device, dtype=torch.long)
            for fid, (st, cnt) in enumerate(zip(first_idx.tolist(), counts.tolist())):
                buf.ingest_frame(
                    vis_tokens[st : st + cnt],
                    frame_id=fid,
                    token_indices=all_idx[st : st + cnt],
                    query_relevance=q_rel_all[st : st + cnt] if q_rel_all is not None else None,
                )
        else:
            tokens_arr = np.asarray(vis_tokens, dtype=np.float32)
            for fid, (st, cnt) in enumerate(zip(first_idx.tolist(), counts.tolist())):
                buf.ingest_frame(
                    tokens_arr[st : st + cnt],
                    frame_id=fid,
                    token_indices=np.arange(st, st + cnt, dtype=np.int64),
                    query_relevance=q_rel_all[st : st + cnt] if q_rel_all is not None else None,
                )
    else:
        unique_ts = np.unique(ts_np)
        if is_torch:
            import torch

            ts_t = torch.as_tensor(ts_np, device=vis_tokens.device, dtype=torch.float32)
            for fid, t_val in enumerate(unique_ts.tolist()):
                cur_idx = torch.nonzero(ts_t == float(t_val), as_tuple=False).squeeze(1)
                buf.ingest_frame(
                    vis_tokens[cur_idx],
                    frame_id=fid,
                    token_indices=cur_idx,
                    query_relevance=q_rel_all[cur_idx] if q_rel_all is not None else None,
                )
        else:
            tokens_arr = np.asarray(vis_tokens, dtype=np.float32)
            for fid, t_val in enumerate(unique_ts.tolist()):
                cur_idx = np.flatnonzero(ts_np == float(t_val)).astype(np.int64)
                buf.ingest_frame(
                    tokens_arr[cur_idx],
                    frame_id=fid,
                    token_indices=cur_idx,
                    query_relevance=q_rel_all[cur_idx] if q_rel_all is not None else None,
                )

    return buf.get_indices(), buf.get_raw_scores()


def select_streaming_zero_probe(
    vis_tokens: Any,
    timestamps: Sequence[float] | np.ndarray,
    budget: int,
    decay: float = 1.0,
    *,
    use_intra_frame_dedup: bool = True,
    use_frame_anchor: bool = True,
    use_neutral_frame0: bool = True,
    balanced_tie_break: bool = True,
    spatial_block_size: int = 0,
    spatial_grid_hw: tuple[int, int] | None = None,
    intra_frame_dedup_order: str = "forward",
    query_relevance: Any = None,
    query_weight: float = 0.0,
) -> np.ndarray:
    """Strict-causal streaming visual token selector with an O(budget) buffer.

    Accepts either a GPU/CPU ``torch.Tensor`` or a ``np.ndarray``. Uses neutral
    frame-0 priors, causal intra-frame duplicate suppression, per-frame top-1
    anchor protection, optional intra-frame spatial-block coverage priority, and
    balanced slot tie-breaking (default ``decay=1.0``) with earlier global
    indices winning exact ties when anchors exceed capacity.
    """
    indices, _ = _run_streaming_selection(
        vis_tokens,
        timestamps,
        budget,
        decay=decay,
        use_intra_frame_dedup=use_intra_frame_dedup,
        use_frame_anchor=use_frame_anchor,
        use_neutral_frame0=use_neutral_frame0,
        balanced_tie_break=balanced_tie_break,
        spatial_block_size=spatial_block_size,
        spatial_grid_hw=spatial_grid_hw,
        intra_frame_dedup_order=intra_frame_dedup_order,
        record_raw_scores=False,
        query_relevance=query_relevance,
        query_weight=query_weight,
    )
    return indices


def select_streaming_zero_probe_with_scores(
    vis_tokens: Any,
    timestamps: Sequence[float] | np.ndarray,
    budget: int,
    decay: float = 1.0,
    *,
    use_intra_frame_dedup: bool = True,
    use_frame_anchor: bool = True,
    use_neutral_frame0: bool = True,
    balanced_tie_break: bool = True,
    spatial_block_size: int = 0,
    spatial_grid_hw: tuple[int, int] | None = None,
    intra_frame_dedup_order: str = "forward",
    query_relevance: Any = None,
    query_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs ``select_streaming_zero_probe`` and also returns per-token raw scores."""
    return _run_streaming_selection(
        vis_tokens,
        timestamps,
        budget,
        decay=decay,
        use_intra_frame_dedup=use_intra_frame_dedup,
        use_frame_anchor=use_frame_anchor,
        use_neutral_frame0=use_neutral_frame0,
        balanced_tie_break=balanced_tie_break,
        spatial_block_size=spatial_block_size,
        spatial_grid_hw=spatial_grid_hw,
        intra_frame_dedup_order=intra_frame_dedup_order,
        record_raw_scores=True,
        query_relevance=query_relevance,
        query_weight=query_weight,
    )


def _paired_probe_rows(groups):
    """Index complete prediction groups, failing before a comparison loses questions."""
    indexed = {}
    reference = None
    for group, rows in groups.items():
        by_key = {}
        for row in rows:
            key = (row["video_id"], row["question_id"])
            if not all(isinstance(v, str) and v.strip() for v in key) or key in by_key:
                raise ValueError(f"{group}: invalid or duplicate question key {key}")
            answer, pred = row.get("answer"), row.get("pred")
            if answer not in ("A", "B", "C", "D") or pred not in ("A", "B", "C", "D", "INVALID"):
                raise ValueError(f"{group}: invalid answer or prediction at {key}")
            if row.get("correct") != int(answer == pred):
                raise ValueError(f"{group}: incorrect stored score at {key}")
            by_key[key] = row
        if not by_key:
            raise ValueError(f"Missing predictions for {group}")
        if reference is None:
            reference = by_key
        elif by_key.keys() != reference.keys():
            raise ValueError(f"{group}: mismatched question keys {sorted(by_key.keys() ^ reference.keys())[:5]}")
        else:
            for key, row in by_key.items():
                if row["answer"] != reference[key]["answer"]:
                    raise ValueError(f"{group}: conflicting answer at {key}")
        indexed[group] = by_key
    if not indexed:
        raise ValueError("No prediction groups")
    return indexed


def summarize_probe1_results(
    records: Sequence[dict[str, Any]],
    *,
    budgets: Sequence[float],
    required_methods: Sequence[str] = ("StreamingZeroProbe", "UniformTemporalPruner", "FastV"),
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregates Probe 1 predictions by budget and computes paired stats vs baselines."""
    core = ("UniformTemporalPruner", "StreamingZeroProbe", "FastV")
    missing = set(required_methods) - {r["method"] for r in records}
    if missing:
        raise ValueError(f"Missing planned methods: {sorted(missing)}")
    full_rows = [r for r in records if r["method"] == "FullMemoryBaseline"]
    records = [r for r in records if r["method"] != "FullMemoryBaseline"]
    present = {r["method"] for r in records}
    # Core methods are optional only in streaming-only runs; ablations are auto-detected.
    methods = tuple(m for m in core if m in present or m == "StreamingZeroProbe") + tuple(
        sorted(present - set(core))
    )
    groups = {(float(b), method): [] for b in budgets for method in methods}
    for row in records:
        group = (float(row["budget_ratio"]), row["method"])
        if group not in groups:
            raise ValueError(f"Unexpected budget/method {group}")
        groups[group].append(row)
    # Full is budget-independent: replicate the same-entry reference under every budget.
    if full_rows:
        for b in budgets:
            groups[(float(b), "FullMemoryBaseline")] = list(full_rows)
        methods = methods + ("FullMemoryBaseline",)
    by_budget_method = _paired_probe_rows(groups)
    per_budget_rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    for b in budgets:
        for m in methods:
            mp = by_budget_method[(float(b), m)]
            vals = list(mp.values())
            per_budget_rows.append(
                {
                    "budget_ratio": float(b),
                    "method": m,
                    "num_questions": len(vals),
                    "correct": int(sum(int(r["correct"]) for r in vals)),
                    "accuracy": float(np.mean([r["correct"] for r in vals])),
                    "mean_wall_ms": float(np.mean([r["wall_ms"] for r in vals])),
                    "mean_select_ms": float(np.mean([r["select_ms"] for r in vals]))
                    if all("select_ms" in r for r in vals) else None,
                    "mean_decode_ms": float(np.mean([r["decode_ms"] for r in vals]))
                    if all("decode_ms" in r for r in vals) else None,
                    "mean_kept_tokens": float(np.mean([r["kept_visual_tokens"] for r in vals])),
                    "mean_kv_mib": float(np.mean([r["kv_mib"] for r in vals])),
                    "fastv_fallback_count": sum(r["fastv_attn_fallback"] for r in vals)
                    if m == "FastV" and all("fastv_attn_fallback" in r for r in vals) else None,
                }
            )

        ours_map = by_budget_method[(float(b), "StreamingZeroProbe")]
        sorted_keys = sorted(ours_map.keys())
        group_ids = [k[0] for k in sorted_keys]
        ours_scores = [float(ours_map[k]["correct"]) for k in sorted_keys]

        base_methods = [
            m for m in methods
            if m != "StreamingZeroProbe" and (m in core or m == "FullMemoryBaseline" or m.startswith("Streaming_"))
        ]
        for base_m in base_methods:
            base_map = by_budget_method[(float(b), base_m)]
            base_scores = [float(base_map[k]["correct"]) for k in sorted_keys]
            bs = grouped_paired_bootstrap(group_ids, ours_scores, base_scores, n_boot=n_boot, seed=seed)
            mc = exact_mcnemar_pvalue([x > 0.5 for x in ours_scores], [x > 0.5 for x in base_scores])
            comparisons.append(
                {
                    "budget_ratio": float(b),
                    "comparison": f"StreamingZeroProbe_vs_{base_m}",
                    "ours_correct": int(sum(x > 0.5 for x in ours_scores)),
                    "baseline_correct": int(sum(x > 0.5 for x in base_scores)),
                    "bootstrap": bs,
                    "mcnemar": mc,
                }
            )

    md = [
        "# Probe 1: High-Frame Strict-Causal StreamingZeroProbe vs Uniform & FastV",
        "",
        "| Budget | Method | Correct / Total | Acc | Mean Post-ViT (ms) | Kept Vis. Tokens | KV (MiB) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in per_budget_rows:
        md.append(
            f"| {r['budget_ratio']:.1%} | `{r['method']}` | {r['correct']} / {r['num_questions']} | "
            f"{r['accuracy']:.3f} | {r['mean_wall_ms']:.2f} | {r['mean_kept_tokens']:.1f} | {r['mean_kv_mib']:.2f} |"
        )
    if comparisons:
        md.extend(
            [
                "",
                "## Paired Comparisons (`StreamingZeroProbe` vs Baselines)",
                "",
                "| Budget | Comparison | Mean ΔAcc | 95% Bootstrap CI | Perm. p | McNemar (`n10/n01`, p) |",
                "|---:|---|---:|---|---:|---:|",
            ]
        )
        for c in comparisons:
            bs = c["bootstrap"]
            mc = c["mcnemar"]
            md.append(
                f"| {c['budget_ratio']:.1%} | `{c['comparison']}` | {bs['mean_delta']:+.3f} | "
                f"[{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}] | {bs['p_value']:.4f} | "
                f"{int(mc['n10_a_only'])} / {int(mc['n01_b_only'])}, p={mc['p_value']:.4f} |"
            )

    return {
        "task": "probe1",
        "per_budget": per_budget_rows,
        "comparisons": comparisons,
        "markdown": "\n".join(md) + "\n",
    }


def run_probe1(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    budget_grid: Sequence[float] = (0.125, 0.25),
    max_samples: int | None = None,
    dtype_name: str = "bfloat16",
    probe_layer: int = 2,
    attn_implementation: str | None = None,
    streaming_decay: float = 1.0,
    include_streaming_ablations: bool = False,
) -> dict[str, Any]:
    """Runs Probe 1 comparing Full, Uniform, StreamingZeroProbe (+optional ablations), and FastV."""
    import inspect
    import torch
    from PIL import Image

    if not budget_grid or len(set(budget_grid)) != len(budget_grid) or any(not np.isfinite(x) or not 0 < x <= 1 for x in budget_grid):
        raise ValueError(f"Invalid budget_grid: {budget_grid}")
    raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        items = items[: int(max_samples)]

    processor, model, submods, option_token_ids, image_token_id, spatial_merge_size = _load_qwen_model(
        model_name, dtype_name, attn_implementation
    )
    torch_dtype = next(model.parameters()).dtype
    try:
        lm_fwd_params = inspect.signature(submods["language_model"].forward).parameters
        cache_kwarg_name = "cache" if "cache" in lm_fwd_params else "past_key_values"
    except (TypeError, ValueError):
        cache_kwarg_name = "past_key_values"

    uniform_pruner = UniformTemporalPruner()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "probe1_predictions.jsonl"
    all_records: list[dict[str, Any]] = []

    with pred_path.open("w", encoding="utf-8") as pred_f, torch.inference_mode():
        for q_idx, item in enumerate(items):
            pil_frames = [Image.open(p).convert("RGB") for p in item["frame_paths"]]
            prompt_text = build_mcqa_prompt(item["question"], item["options"])
            content = [{"type": "image", "image": img} for img in pil_frames]
            content.append({"type": "text", "text": prompt_text})
            chat_text = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
            inputs = processor(text=[chat_text], images=pil_frames, padding=True, return_tensors="pt").to(model.device)
            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]
            pixel_values = inputs["pixel_values"].to(dtype=torch_dtype)
            image_grid_thw = inputs.get("image_grid_thw")

            inputs_embeds = submods["embed_tokens"](input_ids).clone()
            visual_mask_t = input_ids[0] == int(image_token_id)
            vis_out = (
                model.get_image_features(pixel_values, image_grid_thw)
                if hasattr(model, "get_image_features")
                else submods["visual"](pixel_values, grid_thw=image_grid_thw)
            )
            vis_feats = _unwrap_visual_features(vis_out).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            inputs_embeds[0, visual_mask_t] = vis_feats
            position_ids = _compute_rope_position_ids(
                submods["get_rope_index"],
                input_ids=input_ids,
                attention_mask=attention_mask,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
                visual_mask=visual_mask_t,
            )

            visual_mask_np = visual_mask_t.detach().cpu().numpy()
            num_vis = int(vis_feats.shape[0])
            grid_np = image_grid_thw.detach().cpu().numpy() if image_grid_thw is not None else None
            timestamps_np, fallback = _infer_visual_timestamps_checked(num_vis, grid_np, spatial_merge_size)
            if fallback:
                raise ValueError(f"Frame grid does not match visual tokens at {item['question_id']}")
            dummy_batch = MemoryTokenBatch(
                tokens=np.zeros((num_vis, 1), dtype=np.float32),
                timestamps=timestamps_np,
                attention_scores=np.ones(num_vis, dtype=np.float32),
            )

            vis_pos = np.flatnonzero(visual_mask_np)
            last_vis = int(vis_pos[-1]) if vis_pos.size > 0 else 0
            text_tail_mask = torch.zeros_like(visual_mask_t)
            text_tail_mask[last_vis + 1 :] = True

            # Precompute FastV probe once per question (shared across budgets, like StreamingZeroProbe)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_fv0 = time.perf_counter()
            probe_hidden, query_attn_np = _extract_shallow_layer_probe(
                submods["language_model"],
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                visual_mask_t=visual_mask_t,
                text_tail_mask=text_tail_mask,
                probe_layer=probe_layer,
            )
            fastv_fallback = False
            if query_attn_np is None:
                fastv_fallback = True
                aligned_vis = probe_hidden[0, visual_mask_t].float()
                vis_u = aligned_vis / torch.clamp(torch.linalg.norm(aligned_vis, dim=1, keepdim=True), min=1e-8)
                q_t = probe_hidden[0, text_tail_mask].mean(dim=0).float()
                q_u = q_t / torch.clamp(torch.linalg.norm(q_t), min=1e-8)
                query_attn_np = torch.matmul(vis_u, q_u).detach().cpu().numpy().astype(np.float32)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            fastv_probe_ms = (time.perf_counter() - t_fv0) * 1000.0

            ans = str(item["answer"]).strip().upper()

            # 0) FullMemoryBaseline on the same input/scoring entry (budget-independent, stored at 1.0)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            f_out = submods["language_model"](
                inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids, use_cache=True
            )
            f_logits = submods["lm_head"](f_out.last_hidden_state[:, -1:, :])[0, 0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            f_ms = (time.perf_counter() - t0) * 1000.0
            f_pred, _, _, f_inv = _score_option_logits(f_logits, option_token_ids)
            f_kv_bytes, _ = _measure_kv_cache_bytes(getattr(f_out, "past_key_values", None) or getattr(f_out, "cache", None))
            rec_f = {
                "video_id": item["video_id"],
                "question_id": item["question_id"],
                "duration": item["duration"],
                "method": "FullMemoryBaseline",
                "budget_ratio": 1.0,
                "answer": ans,
                "pred": f_pred,
                "correct": int(not f_inv and f_pred == ans),
                "wall_ms": f_ms,
                "original_visual_tokens": num_vis,
                "kept_visual_tokens": num_vis,
                "kv_mib": float(f_kv_bytes / (1024.0 * 1024.0)),
            }
            all_records.append(rec_f)
            pred_f.write(json.dumps(_sanitize_json_value(rec_f), ensure_ascii=False, allow_nan=False) + "\n")
            del f_out

            for b in budget_grid:
                budget = max(1, int(round(num_vis * float(b))))

                # 1) UniformTemporalPruner
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                u_res = uniform_pruner.compress(dummy_batch, budget=budget)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_uniform_decode = time.perf_counter()
                u_mask = build_keep_mask_from_visual_indices(visual_mask_np, u_res.kept_indices)
                u_t = torch.from_numpy(u_mask).to(device=inputs_embeds.device)
                u_pos = position_ids[:, :, u_t] if position_ids.ndim == 3 else position_ids[:, u_t]
                u_out = submods["language_model"](
                    inputs_embeds=inputs_embeds[:, u_t, :],
                    attention_mask=attention_mask[:, u_t],
                    position_ids=u_pos,
                    use_cache=True,
                )
                u_logits = submods["lm_head"](u_out.last_hidden_state[:, -1:, :])[0, 0]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_end = time.perf_counter()
                u_ms = (t_end - t0) * 1000.0
                u_pred, _, _, u_inv = _score_option_logits(u_logits, option_token_ids)
                u_kv_bytes, _ = _measure_kv_cache_bytes(getattr(u_out, "past_key_values", None) or getattr(u_out, "cache", None))
                rec_u = {
                    "video_id": item["video_id"],
                    "question_id": item["question_id"],
                    "duration": item["duration"],
                    "method": "UniformTemporalPruner",
                    "budget_ratio": float(b),
                    "answer": ans,
                    "pred": u_pred,
                    "correct": int(not u_inv and u_pred == ans),
                    "wall_ms": u_ms,
                    "select_ms": (t_uniform_decode - t0) * 1000.0,
                    "decode_ms": (t_end - t_uniform_decode) * 1000.0,
                    "original_visual_tokens": num_vis,
                    "kept_visual_tokens": int(u_res.kept_indices.size),
                    "kv_mib": float(u_kv_bytes / (1024.0 * 1024.0)),
                }
                all_records.append(rec_u)
                pred_f.write(json.dumps(_sanitize_json_value(rec_u), ensure_ascii=False, allow_nan=False) + "\n")

                # 2) StreamingZeroProbe (+ optional single-variable ablations); select/decode timed separately
                variants: list[tuple[str, dict[str, Any]]] = [
                    ("StreamingZeroProbe", {"decay": streaming_decay}),
                ]
                if include_streaming_ablations:
                    variants += [
                        ("Streaming_DecayOnly098", {"decay": 0.98}),
                        ("Streaming_Decay098", {"decay": 0.98, "balanced_tie_break": False}),
                        ("Streaming_wo_IntraDedup", {"decay": streaming_decay, "use_intra_frame_dedup": False}),
                        ("Streaming_wo_Anchor", {"decay": streaming_decay, "use_frame_anchor": False}),
                        ("Streaming_wo_NeutralF0", {"decay": streaming_decay, "use_neutral_frame0": False}),
                    ]
                for v_name, v_kwargs in variants:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    s_idx = select_streaming_zero_probe(vis_feats, timestamps_np, budget=budget, **v_kwargs)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    select_ms = (time.perf_counter() - t0) * 1000.0
                    t1 = time.perf_counter()
                    s_mask = build_keep_mask_from_visual_indices(visual_mask_np, s_idx)
                    s_t = torch.from_numpy(s_mask).to(device=inputs_embeds.device)
                    s_pos = position_ids[:, :, s_t] if position_ids.ndim == 3 else position_ids[:, s_t]
                    s_out = submods["language_model"](
                        inputs_embeds=inputs_embeds[:, s_t, :],
                        attention_mask=attention_mask[:, s_t],
                        position_ids=s_pos,
                        use_cache=True,
                    )
                    s_logits = submods["lm_head"](s_out.last_hidden_state[:, -1:, :])[0, 0]
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    decode_ms = (time.perf_counter() - t1) * 1000.0
                    s_pred, _, _, s_inv = _score_option_logits(s_logits, option_token_ids)
                    s_kv_bytes, _ = _measure_kv_cache_bytes(getattr(s_out, "past_key_values", None) or getattr(s_out, "cache", None))
                    rec_s = {
                        "video_id": item["video_id"],
                        "question_id": item["question_id"],
                        "duration": item["duration"],
                        "method": v_name,
                        "budget_ratio": float(b),
                        "answer": ans,
                        "pred": s_pred,
                        "correct": int(not s_inv and s_pred == ans),
                        "wall_ms": select_ms + decode_ms,
                        "select_ms": select_ms,
                        "decode_ms": decode_ms,
                        "original_visual_tokens": num_vis,
                        "kept_visual_tokens": int(s_idx.size),
                        "kv_mib": float(s_kv_bytes / (1024.0 * 1024.0)),
                        "frames_kept": int(np.unique(timestamps_np[s_idx]).size),
                    }
                    all_records.append(rec_s)
                    pred_f.write(json.dumps(_sanitize_json_value(rec_s), ensure_ascii=False, allow_nan=False) + "\n")

                # 3) FastV (layer-2 GQA text-to-visual attention top-K in-flight pruning)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                fv_idx = np.sort(np.argsort(-query_attn_np, kind="stable")[:budget].astype(np.int64))
                fv_mask = build_keep_mask_from_visual_indices(visual_mask_np, fv_idx)
                fv_t = torch.from_numpy(fv_mask).to(device=inputs_embeds.device)
                fv_pos = position_ids[:, :, fv_t] if position_ids.ndim == 3 else position_ids[:, fv_t]
                fv_len = int(fv_t.sum().item())
                fv_logits, fv_kv = _run_layers_from_probe(
                    submods["language_model"],
                    submods["lm_head"],
                    probe_hidden[:, fv_t, :],
                    fv_pos,
                    probe_layer + 1,
                    past_key_values=None,
                    cache_position=torch.arange(0, fv_len, device=inputs_embeds.device, dtype=torch.long),
                    use_cache=True,
                    cache_kwarg_name=cache_kwarg_name,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                fv_ms = fastv_probe_ms + (time.perf_counter() - t0) * 1000.0
                fv_pred, _, _, fv_inv = _score_option_logits(fv_logits, option_token_ids)
                fv_kv_bytes, _ = _measure_kv_cache_bytes(fv_kv)
                rec_fv = {
                    "video_id": item["video_id"],
                    "question_id": item["question_id"],
                    "duration": item["duration"],
                    "method": "FastV",
                    "budget_ratio": float(b),
                    "answer": ans,
                    "pred": fv_pred,
                    "correct": int(not fv_inv and fv_pred == ans),
                    "wall_ms": fv_ms,
                    "fastv_attn_fallback": fastv_fallback,
                    "original_visual_tokens": num_vis,
                    "kept_visual_tokens": int(fv_idx.size),
                    "kv_mib": float(fv_kv_bytes / (1024.0 * 1024.0)),
                }
                all_records.append(rec_fv)
                pred_f.write(json.dumps(_sanitize_json_value(rec_fv), ensure_ascii=False, allow_nan=False) + "\n")

            del inputs, pixel_values, vis_feats, inputs_embeds, probe_hidden
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (q_idx + 1) % 5 == 0 or q_idx + 1 == len(items):
                print(f"[probe1] Processed {q_idx + 1}/{len(items)} questions")

    planned = ["UniformTemporalPruner", "FastV", "FullMemoryBaseline", *(name for name, _ in variants)]
    summary = summarize_probe1_results(all_records, budgets=budget_grid, required_methods=planned)
    summary.update({"model": model_name, "dtype": dtype_name, "num_questions": len(items), "probe_layer": probe_layer})
    (out_dir / "probe1_summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    (out_dir / "PROBE1.md").write_text(summary["markdown"], encoding="utf-8")
    return summary


def summarize_probe2_adaptive(
    records_by_frames: dict[int, list[dict[str, Any]]],
    *,
    thresholds: Sequence[float] = (0.70, 0.78, 0.85, 0.90),
    pairs: Sequence[tuple[int, int]] = ((16, 128), (32, 128), (16, 64)),
    ref_frames: Sequence[int] = (32, 48, 64),
    n_seeds: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Computes single-pass frame ladder and adaptive entropy-gated re-sampling stats."""
    frame_counts = sorted(records_by_frames.keys())
    maps = _paired_probe_rows(records_by_frames)
    common_keys = sorted(next(iter(maps.values())))
    group_ids = [k[0] for k in common_keys]
    n_q = len(common_keys)

    single_pass = []
    for f in frame_counts:
        rows = [maps[f][k] for k in common_keys]
        single_pass.append(
            {
                "num_frames": f,
                "num_questions": n_q,
                "correct": int(sum(int(r["correct"]) for r in rows)),
                "accuracy": float(np.mean([r["correct"] for r in rows])),
                "mean_wall_ms": float(np.mean([r["wall_ms"] for r in rows])),
            }
        )

    adaptive_rows = []
    for low_f, high_f in pairs:
        if low_f not in maps or high_f not in maps:
            continue
        low_map = maps[low_f]
        high_map = maps[high_f]
        low_scores = np.array([int(low_map[k]["correct"]) for k in common_keys], dtype=np.int64)
        high_scores = np.array([int(high_map[k]["correct"]) for k in common_keys], dtype=np.int64)
        low_ms = np.array([float(low_map[k]["wall_ms"]) for k in common_keys], dtype=np.float64)
        high_ms = np.array([float(high_map[k]["wall_ms"]) for k in common_keys], dtype=np.float64)
        ents = np.array([float(low_map[k]["vlm_entropy"]) for k in common_keys], dtype=np.float64)

        for thr in thresholds:
            trig = ents >= float(thr)
            k_trig = int(np.sum(trig))
            gate_scores = np.where(trig, high_scores, low_scores)
            gate_wall = low_ms + np.where(trig, high_ms, 0.0)
            avg_frames = float(low_f + (k_trig / n_q) * high_f)
            w2r = int(np.sum(trig & (low_scores == 0) & (high_scores == 1)))
            r2w = int(np.sum(trig & (low_scores == 1) & (high_scores == 0)))

            rand_accs = []
            for s_idx in range(int(n_seeds)):
                rng = np.random.default_rng(int(seed) + s_idx)
                chosen = np.zeros(n_q, dtype=bool)
                if k_trig > 0:
                    chosen[rng.choice(n_q, size=k_trig, replace=False)] = True
                rand_accs.append(float(np.mean(np.where(chosen, high_scores, low_scores))))

            vs_refs: dict[str, Any] = {}
            for rf in ref_frames:
                if rf not in maps:
                    continue
                ref_scores = [float(maps[rf][k]["correct"]) for k in common_keys]
                ref_ms = float(np.mean([float(maps[rf][k]["wall_ms"]) for k in common_keys]))
                bs = grouped_paired_bootstrap(group_ids, gate_scores.tolist(), ref_scores, seed=seed)
                mc = exact_mcnemar_pvalue([bool(x) for x in gate_scores], [x > 0.5 for x in ref_scores])
                vs_refs[f"{rf}f"] = {
                    "ref_acc": float(np.mean(ref_scores)),
                    "ref_wall_ms": ref_ms,
                    "wall_diff_ms": float(np.mean(gate_wall) - ref_ms),
                    "bootstrap": bs,
                    "mcnemar": mc,
                }

            adaptive_rows.append(
                {
                    "pair": f"{low_f}->{high_f}",
                    "low_frames": low_f,
                    "high_frames": high_f,
                    "threshold": float(thr),
                    "triggered": k_trig,
                    "trigger_rate": float(k_trig / n_q),
                    "avg_frames": avg_frames,
                    "mean_wall_ms": float(np.mean(gate_wall)),
                    "correct": int(np.sum(gate_scores)),
                    "accuracy": float(np.mean(gate_scores)),
                    "wrong_to_right": w2r,
                    "right_to_wrong": r2w,
                    "net_gain_vs_low": w2r - r2w,
                    "matched_k_rand_mean_acc": float(np.mean(rand_accs)),
                    "matched_k_rand_std_acc": float(np.std(rand_accs)),
                    "vs_single_pass": vs_refs,
                }
            )

    md = [
        "# Probe 2: Confidence-Calibrated Frame Re-sampling vs Single-Pass Uniform",
        "",
        "## 1. Single-Pass Uniform Frame Ladder",
        "",
        "| Frames | Correct / Total | Acc | Mean Cold Wall-Clock (ms) |",
        "|---:|---:|---:|---:|",
    ]
    for s in single_pass:
        md.append(f"| {s['num_frames']} | {s['correct']} / {s['num_questions']} | {s['accuracy']:.3f} | {s['mean_wall_ms']:.2f} |")

    md.extend(
        [
            "",
            "## 2. Adaptive Entropy-Gated Re-sampling (`low_f -> high_f`)",
            "",
            "| Route | Thr | Trig | Avg Frames | Avg Wall (ms) | Gate Acc | Rand Mean±Std | W->R / R->W | vs Single-Pass Ref |",
            "|---|---:|---:|---:|---:|---:|---|---:|---|",
        ]
    )
    for a in adaptive_rows:
        ref_parts = []
        for rname, rval in a["vs_single_pass"].items():
            bs = rval["bootstrap"]
            ref_parts.append(f"{rname}: {bs['mean_delta']:+.3f} (p={bs['p_value']:.3f}, Δt={rval['wall_diff_ms']:+.0f}ms)")
        md.append(
            f"| `{a['pair']}` | {a['threshold']:.2f} | {a['triggered']}/{n_q} | {a['avg_frames']:.1f} | "
            f"{a['mean_wall_ms']:.1f} | {a['accuracy']:.3f} | "
            f"{a['matched_k_rand_mean_acc']:.3f}±{a['matched_k_rand_std_acc']:.3f} | "
            f"{a['wrong_to_right']} / {a['right_to_wrong']} | " + ("; ".join(ref_parts) or "-") + " |"
        )

    return {
        "task": "probe2",
        "num_questions": n_q,
        "num_videos": len(set(group_ids)),
        "single_pass": single_pass,
        "adaptive": adaptive_rows,
        "markdown": "\n".join(md) + "\n",
    }


def run_probe2(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    frame_grid: Sequence[int] = (16, 32, 48, 64, 128),
    max_samples: int | None = None,
    dtype_name: str = "bfloat16",
    attn_implementation: str | None = None,
) -> dict[str, Any]:
    """Runs Probe 2 across `frame_grid` and computes adaptive re-sampling tables."""
    import torch
    from PIL import Image

    if not frame_grid or len(set(frame_grid)) != len(frame_grid) or any(x < 1 for x in frame_grid):
        raise ValueError(f"Invalid frame_grid: {frame_grid}")
    raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        items = items[: int(max_samples)]

    processor, model, _, option_token_ids, _, _ = _load_qwen_model(model_name, dtype_name, attn_implementation)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "probe2_predictions.jsonl"
    records_by_frames: dict[int, list[dict[str, Any]]] = {int(f): [] for f in frame_grid}

    with pred_path.open("w", encoding="utf-8") as pred_f, torch.inference_mode():
        for f_cnt in frame_grid:
            f_int = int(f_cnt)
            for q_idx, item in enumerate(items):
                paths = item["frame_paths"]
                if f_int > len(paths):
                    raise ValueError(f"{item['question_id']}: requested {f_int} frames, found {len(paths)}")
                if f_int == len(paths):
                    sub_paths = paths
                else:
                    idx = np.linspace(0, len(paths) - 1, f_int, dtype=int)
                    sub_paths = [paths[int(i)] for i in idx]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pil_frames = [Image.open(p).convert("RGB") for p in sub_paths]
                prompt_text = build_mcqa_prompt(item["question"], item["options"])
                content = [{"type": "image", "image": img} for img in pil_frames]
                content.append({"type": "text", "text": prompt_text})
                chat_text = processor.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
                inputs = processor(text=[chat_text], images=pil_frames, padding=True, return_tensors="pt").to(model.device)
                out = model(**inputs, use_cache=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t0) * 1000.0

                pred, ent, _, is_inv = _score_option_logits(out.logits[0, -1], option_token_ids)
                ans = str(item["answer"]).strip().upper()
                rec = {
                    "num_frames": f_int,
                    "sample_frame_paths": [sub_paths[0], sub_paths[len(sub_paths) // 2], sub_paths[-1]],
                    "sample_frame_sizes": [list(pil_frames[i].size) for i in (0, len(pil_frames) // 2, -1)],
                    "video_id": item["video_id"],
                    "question_id": item["question_id"],
                    "duration": item["duration"],
                    "answer": ans,
                    "pred": pred,
                    "correct": int(not is_inv and pred == ans),
                    "vlm_entropy": ent,
                    "wall_ms": wall_ms,
                }
                records_by_frames[f_int].append(rec)
                pred_f.write(json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
                del out, inputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if (q_idx + 1) % 10 == 0 or q_idx + 1 == len(items):
                    print(f"[probe2@{f_int}f] Processed {q_idx + 1}/{len(items)} questions")

    summary = summarize_probe2_adaptive(records_by_frames)
    summary.update({"model": model_name, "dtype": dtype_name, "frame_grid": [int(f) for f in frame_grid]})
    (out_dir / "probe2_summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    (out_dir / "PROBE2.md").write_text(summary["markdown"], encoding="utf-8")
    return summary


def summarize_probe2_resolution(
    records_by_res: dict[int, list[dict[str, Any]]],
    *,
    thresholds: Sequence[float] = (0.70, 0.78, 0.85, 0.90),
    low_res: int = 280,
    high_res: int = 560,
    ref_res: Sequence[int] = (392, 560),
    n_seeds: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Computes single-pass resolution ladder and adaptive low->high resolution escalation stats."""
    res_list = sorted(records_by_res.keys())
    maps = _paired_probe_rows(records_by_res)
    common_keys = sorted(next(iter(maps.values())))
    group_ids = [k[0] for k in common_keys]
    n_q = len(common_keys)

    single_pass = []
    for r in res_list:
        rows = [maps[r][k] for k in common_keys]
        single_pass.append(
            {
                "frame_size": r,
                "num_questions": n_q,
                "correct": int(sum(int(rec["correct"]) for rec in rows)),
                "accuracy": float(np.mean([rec["correct"] for rec in rows])),
                "mean_wall_ms": float(np.mean([rec["wall_ms"] for rec in rows])),
                "mean_visual_tokens": float(np.mean([rec.get("visual_tokens", 0) for rec in rows])),
            }
        )

    if low_res not in maps or high_res not in maps:
        raise ValueError(f"Expected both low_res={low_res} and high_res={high_res} in records_by_res")
    low_map = maps[low_res]
    high_map = maps[high_res]
    low_scores = np.array([int(low_map[k]["correct"]) for k in common_keys], dtype=np.int64)
    high_scores = np.array([int(high_map[k]["correct"]) for k in common_keys], dtype=np.int64)
    low_ms = np.array([float(low_map[k]["wall_ms"]) for k in common_keys], dtype=np.float64)
    high_ms = np.array([float(high_map[k]["wall_ms"]) for k in common_keys], dtype=np.float64)
    low_tok = np.array([float(low_map[k].get("visual_tokens", 0)) for k in common_keys], dtype=np.float64)
    high_tok = np.array([float(high_map[k].get("visual_tokens", 0)) for k in common_keys], dtype=np.float64)
    ents = np.array([float(low_map[k]["vlm_entropy"]) for k in common_keys], dtype=np.float64)

    adaptive_rows = []
    for thr in thresholds:
        trig = ents >= float(thr)
        k_trig = int(np.sum(trig))
        gate_scores = np.where(trig, high_scores, low_scores)
        gate_wall = low_ms + np.where(trig, high_ms, 0.0)
        gate_tok = low_tok + np.where(trig, high_tok, 0.0)
        w2r = int(np.sum(trig & (low_scores == 0) & (high_scores == 1)))
        r2w = int(np.sum(trig & (low_scores == 1) & (high_scores == 0)))

        rand_accs = []
        for s_idx in range(int(n_seeds)):
            rng = np.random.default_rng(int(seed) + s_idx)
            chosen = np.zeros(n_q, dtype=bool)
            if k_trig > 0:
                chosen[rng.choice(n_q, size=k_trig, replace=False)] = True
            rand_accs.append(float(np.mean(np.where(chosen, high_scores, low_scores))))

        vs_refs: dict[str, Any] = {}
        for rr in ref_res:
            if rr not in maps:
                continue
            ref_scores = [float(maps[rr][k]["correct"]) for k in common_keys]
            ref_ms = float(np.mean([float(maps[rr][k]["wall_ms"]) for k in common_keys]))
            bs = grouped_paired_bootstrap(group_ids, gate_scores.tolist(), ref_scores, seed=seed)
            mc = exact_mcnemar_pvalue([bool(x) for x in gate_scores], [x > 0.5 for x in ref_scores])
            vs_refs[f"{rr}px"] = {
                "ref_acc": float(np.mean(ref_scores)),
                "ref_wall_ms": ref_ms,
                "wall_diff_ms": float(np.mean(gate_wall) - ref_ms),
                "bootstrap": bs,
                "mcnemar": mc,
            }

        adaptive_rows.append(
            {
                "route": f"{low_res}px->{high_res}px",
                "low_res": low_res,
                "high_res": high_res,
                "threshold": float(thr),
                "triggered": k_trig,
                "trigger_rate": float(k_trig / n_q),
                "mean_wall_ms": float(np.mean(gate_wall)),
                "mean_total_vis_tokens": float(np.mean(gate_tok)),
                "correct": int(np.sum(gate_scores)),
                "accuracy": float(np.mean(gate_scores)),
                "wrong_to_right": w2r,
                "right_to_wrong": r2w,
                "net_gain_vs_low": w2r - r2w,
                "matched_k_rand_mean_acc": float(np.mean(rand_accs)),
                "matched_k_rand_std_acc": float(np.std(rand_accs)),
                "vs_single_pass": vs_refs,
            }
        )

    md = [
        "# Probe 2 (Resolution): Confidence-Calibrated Resolution Escalation vs Single-Pass",
        "",
        "## 1. Single-Pass Resolution Ladder",
        "",
        "| Long-Edge (px) | Correct / Total | Acc | Mean Cold Wall-Clock (ms) | Mean Vis. Tokens |",
        "|---:|---:|---:|---:|---:|",
    ]
    for s in single_pass:
        md.append(
            f"| {s['frame_size']} | {s['correct']} / {s['num_questions']} | {s['accuracy']:.3f} | "
            f"{s['mean_wall_ms']:.2f} | {s['mean_visual_tokens']:.1f} |"
        )
    md.extend(
        [
            "",
            f"## 2. Adaptive Entropy-Gated Escalation (`{low_res}px -> {high_res}px`)",
            "",
            "| Route | Thr | Trig | Avg Wall (ms) | Avg Vis. Tok | Gate Acc | Rand Mean±Std | W->R / R->W | vs Single-Pass Ref |",
            "|---|---:|---:|---:|---:|---:|---|---:|---|",
        ]
    )
    for a in adaptive_rows:
        ref_parts = []
        for rname, rval in a["vs_single_pass"].items():
            bs = rval["bootstrap"]
            ref_parts.append(f"{rname}: {bs['mean_delta']:+.3f} (p={bs['p_value']:.3f}, Δt={rval['wall_diff_ms']:+.0f}ms)")
        md.append(
            f"| `{a['route']}` | {a['threshold']:.2f} | {a['triggered']}/{n_q} | {a['mean_wall_ms']:.1f} | "
            f"{a['mean_total_vis_tokens']:.0f} | {a['accuracy']:.3f} | "
            f"{a['matched_k_rand_mean_acc']:.3f}±{a['matched_k_rand_std_acc']:.3f} | "
            f"{a['wrong_to_right']} / {a['right_to_wrong']} | " + ("; ".join(ref_parts) or "-") + " |"
        )

    return {
        "task": "probe2_resolution",
        "num_questions": n_q,
        "num_videos": len(set(group_ids)),
        "single_pass": single_pass,
        "adaptive": adaptive_rows,
        "markdown": "\n".join(md) + "\n",
    }


def run_probe2_resolution(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    res_grid: Sequence[int] = (280, 392, 560),
    num_frames: int = 32,
    low_manifest_path: Path | None = None,
    max_samples: int | None = None,
    dtype_name: str = "bfloat16",
    attn_implementation: str | None = None,
) -> dict[str, Any]:
    """Runs Probe 2 across `res_grid` (e.g. 280/392/560px) at fixed `num_frames`."""
    import torch
    from PIL import Image

    res_sorted = sorted(int(r) for r in res_grid)
    if num_frames < 1 or len(res_sorted) < 2 or len(set(res_sorted)) != len(res_sorted) or min(res_sorted) < 16:
        raise ValueError(f"Expected >= 2 valid resolutions in res_grid, got {res_grid}")

    raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        items = items[: int(max_samples)]

    low_paths_by_key: dict[tuple[str, str], list[str]] = {}
    if low_manifest_path is not None:
        low_raw = [json.loads(l) for l in low_manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        low_items = validate_manifest_items(low_raw, require_frames=True)
        low_paths_by_key = {(it["video_id"], it["question_id"]): it["frame_paths"] for it in low_items}
        for item in items:
            key = (item["video_id"], item["question_id"])
            if key not in low_paths_by_key:
                raise ValueError(f"Low-resolution manifest missing {key}")
        low_answers = {(r["video_id"], r["question_id"]): r["answer"] for r in low_items}
        if any(low_answers[(r["video_id"], r["question_id"])] != r["answer"] for r in items):
            raise ValueError("Low-resolution manifest has conflicting answers")


    processor, model, _, option_token_ids, image_token_id, _ = _load_qwen_model(
        model_name, dtype_name, attn_implementation
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "probe2_res_predictions.jsonl"
    records_by_res: dict[int, list[dict[str, Any]]] = {r: [] for r in res_sorted}

    with pred_path.open("w", encoding="utf-8") as pred_f, torch.inference_mode():
        for res in res_sorted:
            for q_idx, item in enumerate(items):
                key = (item["video_id"], item["question_id"])
                use_pre_low = res == res_sorted[0] and key in low_paths_by_key
                paths = low_paths_by_key[key] if use_pre_low else item["frame_paths"]
                if num_frames > len(paths):
                    raise ValueError(f"{key}: requested {num_frames} frames, found {len(paths)}")
                if num_frames == len(paths):
                    sub_paths = paths
                else:
                    idx = np.linspace(0, len(paths) - 1, num_frames, dtype=int)
                    sub_paths = [paths[int(i)] for i in idx]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pil_frames = [
                    Image.open(p).convert("RGB") if use_pre_low else _resize_long_edge(Image.open(p).convert("RGB"), res)
                    for p in sub_paths
                ]
                if any(max(img.size) != res for img in pil_frames):
                    raise ValueError(f"{key}: input frames do not reach the requested {res}px long edge")
                prompt_text = build_mcqa_prompt(item["question"], item["options"])
                content = [{"type": "image", "image": img} for img in pil_frames]
                content.append({"type": "text", "text": prompt_text})
                chat_text = processor.apply_chat_template(
                    [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                )
                inputs = processor(text=[chat_text], images=pil_frames, padding=True, return_tensors="pt").to(model.device)
                vis_tokens = int((inputs["input_ids"][0] == int(image_token_id)).sum().item())
                out = model(**inputs, use_cache=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t0) * 1000.0

                pred, ent, _, is_inv = _score_option_logits(out.logits[0, -1], option_token_ids)
                ans = str(item["answer"]).strip().upper()
                rec = {
                    "frame_size": res,
                    "num_frames": len(sub_paths),
                    "visual_tokens": vis_tokens,
                    "sample_frame_paths": [sub_paths[0], sub_paths[len(sub_paths) // 2], sub_paths[-1]],
                    "sample_frame_sizes": [list(pil_frames[i].size) for i in (0, len(pil_frames) // 2, -1)],
                    "used_premade_low_manifest": bool(use_pre_low),
                    "video_id": item["video_id"],
                    "question_id": item["question_id"],
                    "duration": item["duration"],
                    "answer": ans,
                    "pred": pred,
                    "correct": int(not is_inv and pred == ans),
                    "vlm_entropy": ent,
                    "wall_ms": wall_ms,
                }
                records_by_res[res].append(rec)
                pred_f.write(json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
                del out, inputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if (q_idx + 1) % 10 == 0 or q_idx + 1 == len(items):
                    print(f"[probe2@{res}px] Processed {q_idx + 1}/{len(items)} questions")

    summary = summarize_probe2_resolution(
        records_by_res,
        low_res=res_sorted[0],
        high_res=res_sorted[-1],
        ref_res=res_sorted,
    )
    summary.update({"model": model_name, "dtype": dtype_name, "res_grid": res_sorted, "num_frames": num_frames})
    (out_dir / "probe2_res_summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    (out_dir / "PROBE2_RES.md").write_text(summary["markdown"], encoding="utf-8")
    return summary


def _build_chunked_vision_prefix_ids(
    user_prefix_ids: Sequence[int],
    per_frame_token_counts: Sequence[int],
    vision_start_id: int,
    image_token_id: int,
    vision_end_id: int,
) -> list[int]:
    """Builds exact Qwen multi-image prefix token IDs without running full-video tokenization."""
    ids = list(int(x) for x in user_prefix_ids)
    vs, img, ve = int(vision_start_id), int(image_token_id), int(vision_end_id)
    for cnt in per_frame_token_counts:
        n_tok = int(cnt)
        if n_tok < 0:
            raise ValueError(f"Frame token count must be non-negative, got {n_tok}")
        ids.append(vs)
        ids.extend([img] * n_tok)
        ids.append(ve)
    return ids


def run_probe1_streaming_online(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    budget_grid: Sequence[float] = (0.125, 0.25),
    chunk_frames: int = 8,
    fixed_capacities: Sequence[int] | None = None,
    max_samples: int | None = None,
    dtype_name: str = "bfloat16",
    attn_implementation: str | None = None,
    streaming_decay: float = 1.0,
    include_full: bool = False,
) -> dict[str, Any]:
    """True chunked online StreamingZeroProbe with bounded preprocessing and zero-image-IO warm hits.

    Frames are opened, preprocessed, ViT-encoded ``chunk_frames`` at a time, and fed straight
    into a fixed-capacity ``StreamingVisualMemoryBuffer``; raw chunk images/tensors are freed
    before loading the next chunk. Subsequent questions for the same ``video_id`` skip image
    I/O and preprocessing completely, reusing the cached selected features and full-length position metadata. Optionally
    evaluates ``FullMemoryBaseline`` in a separate pass with OOM protection (``include_full=True``).
    """
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")
    raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        items = items[: int(max_samples)]

    # Group by video_id preserving first-seen order so Q1 is cold and Q2/Q3 hit the cache.
    by_video: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        group = by_video.setdefault(it["video_id"], [])
        if group and group[0]["frame_paths"] != it["frame_paths"]:
            raise ValueError(f"Conflicting ordered frames for {it['video_id']} at {it['question_id']}")
        group.append(it)
    ordered_items = [it for v_items in by_video.values() for it in v_items]

    if fixed_capacities is not None:
        if not fixed_capacities or any(type(c) is not int or c < 1 for c in fixed_capacities) or len(set(fixed_capacities)) != len(fixed_capacities):
            raise ValueError(f"Invalid fixed_capacities: {fixed_capacities}")
        settings = [(f"cap{c}", None, c) for c in fixed_capacities]
    else:
        if not budget_grid or len(set(budget_grid)) != len(budget_grid) or any(not 0 < b <= 1 for b in budget_grid):
            raise ValueError(f"Invalid budget_grid: {budget_grid}")
        settings = [(f"b{float(b)}", float(b), None) for b in budget_grid]

    import torch
    from PIL import Image

    processor, model, submods, option_token_ids, image_token_id, spatial_merge_size = _load_qwen_model(
        model_name, dtype_name, attn_implementation
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    executed_manifest = out_dir / "probe1_online_manifest.jsonl"
    with executed_manifest.open("w", encoding="utf-8") as manifest_out:
        for item in ordered_items:
            manifest_out.write(json.dumps(item, ensure_ascii=False) + "\n")
    git = shutil.which("git")
    revision = subprocess.run([git, "rev-parse", "--verify", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, check=False).stdout.strip() if git else None
    config = {
        "git_commit": revision or None,
        "input_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(executed_manifest.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "argv": sys.argv, "model": model_name, "dtype": dtype_name,
        "attention_backend": getattr(model.config, "_attn_implementation", None),
        "settings": settings, "chunk_frames": chunk_frames, "decay": streaming_decay,
        "include_full": include_full,
        "model_baseline_allocated_mib": torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else None,
    }
    (out_dir / "probe1_online_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch_dtype = next(model.parameters()).dtype
    merge_sq = max(int(spatial_merge_size) ** 2, 1)
    tok = processor.tokenizer
    marker = "__ONLINE_SPLIT__"
    marker_chat = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": marker}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    user_prefix_str, _ = marker_chat.split(marker, 1)
    user_prefix_ids = tok.encode(user_prefix_str, add_special_tokens=False)
    vision_start_id = int(tok.convert_tokens_to_ids("<|vision_start|>"))
    vision_end_id = int(tok.convert_tokens_to_ids("<|vision_end|>"))

    # Check splicing against the loaded processor once, outside every timed request.
    first = ordered_items[0]
    sample_text = build_mcqa_prompt(first["question"], first["options"])
    sample_images = [Image.new("RGB", size) for size in ((56, 56), (84, 56))]
    content = [{"type": "image", "image": im} for im in sample_images] + [{"type": "text", "text": sample_text}]
    native_chat = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    native = processor(text=[native_chat], images=sample_images, return_tensors="pt")
    counts = native["image_grid_thw"].prod(dim=1).tolist()
    prefix = _build_chunked_vision_prefix_ids(user_prefix_ids, [n // merge_sq for n in counts],
                                              vision_start_id, image_token_id, vision_end_id)

    def question_suffix(prompt_text):
        chat = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tok.encode(chat, add_special_tokens=False)
        if ids[:len(user_prefix_ids)] != user_prefix_ids:
            raise ValueError("Question template does not match the cached chat prefix")
        return ids[len(user_prefix_ids):]

    if prefix + question_suffix(sample_text) != native["input_ids"][0].tolist():
        raise ValueError("Chunked prompt IDs differ from the loaded multimodal processor")
    native = native.to(model.device)
    sample_ids = native["input_ids"]
    image_mask = sample_ids[0] == image_token_id
    position_args = dict(input_ids=sample_ids, attention_mask=native["attention_mask"],
                         image_grid_thw=native["image_grid_thw"], visual_mask=image_mask)
    native_pos = _compute_rope_position_ids(submods["get_rope_index"], **position_args,
                                            mm_token_type_ids=native.get("mm_token_type_ids"))
    online_pos = _compute_rope_position_ids(submods["get_rope_index"], **position_args)
    if not torch.equal(native_pos, online_pos):
        raise ValueError("Online mRoPE positions differ from the native processor path")
    del native, sample_images, content, sample_ids, position_args, image_mask, native_pos, online_pos

    pred_path = out_dir / "probe1_online_predictions.jsonl"
    records: list[dict[str, Any]] = []

    def run_capacity(name, val, cap, pred_f):
        cache: dict[str, Any] = {"video_id": None}

        for q_idx, item in enumerate(ordered_items):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t_req = time.perf_counter()
            vid = item["video_id"]
            cache_hit = cache.get("video_id") == vid
            encode_ms = 0.0

            if not cache_hit:
                frame_paths = item["frame_paths"]
                n_frames = len(frame_paths)
                cache.clear()
                buf = None
                full_chunks = []
                grid_parts: list[Any] = []
                frame_tok_counts: list[int] = []
                global_tok_offset = 0
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_enc = time.perf_counter()
                for c0 in range(0, n_frames, int(chunk_frames)):
                    c1 = min(c0 + int(chunk_frames), n_frames)
                    chunk_imgs = [Image.open(p).convert("RGB") for p in frame_paths[c0:c1]]
                    if hasattr(processor, "image_processor"):
                        img_in = processor.image_processor(images=chunk_imgs, return_tensors="pt")
                    else:
                        img_in = processor(text=[""], images=chunk_imgs, return_tensors="pt")
                    pix = img_in["pixel_values"].to(device=model.device, dtype=torch_dtype)
                    grid_chunk = img_in["image_grid_thw"].to(device=model.device)
                    vis_out = (
                        model.get_image_features(pix, grid_chunk)
                        if hasattr(model, "get_image_features")
                        else submods["visual"](pix, grid_thw=grid_chunk)
                    )
                    chunk_feats = _unwrap_visual_features(vis_out).to(device=model.device, dtype=torch_dtype)
                    grid_np = grid_chunk.detach().cpu().numpy()
                    chunk_toks = ((grid_np[:, 0] * grid_np[:, 1] * grid_np[:, 2]) // merge_sq).astype(int)
                    if val == 1.0:
                        # Cache the complete chunked ViT output for a matched warm Full baseline.
                        full_chunks.append(chunk_feats)
                        frame_tok_counts.extend(chunk_toks.tolist())
                        global_tok_offset += int(chunk_toks.sum())
                    else:
                        if buf is None:
                            first_count = int(chunk_toks[0])
                            capacity = cap if cap is not None else max(1, round(first_count * n_frames * val))
                            buf = StreamingVisualMemoryBuffer(capacity=capacity, decay=streaming_decay)
                        if cap is None and np.any(chunk_toks != first_count):
                            raise ValueError("Ratio budgets require a uniform frame grid size; use fixed capacities for mixed sizes")

                        local_off = 0
                        for local_fid, n_tok in enumerate(chunk_toks.tolist()):
                            fid = c0 + local_fid
                            gidx = torch.arange(global_tok_offset, global_tok_offset + n_tok, device=chunk_feats.device)
                            f_feats = chunk_feats[local_off : local_off + n_tok]
                            buf.ingest_frame(f_feats, frame_id=fid, token_indices=gidx, store_features=True)
                            local_off += n_tok
                            global_tok_offset += n_tok
                            frame_tok_counts.append(n_tok)
                        del f_feats

                    grid_parts.append(grid_chunk.detach().cpu())
                    del chunk_imgs, img_in, pix, grid_chunk, vis_out, chunk_feats
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                encode_ms = (time.perf_counter() - t_enc) * 1000.0

                prefix_ids = _build_chunked_vision_prefix_ids(
                    user_prefix_ids, frame_tok_counts, vision_start_id, image_token_id, vision_end_id
                )
                if val == 1.0:
                    indices = np.arange(global_tok_offset)
                    features = torch.cat(full_chunks)
                    full_chunks.clear()
                else:
                    order = torch.argsort(buf.buf_indices)
                    indices = buf.buf_indices[order].cpu().numpy()
                    features = buf.buf_features[order]
                    del buf
                cache = {
                    "video_id": vid,
                    "vision_prefix_ids": torch.tensor([prefix_ids], device=model.device, dtype=torch.long),
                    "all_grid_thw": torch.cat(grid_parts, dim=0).to(device=model.device),
                    "num_vis": int(global_tok_offset),
                    "indices": indices,
                    "features": features,
                }
                del features

            # Warm and cold share the same zero-image-IO text suffix splicing path.
            prompt_text = build_mcqa_prompt(item["question"], item["options"])
            suffix_ids = question_suffix(prompt_text)
            suffix_t = torch.tensor([suffix_ids], device=model.device, dtype=torch.long)
            full_input_ids = torch.cat([cache["vision_prefix_ids"], suffix_t], dim=1)
            full_attn = torch.ones_like(full_input_ids)
            full_vmask_t = full_input_ids[0] == int(image_token_id)
            full_vmask_np = full_vmask_t.detach().cpu().numpy()
            full_pos = _compute_rope_position_ids(
                submods["get_rope_index"],
                input_ids=full_input_ids,
                attention_mask=full_attn,
                image_grid_thw=cache["all_grid_thw"],
                visual_mask=full_vmask_t,
            )
            num_vis = int(cache["num_vis"])
            ans = str(item["answer"]).strip().upper()

            kept_idx, kept_feats = cache["indices"], cache["features"]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            keep_mask = build_keep_mask_from_visual_indices(full_vmask_np, kept_idx)
            k_t = torch.from_numpy(keep_mask).to(device=model.device)
            kept_ids = full_input_ids[:, k_t]
            kept_attn = full_attn[:, k_t]
            k_pos = full_pos[:, :, k_t] if full_pos.ndim == 3 else full_pos[:, k_t]
            # Allocate embeddings ONLY at compressed length O(capacity + text_len).
            embeds = submods["embed_tokens"](kept_ids).clone()
            embeds[0, kept_ids[0] == int(image_token_id)] = kept_feats.to(embeds.dtype)
            out = submods["language_model"](
                inputs_embeds=embeds, attention_mask=kept_attn, position_ids=k_pos, use_cache=True
            )
            logits = submods["lm_head"](out.last_hidden_state[:, -1:, :])[0, 0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            decode_ms = (time.perf_counter() - t0) * 1000.0
            kv_bytes, _ = _measure_kv_cache_bytes(getattr(out, "past_key_values", None) or getattr(out, "cache", None))
            pred, _, option_logits, inv = _score_option_logits(logits, option_token_ids)
            rec = {
                "video_id": vid,
                "question_id": item["question_id"],
                "duration": item["duration"],
                "method": "FullMemoryBaseline_Cached" if val == 1.0 else "StreamingZeroProbe_Online",
                "setting": name,
                "budget_ratio": kept_idx.size / num_vis,
                "requested_ratio": val,
                "requested_capacity": cap,
                "option_logits": option_logits,
                "cached_feature_bytes": kept_feats.numel() * kept_feats.element_size(),
                "decoder_tokens": int(kept_ids.shape[1]),
                "capacity": int(kept_idx.size),
                "answer": ans,
                "pred": pred,
                "correct": int(not inv and pred == ans),
                "cache_hit": bool(cache_hit),
                "chunk_frames": int(chunk_frames),
                "encode_stream_ms": encode_ms,
                "decode_ms": decode_ms,
                "total_request_ms": (time.perf_counter() - t_req) * 1000.0,
                "kv_mib": float(kv_bytes / (1024.0 * 1024.0)),
                "peak_gpu_mib": float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0,
                "original_visual_tokens": num_vis,
                "kept_visual_tokens": int(kept_idx.size),
                "oom": False,
            }
            records.append(rec)
            pred_f.write(json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
            del out, embeds, kept_feats
            del full_input_ids, full_attn, full_pos
            if (q_idx + 1) % 5 == 0 or q_idx + 1 == len(ordered_items):
                print(f"[probe1-online] Processed {q_idx + 1}/{len(ordered_items)} questions")

    def full_request(item, t_req, ans):
        t_enc = time.perf_counter()
        pil_frames = [Image.open(p).convert("RGB") for p in item["frame_paths"]]
        prompt_text = build_mcqa_prompt(item["question"], item["options"])
        content = [{"type": "image", "image": img} for img in pil_frames]
        content.append({"type": "text", "text": prompt_text})
        chat_text = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[chat_text], images=pil_frames, padding=True, return_tensors="pt").to(model.device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        image_grid_thw = inputs.get("image_grid_thw")
        vmask = input_ids[0] == int(image_token_id)
        num_vis = int(vmask.sum().item())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        vis_out = (
            model.get_image_features(inputs["pixel_values"].to(dtype=torch_dtype), image_grid_thw)
            if hasattr(model, "get_image_features")
            else submods["visual"](inputs["pixel_values"].to(dtype=torch_dtype), grid_thw=image_grid_thw)
        )
        vis_feats = _unwrap_visual_features(vis_out).to(device=model.device, dtype=torch_dtype)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        encode_ms = (time.perf_counter() - t_enc) * 1000.0
        embeds = submods["embed_tokens"](input_ids).clone()
        embeds[0, vmask] = vis_feats
        pos = _compute_rope_position_ids(
            submods["get_rope_index"],
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
            visual_mask=vmask,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_dec = time.perf_counter()
        out = submods["language_model"](
            inputs_embeds=embeds, attention_mask=attention_mask, position_ids=pos, use_cache=True
        )
        logits = submods["lm_head"](out.last_hidden_state[:, -1:, :])[0, 0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t_dec) * 1000.0
        kv_bytes, _ = _measure_kv_cache_bytes(getattr(out, "past_key_values", None) or getattr(out, "cache", None))
        pred, _, option_logits, inv = _score_option_logits(logits, option_token_ids)
        return {
            "video_id": item["video_id"],
            "question_id": item["question_id"],
            "duration": item["duration"],
            "method": "FullMemoryBaseline",
            "setting": "Full",
            "budget_ratio": 1.0,
            "capacity": num_vis,
            "option_logits": option_logits,
            "decoder_tokens": int(input_ids.shape[1]),
            "answer": ans,
            "pred": pred,
            "correct": int(not inv and pred == ans),
            "cache_hit": False,
            "chunk_frames": 0,
            "encode_stream_ms": encode_ms,
            "decode_ms": decode_ms,
            "total_request_ms": (time.perf_counter() - t_req) * 1000.0,
            "kv_mib": float(kv_bytes / (1024.0 * 1024.0)),
            "peak_gpu_mib": float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0,
            "original_visual_tokens": num_vis,
            "kept_visual_tokens": num_vis,
            "oom": False,
        }

    with pred_path.open("w", encoding="utf-8") as pred_f, torch.inference_mode():
        for setting in settings:
            run_capacity(*setting, pred_f)
        if include_full:
            for q_idx, item in enumerate(ordered_items):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t_req = time.perf_counter()
                ans = str(item["answer"]).strip().upper()
                try:
                    rec_full = full_request(item, t_req, ans)
                except torch.cuda.OutOfMemoryError:
                    rec_full = {
                        "video_id": item["video_id"],
                        "question_id": item["question_id"],
                        "duration": item["duration"],
                        "method": "FullMemoryBaseline",
                        "setting": "Full",
                        "budget_ratio": 1.0,
                        "capacity": 0,
                        "answer": ans,
                        "pred": "INVALID",
                        "correct": 0,
                        "cache_hit": False,
                        "chunk_frames": 0,
                        "encode_stream_ms": None,
                        "decode_ms": None,
                        "total_request_ms": None,
                        "kv_mib": None,
                        "peak_gpu_mib": float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0,
                        "original_visual_tokens": None,
                        "kept_visual_tokens": 0,
                        "oom": True,
                    }
                if rec_full["oom"] and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                records.append(rec_full)
                pred_f.write(json.dumps(_sanitize_json_value(rec_full), ensure_ascii=False, allow_nan=False) + "\n")
                if (q_idx + 1) % 5 == 0 or q_idx + 1 == len(ordered_items):
                    print(f"[probe1-full] Processed {q_idx + 1}/{len(ordered_items)} questions")

    all_settings = [name for name, _, _ in settings] + (["Full"] if include_full else [])
    rows = []
    for name in all_settings:
        sub = [r for r in records if r["setting"] == name]
        ok = [r for r in sub if not r.get("oom")]
        cold = [r for r in ok if not r["cache_hit"]]
        warm = [r for r in ok if r["cache_hit"]]
        rows.append(
            {
                "setting": name,
                "num_questions": len(sub),
                "oom_count": int(sum(1 for r in sub if r.get("oom"))),
                "correct": int(sum(r["correct"] for r in sub)),
                "accuracy": float(np.mean([r["correct"] for r in sub])),
                "mean_total_request_ms": float(np.mean([r["total_request_ms"] for r in ok])) if ok else None,
                "mean_cold_request_ms": float(np.mean([r["total_request_ms"] for r in cold])) if cold else None,
                "mean_warm_request_ms": float(np.mean([r["total_request_ms"] for r in warm])) if warm else None,
                "mean_decode_ms": float(np.mean([r["decode_ms"] for r in ok])) if ok else None,
                "mean_encode_stream_ms_cold": float(np.mean([r["encode_stream_ms"] for r in cold])) if cold else None,
                "mean_kv_mib": float(np.mean([r["kv_mib"] for r in ok])) if ok else None,
                "max_peak_gpu_mib": float(max(r["peak_gpu_mib"] for r in sub)) if sub else None,
                "cache_hit_rate": float(np.mean([r["cache_hit"] for r in sub])) if sub else 0.0,
            }
        )
    md = [
        "# Probe 1 Online: true chunked StreamingZeroProbe",
        "",
        "| Setting | Correct / Total | Acc | Cold Req (ms) | Warm Req (ms) | Decode (ms) | Cold Enc (ms) | KV (MiB) | Peak GPU (MiB) | OOM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        fmt = lambda v: f"{v:.1f}" if v is not None else "-"
        md.append(
            f"| `{r['setting']}` | {r['correct']} / {r['num_questions']} | {r['accuracy']:.3f} | "
            f"{fmt(r['mean_cold_request_ms'])} | {fmt(r['mean_warm_request_ms'])} | {fmt(r['mean_decode_ms'])} | "
            f"{fmt(r['mean_encode_stream_ms_cold'])} | {fmt(r['mean_kv_mib'])} | {fmt(r['max_peak_gpu_mib'])} | {r['oom_count']} |"
        )
    summary = {"task": "probe1_online", "config": config, "model": model_name, "dtype": dtype_name, "chunk_frames": int(chunk_frames), "rows": rows, "markdown": "\n".join(md) + "\n"}
    (out_dir / "probe1_online_summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    (out_dir / "PROBE1_ONLINE.md").write_text(summary["markdown"], encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Probe 1 (StreamingZeroProbe) and Probe 2 (Adaptive Escalation)")
    parser.add_argument("--probe", choices=["1", "2", "all"], required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--budget-grid", default="0.125,0.25")
    parser.add_argument("--probe2-mode", choices=["resolution", "frames"], default="resolution")
    parser.add_argument("--res-grid", default="280,392,560")
    parser.add_argument("--probe2-frames", type=int, default=32)
    parser.add_argument("--low-manifest", default=None)
    parser.add_argument("--frame-grid", default="16,32,48,64,128")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--probe-layer", type=int, default=2)
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager", "flash_attention_2"], default=None)
    parser.add_argument("--streaming-decay", type=float, default=1.0)
    parser.add_argument("--include-streaming-ablations", action="store_true")
    parser.add_argument("--stream-chunk-frames", type=int, default=0, help=">0: chunked online mode (Probe 1 only)")
    parser.add_argument("--fixed-capacities", default="", help="e.g. 950,1900 (online mode; length-independent)")
    parser.add_argument("--include-online-full", action="store_true", help="Also run FullMemoryBaseline in online mode")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stream_chunk_frames < 0 or (args.fixed_capacities or args.include_online_full) and (args.stream_chunk_frames == 0 or args.probe == "2"):
        raise ValueError("Online options require Probe 1 with positive stream-chunk-frames")
    out_dir = Path(args.out_dir)
    manifest_path = Path(args.manifest)
    budgets = tuple(float(x.strip()) for x in args.budget_grid.split(",") if x.strip())
    frames = tuple(int(x.strip()) for x in args.frame_grid.split(",") if x.strip())
    resolutions = tuple(int(x.strip()) for x in args.res_grid.split(",") if x.strip())

    if args.probe in ("1", "all"):
        p1_dir = out_dir / "probe1" if args.probe == "all" else out_dir
        if int(args.stream_chunk_frames) > 0:
            caps = tuple(int(x) for x in args.fixed_capacities.split(",") if x.strip()) or None
            run_probe1_streaming_online(
                manifest_path=manifest_path,
                model_name=args.model,
                out_dir=p1_dir,
                budget_grid=budgets,
                chunk_frames=int(args.stream_chunk_frames),
                fixed_capacities=caps,
                max_samples=args.max_samples,
                dtype_name=args.dtype,
                attn_implementation=args.attn_implementation,
                streaming_decay=float(args.streaming_decay),
                include_full=bool(args.include_online_full),
            )
            print(f"[probe1] Online completed -> {p1_dir / 'PROBE1_ONLINE.md'}")
        else:
            run_probe1(
                manifest_path=manifest_path,
                model_name=args.model,
                out_dir=p1_dir,
                budget_grid=budgets,
                max_samples=args.max_samples,
                dtype_name=args.dtype,
                probe_layer=int(args.probe_layer),
                attn_implementation=args.attn_implementation,
                streaming_decay=float(args.streaming_decay),
                include_streaming_ablations=bool(args.include_streaming_ablations),
            )
            print(f"[probe1] Completed -> {p1_dir / 'PROBE1.md'}")

    if args.probe in ("2", "all"):
        p2_dir = out_dir / "probe2" if args.probe == "all" else out_dir
        if args.probe2_mode == "resolution":
            run_probe2_resolution(
                manifest_path=manifest_path,
                model_name=args.model,
                out_dir=p2_dir,
                res_grid=resolutions,
                num_frames=int(args.probe2_frames),
                low_manifest_path=Path(args.low_manifest) if args.low_manifest else None,
                max_samples=args.max_samples,
                dtype_name=args.dtype,
                attn_implementation=args.attn_implementation,
            )
            print(f"[probe2] Completed -> {p2_dir / 'PROBE2_RES.md'}")
        else:
            run_probe2(
                manifest_path=manifest_path,
                model_name=args.model,
                out_dir=p2_dir,
                frame_grid=frames,
                max_samples=args.max_samples,
                dtype_name=args.dtype,
                attn_implementation=args.attn_implementation,
            )
            print(f"[probe2] Completed -> {p2_dir / 'PROBE2.md'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
