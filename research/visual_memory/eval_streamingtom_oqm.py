"""G2 & Option C: StreamingTOM OQM (4-bit quantized KV + per-layer query retrieval) on Qwen2.5-VL.

Implements StreamingTOM's Online Quantized Memory (OQM) adapted natively to
Qwen2.5-VL-7B across Transformers 4.x/5.x:
  1. Bounded O(1)-KV streaming write: encodes video chunks sequentially with a
     sliding quantized KV window (init prompt + recent window_size tokens) and
     stores all historical visual KV in 4-bit group-quantized storage alongside
     mean-pooled group keys ``K_group`` (group_size=16).
  2. Query-time per-layer selective retrieval: computes rotated query states
     ``q_l`` per layer, scores GQA-matched group keys ``score(q_l, K_group)``
     (with optional TDE neutral-query causal debiasing), selects top-k groups
     chronologically within token budget ``cap``, reconstructs selective KV, and
     evaluates logits under controlled positions (``orig`` / ``T33``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory import a1_oracle_headroom as a1
from research.visual_memory import c1_query_retrieval as c1
from research.visual_memory import eval_position_controls as epc
from research.visual_memory import eval_videomemcomp as vmc
from research.visual_memory.cloud_vlm import _build_4d_causal_mask_torch
from research.visual_memory.eval_position_controls import LETTERS, base, encode_video, load_dev32

DEFAULT_BUDGETS: tuple[int, ...] = (1900, 3800)


def quantize_group_4bit_np(
    arr: np.ndarray,
    group_size: int = 16,
    bits: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Group-wise min-max 4-bit quantization & uint8 packing matching StreamingTOM ``oqm.py``.

    Input ``arr`` has shape ``(B, H, S, D)`` where ``S % group_size == 0``.
    Returns ``(packed, scales, mins, S)`` where ``packed`` packs ``8 // bits``
    consecutive tokens per byte along the sequence dimension.
    """
    if bits != 4:
        raise ValueError(f"Only 4-bit packing is supported here, got bits={bits}")
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, H, S, D), got {x.shape}")
    bsz, heads, seq_len, dim = x.shape
    if seq_len <= 0 or seq_len % group_size != 0:
        raise ValueError(f"Sequence length {seq_len} must be a positive multiple of {group_size}")

    num_groups = seq_len // group_size
    levels = float((1 << bits) - 1)
    # Reshape to (B, H, D, num_groups, group_size) for per-group min/max over tokens
    x_perm = np.transpose(x, (0, 1, 3, 2)).reshape(bsz, heads, dim, num_groups, group_size)
    mins = x_perm.min(axis=-1)
    maxs = x_perm.max(axis=-1)
    scales = np.maximum((maxs - mins) / levels, 1e-8)

    q = np.clip(np.round((x_perm - mins[..., None]) / scales[..., None]), 0.0, levels).astype(np.uint8)
    q = q.reshape(bsz, heads, dim, num_groups * group_size // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).astype(np.uint8)
    packed = np.transpose(packed, (0, 1, 3, 2)).copy()
    scales_out = np.transpose(scales, (0, 1, 3, 2)).copy()
    mins_out = np.transpose(mins, (0, 1, 3, 2)).copy()
    return packed, scales_out, mins_out, seq_len


def dequantize_group_4bit_np(
    packed: np.ndarray,
    scales: np.ndarray,
    mins: np.ndarray,
    seq_len: int,
    group_size: int = 16,
    bits: int = 4,
) -> np.ndarray:
    """Invert ``quantize_group_4bit_np`` back to float32 ``(B, H, S, D)``."""
    if bits != 4:
        raise ValueError(f"Only 4-bit packing is supported here, got bits={bits}")
    p = np.transpose(np.asarray(packed, dtype=np.uint8), (0, 1, 3, 2))
    sc = np.transpose(np.asarray(scales, dtype=np.float32), (0, 1, 3, 2))
    mn = np.transpose(np.asarray(mins, dtype=np.float32), (0, 1, 3, 2))
    bsz, heads, dim, half_s = p.shape
    if half_s * 2 != seq_len:
        raise ValueError(f"Packed half-length {half_s} does not match seq_len={seq_len}")
    num_groups = seq_len // group_size

    lo = p & 0x0F
    hi = (p >> 4) & 0x0F
    unpacked = np.stack([lo, hi], axis=-1).reshape(bsz, heads, dim, num_groups, group_size).astype(np.float32)
    dequant = unpacked * sc[..., None] + mn[..., None]
    return np.transpose(dequant.reshape(bsz, heads, dim, seq_len), (0, 1, 3, 2)).copy()


def score_groups_gqa_np(q_states: np.ndarray, group_keys: np.ndarray) -> np.ndarray:
    """Compute GQA-aware mean query-to-group-key dot product ``(G,)``.

    Args:
        q_states: Query tensor of shape ``(H_q, L_q, D)`` or ``(1, H_q, L_q, D)``.
        group_keys: Pooled group keys of shape ``(G, H_kv, D)``.
    """
    q = np.asarray(q_states, dtype=np.float32)
    if q.ndim == 4:
        q = q[0]
    gk = np.asarray(group_keys, dtype=np.float32)
    if q.ndim != 3 or gk.ndim != 3:
        raise ValueError(f"Expected 3D tensors, got q={q.shape}, gk={gk.shape}")
    h_q, l_q, dim = q.shape
    num_groups, h_kv, k_dim = gk.shape
    if dim != k_dim or h_q % h_kv != 0 or l_q == 0 or num_groups == 0:
        raise ValueError(f"Incompatible GQA shapes q={q.shape}, gk={gk.shape}")
    gqa = h_q // h_kv
    q_grouped = q.reshape(h_kv, gqa, l_q, dim)
    # Average query vectors across query tokens and GQA query heads, then contract with group keys
    q_mean = q_grouped.mean(axis=(1, 2))  # (H_kv, D)
    scores = np.einsum("hd,ghd->g", q_mean, gk) / float(h_kv)
    return scores.astype(np.float64)


def select_topk_groups_np(scores: np.ndarray, k_groups: int) -> np.ndarray:
    """Select ``k_groups`` highest-scoring group indices in ascending chronological order."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or k_groups <= 0:
        raise ValueError(f"Invalid scores shape {arr.shape} or k_groups={k_groups}")
    k = min(int(k_groups), len(arr))
    # Stable descending sort with index tie-breaking, then sort selected indices chronologically
    order = np.argsort(-arr, kind="mergesort")[:k]
    return np.sort(order.astype(np.int64))


def build_oqm_arms(budgets: Sequence[int] = DEFAULT_BUDGETS, include_fp16: bool = True) -> list[str]:
    arms: list[str] = []
    for cap in budgets:
        arms.extend([f"oqm_4bit_raw_{cap}", f"oqm_4bit_causal_{cap}"])
        if include_fp16:
            arms.append(f"oqm_fp16_raw_{cap}")
    return arms


def summarize_oqm(
    rows: list[dict[str, Any]],
    keys: Sequence[tuple[str, str]],
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    *,
    include_fp16: bool = True,
    seed: int = 55,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Summarize OQM retrieval accuracy, KV memory bytes, write/read ms, and bootstrap CIs."""
    arms = build_oqm_arms(budgets, include_fp16=include_fp16)
    summary = epc.summarize(rows, keys, arms=arms, comparisons=[])

    paired: dict[tuple[str, str], dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        paired[(r["video_id"], r["question_id"])][(r["arm"], int(r["shift"]))] = r
        by_arm[r["arm"]].append(r)

    overhead = {
        arm: {
            "mean_write_ms": float(np.mean([x.get("write_ms", 0.0) for x in by_arm[arm]])),
            "mean_read_ms": float(np.mean([x.get("read_ms", 0.0) for x in by_arm[arm]])),
            "mean_kv_bytes": float(np.mean([x.get("kv_bytes", 0) for x in by_arm[arm]])),
            "mean_group_key_bytes": float(np.mean([x.get("group_key_bytes", 0) for x in by_arm[arm]])),
            "kept_vis": int(by_arm[arm][0].get("kept_vis", 0)) if by_arm[arm] else 0,
        }
        for arm in arms
    }

    vids = sorted({v for v, _ in keys})
    draws = np.random.default_rng(seed).integers(len(vids), size=(n_boot, len(vids)))

    contrasts: dict[str, Any] = {}
    for cap in budgets:
        pairs = [(f"oqm_4bit_causal_{cap}_minus_raw_{cap}", f"oqm_4bit_causal_{cap}", f"oqm_4bit_raw_{cap}")]
        if include_fp16:
            pairs.append((f"oqm_4bit_raw_{cap}_minus_fp16_{cap}", f"oqm_4bit_raw_{cap}", f"oqm_fp16_raw_{cap}"))
        cap_dict: dict[str, Any] = {}
        for cname, arm_a, arm_b in pairs:
            per_vid = []
            for v in vids:
                q_diffs = [
                    np.mean([paired[(v, q)][(arm_a, s)]["correct"] - paired[(v, q)][(arm_b, s)]["correct"] for s in range(4)])
                    for vid, q in keys
                    if vid == v
                ]
                per_vid.append(float(np.mean(q_diffs)))
            arr = np.array(per_vid, dtype=np.float64)
            cap_dict[cname] = {
                "delta": float(arr.mean()),
                "ci95": np.quantile(arr[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                "positive_videos": int((arr > 0).sum()),
            }
        contrasts[str(cap)] = cap_dict

    summary["overhead"] = overhead
    summary["oqm_contrasts"] = contrasts
    return summary


class TorchQuantizedKVBank:
    """StreamingTOM OQM-equivalent KV storage bank supporting 4-bit quantization or bf16."""

    def __init__(
        self,
        num_layers: int,
        *,
        group_size: int = 16,
        sliding_window_size: int = 1920,
        enable_quantization: bool = True,
        bits: int = 4,
    ) -> None:
        self.num_layers = int(num_layers)
        self.group_size = int(group_size)
        self.sliding_window_size = int(sliding_window_size)
        self.enable_quantization = bool(enable_quantization)
        self.bits = int(bits)
        self.levels = (1 << self.bits) - 1
        self.pack_size = 8 // self.bits
        if self.group_size % self.pack_size != 0:
            raise ValueError("group_size must be divisible by pack_size")

        self.init_kv: list[tuple[Any, Any] | None] = [None] * self.num_layers
        self.group_keys: list[list[Any]] = [[] for _ in range(self.num_layers)]
        self.chunks_fp: list[list[tuple[Any, Any]]] = [[] for _ in range(self.num_layers)]
        self.chunks_q: list[list[dict[str, Any]]] = [[] for _ in range(self.num_layers)]
        self.chunk_lengths: list[int] = []
        self.dtype: Any = None

    def store_init_kv(self, layer_idx: int, k_init: Any, v_init: Any) -> None:
        self.dtype = k_init.dtype
        self.init_kv[layer_idx] = (k_init.detach(), v_init.detach())

    def _quantize_tensor_torch(self, tensor: Any) -> tuple[Any, Any, Any, int]:
        import torch

        bsz, heads, seq_len, dim = tensor.shape
        num_groups = seq_len // self.group_size
        x_perm = tensor.float().permute(0, 1, 3, 2).contiguous().reshape(bsz * heads * dim, num_groups, self.group_size)
        mins = x_perm.min(dim=-1)[0]
        maxs = x_perm.max(dim=-1)[0]
        scales = torch.clamp((maxs - mins) / float(self.levels), min=1e-8)
        q = torch.clamp(torch.round((x_perm - mins.unsqueeze(-1)) / scales.unsqueeze(-1)), 0, self.levels).to(torch.uint8)
        q = q.reshape(bsz, heads, dim, seq_len // self.pack_size, self.pack_size)
        shifts = torch.arange(self.pack_size, device=tensor.device, dtype=torch.uint8) * self.bits
        packed = (q << shifts).sum(dim=-1).to(torch.uint8).permute(0, 1, 3, 2).contiguous()
        sc = scales.to(tensor.dtype).reshape(bsz, heads, dim, num_groups).permute(0, 1, 3, 2).contiguous()
        mn = mins.to(tensor.dtype).reshape(bsz, heads, dim, num_groups).permute(0, 1, 3, 2).contiguous()
        return packed, sc, mn, seq_len

    def _dequantize_tensor_torch(self, packed: Any, sc: Any, mn: Any, seq_len: int) -> Any:
        import torch

        bsz, heads, _, dim = packed.shape
        num_groups = seq_len // self.group_size
        p = packed.permute(0, 1, 3, 2).contiguous().unsqueeze(-1)
        shifts = torch.arange(self.pack_size, device=packed.device, dtype=torch.uint8) * self.bits
        mask = (1 << self.bits) - 1
        unpacked = ((p >> shifts) & mask).reshape(bsz, heads, dim, num_groups, self.group_size).to(sc.dtype)
        sc_p = sc.permute(0, 1, 3, 2).unsqueeze(-1)
        mn_p = mn.permute(0, 1, 3, 2).unsqueeze(-1)
        dequant = (unpacked * sc_p + mn_p).reshape(bsz, heads, dim, seq_len).permute(0, 1, 3, 2).contiguous()
        return dequant

    def append_chunk_kv(self, layer_idx: int, k_new: Any, v_new: Any) -> None:
        seq_len = int(k_new.shape[2])
        if seq_len % self.group_size != 0:
            raise ValueError(f"Chunk length {seq_len} not divisible by group_size={self.group_size}")
        if layer_idx == 0:
            self.chunk_lengths.append(seq_len)
        num_groups = seq_len // self.group_size
        # Pool key states across groups -> (G_c, H_kv, D)
        gk = k_new[0].reshape(k_new.shape[1], num_groups, self.group_size, k_new.shape[3]).mean(dim=2).permute(1, 0, 2)
        self.group_keys[layer_idx].append(gk.detach())

        if self.enable_quantization:
            kp, ks, km, s_len = self._quantize_tensor_torch(k_new)
            vp, vs, vm, _ = self._quantize_tensor_torch(v_new)
            self.chunks_q[layer_idx].append(
                dict(kp=kp.detach(), ks=ks.detach(), km=km.detach(), vp=vp.detach(), vs=vs.detach(), vm=vm.detach(), s=s_len)
            )
        else:
            self.chunks_fp[layer_idx].append((k_new.detach(), v_new.detach()))

    def get_merged_group_keys(self, layer_idx: int) -> Any:
        import torch

        return torch.cat(self.group_keys[layer_idx], dim=0)

    def _reconstruct_chunk(self, layer_idx: int, c_idx: int) -> tuple[Any, Any]:
        if self.enable_quantization:
            d = self.chunks_q[layer_idx][c_idx]
            return (
                self._dequantize_tensor_torch(d["kp"], d["ks"], d["km"], d["s"]),
                self._dequantize_tensor_torch(d["vp"], d["vs"], d["vm"], d["s"]),
            )
        return self.chunks_fp[layer_idx][c_idx]

    def get_windowed_kv(self, layer_idx: int) -> tuple[Any, Any] | None:
        import torch

        init = self.init_kv[layer_idx]
        if init is None:
            return None
        k_parts, v_parts = [init[0]], [init[1]]
        needed = self.sliding_window_size
        rev_chunks: list[tuple[Any, Any]] = []
        acc = 0
        for c_idx in range(len(self.chunk_lengths) - 1, -1, -1):
            c_len = self.chunk_lengths[c_idx]
            kc, vc = self._reconstruct_chunk(layer_idx, c_idx)
            if acc + c_len <= needed:
                rev_chunks.append((kc, vc))
                acc += c_len
            else:
                take = needed - acc
                if take > 0:
                    rev_chunks.append((kc[:, :, -take:, :], vc[:, :, -take:, :]))
                break
        for kc, vc in reversed(rev_chunks):
            k_parts.append(kc)
            v_parts.append(vc)
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def reconstruct_selective_kv(self, layer_idx: int, selected_groups: np.ndarray) -> tuple[Any, Any]:
        import torch

        init = self.init_kv[layer_idx]
        assert init is not None
        device = init[0].device
        g_idx = torch.as_tensor(selected_groups, device=device, dtype=torch.long)

        # Concatenate all groups in sequence order per layer on the fly (chunk_lengths are small: 8 chunks)
        all_k, all_v = [], []
        for c_idx in range(len(self.chunk_lengths)):
            kc, vc = self._reconstruct_chunk(layer_idx, c_idx)
            all_k.append(kc)
            all_v.append(vc)
        full_k = torch.cat(all_k, dim=2)
        full_v = torch.cat(all_v, dim=2)
        tok_idx = (g_idx.unsqueeze(1) * self.group_size + torch.arange(self.group_size, device=device)).flatten()
        k_sel = torch.cat([init[0], full_k[:, :, tok_idx, :]], dim=2)
        v_sel = torch.cat([init[1], full_v[:, :, tok_idx, :]], dim=2)
        return k_sel, v_sel

    def memory_bytes(self) -> tuple[int, int]:
        """Return ``(kv_storage_bytes, group_keys_bytes)`` across all layers."""
        kv_bytes = 0
        gk_bytes = 0
        for l in range(self.num_layers):
            init = self.init_kv[l]
            if init is not None:
                kv_bytes += int(init[0].numel() * init[0].element_size() + init[1].numel() * init[1].element_size())
            for gk in self.group_keys[l]:
                gk_bytes += int(gk.numel() * gk.element_size())
            if self.enable_quantization:
                for d in self.chunks_q[l]:
                    for key in ("kp", "ks", "km", "vp", "vs", "vm"):
                        t = d[key]
                        kv_bytes += int(t.numel() * t.element_size())
            else:
                for kc, vc in self.chunks_fp[l]:
                    kv_bytes += int(kc.numel() * kc.element_size() + vc.numel() * vc.element_size())
        return kv_bytes, gk_bytes


def stream_write_video_kv(
    *,
    sub: dict[str, Any],
    processor: Any,
    feats: Any,
    grid: Any,
    seconds: Any,
    tid: int,
    chunk_tgrids: int = 32,
    group_size: int = 16,
    sliding_window_size: int = 1920,
    include_fp16: bool = True,
) -> tuple[TorchQuantizedKVBank, TorchQuantizedKVBank | None, float, int]:
    """Stream 512f visual embeddings in O(1)-window chunks into 4-bit (and optional bf16) OQM banks."""
    import torch

    lm = sub["language_model"]
    layers = lm.layers
    cfg = lm.config
    num_layers = len(layers)
    device = feats.device

    n = int(len(feats))
    grids = int(grid[0, 0].item())
    hw = base._infer_post_merge_hw(n, grid)
    if hw is None or grids * hw[0] * hw[1] != n:
        raise ValueError(f"Expected uniform grid geometry, got n={n}, grids={grids}, hw={hw}")
    area = int(hw[0] * hw[1])

    # Build a canonical prompt purely to locate prefix boundary and compute true 3D mRoPE coordinates
    ids = base._build_prompt_ids_from_video_meta(
        processor=processor,
        tokenizer=processor.tokenizer,
        video_tid=tid,
        prompt_text="Placeholder.",
        total_vis=n,
        device=device,
    )
    raw_pos = base._compute_video_rope_position_ids(
        sub["get_rope_index"],
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        video_grid_thw=grid,
        second_per_grid_ts=seconds,
        mm_token_type_ids=base._video_type_ids(ids, tid),
    )
    visual = (ids[0] == tid).cpu().numpy()
    slots = np.flatnonzero(visual)
    v_start, v_end = int(slots[0]), int(slots[-1]) + 1

    full_embeds = sub["embed_tokens"](ids).clone()
    full_embeds[0, v_start:v_end] = feats.to(device=full_embeds.device, dtype=full_embeds.dtype)

    bank_4bit = TorchQuantizedKVBank(
        num_layers, group_size=group_size, sliding_window_size=sliding_window_size, enable_quantization=True
    )
    bank_fp16 = (
        TorchQuantizedKVBank(
            num_layers, group_size=group_size, sliding_window_size=sliding_window_size, enable_quantization=False
        )
        if include_fp16
        else None
    )

    has_cuda = bool(torch.cuda.is_available())
    if has_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # 1. Encode system/user prefix up to <|vision_start|>
    init_embeds = full_embeds[:, :v_start, :]
    init_pos = raw_pos[:, :, :v_start]
    init_cache = vmc._cache_create(cfg)
    init_pos_emb = lm.rotary_emb(init_embeds, init_pos)
    init_cpos = torch.arange(v_start, device=device, dtype=torch.long)
    h = init_embeds
    for l, layer in enumerate(layers):
        h = vmc.VideoMemCompEngine._call_decoder_layer(
            layer,
            h,
            attention_mask=None,
            past_key_values=init_cache,
            position_embeddings=init_pos_emb,
            cache_position=init_cpos,
            use_cache=True,
        )
        k_init, v_init = vmc._cache_get_layer_kv(init_cache, l)
        bank_4bit.store_init_kv(l, k_init, v_init)
        if bank_fp16 is not None:
            bank_fp16.store_init_kv(l, k_init, v_init)
    del init_cache

    # 2. Stream visual tokens in bounded O(1)-window chunks
    chunk_tokens = chunk_tgrids * area
    if n % chunk_tokens != 0:
        raise ValueError(f"Total visual tokens {n} must be divisible by chunk_tokens {chunk_tokens}")
    peak_write_kv = v_start
    for offset in range(0, n, chunk_tokens):
        c_embeds = full_embeds[:, v_start + offset : v_start + offset + chunk_tokens, :]
        c_pos = raw_pos[:, :, v_start + offset : v_start + offset + chunk_tokens]
        c_pos_emb = lm.rotary_emb(c_embeds, c_pos)

        win_cache = vmc._cache_create(cfg)
        for l in range(num_layers):
            kw, vw = bank_4bit.get_windowed_kv(l)
            win_cache.update(kw, vw, layer_idx=l)
        past_len = vmc._cache_get_seq_len(win_cache, 0)
        peak_write_kv = max(peak_write_kv, past_len + chunk_tokens)
        attn_mask = _build_4d_causal_mask_torch(chunk_tokens, past_len + chunk_tokens, c_embeds.dtype, device)
        c_cpos = torch.arange(past_len, past_len + chunk_tokens, device=device, dtype=torch.long)

        h = c_embeds
        for l, layer in enumerate(layers):
            h = vmc.VideoMemCompEngine._call_decoder_layer(
                layer,
                h,
                attention_mask=attn_mask,
                past_key_values=win_cache,
                position_embeddings=c_pos_emb,
                cache_position=c_cpos,
                use_cache=True,
            )
            k_all, v_all = vmc._cache_get_layer_kv(win_cache, l)
            k_new = k_all[:, :, -chunk_tokens:, :]
            v_new = v_all[:, :, -chunk_tokens:, :]
            bank_4bit.append_chunk_kv(l, k_new, v_new)
            if bank_fp16 is not None:
                bank_fp16.append_chunk_kv(l, k_new, v_new)
        del win_cache

    if has_cuda:
        torch.cuda.synchronize()
    write_ms = (time.perf_counter() - t0) * 1000.0
    return bank_4bit, bank_fp16, write_ms, peak_write_kv


def _score_and_run_oqm_query(
    *,
    sub: dict[str, Any],
    bank: TorchQuantizedKVBank,
    suffix_embeds: Any,
    suffix_pos: Any,
    cap: int,
    option_ids: dict[str, int] | None,
    null_group_scores: list[np.ndarray] | None = None,
) -> tuple[dict[str, float] | None, list[np.ndarray], float]:
    """Run OQM per-layer retrieval + selective KV prefill for a query suffix."""
    import torch

    lm = sub["language_model"]
    layers = lm.layers
    cfg = lm.config
    mrope_section = vmc._resolve_mrope_section(cfg)
    device = suffix_embeds.device
    q_len = int(suffix_embeds.shape[1])
    k_groups = max(1, int(cap) // bank.group_size)

    has_cuda = bool(torch.cuda.is_available())
    if has_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    pos_emb = lm.rotary_emb(suffix_embeds, suffix_pos)
    cos_p, sin_p = pos_emb
    h = suffix_embeds
    raw_scores_per_layer: list[np.ndarray] = []

    for l, layer in enumerate(layers):
        normed = layer.input_layernorm(h)
        q_proj = layer.self_attn.q_proj(normed)
        num_heads = int(getattr(layer.self_attn, "num_heads", getattr(cfg, "num_attention_heads", 28)))
        head_dim = int(getattr(layer.self_attn, "head_dim", cfg.hidden_size // num_heads))
        q_vec = q_proj.view(1, q_len, num_heads, head_dim).transpose(1, 2)
        q_rot = vmc._apply_mrope_q(q_vec, cos_p, sin_p, mrope_section)

        gk = bank.get_merged_group_keys(l)
        raw_s = score_groups_gqa_np(q_rot.float().cpu().numpy(), gk.float().cpu().numpy())
        raw_scores_per_layer.append(raw_s)
        eff_s = c1.causal_debias_scores(raw_s, null_group_scores[l]) if null_group_scores is not None else raw_s
        sel_groups = select_topk_groups_np(eff_s, k_groups)

        k_sel, v_sel = bank.reconstruct_selective_kv(l, sel_groups)
        layer_cache = vmc._cache_create(cfg)
        layer_cache.update(k_sel, v_sel, layer_idx=l)
        past_len = int(k_sel.shape[2])
        attn_mask = _build_4d_causal_mask_torch(q_len, past_len + q_len, h.dtype, device)
        cpos = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)

        h = vmc.VideoMemCompEngine._call_decoder_layer(
            layer,
            h,
            attention_mask=attn_mask,
            past_key_values=layer_cache,
            position_embeddings=pos_emb,
            cache_position=cpos,
            use_cache=True,
        )
        del layer_cache

    opt_logits = None
    if option_ids is not None:
        if getattr(lm, "norm", None) is not None:
            h = lm.norm(h)
        logits = sub["lm_head"](h[:, -1:, :])[0, -1, :]
        opt_logits = {letter: float(logits[tok_id].detach().cpu().item()) for letter, tok_id in option_ids.items()}

    if has_cuda:
        torch.cuda.synchronize()
    read_ms = (time.perf_counter() - t0) * 1000.0
    return opt_logits, raw_scores_per_layer, read_ms


def evaluate_video(
    items: list[dict[str, Any]],
    model: Any,
    processor: Any,
    sub: dict[str, Any],
    option_ids: dict[str, int],
    audit_path: Path,
    *,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    teacher_mode: str = "orig",
    chunk_tgrids: int = 32,
    group_size: int = 16,
    sliding_window_size: int = 1920,
    include_fp16: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate OQM 4-bit raw, 4-bit causal, and optional fp16 raw on one dev32 video."""
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub)
    n = int(len(feats))
    tid = int(model.config.video_token_id)

    bank_4bit, bank_fp16, write_ms, peak_write_kv = stream_write_video_kv(
        sub=sub,
        processor=processor,
        feats=feats,
        grid=grid,
        seconds=seconds,
        tid=tid,
        chunk_tgrids=chunk_tgrids,
        group_size=group_size,
        sliding_window_size=sliding_window_size,
        include_fp16=include_fp16,
    )
    kv_4bit_bytes, gk_bytes = bank_4bit.memory_bytes()
    kv_fp16_bytes = bank_fp16.memory_bytes()[0] if bank_fp16 is not None else 0

    def _build_suffix(prompt_text: str):
        ids = base._build_prompt_ids_from_video_meta(
            processor=processor,
            tokenizer=processor.tokenizer,
            video_tid=tid,
            prompt_text=prompt_text,
            total_vis=n,
            device=model.device,
        )
        raw_pos = base._compute_video_rope_position_ids(
            sub["get_rope_index"],
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            video_grid_thw=grid,
            second_per_grid_ts=seconds,
            mm_token_type_ids=base._video_type_ids(ids, tid),
        ).cpu().numpy()
        visual = (ids[0] == tid).cpu().numpy()
        end = int(np.flatnonzero(visual)[-1]) + 1
        pos = a1.apply_teacher_positions(raw_pos, visual, teacher_mode)
        suf_ids = ids[:, end:]
        suf_embeds = sub["embed_tokens"](suf_ids)
        suf_pos = torch.as_tensor(pos[:, :, end:], device=model.device)
        return suf_embeds, suf_pos

    # Compute per-layer neutral query group scores once per video for TDE causal debiasing
    null_embeds, null_pos = _build_suffix(c1.NEUTRAL_QUERY)
    _, null_scores, null_ms = _score_and_run_oqm_query(
        sub=sub,
        bank=bank_4bit,
        suffix_embeds=null_embeds,
        suffix_pos=null_pos,
        cap=max(budgets),
        option_ids=None,
        null_group_scores=None,
    )

    rows: list[dict[str, Any]] = []
    for item in items:
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            shift = int(perm["shift"])
            suf_embeds, suf_pos = _build_suffix(base.build_mcqa_prompt(item["question"], perm["options"]))
            for cap in budgets:
                c = int(cap)
                kept_vis = max(1, c // group_size) * group_size
                configs = [
                    (f"oqm_4bit_raw_{c}", bank_4bit, None, kv_4bit_bytes, 0.0),
                    (f"oqm_4bit_causal_{c}", bank_4bit, null_scores, kv_4bit_bytes, null_ms),
                ]
                if bank_fp16 is not None:
                    configs.append((f"oqm_fp16_raw_{c}", bank_fp16, None, kv_fp16_bytes, 0.0))
                for arm_name, bnk, n_sc, kv_b, extra_ms in configs:
                    logits, _, read_ms = _score_and_run_oqm_query(
                        sub=sub,
                        bank=bnk,
                        suffix_embeds=suf_embeds,
                        suffix_pos=suf_pos,
                        cap=c,
                        option_ids=option_ids,
                        null_group_scores=n_sc,
                    )
                    row = base._score_logits_record(
                        logits,
                        perm["answer"],
                        experiment=f"oqm_{teacher_mode}",
                        arm=arm_name,
                        item=item,
                        extra=dict(
                            shift=shift,
                            original_answer=item["answer"],
                            kept_vis=kept_vis,
                            write_ms=write_ms,
                            read_ms=read_ms + extra_ms,
                            kv_bytes=kv_b,
                            group_key_bytes=gk_bytes,
                            peak_write_kv=peak_write_kv,
                        ),
                    )
                    if row["non_finite_logits"]:
                        raise ValueError(f"Non-finite logits for {item['question_id']} {arm_name}")
                    row["original_pred"] = LETTERS[(LETTERS.index(row["pred"]) - shift) % 4]
                    rows.append(row)

    np.savez_compressed(
        audit_path,
        grid=grid.cpu().numpy(),
        null_scores=np.stack(null_scores, axis=0),
        kv_4bit_bytes=np.array([kv_4bit_bytes], dtype=np.int64),
        kv_fp16_bytes=np.array([kv_fp16_bytes], dtype=np.int64),
        group_key_bytes=np.array([gk_bytes], dtype=np.int64),
        write_ms=np.array([write_ms], dtype=np.float64),
        peak_write_kv=np.array([peak_write_kv], dtype=np.int64),
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="StreamingTOM OQM 4-bit quantized KV retrieval on dev32.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--teacher", choices=["orig", "T33"], default="orig")
    parser.add_argument("--chunk-tgrids", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--sliding-window-size", type=int, default=1920)
    parser.add_argument("--no-fp16", action="store_true")
    args = parser.parse_args()

    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if manifest_sha != a1.DEV32_MANIFEST_SHA256:
        raise ValueError(f"OQM dev32 check requires dev32 manifest ({a1.DEV32_MANIFEST_SHA256}), got {manifest_sha}")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups = load_dev32(args.manifest)
    keys = [(v, x["question_id"]) for v in sorted(groups) for x in groups[v]]
    include_fp16 = not args.no_fp16
    arms = build_oqm_arms(args.budgets, include_fp16=include_fp16)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        stage="oqm_kv",
        commit=base._git_head_short(base.REPO_ROOT),
        model=args.model_name,
        manifest_sha256=manifest_sha,
        budgets=list(args.budgets),
        teacher=args.teacher,
        chunk_tgrids=args.chunk_tgrids,
        group_size=args.group_size,
        sliding_window_size=args.sliding_window_size,
        include_fp16=include_fp16,
        arms=arms,
        transformers=str(transformers.__version__),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    config = args.out_dir / "run.json"
    if config.exists() and json.loads(config.read_text(encoding="utf8")) != meta:
        raise ValueError("Changed configuration; use a fresh --out-dir")
    config.write_text(json.dumps(meta, indent=2), encoding="utf8")

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    ).eval()
    sub = base._resolve_qwen_vl_submodules(model)
    option_ids = {a: int(processor.tokenizer.encode(a, add_special_tokens=False)[-1]) for a in LETTERS}

    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for i, vid in enumerate(sorted(groups), 1):
            path = args.out_dir / f"video_{i:02d}.jsonl"
            if path.exists():
                batch = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
            else:
                batch = evaluate_video(
                    groups[vid],
                    model,
                    processor,
                    sub,
                    option_ids,
                    path.with_suffix(".npz"),
                    budgets=args.budgets,
                    teacher_mode=args.teacher,
                    chunk_tgrids=args.chunk_tgrids,
                    group_size=args.group_size,
                    sliding_window_size=args.sliding_window_size,
                    include_fp16=include_fp16,
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x) + "\n" for x in batch), encoding="utf8")
                tmp.replace(path)
            epc.summarize(batch, [k for k in keys if k[0] == vid], arms=arms, comparisons=[])
            rows.extend(batch)
            print(f"[{i}/{len(groups)}] {vid} {len(rows)}/{len(keys) * len(arms) * 4}", flush=True)

    report = summarize_oqm(rows, keys, budgets=args.budgets, include_fp16=include_fp16)
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
