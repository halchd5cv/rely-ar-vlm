"""Same-path native ``videos`` evaluation runner for StreamingZeroProbe and Uniform.

Evaluates ``StreamingZeroProbe``, ``UniformTemporalPruner``, and ``FullVideoNative``
on the exact same native Transformers 4.x/5.x ``videos`` encoding pipeline
(``temporal_patch_size=2``, ~3,800 tokens on 128-frame Video-MME) used by
``eval_fluxmem.py``, ``eval_videomemcomp.py``, and ``eval_stc.py`` so comparisons
against 2026 CCF-A baselines eliminate ``images`` vs ``videos`` entry differences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local CPU envs without PyTorch
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import (  # noqa: E402
    OPTION_LETTERS,
    _measure_kv_cache_bytes,
    _resolve_qwen_vl_submodules,
    _sanitize_json_value,
    _unwrap_visual_features,
    build_mcqa_prompt,
    extract_option_choice,
)
from research.visual_memory.eval_fluxmem import (  # noqa: E402
    _compute_video_rope_position_ids,
    _count_visual_tokens,
    _git_head_short,
)
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402
from research.visual_memory.run_probes import select_streaming_zero_probe  # noqa: E402

VALID_METHODS = ("StreamingZeroProbe", "UniformTemporalPruner", "FullVideoNative")


def select_uniform_temporal_indices_np(total_tokens: int, budget: int) -> np.ndarray:
    """Selects ``min(total_tokens, budget)`` uniformly spaced indices in ascending order."""
    n = int(total_tokens)
    k = int(budget)
    if n <= 0 or k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    idx = np.linspace(0, n - 1, num=k, dtype=np.int64)
    return np.unique(idx)


def _build_timestamps_from_grid(total_vis: int, video_grid_thw: Any) -> np.ndarray:
    """Assigns monotonic temporal-grid timestamps to native ``videos`` visual tokens."""
    if total_vis <= 0:
        return np.empty(0, dtype=np.float32)
    if video_grid_thw is not None and getattr(video_grid_thw, "ndim", 0) >= 2 and int(video_grid_thw.shape[0]) == 1:
        t_val = video_grid_thw[0, 0]
        t_grid = int(t_val.item()) if hasattr(t_val, "item") else int(t_val)
        if t_grid > 0 and total_vis % t_grid == 0:
            per_grid = total_vis // t_grid
            return np.repeat(np.arange(t_grid, dtype=np.float32), per_grid)
    return np.arange(total_vis, dtype=np.float32)


def _compute_kept_per_tgrid(
    total_vis: int,
    kept_indices: np.ndarray | None,
    video_grid_thw: Any,
) -> tuple[int, list[int]]:
    """Computes temporal grid count and kept token counts per temporal grid."""
    if total_vis <= 0 or video_grid_thw is None or getattr(video_grid_thw, "ndim", 0) < 2 or int(video_grid_thw.shape[0]) != 1:
        return 0, []
    t_val = video_grid_thw[0, 0]
    t_grid = int(t_val.item()) if hasattr(t_val, "item") else int(t_val)
    if t_grid <= 0 or total_vis % t_grid != 0:
        return 0, []
    per_grid = total_vis // t_grid
    if kept_indices is None:
        return t_grid, [per_grid] * t_grid
    if kept_indices.size == 0:
        return t_grid, [0] * t_grid
    t_idx = np.asarray(kept_indices, dtype=np.int64) // per_grid
    valid = t_idx[(t_idx >= 0) & (t_idx < t_grid)]
    counts = np.bincount(valid, minlength=t_grid)[:t_grid]
    return t_grid, [int(x) for x in counts.tolist()]


def _infer_kept_visual_tokens(
    outputs: Any,
    *,
    input_seq_len: int,
    total_vis_tokens: int,
) -> int:
    """Infers kept visual token count from output metadata or sequence length."""
    stats = getattr(outputs, "native_stats", None)
    if isinstance(stats, dict) and "kept_vis_tokens" in stats:
        return max(0, min(int(total_vis_tokens), int(stats["kept_vis_tokens"])))

    text_tokens = max(0, int(input_seq_len) - int(total_vis_tokens))
    out_seq_len_attr = getattr(outputs, "out_seq_len", None)
    if out_seq_len_attr is not None:
        return max(0, min(int(total_vis_tokens), int(out_seq_len_attr) - text_tokens))

    logits = getattr(outputs, "logits", None)
    if logits is not None and getattr(logits, "ndim", 0) >= 2:
        return max(0, min(int(total_vis_tokens), int(logits.shape[1]) - text_tokens))

    past_kv = getattr(outputs, "past_key_values", None)
    if past_kv is not None and hasattr(past_kv, "get_seq_length"):
        return max(0, min(int(total_vis_tokens), int(past_kv.get_seq_length()) - text_tokens))

    return int(total_vis_tokens)


def _run_native_videos_forward(
    *,
    model: Any,
    submods: dict[str, Any],
    inputs: dict[str, Any],
    method: str,
    budget_ratio: float,
    token_cap: int | None,
    decay: float,
    dtype: Any,
    tokenizer: Any,
) -> Any:
    """Runs native Qwen2.5-VL ``videos`` ViT -> optional selector -> LM prefill."""
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    video_grid_thw = inputs.get("video_grid_thw")
    pixel_values_videos = inputs.get("pixel_values_videos")

    has_cuda = bool(torch is not None and torch.cuda.is_available())
    inputs_embeds = submods["embed_tokens"](input_ids).clone()
    cfg = getattr(model, "config", None)
    video_tid = getattr(cfg, "video_token_id", None)
    if video_tid is None and tokenizer is not None:
        tid = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if isinstance(tid, int) and tid >= 0:
            video_tid = tid

    if has_cuda:
        torch.cuda.synchronize()
    t_vit0 = time.perf_counter()
    vis_mask = None
    if pixel_values_videos is not None and video_tid is not None:
        if dtype is not None:
            pixel_values_videos = pixel_values_videos.to(dtype=dtype)
        if hasattr(model, "get_video_features"):
            vis_out = model.get_video_features(pixel_values_videos, video_grid_thw)
        else:
            vis_out = submods["visual"](pixel_values_videos, grid_thw=video_grid_thw)
        vis_feats = _unwrap_visual_features(vis_out).to(
            device=inputs_embeds.device, dtype=inputs_embeds.dtype
        )
        vis_mask = input_ids[0] == int(video_tid)
        inputs_embeds[0, vis_mask] = vis_feats
    if has_cuda:
        torch.cuda.synchronize()
    vit_ms = (time.perf_counter() - t_vit0) * 1000.0

    position_ids = _compute_video_rope_position_ids(
        submods["get_rope_index"],
        input_ids=input_ids,
        attention_mask=attention_mask,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=inputs.get("second_per_grid_ts"),
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
    )

    if has_cuda:
        torch.cuda.synchronize()
    t_sel0 = time.perf_counter()
    kept_np_trace: np.ndarray | None = None
    total_vis_count = int(vis_mask.sum().item()) if vis_mask is not None else 0
    if method != "FullVideoNative" and vis_mask is not None and bool(vis_mask.any()):
        total_vis = total_vis_count
        target_budget = (
            max(1, min(total_vis, int(token_cap)))
            if token_cap is not None
            else max(1, min(total_vis, int(round(total_vis * float(budget_ratio)))))
        )
        if target_budget < total_vis:
            if method == "StreamingZeroProbe":
                timestamps = _build_timestamps_from_grid(total_vis, video_grid_thw)
                kept_np = select_streaming_zero_probe(
                    inputs_embeds[0, vis_mask],
                    timestamps,
                    budget=target_budget,
                    decay=float(decay),
                )
            else:  # UniformTemporalPruner
                kept_np = select_uniform_temporal_indices_np(total_vis, target_budget)
            kept_np_trace = kept_np
            kept_rel = torch.as_tensor(kept_np, device=inputs_embeds.device, dtype=torch.long)
            vis_positions = vis_mask.nonzero(as_tuple=True)[0]
            keep_mask = ~vis_mask
            if kept_rel.numel() > 0:
                keep_mask[vis_positions[kept_rel]] = True
            comp_embeds = inputs_embeds[:, keep_mask, :]
            comp_attn = attention_mask[:, keep_mask]
            comp_pos = position_ids[:, :, keep_mask] if position_ids.ndim == 3 else position_ids[:, keep_mask]
            kept_vis_count = int(kept_rel.numel())
        else:
            comp_embeds, comp_attn, comp_pos = inputs_embeds, attention_mask, position_ids
            kept_vis_count = total_vis
    else:
        comp_embeds, comp_attn, comp_pos = inputs_embeds, attention_mask, position_ids
        kept_vis_count = total_vis_count
    if has_cuda:
        torch.cuda.synchronize()
    select_ms = (time.perf_counter() - t_sel0) * 1000.0
    num_tgrids, kept_per_tgrid = _compute_kept_per_tgrid(total_vis_count, kept_np_trace, video_grid_thw)

    if has_cuda:
        torch.cuda.synchronize()
    t_prefill0 = time.perf_counter()
    lm_out = submods["language_model"](
        inputs_embeds=comp_embeds,
        attention_mask=comp_attn,
        position_ids=comp_pos,
        use_cache=True,
    )
    last_hidden = lm_out.last_hidden_state[:, -1:, :]
    logits = submods["lm_head"](last_hidden)
    if has_cuda:
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

    return type(
        "NativeVideosEvalOut",
        (),
        {
            "logits": logits,
            "past_key_values": getattr(lm_out, "past_key_values", None),
            "out_seq_len": int(comp_embeds.shape[1]),
            "native_stats": {
                "kept_vis_tokens": kept_vis_count,
                "num_tgrids": int(num_tgrids),
                "kept_per_tgrid": kept_per_tgrid,
                "vit_ms": float(vit_ms),
                "select_ms": float(select_ms),
                "prefill_ms": float(prefill_ms),
            },
        },
    )()


def evaluate_native_videos_items(
    *,
    items: Sequence[dict[str, Any]],
    model: Any,
    processor: Any,
    method: str,
    budget_ratio: float,
    token_cap: int | None = None,
    decay: float = 1.0,
    use_submods: bool = True,
    load_pil_frames: bool = True,
    dtype: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scores Video-MME items on the shared native ``videos`` input pipeline."""
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {VALID_METHODS}")

    tokenizer = processor.tokenizer
    option_token_ids = {
        letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
        for letter in OPTION_LETTERS
    }
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    model_device = getattr(model, "device", "cpu")
    submods = _resolve_qwen_vl_submodules(model) if use_submods else None
    seen_videos: set[str] = set()
    records: list[dict[str, Any]] = []
    pil_image_cls = None
    if load_pil_frames:
        from PIL import Image

        pil_image_cls = Image

    infer_ctx = torch.inference_mode() if torch is not None else nullcontext()
    with infer_ctx:
        for item in items:
            vid = str(item["video_id"])
            qid = str(item["question_id"])
            is_cold = vid not in seen_videos
            seen_videos.add(vid)

            if has_cuda:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t_wall0 = time.perf_counter()

            frames_input: list[Any]
            if load_pil_frames and pil_image_cls is not None:
                frames_input = [pil_image_cls.open(p).convert("RGB") for p in item["frame_paths"]]
            else:
                frames_input = list(item["frame_paths"])

            prompt_text = build_mcqa_prompt(item["question"], item["options"])
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": frames_input},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            chat_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[chat_text],
                videos=[frames_input],
                padding=True,
                return_tensors="pt",
            )
            if hasattr(inputs, "to"):
                inputs = inputs.to(model_device)

            input_ids = inputs["input_ids"]
            input_seq_len = int(input_ids.shape[1])
            total_vis_tokens = _count_visual_tokens(input_ids, getattr(model, "config", None), tokenizer)

            if has_cuda:
                torch.cuda.synchronize()
            t_fwd0 = time.perf_counter()

            if submods is not None:
                outputs = _run_native_videos_forward(
                    model=model,
                    submods=submods,
                    inputs=inputs,
                    method=method,
                    budget_ratio=float(budget_ratio),
                    token_cap=token_cap,
                    decay=float(decay),
                    dtype=dtype,
                    tokenizer=tokenizer,
                )
            else:
                outputs = model(
                    **inputs,
                    use_cache=True,
                    return_dict=True,
                    method=method,
                    budget_ratio=float(budget_ratio),
                    token_cap=token_cap,
                    decay=float(decay),
                )

            if has_cuda:
                torch.cuda.synchronize()
            forward_ms = (time.perf_counter() - t_fwd0) * 1000.0
            wall_ms = (time.perf_counter() - t_wall0) * 1000.0

            peak_gpu_mib = (
                float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                if has_cuda
                else 0.0
            )
            kv_bytes, kv_layers = _measure_kv_cache_bytes(getattr(outputs, "past_key_values", None))
            kv_mib = float(kv_bytes / (1024.0 * 1024.0))

            kept_vis_tokens = _infer_kept_visual_tokens(
                outputs,
                input_seq_len=input_seq_len,
                total_vis_tokens=total_vis_tokens,
            )
            n_stats = getattr(outputs, "native_stats", None) or {}
            vit_ms = float(n_stats.get("vit_ms", 0.0))
            select_ms = float(n_stats.get("select_ms", 0.0))
            prefill_ms = float(n_stats.get("prefill_ms", 0.0))
            num_tgrids = int(n_stats.get("num_tgrids", 0))
            kept_per_tgrid = [int(x) for x in (n_stats.get("kept_per_tgrid") or [])]

            last_logits = outputs.logits[0, -1, :]
            raw_option_logits = {
                letter: float(
                    last_logits[tok_id].detach().cpu().item()
                    if hasattr(last_logits[tok_id], "detach")
                    else last_logits[tok_id]
                )
                for letter, tok_id in option_token_ids.items()
            }
            non_finite = not all(np.isfinite(v) for v in raw_option_logits.values())
            if non_finite:
                pred = "INVALID"
                entropy = float("nan")
            else:
                pred, entropy = extract_option_choice(raw_option_logits)

            answer = str(item["answer"]).strip().upper()
            correct = int(not non_finite and pred == answer)
            retention_ratio = (
                float(kept_vis_tokens) / float(total_vis_tokens)
                if total_vis_tokens > 0
                else 1.0
            )

            records.append(
                {
                    "method": method,
                    "budget_ratio": float(budget_ratio),
                    "video_id": vid,
                    "question_id": qid,
                    "duration": str(item["duration"]),
                    "answer": answer,
                    "pred": pred,
                    "correct": correct,
                    "non_finite_logits": bool(non_finite),
                    "option_logits": _sanitize_json_value(raw_option_logits),
                    "option_entropy": _sanitize_json_value(entropy),
                    "total_vis_tokens": int(total_vis_tokens),
                    "kept_vis_tokens": int(kept_vis_tokens),
                    "actual_retention_ratio": float(retention_ratio),
                    "num_tgrids": int(num_tgrids),
                    "kept_per_tgrid": kept_per_tgrid,
                    "vit_ms": float(vit_ms),
                    "select_ms": float(select_ms),
                    "prefill_ms": float(prefill_ms),
                    "wall_ms": float(wall_ms),
                    "forward_ms": float(forward_ms),
                    "peak_gpu_mib": float(peak_gpu_mib),
                    "kv_mib": float(kv_mib),
                    "kv_layers": int(kv_layers),
                    "is_cold": bool(is_cold),
                    "token_cap": token_cap,
                    "decay": float(decay),
                }
            )

    n = len(records)
    correct_count = sum(r["correct"] for r in records)
    summary = {
        "method": method,
        "budget_ratio": float(budget_ratio),
        "num_questions": n,
        "num_videos": len(seen_videos),
        "correct": int(correct_count),
        "acc": float(correct_count / n) if n else 0.0,
        "mean_total_vis_tokens": float(np.mean([r["total_vis_tokens"] for r in records])) if n else 0.0,
        "mean_kept_vis_tokens": float(np.mean([r["kept_vis_tokens"] for r in records])) if n else 0.0,
        "mean_actual_retention_ratio": float(np.mean([r["actual_retention_ratio"] for r in records])) if n else 0.0,
        "mean_vit_ms": float(np.mean([r["vit_ms"] for r in records])) if n else 0.0,
        "mean_select_ms": float(np.mean([r["select_ms"] for r in records])) if n else 0.0,
        "mean_prefill_ms": float(np.mean([r["prefill_ms"] for r in records])) if n else 0.0,
        "mean_wall_ms": float(np.mean([r["wall_ms"] for r in records])) if n else 0.0,
        "mean_forward_ms": float(np.mean([r["forward_ms"] for r in records])) if n else 0.0,
        "max_peak_gpu_mib": float(max(r["peak_gpu_mib"] for r in records)) if n else 0.0,
        "mean_kv_mib": float(np.mean([r["kv_mib"] for r in records])) if n else 0.0,
        "non_finite_count": int(sum(1 for r in records if r["non_finite_logits"])),
        "token_cap": token_cap,
        "decay": float(decay),
    }
    return records, summary


def _build_dry_run_components(num_frames: int = 16) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Builds lightweight synthetic model, processor, and items for CPU dry-runs."""

    class _DryTokenizer:
        _MAP = {"A": 10, "B": 11, "C": 12, "D": 13}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [self._MAP[text.strip().upper()]]

        def convert_tokens_to_ids(self, tok: str) -> int:
            if tok == "<|video_pad|>":
                return 99
            return -1

    class _DryProcessor:
        def __init__(self) -> None:
            self.tokenizer = _DryTokenizer()

        def apply_chat_template(
            self, messages: list[dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = True
        ) -> str:
            return str(messages[0]["content"][-1]["text"])

        def __call__(
            self,
            *,
            text: list[str],
            videos: list[list[Any]],
            padding: bool = True,
            return_tensors: str = "pt",
        ) -> dict[str, Any]:
            n_frames = len(videos[0])
            n_grids = max(1, n_frames // 2)
            n_vis = n_grids * 8
            ids = [99] * n_vis + [1, 2, 3, 4, 5, 6]
            return {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                "video_grid_thw": np.array([[n_grids, 4, 2]], dtype=np.int64),
            }

    class _DryNativeVideosModel:
        def __init__(self) -> None:
            self.device = "cpu"
            self.config = type("Cfg", (), {"video_token_id": 99, "image_token_id": 98})()

        def __call__(self, **kwargs: Any) -> Any:
            return self.forward(**kwargs)

        def forward(self, **kwargs: Any) -> Any:
            input_ids = kwargs["input_ids"]
            thw = kwargs["video_grid_thw"]
            seq_len = int(input_ids.shape[1])
            n_vis = int(np.sum(input_ids[0] == 99))
            n_txt = seq_len - n_vis
            method = str(kwargs.get("method", "FullVideoNative"))
            budget_ratio = float(kwargs.get("budget_ratio", 0.25))
            token_cap = kwargs.get("token_cap")
            decay = float(kwargs.get("decay", 1.0))

            kept_idx_trace: np.ndarray | None = None
            if method == "FullVideoNative":
                kept_vis = n_vis
            else:
                target = max(1, min(n_vis, int(token_cap))) if token_cap is not None else max(1, min(n_vis, int(round(n_vis * budget_ratio))))
                if method == "StreamingZeroProbe":
                    rng = np.random.default_rng(7)
                    vis_feats = rng.normal(size=(n_vis, 16)).astype(np.float32)
                    ts = _build_timestamps_from_grid(n_vis, thw)
                    kept_idx = select_streaming_zero_probe(vis_feats, ts, budget=target, decay=decay)
                    kept_vis = int(kept_idx.size)
                else:
                    kept_idx = select_uniform_temporal_indices_np(n_vis, target)
                    kept_vis = int(kept_idx.size)
                kept_idx_trace = kept_idx
            num_tgrids, kept_per_tgrid = _compute_kept_per_tgrid(n_vis, kept_idx_trace, thw)

            out_seq = kept_vis + n_txt
            logits = np.zeros((1, 1, 20), dtype=np.float32)
            logits[0, -1, 10] = 2.0
            logits[0, -1, 11] = 3.0 if method == "StreamingZeroProbe" else 1.0
            logits[0, -1, 12] = 0.5
            logits[0, -1, 13] = 0.2
            k = np.zeros((1, 2, out_seq, 8), dtype=np.float16)
            v = np.zeros((1, 2, out_seq, 8), dtype=np.float16)
            past_kv = tuple((k, v) for _ in range(2))
            return type(
                "DryOut",
                (),
                {
                    "logits": logits,
                    "past_key_values": past_kv,
                    "out_seq_len": out_seq,
                    "native_stats": {
                        "kept_vis_tokens": kept_vis,
                        "num_tgrids": int(num_tgrids),
                        "kept_per_tgrid": kept_per_tgrid,
                        "vit_ms": 1.0,
                        "select_ms": 0.3 if method != "FullVideoNative" else 0.0,
                        "prefill_ms": 2.0,
                    },
                },
            )()

    items = [
        {
            "video_id": f"dry_vid_{i // 3}",
            "question_id": f"dry_{i}",
            "duration": "long",
            "question": f"Synthetic question {i}",
            "options": ["opt A", "opt B", "opt C", "opt D"],
            "answer": "B" if i % 2 == 0 else "A",
            "frame_paths": [f"frame_{j:03d}.jpg" for j in range(num_frames)],
        }
        for i in range(6)
    ]
    return _DryNativeVideosModel(), _DryProcessor(), items


def _write_outputs(
    *,
    out_dir: Path,
    records: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    """Writes predictions.jsonl, summary.json, and RESULTS.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    (out_dir / "summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    md = (
        f"# {summary['method']} (Native Videos) Evaluation Summary\n\n"
        f"- Questions: `{summary['correct']} / {summary['num_questions']}` (`{summary['acc']:.3f}`)\n"
        f"- Videos: `{summary['num_videos']}`\n"
        f"- Mean Vis Tokens: `{summary['mean_kept_vis_tokens']:.1f} / {summary['mean_total_vis_tokens']:.1f}` "
        f"(`{summary['mean_actual_retention_ratio']:.1%}`)\n"
        f"- Mean ViT / Select / Prefill (ms): `{summary['mean_vit_ms']:.2f}` / "
        f"`{summary['mean_select_ms']:.2f}` / `{summary['mean_prefill_ms']:.2f}`\n"
        f"- Mean Wall / Forward (ms): `{summary['mean_wall_ms']:.2f}` / `{summary['mean_forward_ms']:.2f}`\n"
        f"- Mean KV (MiB): `{summary['mean_kv_mib']:.2f}` | Max Peak GPU (MiB): `{summary['max_peak_gpu_mib']:.1f}`\n"
    )
    (out_dir / "RESULTS.md").write_text(md, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate StreamingZeroProbe / Uniform on native videos path")
    parser.add_argument("--mode", choices=["cloud", "dry-run"], default="cloud")
    parser.add_argument("--method", choices=list(VALID_METHODS), default="StreamingZeroProbe")
    parser.add_argument("--manifest", type=Path, default=None, help="Video-MME JSONL manifest")
    parser.add_argument(
        "--model-name",
        type=str,
        default="/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--budget-ratio",
        type=float,
        default=0.25,
        help="Target visual retention ratio on native videos tokens (and compare_runs tag)",
    )
    parser.add_argument(
        "--token-cap",
        type=int,
        default=None,
        help="Optional explicit visual token cap (overrides round(total_vis * budget_ratio))",
    )
    parser.add_argument("--decay", type=float, default=1.0, help="StreamingZeroProbe decay factor")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--attn-impl", type=str, default=None, help="Optional attention backend (e.g. sdpa)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.mode == "dry-run":
        model, processor, items = _build_dry_run_components()
        if args.max_samples is not None:
            items = items[: int(args.max_samples)]
        records, summary = evaluate_native_videos_items(
            items=items,
            model=model,
            processor=processor,
            method=args.method,
            budget_ratio=float(args.budget_ratio),
            token_cap=args.token_cap,
            decay=float(args.decay),
            use_submods=False,
            load_pil_frames=False,
        )
        summary["mode"] = "dry-run"
        _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.manifest is None or not args.manifest.is_file():
        raise FileNotFoundError(f"Cloud mode requires an existing --manifest JSONL, got {args.manifest!r}")

    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText

        model_cls: Any = AutoModelForImageTextToText
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_cls = Qwen2_5_VLForConditionalGeneration

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]

    manifest_bytes = args.manifest.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    raw_items = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if args.max_samples is not None:
        items = items[: int(args.max_samples)]

    print(f"[eval_native_videos] Loading {args.model_name} ({args.dtype}) with method={args.method} ...")
    processor = AutoProcessor.from_pretrained(args.model_name)
    model_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": "auto",
    }
    if args.attn_impl:
        model_kwargs["attn_implementation"] = args.attn_impl
    model = model_cls.from_pretrained(args.model_name, **model_kwargs)
    model.eval()

    records, summary = evaluate_native_videos_items(
        items=items,
        model=model,
        processor=processor,
        method=args.method,
        budget_ratio=float(args.budget_ratio),
        token_cap=args.token_cap,
        decay=float(args.decay),
        use_submods=True,
        load_pil_frames=True,
        dtype=torch_dtype,
    )
    summary["mode"] = "cloud"
    summary["model_name"] = str(args.model_name)
    summary["manifest"] = str(args.manifest)
    summary["manifest_sha256"] = manifest_sha256
    summary["rely_commit"] = _git_head_short(REPO_ROOT)

    _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
