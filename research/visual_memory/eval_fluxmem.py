"""Unified, isolated-process evaluation runner for FluxMem (CVPR 2026) on Video-MME.

Loads the upstream pure-PyTorch ``FluxMem`` algorithm (``fluxmem.py`` + ``utils.py``)
from ``ShareLab-SII/FluxMem`` and runs it directly on the native Transformers 4/5
``Qwen2.5-VL-7B-Instruct`` stack, avoiding Transformers-version-specific model/processor
shims (e.g. ``VideoInput`` removal in Transformers 5.x). Supports both ``FluxMem`` and
a strictly matched same-path control ``FullVideoNative`` in a schema joinable by
``research.visual_memory.compare_runs``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import random
import subprocess
import sys
import types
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
    _measure_kv_cache_stats,
    _resolve_qwen_vl_submodules,
    _sanitize_json_value,
    _unwrap_visual_features,
    build_mcqa_prompt,
    extract_option_choice,
)
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402

VALID_METHODS = ("FluxMem", "FullVideoNative")


def _set_all_seeds(seed: int) -> None:
    """Resets Python, NumPy, and PyTorch RNG state deterministically."""
    seed_i = int(seed)
    random.seed(seed_i)
    np.random.seed(seed_i)
    if torch is not None:
        torch.manual_seed(seed_i)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_i)


def _tensor_sha256_16(value: Any) -> str | None:
    """Computes a 16-hex-char SHA-256 digest of a tensor/array/sequence outside timed regions."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        t = value.detach().cpu()
        if t.is_floating_point():
            arr = t.to(dtype=torch.float32).contiguous().numpy()
        else:
            arr = t.to(dtype=torch.int64).contiguous().numpy()
    elif isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
    elif isinstance(value, (list, tuple)):
        if not value:
            return hashlib.sha256(b"empty").hexdigest()[:16]
        first = value[0]
        if hasattr(first, "detach") or isinstance(first, np.ndarray):
            return _tensor_sha256_16(first)
        arr = np.asarray(value, dtype=np.int64)
    else:
        return hashlib.sha256(repr(value).encode("utf-8")).hexdigest()[:16]
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(str(arr.dtype).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()[:16]


def _git_head_short(repo_dir: Path) -> str | None:
    """Returns short HEAD commit hash if ``repo_dir`` is a git repository."""
    if not repo_dir.exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or None
    except Exception:
        return None


def _load_fluxmem_class(fluxmem_repo: Path) -> type[Any]:
    """Loads ``FluxMem`` directly from ``fluxmem.py`` + ``utils.py`` without model/processor shims."""
    pkg_dir = fluxmem_repo / "models" / "qwen2-5-vl" / "src" / "qwen2_5_vl_fluxmem"
    utils_path = pkg_dir / "utils.py"
    fluxmem_path = pkg_dir / "fluxmem.py"
    if not utils_path.is_file() or not fluxmem_path.is_file():
        raise RuntimeError(
            f"Cannot find FluxMem algorithm files under {pkg_dir}. "
            "Clone https://github.com/ShareLab-SII/FluxMem.git or pass --fluxmem-repo."
        )

    pkg_name = "_fluxmem_algo_pkg"
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg_mod

    for sub_name, file_path in (("utils", utils_path), ("fluxmem", fluxmem_path)):
        full_name = f"{pkg_name}.{sub_name}"
        spec = importlib.util.spec_from_file_location(full_name, file_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load spec for {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)

    fluxmem_mod = sys.modules[f"{pkg_name}.fluxmem"]
    return getattr(fluxmem_mod, "FluxMem")


def _count_visual_tokens(input_ids: Any, config: Any, tokenizer: Any) -> int:
    """Counts video (or image) placeholder tokens in a 1D/2D ``input_ids`` tensor."""
    ids = input_ids[0] if getattr(input_ids, "ndim", 1) == 2 else input_ids
    video_tid = getattr(config, "video_token_id", None)
    if video_tid is None and tokenizer is not None:
        tid = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if isinstance(tid, int) and tid >= 0:
            video_tid = tid
    if video_tid is not None:
        eq = ids == int(video_tid)
        count = int(eq.sum().item() if hasattr(eq.sum(), "item") else np.sum(eq))
        if count > 0:
            return count

    image_tid = getattr(config, "image_token_id", None)
    if image_tid is None and tokenizer is not None:
        tid = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if isinstance(tid, int) and tid >= 0:
            image_tid = tid
    if image_tid is not None:
        eq = ids == int(image_tid)
        return int(eq.sum().item() if hasattr(eq.sum(), "item") else np.sum(eq))
    return 0


def _compute_video_rope_position_ids(
    get_rope_index_fn: Any,
    *,
    input_ids: Any,
    attention_mask: Any,
    video_grid_thw: Any,
    second_per_grid_ts: Any = None,
    mm_token_type_ids: Any = None,
) -> Any:
    """Computes 3D mRoPE ``position_ids`` for video inputs across Transformers 4.x/5.x."""
    if get_rope_index_fn is None:
        seq_len = int(input_ids.shape[1])
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        return pos.unsqueeze(0).expand(3, -1, -1)

    candidate_kwargs = {
        "input_ids": input_ids,
        "video_grid_thw": video_grid_thw,
        "second_per_grid_ts": second_per_grid_ts,
        "mm_token_type_ids": mm_token_type_ids,
        "attention_mask": attention_mask,
    }
    try:
        params = inspect.signature(get_rope_index_fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        call_kwargs = (
            {k: v for k, v in candidate_kwargs.items() if v is not None}
            if has_var_kw
            else {k: v for k, v in candidate_kwargs.items() if k in params and v is not None}
        )
    except (TypeError, ValueError):
        call_kwargs = {k: v for k, v in candidate_kwargs.items() if v is not None}

    rope_out = get_rope_index_fn(**call_kwargs)
    return rope_out[0] if isinstance(rope_out, tuple) else rope_out


def _infer_kept_visual_tokens(
    outputs: Any,
    *,
    input_seq_len: int,
    total_vis_tokens: int,
) -> int:
    """Infers post-FluxMem kept visual token count from output sequence length."""
    kept_indices = getattr(outputs, "fluxmem_kept_indices", None)
    text_tokens = max(0, int(input_seq_len) - int(total_vis_tokens))
    if isinstance(kept_indices, (list, tuple)) and kept_indices:
        first = kept_indices[0]
        if hasattr(first, "numel"):
            return max(0, int(first.numel()) - text_tokens)
        return max(0, len(first) - text_tokens)

    out_seq_len_attr = getattr(outputs, "out_seq_len", None)
    if out_seq_len_attr is not None:
        return max(0, min(int(total_vis_tokens), int(out_seq_len_attr) - text_tokens))

    logits = getattr(outputs, "logits", None)
    if logits is not None and getattr(logits, "ndim", 0) >= 2:
        out_seq_len = int(logits.shape[1])
        return max(0, min(int(total_vis_tokens), out_seq_len - text_tokens))

    past_kv = getattr(outputs, "past_key_values", None)
    if past_kv is not None and hasattr(past_kv, "get_seq_length"):
        kv_len = int(past_kv.get_seq_length())
        return max(0, min(int(total_vis_tokens), kv_len - text_tokens))

    return int(total_vis_tokens)


def _run_native_fluxmem_forward(
    *,
    model: Any,
    submods: dict[str, Any],
    inputs: dict[str, Any],
    fluxmem_algo: Any,
    use_fluxmem: bool,
    pair_sim_threshold: float | None,
    dtype: Any,
    tokenizer: Any,
    collect_profile: bool = False,
    capture_diag_tensors: bool = False,
) -> Any:
    """Runs native Qwen2.5-VL vision encode -> optional FluxMem compression -> LM prefill."""
    has_cuda = bool(collect_profile and torch is not None and torch.cuda.is_available())
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    video_grid_thw = inputs.get("video_grid_thw")
    pixel_values_videos = inputs.get("pixel_values_videos")

    inputs_embeds = submods["embed_tokens"](input_ids).clone()
    cfg = getattr(model, "config", None)
    video_tid = getattr(cfg, "video_token_id", None)
    if video_tid is None and tokenizer is not None:
        tid = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if isinstance(tid, int) and tid >= 0:
            video_tid = tid

    if collect_profile:
        if has_cuda:
            torch.cuda.synchronize()
        t_vit0 = time.perf_counter()
    vis_feats = None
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
    if collect_profile:
        if has_cuda:
            torch.cuda.synchronize()
        vit_ms = (time.perf_counter() - t_vit0) * 1000.0
    else:
        vit_ms = 0.0

    position_ids = _compute_video_rope_position_ids(
        submods["get_rope_index"],
        input_ids=input_ids,
        attention_mask=attention_mask,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=inputs.get("second_per_grid_ts"),
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
    )

    if collect_profile:
        if has_cuda:
            torch.cuda.synchronize()
        t_comp0 = time.perf_counter()
    kept_indices_list = None
    if use_fluxmem and video_grid_thw is not None and inputs_embeds.shape[1] > 1:
        dummy_pe = torch.zeros(
            (1, inputs_embeds.shape[0], inputs_embeds.shape[1], 1),
            device=inputs_embeds.device,
            dtype=inputs_embeds.dtype,
        )
        pair_dist = (1.0 - float(pair_sim_threshold)) if pair_sim_threshold is not None else None
        comp_embeds, _, comp_pos, comp_attn, kept_indices_list = fluxmem_algo.process_memory_streaming(
            hidden_states=inputs_embeds,
            position_ids=position_ids,
            position_embeddings=(dummy_pe, dummy_pe),
            input_ids=input_ids,
            video_grid_thw=video_grid_thw,
            pair_distance_threshold=pair_dist,
        )
    else:
        comp_embeds, comp_pos, comp_attn = inputs_embeds, position_ids, attention_mask
    if collect_profile:
        if has_cuda:
            torch.cuda.synchronize()
        compress_ms = (time.perf_counter() - t_comp0) * 1000.0
        t_pre0 = time.perf_counter()
    else:
        compress_ms = 0.0

    lm_out = submods["language_model"](
        inputs_embeds=comp_embeds,
        attention_mask=comp_attn,
        position_ids=comp_pos,
        use_cache=True,
    )
    last_hidden = lm_out.last_hidden_state[:, -1:, :]
    logits = submods["lm_head"](last_hidden)
    if collect_profile:
        if has_cuda:
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
    else:
        prefill_ms = 0.0
    return type(
        "FluxMemEvalOut",
        (),
        {
            "logits": logits,
            "past_key_values": getattr(lm_out, "past_key_values", None),
            "fluxmem_kept_indices": kept_indices_list,
            "out_seq_len": int(comp_embeds.shape[1]),
            "fluxmem_stats": (
                {"vit_ms": float(vit_ms), "compress_ms": float(compress_ms), "prefill_ms": float(prefill_ms)}
                if collect_profile
                else None
            ),
            "diag_vis_feats": vis_feats if capture_diag_tensors else None,
            "diag_comp_embeds": comp_embeds if capture_diag_tensors else None,
        },
    )()


def evaluate_fluxmem_items(
    *,
    items: Sequence[dict[str, Any]],
    model: Any,
    processor: Any,
    method: str,
    budget_ratio: float,
    short_frames: int = 8,
    medium_frames: int = 32,
    pair_sim_threshold: float | None = None,
    fluxmem_algo: Any = None,
    fluxmem_algo_factory: Any = None,
    fresh_algo_per_item: bool = False,
    seed: int | None = None,
    reset_seed_per_item: bool = False,
    record_diag_hashes: bool = False,
    warmup_items: int = 0,
    collect_profile: bool = False,
    deterministic: bool = False,
    load_pil_frames: bool = True,
    dtype: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scores Video-MME items using ``FluxMem`` or ``FullVideoNative``."""
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {VALID_METHODS}")
    use_fluxmem = method == "FluxMem"
    if fresh_algo_per_item and fluxmem_algo_factory is None and fluxmem_algo is not None:
        raise ValueError("fresh_algo_per_item=True requires fluxmem_algo_factory")

    tokenizer = processor.tokenizer
    option_token_ids = {
        letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
        for letter in OPTION_LETTERS
    }
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    model_device = getattr(model, "device", "cpu")
    use_native_submods = (fluxmem_algo is not None) or (fluxmem_algo_factory is not None)
    submods = _resolve_qwen_vl_submodules(model) if use_native_submods else None
    seen_videos: set[str] = set()
    records: list[dict[str, Any]] = []
    warned_no_compression = False
    pil_image_cls = None
    if load_pil_frames:
        from PIL import Image

        pil_image_cls = Image

    if seed is not None:
        _set_all_seeds(seed)

    infer_ctx = torch.inference_mode() if torch is not None else nullcontext()
    total_items = len(items)
    n_warmup = max(0, min(total_items, int(warmup_items)))
    schedule: list[tuple[bool, int, dict[str, Any]]] = [
        (True, 0, item) for item in items[:n_warmup]
    ] + [
        (False, idx, item) for idx, item in enumerate(items, start=1)
    ]
    did_post_warmup_reset = False
    with infer_ctx:
        for is_warmup, idx, item in schedule:
            if not is_warmup and not did_post_warmup_reset:
                if seed is not None:
                    _set_all_seeds(seed)
                did_post_warmup_reset = True
            elif not is_warmup and reset_seed_per_item and seed is not None:
                _set_all_seeds(seed)

            active_algo = fluxmem_algo_factory() if (fresh_algo_per_item and fluxmem_algo_factory is not None) else fluxmem_algo
            if active_algo is None and fluxmem_algo_factory is not None:
                active_algo = fluxmem_algo_factory()
                fluxmem_algo = active_algo
            vid = str(item["video_id"])
            qid = str(item["question_id"])
            is_cold = False if is_warmup else (vid not in seen_videos)
            if not is_warmup:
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

            if submods is not None and active_algo is not None:
                outputs = _run_native_fluxmem_forward(
                    model=model,
                    submods=submods,
                    inputs=inputs,
                    fluxmem_algo=active_algo,
                    use_fluxmem=use_fluxmem,
                    pair_sim_threshold=pair_sim_threshold,
                    dtype=dtype,
                    tokenizer=tokenizer,
                    collect_profile=bool(collect_profile),
                    capture_diag_tensors=bool(record_diag_hashes and not is_warmup),
                )
            else:
                fwd_kwargs: dict[str, Any] = {
                    "use_cache": True,
                    "return_dict": True,
                    "use_fluxmem": use_fluxmem,
                    "short_frames": int(short_frames),
                    "medium_frames": int(medium_frames),
                }
                if pair_sim_threshold is not None:
                    fwd_kwargs["pair_sim_threshold"] = float(pair_sim_threshold)
                outputs = model(**inputs, **fwd_kwargs)

            if has_cuda:
                torch.cuda.synchronize()
            forward_ms = (time.perf_counter() - t_fwd0) * 1000.0
            wall_ms = (time.perf_counter() - t_wall0) * 1000.0
            prep_ms = (t_fwd0 - t_wall0) * 1000.0
            if is_warmup:
                continue

            peak_gpu_mib = (
                float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                if has_cuda
                else 0.0
            )
            kv_bytes, kv_layers, final_max_layer_kv_len = _measure_kv_cache_stats(
                getattr(outputs, "past_key_values", None)
            )
            kv_mib = float(kv_bytes / (1024.0 * 1024.0))
            f_stats = getattr(outputs, "fluxmem_stats", None) or {}
            vit_ms = float(f_stats.get("vit_ms", 0.0))
            compress_ms = float(f_stats.get("compress_ms", 0.0))
            prefill_ms = float(f_stats.get("prefill_ms", 0.0))

            kept_vis_tokens = _infer_kept_visual_tokens(
                outputs,
                input_seq_len=input_seq_len,
                total_vis_tokens=total_vis_tokens,
            )
            if use_fluxmem and total_vis_tokens > 0 and kept_vis_tokens >= total_vis_tokens and not warned_no_compression:
                print(
                    f"[eval_fluxmem][warn] FluxMem kept {kept_vis_tokens}/{total_vis_tokens} visual tokens "
                    f"on {vid}-{qid}; verify video_grid_thw and short/medium frame settings."
                )
                warned_no_compression = True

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

            diag_hashes: dict[str, str | None] = {}
            if record_diag_hashes:
                diag_hashes = {
                    "input_ids_sha256_16": _tensor_sha256_16(input_ids),
                    "vis_feats_sha256_16": _tensor_sha256_16(getattr(outputs, "diag_vis_feats", None)),
                    "compressed_embeds_sha256_16": _tensor_sha256_16(getattr(outputs, "diag_comp_embeds", None)),
                    "kept_indices_sha256_16": _tensor_sha256_16(getattr(outputs, "fluxmem_kept_indices", None)),
                }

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
                    "vit_ms": float(vit_ms),
                    "compress_ms": float(compress_ms),
                    "prefill_ms": float(prefill_ms),
                    "prep_ms": float(prep_ms),
                    "wall_ms": float(wall_ms),
                    "forward_ms": float(forward_ms),
                    "peak_gpu_mib": float(peak_gpu_mib),
                    "kv_mib": float(kv_mib),
                    "kv_layers": int(kv_layers),
                    "final_max_layer_kv_len": int(final_max_layer_kv_len),
                    "observed_peak_kv_mib": float(kv_mib) if collect_profile else None,
                    "observed_peak_max_layer_kv_len": int(final_max_layer_kv_len) if collect_profile else None,
                    "observed_peak_kv_stage": "single_pass_prefill" if collect_profile else None,
                    "is_cold": bool(is_cold),
                    "short_frames": int(short_frames),
                    "medium_frames": int(medium_frames),
                    "pair_sim_threshold": pair_sim_threshold,
                    **diag_hashes,
                }
            )
            if idx % 16 == 0 or idx == total_items:
                print(
                    f"[eval_fluxmem] {method} [{idx}/{total_items}] kept={kept_vis_tokens}/{total_vis_tokens} "
                    f"acc={sum(r['correct'] for r in records)}/{idx}",
                    flush=True,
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
        "mean_compress_ms": float(np.mean([r["compress_ms"] for r in records])) if n else 0.0,
        "mean_prefill_ms": float(np.mean([r["prefill_ms"] for r in records])) if n else 0.0,
        "mean_prep_ms": float(np.mean([r["prep_ms"] for r in records])) if n else 0.0,
        "mean_wall_ms": float(np.mean([r["wall_ms"] for r in records])) if n else 0.0,
        "mean_forward_ms": float(np.mean([r["forward_ms"] for r in records])) if n else 0.0,
        "max_peak_gpu_mib": float(max(r["peak_gpu_mib"] for r in records)) if n else 0.0,
        "mean_kv_mib": float(np.mean([r["kv_mib"] for r in records])) if n else 0.0,
        "max_observed_peak_kv_mib": (
            float(max(r["observed_peak_kv_mib"] for r in records if r["observed_peak_kv_mib"] is not None))
            if (n and collect_profile)
            else None
        ),
        "max_observed_peak_layer_kv_len": (
            int(max(r["observed_peak_max_layer_kv_len"] for r in records if r["observed_peak_max_layer_kv_len"] is not None))
            if (n and collect_profile)
            else None
        ),
        "non_finite_count": int(sum(1 for r in records if r["non_finite_logits"])),
        "short_frames": int(short_frames),
        "medium_frames": int(medium_frames),
        "pair_sim_threshold": pair_sim_threshold,
        "warmup_items": int(n_warmup),
        "collect_profile": bool(collect_profile),
        "seed": int(seed) if seed is not None else None,
        "reset_seed_per_item": bool(reset_seed_per_item),
        "fresh_algo_per_item": bool(fresh_algo_per_item),
        "record_diag_hashes": bool(record_diag_hashes),
        "deterministic": bool(deterministic),
        "audit_timing_scope": "outside_wall_and_forward",
    }
    return records, summary


def _build_dry_run_components(num_frames: int = 16) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Builds lightweight synthetic FluxMem-compatible model, processor, and items for CPU dry-runs."""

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
            n_vis = n_frames * 4
            ids = [99] * n_vis + [1, 2, 3, 4, 5, 6]
            return {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                "video_grid_thw": np.array([[max(1, n_frames // 2), 2, 2]], dtype=np.int64),
            }

    class _DryFluxMemModel:
        def __init__(self) -> None:
            self.device = "cpu"
            self.config = type("Cfg", (), {"video_token_id": 99, "image_token_id": 98})()

        def __call__(self, **kwargs: Any) -> Any:
            return self.forward(**kwargs)

        def forward(self, **kwargs: Any) -> Any:
            input_ids = kwargs["input_ids"]
            seq_len = int(input_ids.shape[1])
            n_vis = int(np.sum(input_ids[0] == 99))
            n_txt = seq_len - n_vis
            use_fluxmem = bool(kwargs.get("use_fluxmem", False))
            kept_vis = max(4, n_vis // 4) if use_fluxmem else n_vis
            out_seq = kept_vis + n_txt
            logits = np.zeros((1, out_seq, 20), dtype=np.float32)
            logits[0, -1, 10] = 2.0
            logits[0, -1, 11] = 3.0 if use_fluxmem else 1.0
            logits[0, -1, 12] = 0.5
            logits[0, -1, 13] = 0.2
            k = np.zeros((1, 2, out_seq, 8), dtype=np.float16)
            v = np.zeros((1, 2, out_seq, 8), dtype=np.float16)
            past_kv = tuple((k, v) for _ in range(2))
            kept_indices = [np.arange(out_seq, dtype=np.int64)]
            return type(
                "DryOut",
                (),
                {
                    "logits": logits,
                    "past_key_values": past_kv,
                    "fluxmem_kept_indices": kept_indices,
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
    return _DryFluxMemModel(), _DryProcessor(), items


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
        f"# {summary['method']} Evaluation Summary\n\n"
        f"- Questions: `{summary['correct']} / {summary['num_questions']}` (`{summary['acc']:.3f}`)\n"
        f"- Videos: `{summary['num_videos']}`\n"
        f"- Mean Vis Tokens: `{summary['mean_kept_vis_tokens']:.1f} / {summary['mean_total_vis_tokens']:.1f}` "
        f"(`{summary['mean_actual_retention_ratio']:.1%}`)\n"
        f"- Mean Wall / Forward (ms): `{summary['mean_wall_ms']:.2f}` / `{summary['mean_forward_ms']:.2f}`\n"
        f"- Mean KV (MiB): `{summary['mean_kv_mib']:.2f}` | Max Peak GPU (MiB): `{summary['max_peak_gpu_mib']:.1f}`\n"
    )
    (out_dir / "RESULTS.md").write_text(md, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FluxMem (CVPR 2026) on Video-MME")
    parser.add_argument("--mode", choices=["cloud", "dry-run"], default="cloud")
    parser.add_argument("--method", choices=list(VALID_METHODS), default="FluxMem")
    parser.add_argument("--manifest", type=Path, default=None, help="Video-MME JSONL manifest")
    parser.add_argument(
        "--model-name",
        type=str,
        default="/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument(
        "--fluxmem-repo",
        type=Path,
        default=Path("/root/autodl-tmp/baselines_2026/FluxMem"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--budget-ratio",
        type=float,
        default=0.25,
        help="Nominal budget label written to predictions.jsonl for compare_runs alignment",
    )
    parser.add_argument("--short-frames", type=int, default=8)
    parser.add_argument("--medium-frames", type=int, default=32)
    parser.add_argument("--pair-sim-threshold", type=float, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--warmup-items", type=int, default=0, help="Unrecorded warmup items before measured loop")
    parser.add_argument("--collect-profile", action="store_true", help="Record profile and observed KV high-watermark fields")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed (reset after warmup before measured loop)")
    parser.add_argument("--reset-seed-per-item", action="store_true", help="Reset RNG to --seed before every measured item")
    parser.add_argument("--fresh-algo-per-item", action="store_true", help="Instantiate a fresh FluxMem object per item")
    parser.add_argument("--record-diag-hashes", action="store_true", help="Record outside-timing hashes of input/vision/compressed tensors")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable torch.use_deterministic_algorithms(True, warn_only=True)",
    )
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--attn-impl", type=str, default=None, help="Optional attention implementation (e.g. sdpa, flash_attention_2)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.mode == "dry-run":
        model, processor, items = _build_dry_run_components()
        if args.max_samples is not None:
            items = items[: int(args.max_samples)]
        records, summary = evaluate_fluxmem_items(
            items=items,
            model=model,
            processor=processor,
            method=args.method,
            budget_ratio=float(args.budget_ratio),
            short_frames=int(args.short_frames),
            medium_frames=int(args.medium_frames),
            pair_sim_threshold=args.pair_sim_threshold,
            warmup_items=int(args.warmup_items),
            collect_profile=bool(args.collect_profile),
            seed=args.seed,
            reset_seed_per_item=bool(args.reset_seed_per_item),
            fresh_algo_per_item=bool(args.fresh_algo_per_item),
            record_diag_hashes=bool(args.record_diag_hashes),
            deterministic=bool(args.deterministic),
            load_pil_frames=False,
        )
        summary["mode"] = "dry-run"
        _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.manifest is None or not args.manifest.is_file():
        raise FileNotFoundError(f"Cloud mode requires an existing --manifest JSONL, got {args.manifest!r}")

    if args.deterministic and torch is not None:
        torch.use_deterministic_algorithms(True, warn_only=True)

    import transformers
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

    fluxmem_cls = _load_fluxmem_class(args.fluxmem_repo)
    print(f"[eval_fluxmem] Loading {args.model_name} ({args.dtype}) with method={args.method} ...")
    processor = AutoProcessor.from_pretrained(args.model_name)
    model_kwargs: dict[str, Any] = {
        "dtype": torch_dtype,
        "device_map": "auto",
    }
    if args.attn_impl:
        model_kwargs["attn_implementation"] = args.attn_impl
    model = model_cls.from_pretrained(args.model_name, **model_kwargs)
    model.eval()

    tokenizer = processor.tokenizer
    cfg = getattr(model, "config", None)
    v_start = getattr(cfg, "vision_start_token_id", None)
    if v_start is None:
        v_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    v_end = getattr(cfg, "vision_end_token_id", None)
    if v_end is None:
        v_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")

    def _make_fluxmem_algo() -> Any:
        return fluxmem_cls(
            vision_start_token_id=int(v_start),
            vision_end_token_id=int(v_end),
            short_term_frames=int(args.short_frames),
            mid_term_frames=int(args.medium_frames),
        )

    fluxmem_algo = None if args.fresh_algo_per_item else _make_fluxmem_algo()

    records, summary = evaluate_fluxmem_items(
        items=items,
        model=model,
        processor=processor,
        method=args.method,
        budget_ratio=float(args.budget_ratio),
        short_frames=int(args.short_frames),
        medium_frames=int(args.medium_frames),
        pair_sim_threshold=args.pair_sim_threshold,
        fluxmem_algo=fluxmem_algo,
        fluxmem_algo_factory=_make_fluxmem_algo,
        fresh_algo_per_item=bool(args.fresh_algo_per_item),
        seed=args.seed,
        reset_seed_per_item=bool(args.reset_seed_per_item),
        record_diag_hashes=bool(args.record_diag_hashes),
        warmup_items=int(args.warmup_items),
        collect_profile=bool(args.collect_profile),
        deterministic=bool(args.deterministic),
        load_pil_frames=True,
        dtype=torch_dtype,
    )
    summary["mode"] = "cloud"
    summary["model_name"] = str(args.model_name)
    summary["dtype"] = str(args.dtype)
    summary["gpu_name"] = torch.cuda.get_device_name(0) if (torch is not None and torch.cuda.is_available()) else None
    summary["attn_impl"] = args.attn_impl
    summary["manifest"] = str(args.manifest)
    summary["manifest_sha256"] = manifest_sha256
    summary["torch_version"] = getattr(torch, "__version__", None)
    summary["transformers_version"] = getattr(transformers, "__version__", None)
    summary["fluxmem_repo"] = str(args.fluxmem_repo)
    summary["fluxmem_commit"] = _git_head_short(args.fluxmem_repo)
    summary["rely_commit"] = _git_head_short(REPO_ROOT)
    summary["adaptation_note"] = (
        "Official ShareLab-SII/FluxMem@6fdbf65 algorithm loaded directly onto native "
        f"Transformers Qwen2.5-VL-7B-Instruct (short_frames={args.short_frames}, "
        f"medium_frames={args.medium_frames}, pair_sim_threshold={args.pair_sim_threshold})"
    )

    _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
