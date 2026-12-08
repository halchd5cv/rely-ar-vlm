"""Minimal root-cause diagnostics for FluxMem (#104) and Video-MemComp (#107).

Isolates upstream/local non-determinism on serialized per-item call bundles without
modifying the formal evaluation pipelines in ``eval_fluxmem.py`` or ``eval_videomemcomp.py``.
Supports both ``--mode dry-run`` (CPU/NumPy verification without PyTorch) and ``--mode cloud``
(real GPU Qwen2.5-VL-7B-Instruct diagnosis).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import sys
import warnings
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
from research.visual_memory.eval_fluxmem import (  # noqa: E402
    _compute_video_rope_position_ids,
    _git_head_short,
    _load_fluxmem_class,
    _set_all_seeds,
)
from research.visual_memory.eval_videomemcomp import (  # noqa: E402
    VideoMemCompEngine,
    _cache_get_layer_kv,
    _cache_get_seq_len,
)
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402

NONDET_SOURCE_PATTERN = re.compile(
    r"(?:\brandom\.[A-Za-z0-9_]+"
    r"|\bnp\.random\.[A-Za-z0-9_]+"
    r"|\btorch\.(?:rand|randn|randint|randperm|bernoulli|multinomial|Generator|empty)\b"
    r"|\b(?:index_add_|scatter_add_|scatter_|bincount|topk|sort|unique|kmeans|KMeans)\b"
    r"|\bset\s*\("
    r"|\bempty\s*\()"
)


def _update_raw_digest(hasher: "hashlib._Hash", value: Any) -> None:
    """Feeds exact raw bytes, shape, and dtype of ``value`` into ``hasher``."""
    if value is None:
        hasher.update(b"None")
        return

    if hasattr(value, "detach"):
        t = value.detach().cpu().contiguous()
        hasher.update(f"torch:{tuple(t.shape)}:{t.dtype}:".encode("ascii"))
        if t.numel() > 0:
            raw_bytes = t.reshape(-1).view(torch.uint8).numpy().tobytes()
            hasher.update(raw_bytes)
        return

    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        hasher.update(f"np:{arr.shape}:{arr.dtype}:".encode("ascii"))
        hasher.update(arr.tobytes())
        return

    if isinstance(value, (list, tuple)):
        tag = "tuple" if isinstance(value, tuple) else "list"
        hasher.update(f"{tag}:{len(value)}[".encode("ascii"))
        for elem in value:
            _update_raw_digest(hasher, elem)
            hasher.update(b",")
        hasher.update(b"]")
        return

    if isinstance(value, dict):
        hasher.update(f"dict:{len(value)}{{".encode("ascii"))
        for key in sorted(value.keys(), key=lambda x: repr(x)):
            hasher.update(repr(key).encode("utf-8"))
            hasher.update(b":")
            _update_raw_digest(hasher, value[key])
            hasher.update(b";")
        hasher.update(b"}")
        return

    hasher.update(f"{type(value).__name__}:{repr(value)}".encode("utf-8"))


def raw_tensor_sha256_16(value: Any) -> str:
    """Computes a bit-exact 16-hex-char SHA-256 digest without lossy dtype casts."""
    h = hashlib.sha256()
    _update_raw_digest(h, value)
    return h.hexdigest()[:16]


def _to_float64_array(value: Any) -> np.ndarray:
    """Converts a torch Tensor or NumPy array into a float64 NumPy array for numeric diffs."""
    if hasattr(value, "detach"):
        t = value.detach().cpu()
        if t.dtype == torch.bool:
            return t.to(dtype=torch.int64).numpy().astype(np.float64)
        return t.to(dtype=torch.float64).numpy()
    return np.asarray(value, dtype=np.float64)


def tensor_diff_stats(a: Any, b: Any) -> dict[str, Any]:
    """Computes exact-equality and max absolute difference stats between two tensors/arrays."""
    arr_a = _to_float64_array(a)
    arr_b = _to_float64_array(b)
    shape_match = arr_a.shape == arr_b.shape
    exact_equal = bool(shape_match and raw_tensor_sha256_16(a) == raw_tensor_sha256_16(b))
    if not shape_match:
        return {"exact_equal": False, "shape_match": False, "max_abs_diff": None}
    if arr_a.size == 0:
        return {"exact_equal": exact_equal, "shape_match": True, "max_abs_diff": 0.0}
    diff = np.abs(arr_a - arr_b)
    max_diff = float(np.max(diff))
    return {
        "exact_equal": exact_equal,
        "shape_match": True,
        "max_abs_diff": max_diff if np.isfinite(max_diff) else None,
    }


def scan_fluxmem_source_nondeterminism(fluxmem_repo: Path) -> list[dict[str, Any]]:
    """Statically scans upstream FluxMem Python sources for RNG/non-deterministic ops."""
    pkg_dir = fluxmem_repo / "models" / "qwen2-5-vl" / "src" / "qwen2_5_vl_fluxmem"
    hits: list[dict[str, Any]] = []
    for fname in ("fluxmem.py", "utils.py"):
        fpath = pkg_dir / fname
        if not fpath.is_file():
            continue
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        for line_no, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            matches = list(NONDET_SOURCE_PATTERN.finditer(raw_line))
            if not matches:
                continue
            patterns = sorted({m.group(0) for m in matches})
            hits.append(
                {
                    "file": fname,
                    "line": int(line_no),
                    "pattern": ", ".join(patterns),
                    "code": stripped,
                }
            )
    return hits


class TraceLog(list):
    """List of recorded method call events with an optional ``restore()`` helper."""

    def __init__(self, restore_fn: Any = None) -> None:
        super().__init__()
        self._restore_fn = restore_fn

    def restore(self) -> None:
        if self._restore_fn is not None:
            self._restore_fn()
            self._restore_fn = None


def trace_object_methods(obj: Any) -> TraceLog:
    """Wraps callable methods on ``obj`` (excluding ``__dunder__``) to record call digests.

    Appends records in post-order (at method return) while hashing inputs on entry, so
    innermost root-cause divergences appear first in the trace.
    """
    originals: dict[str, tuple[bool, Any]] = {}
    depth_box = [0]

    def _restore() -> None:
        for attr_name, (existed_in_dict, prev_val) in originals.items():
            if existed_in_dict:
                obj.__dict__[attr_name] = prev_val
            else:
                obj.__dict__.pop(attr_name, None)

    trace = TraceLog(restore_fn=_restore)
    cls = type(obj)
    candidate_names: list[str] = []
    seen: set[str] = set()
    for name in list(getattr(obj, "__dict__", {}).keys()) + dir(cls):
        if name in seen:
            continue
        seen.add(name)
        if name.startswith("__") and name.endswith("__"):
            continue
        static_cls_attr = inspect.getattr_static(cls, name, None)
        if isinstance(static_cls_attr, property):
            continue
        try:
            attr = getattr(obj, name)
        except Exception:
            continue
        if callable(attr):
            candidate_names.append(name)

    for name in candidate_names:
        in_instance_dict = name in getattr(obj, "__dict__", {})
        prev_dict_val = obj.__dict__[name] if in_instance_dict else None
        orig_callable = getattr(obj, name)
        originals[name] = (in_instance_dict, prev_dict_val)

        def _make_wrapper(method_name: str, fn: Any) -> Any:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                args_digest = raw_tensor_sha256_16((args, kwargs))
                cur_depth = depth_box[0]
                depth_box[0] += 1
                try:
                    result = fn(*args, **kwargs)
                except Exception as exc:
                    depth_box[0] = cur_depth
                    trace.append(
                        {
                            "seq_idx": len(trace),
                            "depth": cur_depth,
                            "method": method_name,
                            "args_digest": args_digest,
                            "out_digest": f"EXC:{type(exc).__name__}:{exc}",
                        }
                    )
                    raise
                depth_box[0] = cur_depth
                trace.append(
                    {
                        "seq_idx": len(trace),
                        "depth": cur_depth,
                        "method": method_name,
                        "args_digest": args_digest,
                        "out_digest": raw_tensor_sha256_16(result),
                    }
                )
                return result

            return _wrapped

        setattr(obj, name, _make_wrapper(name, orig_callable))

    return trace


def find_first_trace_divergence(
    trace_a: Sequence[dict[str, Any]],
    trace_b: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Finds the first step in post-order traces where outputs diverge on aligned calls."""
    n = min(len(trace_a), len(trace_b))
    for idx in range(n):
        ea = trace_a[idx]
        eb = trace_b[idx]
        if ea.get("method") != eb.get("method"):
            return {
                "diverged": True,
                "step_idx": int(idx),
                "method": f"{ea.get('method')} vs {eb.get('method')}",
                "args_match": False,
                "out_a": ea.get("out_digest"),
                "out_b": eb.get("out_digest"),
                "reason": "method_sequence_mismatch",
            }
        args_match = bool(ea.get("args_digest") == eb.get("args_digest"))
        if ea.get("out_digest") != eb.get("out_digest"):
            return {
                "diverged": True,
                "step_idx": int(idx),
                "method": str(ea.get("method")),
                "args_match": args_match,
                "out_a": ea.get("out_digest"),
                "out_b": eb.get("out_digest"),
                "reason": "same_args_different_output" if args_match else "diverged_args_and_output",
            }
        if not args_match:
            return {
                "diverged": True,
                "step_idx": int(idx),
                "method": str(ea.get("method")),
                "args_match": False,
                "out_a": ea.get("out_digest"),
                "out_b": eb.get("out_digest"),
                "reason": "args_mismatch_same_output",
            }

    if len(trace_a) != len(trace_b):
        return {
            "diverged": True,
            "step_idx": int(n),
            "method": (trace_a[n].get("method") if len(trace_a) > n else trace_b[n].get("method")),
            "args_match": False,
            "out_a": None,
            "out_b": None,
            "reason": "trace_length_mismatch",
        }

    return {
        "diverged": False,
        "step_idx": None,
        "method": None,
        "args_match": True,
        "out_a": None,
        "out_b": None,
        "reason": "identical",
    }


def classify_vmc_first_divergence(run_a: dict[str, Any], run_b: dict[str, Any]) -> dict[str, Any]:
    """Pinpoints the earliest Video-MemComp execution stage where two runs diverge."""
    ol_a = run_a.get("option_logits") or {}
    ol_b = run_b.get("option_logits") or {}
    max_abs_logit_diff = 0.0
    for letter in OPTION_LETTERS:
        if letter in ol_a and letter in ol_b and ol_a[letter] is not None and ol_b[letter] is not None:
            max_abs_logit_diff = max(max_abs_logit_diff, abs(float(ol_a[letter]) - float(ol_b[letter])))

    pred_flip = str(run_a.get("pred")) != str(run_b.get("pred"))
    s1_a = run_a.get("stage1") or {}
    s1_b = run_b.get("stage1") or {}
    stage1_kept_diff = abs(
        int(s1_a.get("stage1_kept_vis_tokens", 0)) - int(s1_b.get("stage1_kept_vis_tokens", 0))
    )

    s2_a = run_a.get("stage2_calls") or []
    s2_b = run_b.get("stage2_calls") or []
    stage2_calls_diff = abs(len(s2_a) - len(s2_b))
    first_stage2_call_diff: int | None = None
    for idx in range(min(len(s2_a), len(s2_b))):
        if s2_a[idx] != s2_b[idx]:
            first_stage2_call_diff = idx
            break
    if first_stage2_call_diff is None and len(s2_a) != len(s2_b):
        first_stage2_call_diff = min(len(s2_a), len(s2_b))

    first_stage = "none"
    if run_a.get("input_sha256_16") != run_b.get("input_sha256_16"):
        first_stage = "input_mismatch"
    elif s1_a != s1_b:
        first_stage = "stage1_chunks"
    elif first_stage2_call_diff is not None:
        first_stage = "stage2_kv_compress"
    elif (
        run_a.get("final_kv_sha256_16") != run_b.get("final_kv_sha256_16")
        or run_a.get("logits_sha256_16") != run_b.get("logits_sha256_16")
        or max_abs_logit_diff > 0.0
        or pred_flip
    ):
        first_stage = "lm_prefill_logits"

    return {
        "first_divergence_stage": first_stage,
        "max_abs_logit_diff": float(max_abs_logit_diff),
        "pred_flip": bool(pred_flip),
        "stage1_kept_diff": int(stage1_kept_diff),
        "stage2_calls_diff": int(stage2_calls_diff),
        "first_stage2_call_diff": first_stage2_call_diff,
    }


def _deterministic_context(enabled: bool):
    """Context manager enabling PyTorch deterministic algorithms with ``warn_only=True``."""
    if not enabled or torch is None:
        return nullcontext()

    class _DetCtx:
        def __init__(self) -> None:
            self.prev_enabled = False
            self.prev_warn = False

        def __enter__(self) -> "_DetCtx":
            self.prev_enabled = bool(torch.are_deterministic_algorithms_enabled())
            self.prev_warn = bool(torch.is_deterministic_algorithms_warn_only_enabled())
            torch.use_deterministic_algorithms(True, warn_only=True)
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            torch.use_deterministic_algorithms(self.prev_enabled, warn_only=self.prev_warn)

    return _DetCtx()


def _clone_value(val: Any, device: Any = None) -> Any:
    """Deep-clones tensors/containers onto ``device`` (or preserves current device)."""
    if torch is not None and hasattr(val, "detach"):
        t = val.detach().clone()
        return t.to(device=device) if device is not None else t
    if isinstance(val, tuple):
        return tuple(_clone_value(x, device=device) for x in val)
    if isinstance(val, list):
        return [_clone_value(x, device=device) for x in val]
    if isinstance(val, dict):
        return {k: _clone_value(v, device=device) for k, v in val.items()}
    return val


def _assert_equal_tensors(a: Any, b: Any, label: str) -> None:
    if torch is not None and hasattr(a, "detach"):
        if not torch.equal(a, b):
            raise AssertionError(f"Cloned input mismatch for {label}")
    elif isinstance(a, (tuple, list)):
        for idx, (xa, xb) in enumerate(zip(a, b)):
            _assert_equal_tensors(xa, xb, f"{label}[{idx}]")


class _ProbedVideoMemCompEngine(VideoMemCompEngine):
    """VideoMemCompEngine subclass recording exact Stage-1 and Stage-2 tensor digests."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.last_probe: dict[str, Any] = {"stage1": None, "stage2_calls": []}

    def reset_probe(self) -> None:
        self.last_probe = {"stage1": None, "stage2_calls": []}

    def _build_stage1_chunks(self, **kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
        chunks, stats = super()._build_stage1_chunks(**kwargs)
        vid_chunks = [c for c in chunks if c.get("is_video")]
        self.last_probe["stage1"] = {
            "stage1_kept_vis_tokens": int(stats.get("stage1_kept_vis_tokens", 0)),
            "inter_dropped_tokens": int(stats.get("inter_dropped_tokens", 0)),
            "intra_dropped_tokens": int(stats.get("intra_dropped_tokens", 0)),
            "num_chunks": int(len(chunks)),
            "video_chunk_lens": [int(c["embeds"].shape[1]) for c in vid_chunks],
            "video_embeds_sha256_16": raw_tensor_sha256_16([c["embeds"] for c in vid_chunks]),
            "video_pos_sha256_16": raw_tensor_sha256_16([c["pos_ids"] for c in vid_chunks]),
            "video_fc_sha256_16": raw_tensor_sha256_16([c["fusion_counts"] for c in vid_chunks]),
        }
        return chunks, stats

    def _compress_kv_cache(self, **kwargs: Any) -> tuple[Any, list[Any], float]:
        rebuilt_cache, new_fcs, mean_evicted = super()._compress_kv_cache(**kwargs)
        num_layers = len(new_fcs)
        layer_lens = [_cache_get_seq_len(rebuilt_cache, i) for i in range(num_layers)]
        kv_pairs = [_cache_get_layer_kv(rebuilt_cache, i) for i in range(num_layers)]
        self.last_probe["stage2_calls"].append(
            {
                "call_idx": len(self.last_probe["stage2_calls"]),
                "mean_evicted": float(mean_evicted),
                "rebuilt_layer_lens": [int(x) for x in layer_lens],
                "rebuilt_kv_sha256_16": raw_tensor_sha256_16(kv_pairs),
                "new_fcs_sha256_16": raw_tensor_sha256_16(new_fcs),
            }
        )
        return rebuilt_cache, new_fcs, mean_evicted


def _prepare_qwen_vl_inputs(
    *,
    item: dict[str, Any],
    model: Any,
    processor: Any,
    dtype: Any,
) -> dict[str, Any]:
    """Encodes a Video-MME item once into exact GPU tensors for repeated isolation runs."""
    from PIL import Image

    frames = [Image.open(p).convert("RGB") for p in item["frame_paths"]]
    prompt_text = build_mcqa_prompt(item["question"], item["options"])
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": frames},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat_text], videos=[frames], padding=True, return_tensors="pt")
    if hasattr(inputs, "to"):
        inputs = inputs.to(getattr(model, "device", "cpu"))

    submods = _resolve_qwen_vl_submodules(model)
    tokenizer = processor.tokenizer
    cfg = getattr(model, "config", None)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    video_grid_thw = inputs.get("video_grid_thw")
    pixel_values_videos = inputs.get("pixel_values_videos")

    inputs_embeds = submods["embed_tokens"](input_ids).clone()
    video_tid = getattr(cfg, "video_token_id", None)
    if video_tid is None and tokenizer is not None:
        tid = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        if isinstance(tid, int) and tid >= 0:
            video_tid = tid

    if pixel_values_videos is not None and video_tid is not None:
        if dtype is not None:
            pixel_values_videos = pixel_values_videos.to(dtype=dtype)
        if hasattr(model, "get_video_features"):
            vis_out = model.get_video_features(pixel_values_videos, video_grid_thw)
        else:
            vis_out = submods["visual"](pixel_values_videos, grid_thw=video_grid_thw)
        vis_feats = _unwrap_visual_features(vis_out).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        vis_mask = input_ids[0] == int(video_tid)
        inputs_embeds[0, vis_mask] = vis_feats

    position_ids = _compute_video_rope_position_ids(
        submods["get_rope_index"],
        input_ids=input_ids,
        attention_mask=attention_mask,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=inputs.get("second_per_grid_ts"),
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
    )

    return {
        "submods": submods,
        "tokenizer": tokenizer,
        "config": cfg,
        "input_ids": input_ids.detach().clone(),
        "attention_mask": attention_mask.detach().clone(),
        "video_grid_thw": video_grid_thw.detach().clone() if video_grid_thw is not None else None,
        "inputs_embeds": inputs_embeds.detach().clone(),
        "position_ids": position_ids.detach().clone(),
    }


def _score_option_logits(last_logits: Any, option_token_ids: dict[str, int]) -> dict[str, Any]:
    raw_option_logits = {
        letter: float(last_logits[tok_id].detach().cpu().item())
        for letter, tok_id in option_token_ids.items()
    }
    non_finite = not all(np.isfinite(v) for v in raw_option_logits.values())
    if non_finite:
        pred = "INVALID"
    else:
        pred, _ = extract_option_choice(raw_option_logits)
    return {
        "option_logits": _sanitize_json_value(raw_option_logits),
        "pred": pred,
        "non_finite_logits": bool(non_finite),
    }


def run_fluxmem_root_cause(
    *,
    item: dict[str, Any],
    model: Any,
    processor: Any,
    fluxmem_repo: Path,
    out_dir: Path,
    dtype: Any,
    short_frames: int = 2,
    medium_frames: int = 4,
    pair_sim_threshold: float | None = 0.32,
    seed: int = 42,
    save_bundles: bool = True,
    skip_cpu_check: bool = False,
) -> dict[str, Any]:
    """Runs serialized-input FluxMem root-cause diagnostics on GPU (and optionally CPU)."""
    source_hits = scan_fluxmem_source_nondeterminism(fluxmem_repo)
    fluxmem_cls = _load_fluxmem_class(fluxmem_repo)
    encoded = _prepare_qwen_vl_inputs(item=item, model=model, processor=processor, dtype=dtype)

    tokenizer = encoded["tokenizer"]
    cfg = encoded["config"]
    submods = encoded["submods"]
    option_token_ids = {
        letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
        for letter in OPTION_LETTERS
    }
    v_start = getattr(cfg, "vision_start_token_id", None) or tokenizer.convert_tokens_to_ids("<|vision_start|>")
    v_end = getattr(cfg, "vision_end_token_id", None) or tokenizer.convert_tokens_to_ids("<|vision_end|>")
    pair_dist = (1.0 - float(pair_sim_threshold)) if pair_sim_threshold is not None else None

    inputs_embeds = encoded["inputs_embeds"]
    position_ids = encoded["position_ids"]
    input_ids = encoded["input_ids"]
    video_grid_thw = encoded["video_grid_thw"]
    dummy_pe = torch.zeros(
        (1, inputs_embeds.shape[0], inputs_embeds.shape[1], 1),
        device=inputs_embeds.device,
        dtype=inputs_embeds.dtype,
    )

    bundle = {
        "video_id": str(item["video_id"]),
        "question_id": str(item["question_id"]),
        "hidden_states": inputs_embeds.detach().cpu(),
        "position_ids": position_ids.detach().cpu(),
        "position_embeddings": (dummy_pe.detach().cpu(), dummy_pe.detach().cpu()),
        "input_ids": input_ids.detach().cpu(),
        "video_grid_thw": video_grid_thw.detach().cpu() if video_grid_thw is not None else None,
        "pair_distance_threshold": pair_dist,
        "short_term_frames": int(short_frames),
        "mid_term_frames": int(medium_frames),
        "vision_start_token_id": int(v_start),
        "vision_end_token_id": int(v_end),
    }
    bundle_path: Path | None = None
    if save_bundles:
        bundle_dir = out_dir / "bundles"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = bundle_dir / f"fluxmem_call_bundle_{item['question_id']}.pt"
        torch.save(bundle, bundle_path)

    def _run_once(
        run_label: str,
        *,
        device: Any,
        deterministic: bool,
        run_lm: bool,
        with_trace: bool,
    ) -> tuple[dict[str, Any], TraceLog | None, Any]:
        _set_all_seeds(seed)
        hs = _clone_value(inputs_embeds, device=device)
        pos = _clone_value(position_ids, device=device)
        pe = (_clone_value(dummy_pe, device=device), _clone_value(dummy_pe, device=device))
        ids = _clone_value(input_ids, device=device)
        grid = _clone_value(video_grid_thw, device=device)
        if device == inputs_embeds.device:
            _assert_equal_tensors(hs, inputs_embeds, f"{run_label}.hidden_states")
            _assert_equal_tensors(pos, position_ids, f"{run_label}.position_ids")
            _assert_equal_tensors(ids, input_ids, f"{run_label}.input_ids")

        algo = fluxmem_cls(
            vision_start_token_id=int(v_start),
            vision_end_token_id=int(v_end),
            short_term_frames=int(short_frames),
            mid_term_frames=int(medium_frames),
        )
        trace = trace_object_methods(algo) if with_trace else None
        warn_msgs: list[str] = []
        error_msg: str | None = None
        comp_embeds = comp_pos = comp_attn = kept_indices_list = None
        lm_score: dict[str, Any] = {}

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with _deterministic_context(deterministic):
                    comp_embeds, _, comp_pos, comp_attn, kept_indices_list = algo.process_memory_streaming(
                        hidden_states=hs,
                        position_ids=pos,
                        position_embeddings=pe,
                        input_ids=ids,
                        video_grid_thw=grid,
                        pair_distance_threshold=pair_dist,
                    )
                    if run_lm:
                        lm_out = submods["language_model"](
                            inputs_embeds=comp_embeds,
                            attention_mask=comp_attn,
                            position_ids=comp_pos,
                            use_cache=True,
                        )
                        logits = submods["lm_head"](lm_out.last_hidden_state[:, -1:, :])
                        lm_score = _score_option_logits(logits[0, -1, :], option_token_ids)
                        lm_score["logits_sha256_16"] = raw_tensor_sha256_16(logits)
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
            finally:
                if trace is not None:
                    trace.restore()

        for w in caught:
            msg = str(w.message)
            if msg not in warn_msgs:
                warn_msgs.append(msg)

        out_seq = int(comp_embeds.shape[1]) if comp_embeds is not None else 0
        rec = {
            "label": run_label,
            "device": str(device),
            "deterministic": bool(deterministic),
            "input_sha256_16": raw_tensor_sha256_16((hs, pos, ids, grid)),
            "comp_embeds_sha256_16": raw_tensor_sha256_16(comp_embeds) if comp_embeds is not None else None,
            "kept_indices_sha256_16": raw_tensor_sha256_16(kept_indices_list) if kept_indices_list is not None else None,
            "out_seq_len": out_seq,
            "trace_len": len(trace) if trace is not None else 0,
            "warnings": warn_msgs,
            "error": error_msg,
            **lm_score,
        }
        return rec, trace, (comp_embeds.detach().cpu() if comp_embeds is not None else None)

    gpu_dev = inputs_embeds.device
    gpu_r1, tr_gpu_r1, ce_gpu_r1 = _run_once("gpu_r1", device=gpu_dev, deterministic=False, run_lm=True, with_trace=True)
    gpu_r2, tr_gpu_r2, ce_gpu_r2 = _run_once("gpu_r2", device=gpu_dev, deterministic=False, run_lm=True, with_trace=True)
    gpu_det_r1, tr_det_r1, _ = _run_once("gpu_det_r1", device=gpu_dev, deterministic=True, run_lm=False, with_trace=True)
    gpu_det_r2, tr_det_r2, _ = _run_once("gpu_det_r2", device=gpu_dev, deterministic=True, run_lm=False, with_trace=True)

    runs = [gpu_r1, gpu_r2, gpu_det_r1, gpu_det_r2]
    cpu_div = None
    if not skip_cpu_check:
        cpu_r1, tr_cpu_r1, _ = _run_once("cpu_r1", device="cpu", deterministic=False, run_lm=False, with_trace=True)
        cpu_r2, tr_cpu_r2, _ = _run_once("cpu_r2", device="cpu", deterministic=False, run_lm=False, with_trace=True)
        runs.extend([cpu_r1, cpu_r2])
        if tr_cpu_r1 is not None and tr_cpu_r2 is not None:
            cpu_div = find_first_trace_divergence(tr_cpu_r1, tr_cpu_r2)

    gpu_div = find_first_trace_divergence(tr_gpu_r1 or [], tr_gpu_r2 or [])
    det_div = find_first_trace_divergence(tr_det_r1 or [], tr_det_r2 or [])
    comp_embeds_diff = (
        tensor_diff_stats(ce_gpu_r1, ce_gpu_r2) if (ce_gpu_r1 is not None and ce_gpu_r2 is not None) else None
    )

    return {
        "video_id": str(item["video_id"]),
        "question_id": str(item["question_id"]),
        "seed": int(seed),
        "bundle_path": str(bundle_path) if bundle_path is not None else None,
        "source_scan_hits": source_hits,
        "runs": runs,
        "gpu_first_trace_divergence": gpu_div,
        "gpu_det_first_trace_divergence": det_div,
        "cpu_first_trace_divergence": cpu_div,
        "gpu_r1_vs_r2_comp_embeds_diff": comp_embeds_diff,
        "gpu_r1_vs_r2_pred_flip": bool(gpu_r1.get("pred") != gpu_r2.get("pred")),
    }


def run_vmc_root_cause(
    *,
    items: Sequence[dict[str, Any]],
    model: Any,
    processor: Any,
    out_dir: Path,
    dtype: Any,
    drop_threshold: float = 0.5,
    in_frame_threshold: float = 0.75,
    kv_budget_per_layer: int = 1750,
    budget_strategy: str = "tri_hybrid",
    use_logit_bias: bool = True,
    save_bundles: bool = True,
) -> list[dict[str, Any]]:
    """Runs serialized-input interleaved VMC stage-probe diagnostics on target samples."""
    schedule = [
        ("noprof_r1", False, False),
        ("noprof_r2", False, False),
        ("prof_r1", True, False),
        ("noprof_r3", False, False),
        ("prof_r2", True, False),
        ("det_noprof_r1", False, True),
        ("det_noprof_r2", False, True),
    ]
    results: list[dict[str, Any]] = []
    engine = _ProbedVideoMemCompEngine(
        drop_threshold=float(drop_threshold),
        in_frame_threshold=float(in_frame_threshold),
        kv_budget_per_layer=int(kv_budget_per_layer),
        budget_strategy=str(budget_strategy),
        use_logit_bias=bool(use_logit_bias),
    )

    for item in items:
        encoded = _prepare_qwen_vl_inputs(item=item, model=model, processor=processor, dtype=dtype)
        tokenizer = encoded["tokenizer"]
        option_token_ids = {
            letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
            for letter in OPTION_LETTERS
        }
        bundle_path: Path | None = None
        if save_bundles:
            bundle_dir = out_dir / "bundles"
            bundle_dir.mkdir(parents=True, exist_ok=True)
            bundle_path = bundle_dir / f"vmc_input_bundle_{item['question_id']}.pt"
            torch.save(
                {
                    "video_id": str(item["video_id"]),
                    "question_id": str(item["question_id"]),
                    "inputs_embeds": encoded["inputs_embeds"].detach().cpu(),
                    "position_ids": encoded["position_ids"].detach().cpu(),
                    "input_ids": encoded["input_ids"].detach().cpu(),
                },
                bundle_path,
            )

        runs_by_label: dict[str, dict[str, Any]] = {}
        run_order: list[dict[str, Any]] = []
        for label, collect_prof, deterministic in schedule:
            embeds_c = encoded["inputs_embeds"].clone()
            pos_c = encoded["position_ids"].clone()
            ids_c = encoded["input_ids"].clone()
            _assert_equal_tensors(embeds_c, encoded["inputs_embeds"], f"{label}.inputs_embeds")
            _assert_equal_tensors(pos_c, encoded["position_ids"], f"{label}.position_ids")
            _assert_equal_tensors(ids_c, encoded["input_ids"], f"{label}.input_ids")

            engine.reset_probe()
            warn_msgs: list[str] = []
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with _deterministic_context(deterministic):
                    res = engine.forward(
                        submods=encoded["submods"],
                        inputs_embeds=embeds_c,
                        position_ids=pos_c,
                        input_ids=ids_c,
                        config=encoded["config"],
                        tokenizer=tokenizer,
                        collect_profile=bool(collect_prof),
                    )
            for w in caught:
                msg = str(w.message)
                if msg not in warn_msgs:
                    warn_msgs.append(msg)

            pkv = res.get("past_key_values")
            kv_bytes, _, _ = _measure_kv_cache_stats(pkv)
            num_layers = len(encoded["submods"]["language_model"].layers)
            final_kv_pairs = [_cache_get_layer_kv(pkv, i) for i in range(num_layers)]
            logits = res["logits"]
            scored = _score_option_logits(logits[0, -1, :], option_token_ids)
            rec = {
                "label": label,
                "collect_profile": bool(collect_prof),
                "deterministic": bool(deterministic),
                "input_sha256_16": raw_tensor_sha256_16((embeds_c, pos_c, ids_c)),
                "stage1": engine.last_probe["stage1"],
                "stage2_calls": engine.last_probe["stage2_calls"],
                "final_kv_mib": float(kv_bytes / (1024.0 * 1024.0)),
                "final_kv_sha256_16": raw_tensor_sha256_16(final_kv_pairs),
                "logits_sha256_16": raw_tensor_sha256_16(logits),
                "warnings": warn_msgs,
                **scored,
            }
            runs_by_label[label] = rec
            run_order.append(rec)

        pairwise_specs = [
            ("noprof_r1_vs_r2", "noprof_r1", "noprof_r2"),
            ("noprof_r1_vs_r3", "noprof_r1", "noprof_r3"),
            ("noprof_r1_vs_prof_r1", "noprof_r1", "prof_r1"),
            ("noprof_r3_vs_prof_r2", "noprof_r3", "prof_r2"),
            ("prof_r1_vs_prof_r2", "prof_r1", "prof_r2"),
            ("det_r1_vs_det_r2", "det_noprof_r1", "det_noprof_r2"),
        ]
        comparisons = {
            comp_name: classify_vmc_first_divergence(runs_by_label[a], runs_by_label[b])
            for comp_name, a, b in pairwise_specs
        }
        results.append(
            {
                "video_id": str(item["video_id"]),
                "question_id": str(item["question_id"]),
                "bundle_path": str(bundle_path) if bundle_path is not None else None,
                "runs": run_order,
                "comparisons": comparisons,
            }
        )

    return results


def _run_dry_run_diagnostics(out_dir: Path) -> dict[str, Any]:
    """Executes synthetic CPU-only diagnostics covering all tracing, scanning, and classifiers."""
    class _DryFluxAlgo:
        def __init__(self, flip_step2: bool = False) -> None:
            self.flip_step2 = flip_step2

        def _stage_a(self, x: np.ndarray) -> np.ndarray:
            return x * 2.0

        def _stage_b(self, x: np.ndarray) -> np.ndarray:
            if self.flip_step2:
                out = x.copy()
                out[0, 0] += 0.25
                return out
            return x + 1.0

        def process_memory_streaming(self, hidden_states: np.ndarray) -> np.ndarray:
            a = self._stage_a(hidden_states)
            return self._stage_b(a)

    arr = np.ones((2, 4), dtype=np.float32)
    a1 = _DryFluxAlgo(flip_step2=False)
    a2 = _DryFluxAlgo(flip_step2=True)
    tr1 = trace_object_methods(a1)
    tr2 = trace_object_methods(a2)
    out1 = a1.process_memory_streaming(arr)
    out2 = a2.process_memory_streaming(arr)
    tr1.restore()
    tr2.restore()
    flux_div = find_first_trace_divergence(tr1, tr2)

    flux_section = {
        "video_id": "dry_vid_0",
        "question_id": "dry_883-1",
        "seed": 42,
        "bundle_path": None,
        "source_scan_hits": [],
        "runs": [
            {
                "label": "dry_r1",
                "device": "cpu",
                "deterministic": False,
                "input_sha256_16": raw_tensor_sha256_16(arr),
                "comp_embeds_sha256_16": raw_tensor_sha256_16(out1),
                "kept_indices_sha256_16": raw_tensor_sha256_16([0, 1]),
                "out_seq_len": 2,
                "trace_len": len(tr1),
                "warnings": [],
                "error": None,
                "pred": "A",
            },
            {
                "label": "dry_r2",
                "device": "cpu",
                "deterministic": False,
                "input_sha256_16": raw_tensor_sha256_16(arr),
                "comp_embeds_sha256_16": raw_tensor_sha256_16(out2),
                "kept_indices_sha256_16": raw_tensor_sha256_16([0, 1]),
                "out_seq_len": 2,
                "trace_len": len(tr2),
                "warnings": [],
                "error": None,
                "pred": "B",
            },
        ],
        "gpu_first_trace_divergence": flux_div,
        "gpu_det_first_trace_divergence": {"diverged": False, "reason": "dry_run_skipped"},
        "cpu_first_trace_divergence": flux_div,
        "gpu_r1_vs_r2_comp_embeds_diff": tensor_diff_stats(out1, out2),
        "gpu_r1_vs_r2_pred_flip": True,
    }

    vmc_r1 = {
        "label": "noprof_r1",
        "input_sha256_16": "inp_001",
        "stage1": {"stage1_kept_vis_tokens": 100, "video_embeds_sha256_16": "s1_a"},
        "stage2_calls": [{"call_idx": 0, "rebuilt_kv_sha256_16": "kv_a"}],
        "final_kv_sha256_16": "fkv_a",
        "logits_sha256_16": "log_a",
        "option_logits": {"A": 2.0, "B": 1.0, "C": 0.5, "D": 0.1},
        "pred": "A",
    }
    vmc_r2 = {
        **vmc_r1,
        "label": "prof_r1",
        "stage1": {"stage1_kept_vis_tokens": 103, "video_embeds_sha256_16": "s1_b"},
        "logits_sha256_16": "log_b",
        "option_logits": {"A": 2.125, "B": 1.0, "C": 0.5, "D": 0.1},
    }
    vmc_section = [
        {
            "video_id": "dry_vid_0",
            "question_id": "dry_883-3",
            "bundle_path": None,
            "runs": [vmc_r1, vmc_r2],
            "comparisons": {
                "noprof_r1_vs_prof_r1": classify_vmc_first_divergence(vmc_r1, vmc_r2),
            },
        }
    ]
    return {"mode": "dry-run", "fluxmem": flux_section, "videomemcomp": vmc_section}


def render_root_cause_markdown(report: dict[str, Any]) -> str:
    """Formats the root-cause summary dict into a concise Markdown report."""
    lines = ["# Run 35 Root-Cause Diagnostic Report", ""]
    lines.append(f"- Mode: `{report.get('mode')}`")
    if report.get("rely_commit"):
        lines.append(f"- Rely Commit: `{report.get('rely_commit')}`")
    if report.get("fluxmem_commit"):
        lines.append(f"- FluxMem Commit: `{report.get('fluxmem_commit')}`")

    flux = report.get("fluxmem") or {}
    lines.extend(["", "## 1. FluxMem (#104) Root-Cause Isolation", ""])
    lines.append(f"- Target Item: `{flux.get('video_id')} / {flux.get('question_id')}` (seed=`{flux.get('seed')}`)")
    if flux.get("bundle_path"):
        lines.append(f"- Serialized Call Bundle: `{flux.get('bundle_path')}`")

    g_div = flux.get("gpu_first_trace_divergence") or {}
    d_div = flux.get("gpu_det_first_trace_divergence") or {}
    c_div = flux.get("cpu_first_trace_divergence")
    lines.append(
        f"- GPU First Divergence: `diverged={g_div.get('diverged')}`, "
        f"step=`{g_div.get('step_idx')}`, method=`{g_div.get('method')}`, "
        f"args_match=`{g_div.get('args_match')}`, reason=`{g_div.get('reason')}`"
    )
    lines.append(
        f"- GPU Deterministic First Divergence: `diverged={d_div.get('diverged')}`, "
        f"step=`{d_div.get('step_idx')}`, method=`{d_div.get('method')}`, reason=`{d_div.get('reason')}`"
    )
    if c_div is not None:
        lines.append(
            f"- CPU First Divergence: `diverged={c_div.get('diverged')}`, "
            f"step=`{c_div.get('step_idx')}`, method=`{c_div.get('method')}`, reason=`{c_div.get('reason')}`"
        )
    cdiff = flux.get("gpu_r1_vs_r2_comp_embeds_diff") or {}
    lines.append(
        f"- GPU `r1 vs r2` `comp_embeds`: `exact_equal={cdiff.get('exact_equal')}`, "
        f"`shape_match={cdiff.get('shape_match')}`, `max_abs_diff={cdiff.get('max_abs_diff')}`, "
        f"`pred_flip={flux.get('gpu_r1_vs_r2_pred_flip')}`"
    )
    lines.extend(["", "| Run | Device | Det | OutSeq | CompEmbeds Hash | KeptIdx Hash | Pred | Warnings |", "|---|---|---|---:|---|---|---|---|"])
    for r in flux.get("runs") or []:
        warn_str = "; ".join(r.get("warnings") or [])[:120] or "-"
        lines.append(
            f"| `{r['label']}` | `{r['device']}` | `{r['deterministic']}` | `{r['out_seq_len']}` | "
            f"`{r.get('comp_embeds_sha256_16')}` | `{r.get('kept_indices_sha256_16')}` | "
            f"`{r.get('pred', '-')}` | {warn_str} |"
        )

    hits = flux.get("source_scan_hits") or []
    lines.extend(["", f"### FluxMem Upstream Static Scan ({len(hits)} hits)", ""])
    if hits:
        lines.extend(["| File | Line | Pattern | Code |", "|---|---:|---|---|"])
        for h in hits[:40]:
            code_escaped = str(h["code"]).replace("|", "\\|")
            lines.append(f"| `{h['file']}` | `{h['line']}` | `{h['pattern']}` | `{code_escaped}` |")
    else:
        lines.append("- No regex hits (or source directory unavailable in current mode).")

    vmc_list = report.get("videomemcomp") or []
    lines.extend(["", "## 2. Video-MemComp (#107) Stage-by-Stage Interleaved Isolation", ""])
    for item_res in vmc_list:
        lines.append(f"### Item `{item_res['video_id']} / {item_res['question_id']}`")
        lines.extend(["", "| Comparison | First Divergence Stage | Max |ΔLogit| | Pred Flip | Stage1 Kept Diff | Stage2 Diff Call |", "|---|---|---:|---|---:|---:|"])
        for cname, cval in (item_res.get("comparisons") or {}).items():
            lines.append(
                f"| `{cname}` | `{cval['first_divergence_stage']}` | `{cval['max_abs_logit_diff']:.6f}` | "
                f"`{cval['pred_flip']}` | `{cval['stage1_kept_diff']}` | `{cval.get('first_stage2_call_diff')}` |"
            )
        lines.extend(["", "| Run | Prof | Det | Stage1 Kept | Stage1 Embeds Hash | Stage2 Calls | Final KV Hash | Logits Hash | Pred | Warnings |", "|---|---|---|---:|---|---:|---|---|---|---|"])
        for r in item_res.get("runs") or []:
            s1 = r.get("stage1") or {}
            warn_str = "; ".join(r.get("warnings") or [])[:80] or "-"
            lines.append(
                f"| `{r['label']}` | `{r.get('collect_profile')}` | `{r.get('deterministic')}` | "
                f"`{s1.get('stage1_kept_vis_tokens', '-')}` | `{s1.get('video_embeds_sha256_16', '-')}` | "
                f"`{len(r.get('stage2_calls') or [])}` | `{r.get('final_kv_sha256_16', '-')}` | "
                f"`{r.get('logits_sha256_16', '-')}` | `{r.get('pred', '-')}` | {warn_str} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _select_items_by_qid(items: Sequence[dict[str, Any]], qids: Sequence[str]) -> list[dict[str, Any]]:
    by_qid = {str(it["question_id"]): it for it in items}
    selected: list[dict[str, Any]] = []
    for qid in qids:
        if qid not in by_qid:
            raise ValueError(f"Requested question_id {qid!r} not found in manifest (available: {sorted(by_qid.keys())})")
        selected.append(by_qid[qid])
    return selected


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Root-cause diagnostics for FluxMem (#104) & Video-MemComp (#107)")
    parser.add_argument("--mode", choices=["cloud", "dry-run"], default="cloud")
    parser.add_argument("--manifest", type=Path, default=None, help="dev4_512f JSONL manifest")
    parser.add_argument("--model-name", type=str, default="/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--fluxmem-repo", type=Path, default=Path("/root/autodl-tmp/baselines_2026/FluxMem"))
    parser.add_argument("--videomemcomp-repo", type=Path, default=Path("/root/autodl-tmp/baselines_2026/VideoMemComp"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--flux-question-id", type=str, default="883-1")
    parser.add_argument("--vmc-question-ids", type=str, default="883-3,779-2")
    parser.add_argument("--short-frames", type=int, default=2)
    parser.add_argument("--medium-frames", type=int, default=4)
    parser.add_argument("--pair-sim-threshold", type=float, default=0.32)
    parser.add_argument("--drop-threshold", type=float, default=0.5)
    parser.add_argument("--in-frame-threshold", type=float, default=0.75)
    parser.add_argument("--kv-budget-per-layer", type=int, default=1750)
    parser.add_argument("--budget-strategy", type=str, default="tri_hybrid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--attn-impl", type=str, default="sdpa")
    parser.add_argument("--skip-cpu-check", action="store_true")
    parser.add_argument("--no-save-bundles", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "dry-run":
        report = _run_dry_run_diagnostics(args.out_dir)
    else:
        if torch is None:
            raise RuntimeError("Cloud mode requires PyTorch")
        if args.manifest is None or not args.manifest.is_file():
            raise FileNotFoundError(f"Cloud mode requires an existing --manifest JSONL, got {args.manifest!r}")

        import transformers
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText

            model_cls: Any = AutoModelForImageTextToText
        except ImportError:
            from transformers import Qwen2_5_VLForConditionalGeneration

            model_cls = Qwen2_5_VLForConditionalGeneration

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        torch_dtype = dtype_map[args.dtype]

        raw_items = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        items = validate_manifest_items(raw_items, require_frames=True)
        flux_item = _select_items_by_qid(items, [args.flux_question_id])[0]
        vmc_qids = [q.strip() for q in str(args.vmc_question_ids).split(",") if q.strip()]
        vmc_items = _select_items_by_qid(items, vmc_qids)

        print(f"[diagnose_root_cause] Loading {args.model_name} ({args.dtype}, attn={args.attn_impl}) ...")
        processor = AutoProcessor.from_pretrained(args.model_name)
        model = model_cls.from_pretrained(
            args.model_name,
            dtype=torch_dtype,
            device_map="auto",
            attn_implementation=args.attn_impl,
        )
        model.eval()

        with torch.inference_mode():
            flux_res = run_fluxmem_root_cause(
                item=flux_item,
                model=model,
                processor=processor,
                fluxmem_repo=args.fluxmem_repo,
                out_dir=args.out_dir,
                dtype=torch_dtype,
                short_frames=int(args.short_frames),
                medium_frames=int(args.medium_frames),
                pair_sim_threshold=args.pair_sim_threshold,
                seed=int(args.seed),
                save_bundles=not bool(args.no_save_bundles),
                skip_cpu_check=bool(args.skip_cpu_check),
            )
            vmc_res = run_vmc_root_cause(
                items=vmc_items,
                model=model,
                processor=processor,
                out_dir=args.out_dir,
                dtype=torch_dtype,
                drop_threshold=float(args.drop_threshold),
                in_frame_threshold=float(args.in_frame_threshold),
                kv_budget_per_layer=int(args.kv_budget_per_layer),
                budget_strategy=str(args.budget_strategy),
                use_logit_bias=True,
                save_bundles=not bool(args.no_save_bundles),
            )

        report = {
            "mode": "cloud",
            "model_name": str(args.model_name),
            "dtype": str(args.dtype),
            "attn_impl": str(args.attn_impl),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_version": getattr(torch, "__version__", None),
            "transformers_version": getattr(transformers, "__version__", None),
            "rely_commit": _git_head_short(REPO_ROOT),
            "fluxmem_commit": _git_head_short(args.fluxmem_repo),
            "videomemcomp_commit": _git_head_short(args.videomemcomp_repo),
            "fluxmem": flux_res,
            "videomemcomp": vmc_res,
        }

    md = render_root_cause_markdown(report)
    (args.out_dir / "root_cause_summary.json").write_text(
        json.dumps(_sanitize_json_value(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "ROOT_CAUSE_REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
