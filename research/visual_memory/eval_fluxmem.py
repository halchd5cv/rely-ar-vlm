"""Unified, isolated-process evaluation runner for FluxMem (CVPR 2026) on Video-MME.

Supports ``FluxMem`` (``use_fluxmem=True``) and a strictly matched same-path control
``FullVideoNative`` (``use_fluxmem=False``) using the upstream ``qwen2_5_vl_fluxmem``
package so that every question is scored via single-token A/B/C/D logits and logged
in a schema directly joinable by ``research.visual_memory.compare_runs``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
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
    _sanitize_json_value,
    build_mcqa_prompt,
    extract_option_choice,
)
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402

VALID_METHODS = ("FluxMem", "FullVideoNative")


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


def _ensure_fluxmem_importable(fluxmem_repo: Path) -> Any:
    """Adds ``fluxmem_repo/models/qwen2-5-vl/src`` to sys.path and imports classes."""
    src_dir = fluxmem_repo / "models" / "qwen2-5-vl" / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    try:
        from qwen2_5_vl_fluxmem import (  # type: ignore[import-not-found]
            Qwen2_5_VLForConditionalGeneration,
            Qwen2_5_VLProcessor,
        )
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot import qwen2_5_vl_fluxmem (checked {src_dir}). "
            "Clone https://github.com/ShareLab-SII/FluxMem.git or pass --fluxmem-repo."
        ) from exc
    return Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor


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

    logits = getattr(outputs, "logits", None)
    if logits is not None and getattr(logits, "ndim", 0) >= 2:
        out_seq_len = int(logits.shape[1])
        return max(0, min(int(total_vis_tokens), out_seq_len - text_tokens))

    past_kv = getattr(outputs, "past_key_values", None)
    if past_kv is not None and hasattr(past_kv, "get_seq_length"):
        kv_len = int(past_kv.get_seq_length())
        return max(0, min(int(total_vis_tokens), kv_len - text_tokens))

    return int(total_vis_tokens)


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
    load_pil_frames: bool = True,
    dtype: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scores Video-MME items using ``FluxMem`` or ``FullVideoNative``."""
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {VALID_METHODS}")
    use_fluxmem = method == "FluxMem"

    tokenizer = processor.tokenizer
    option_token_ids = {
        letter: int(tokenizer.encode(letter, add_special_tokens=False)[-1])
        for letter in OPTION_LETTERS
    }
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    model_device = getattr(model, "device", "cpu")
    seen_videos: set[str] = set()
    records: list[dict[str, Any]] = []
    warned_no_compression = False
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

            if dtype is not None and "pixel_values_videos" in inputs and inputs["pixel_values_videos"] is not None:
                inputs["pixel_values_videos"] = inputs["pixel_values_videos"].to(dtype=dtype)

            input_ids = inputs["input_ids"]
            input_seq_len = int(input_ids.shape[1])
            total_vis_tokens = _count_visual_tokens(input_ids, getattr(model, "config", None), tokenizer)

            if has_cuda:
                torch.cuda.synchronize()
            t_fwd0 = time.perf_counter()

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
                    "wall_ms": float(wall_ms),
                    "forward_ms": float(forward_ms),
                    "peak_gpu_mib": float(peak_gpu_mib),
                    "kv_mib": float(kv_mib),
                    "kv_layers": int(kv_layers),
                    "is_cold": bool(is_cold),
                    "short_frames": int(short_frames),
                    "medium_frames": int(medium_frames),
                    "pair_sim_threshold": pair_sim_threshold,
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
        "mean_wall_ms": float(np.mean([r["wall_ms"] for r in records])) if n else 0.0,
        "mean_forward_ms": float(np.mean([r["forward_ms"] for r in records])) if n else 0.0,
        "max_peak_gpu_mib": float(max(r["peak_gpu_mib"] for r in records)) if n else 0.0,
        "mean_kv_mib": float(np.mean([r["kv_mib"] for r in records])) if n else 0.0,
        "non_finite_count": int(sum(1 for r in records if r["non_finite_logits"])),
        "short_frames": int(short_frames),
        "medium_frames": int(medium_frames),
        "pair_sim_threshold": pair_sim_threshold,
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
            load_pil_frames=False,
        )
        summary["mode"] = "dry-run"
        _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.manifest is None or not args.manifest.is_file():
        raise FileNotFoundError(f"Cloud mode requires an existing --manifest JSONL, got {args.manifest!r}")

    import torch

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

    model_cls, proc_cls = _ensure_fluxmem_importable(args.fluxmem_repo)
    print(f"[eval_fluxmem] Loading {args.model_name} ({args.dtype}) with method={args.method} ...")
    processor = proc_cls.from_pretrained(args.model_name)
    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": "auto",
    }
    if args.attn_impl:
        model_kwargs["attn_implementation"] = args.attn_impl
    model = model_cls.from_pretrained(args.model_name, **model_kwargs)
    model.eval()

    records, summary = evaluate_fluxmem_items(
        items=items,
        model=model,
        processor=processor,
        method=args.method,
        budget_ratio=float(args.budget_ratio),
        short_frames=int(args.short_frames),
        medium_frames=int(args.medium_frames),
        pair_sim_threshold=args.pair_sim_threshold,
        load_pil_frames=True,
        dtype=torch_dtype,
    )
    summary["mode"] = "cloud"
    summary["model_name"] = str(args.model_name)
    summary["manifest"] = str(args.manifest)
    summary["manifest_sha256"] = manifest_sha256
    summary["fluxmem_repo"] = str(args.fluxmem_repo)
    summary["fluxmem_commit"] = _git_head_short(args.fluxmem_repo)
    summary["rely_commit"] = _git_head_short(REPO_ROOT)

    _write_outputs(out_dir=args.out_dir, records=records, summary=summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
