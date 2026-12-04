"""Path 0 pre-diagnostic verification suite (no new holdout videos consumed).

Implements three fast diagnostic checks from ``纠错记录.md`` before choosing the
final paper storyline and freezing parameters on unseen videos:
  1. ``gate_audit`` (CPU only): audits Run 7A/7B entropy gating by entropy bins
     (pass-1 error rate & pass-2 wrong->right / right->wrong net gain) and
     compares against a matched-trigger-count multi-seed random baseline (#20/#22).
  2. ``wallclock`` (GPU): measures true continuous single-request wall-clock
     latency (Cold Q1 from frame load -> final answer, and Cache-Hit Q2/Q3
     reusing per-video cached ViT features) and true request peak VRAM (#05/#06).
  3. ``visual_dep`` (GPU): measures normal vs text-only vs mismatched-video vs
     shuffled-frames controls on the same manifest (#27).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import (  # noqa: E402
    OPTION_LETTERS,
    _compute_frame_motion_weights_gpu,
    _compute_rope_position_ids,
    _compute_temporal_novelty_gpu,
    _compute_visual_distinctiveness_gpu,
    _extract_shallow_layer_hidden,
    _infer_visual_timestamps_checked,
    _resolve_qwen_vl_submodules,
    _run_layers_from_probe,
    _sanitize_json_value,
    _unwrap_visual_features,
    build_keep_mask_from_visual_indices,
    build_mcqa_prompt,
    compute_exact_recall_prefix_plan,
    extract_option_choice,
)
from research.visual_memory.compare_runs import load_method_predictions  # noqa: E402
from research.visual_memory.compressor import (  # noqa: E402
    AttentionTopKPruner,
    DeconfoundedMemoryCompressor,
    FullMemoryBaseline,
    MemoryTokenBatch,
    UniformTemporalPruner,
)
from research.visual_memory.metrics import exact_mcnemar_pvalue, grouped_paired_bootstrap  # noqa: E402
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402

DEFAULT_RUN7_MAIN = Path("research/results/visual_memory_pilot_archive/predictions-vm_run7_unseen_main.jsonl")
DEFAULT_RUN7_ABL = Path("research/results/visual_memory_pilot_archive/predictions-vm_run7_unseen_ablation.jsonl")

ENTROPY_BINS: tuple[tuple[str, float, float], ...] = (
    ("[0.00, 0.50)", 0.00, 0.50),
    ("[0.50, 0.78)", 0.50, 0.78),
    ("[0.78, 0.90)", 0.78, 0.90),
    ("[0.90, 1.00]", 0.90, 1.01),
)


def _bin_label(entropy: float) -> str:
    for label, lo, hi in ENTROPY_BINS:
        if lo <= entropy < hi:
            return label
    return ENTROPY_BINS[-1][0]


def _summarize_gate_method(
    rows_by_key: dict[tuple[str, str], dict[str, Any]],
    sorted_keys: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Summarizes pass-1 error rate and pass-2 flip counts across entropy bins."""
    bins: dict[str, dict[str, int]] = {
        label: {"total": 0, "triggered": 0, "pass1_correct": 0, "pass2_correct": 0, "wrong_to_right": 0, "right_to_wrong": 0}
        for label, _, _ in ENTROPY_BINS
    }
    total_w2r = 0
    total_r2w = 0
    total_trig = 0
    total_p1_ok = 0
    total_p2_ok = 0

    for k in sorted_keys:
        row = rows_by_key[k]
        ans = str(row["answer"]).strip().upper()
        p1_pred = str(row.get("pass1_pred", row["pred"])).strip().upper()
        p2_pred = str(row["pred"]).strip().upper()
        ent = float(row.get("pass1_entropy", row.get("vlm_entropy", 0.0)))
        trig = bool(row.get("external_pass2_triggered", False))
        p1_ok = int(p1_pred == ans)
        p2_ok = int(p2_pred == ans and not row.get("non_finite_logits", False))

        b = bins[_bin_label(ent)]
        b["total"] += 1
        b["pass1_correct"] += p1_ok
        b["pass2_correct"] += p2_ok
        total_p1_ok += p1_ok
        total_p2_ok += p2_ok
        if trig:
            b["triggered"] += 1
            total_trig += 1
            if p1_ok == 0 and p2_ok == 1:
                b["wrong_to_right"] += 1
                total_w2r += 1
            elif p1_ok == 1 and p2_ok == 0:
                b["right_to_wrong"] += 1
                total_r2w += 1

    bin_rows = []
    for label, _, _ in ENTROPY_BINS:
        st = bins[label]
        n = st["total"]
        bin_rows.append(
            {
                "bin": label,
                "total": n,
                "triggered": st["triggered"],
                "pass1_acc": (st["pass1_correct"] / n) if n else None,
                "pass1_err_rate": (1.0 - st["pass1_correct"] / n) if n else None,
                "pass2_acc": (st["pass2_correct"] / n) if n else None,
                "wrong_to_right": st["wrong_to_right"],
                "right_to_wrong": st["right_to_wrong"],
                "net_gain": st["wrong_to_right"] - st["right_to_wrong"],
            }
        )

    n_all = len(sorted_keys)
    return {
        "num_questions": n_all,
        "triggered": total_trig,
        "pass1_correct": total_p1_ok,
        "pass2_correct": total_p2_ok,
        "pass1_acc": total_p1_ok / max(n_all, 1),
        "pass2_acc": total_p2_ok / max(n_all, 1),
        "wrong_to_right": total_w2r,
        "right_to_wrong": total_r2w,
        "net_gain": total_w2r - total_r2w,
        "bins": bin_rows,
    }


def run_gate_audit(
    *,
    run7_main_path: Path,
    run7_ablation_path: Path,
    out_dir: Path,
    budget_ratio: float = 0.20,
    n_seeds: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Audits Run 7A/7B entropy gating vs matched-trigger-count random recall (CPU only)."""
    strict_map = load_method_predictions(run7_main_path, "DeconfoundedMemoryCompressor", budget_ratio)
    append_map = load_method_predictions(run7_main_path, "Deconfounded_AppendRecall", budget_ratio)
    wo_unc_map = load_method_predictions(run7_ablation_path, "Ablation_wo_UncRecall", budget_ratio)
    fixed15_map = load_method_predictions(run7_ablation_path, "Ablation_Fixed15", budget_ratio)
    rand_map = load_method_predictions(run7_ablation_path, "Ablation_RandomRecall", budget_ratio)

    sorted_keys = sorted(strict_map.keys())
    key_set = set(sorted_keys)
    for name, mp in (
        ("Deconfounded_AppendRecall", append_map),
        ("Ablation_wo_UncRecall", wo_unc_map),
        ("Ablation_Fixed15", fixed15_map),
        ("Ablation_RandomRecall", rand_map),
    ):
        if set(mp.keys()) != key_set:
            raise ValueError(f"Question key mismatch for {name}")
        for key in sorted_keys:
            if mp[key]["answer"] != strict_map[key]["answer"]:
                raise ValueError(f"Conflicting answer for {name} at {key}")

    strict_summary = _summarize_gate_method(strict_map, sorted_keys)
    append_summary = _summarize_gate_method(append_map, sorted_keys)
    rand_archived_summary = _summarize_gate_method(rand_map, sorted_keys)

    # Matched-K multi-seed simulation: unselected questions stay at real pass1_pred (15%),
    # selected questions switch to 20%-budget prediction (strict pass2 pred if triggered,
    # otherwise Ablation_wo_UncRecall 20% single-pass pred).
    n_total = len(sorted_keys)
    target_k = int(strict_summary["triggered"])
    p1_correct = np.array(
        [int(str(strict_map[k].get("pass1_pred", strict_map[k]["pred"])).strip().upper() == str(strict_map[k]["answer"]).strip().upper()) for k in sorted_keys],
        dtype=np.int64,
    )
    cand20_correct = np.array(
        [
            int(strict_map[k]["correct"]) if bool(strict_map[k].get("external_pass2_triggered", False)) else int(wo_unc_map[k]["correct"])
            for k in sorted_keys
        ],
        dtype=np.int64,
    )
    strict_correct = np.array([int(strict_map[k]["correct"]) for k in sorted_keys], dtype=np.int64)
    wo_unc_correct = np.array([int(wo_unc_map[k]["correct"]) for k in sorted_keys], dtype=np.int64)
    fixed15_correct = np.array([int(fixed15_map[k]["correct"]) for k in sorted_keys], dtype=np.int64)

    sim_accs: list[float] = []
    sim_nets: list[int] = []
    for s_idx in range(int(n_seeds)):
        rng = np.random.default_rng(int(seed) + s_idx)
        chosen = np.zeros(n_total, dtype=bool)
        if target_k > 0:
            chosen[rng.choice(n_total, size=min(target_k, n_total), replace=False)] = True
        sim_scores = np.where(chosen, cand20_correct, p1_correct)
        sim_accs.append(float(np.mean(sim_scores)))
        sim_nets.append(int(np.sum(sim_scores) - np.sum(p1_correct)))

    summary = {
        "task": "gate_audit",
        "budget_ratio": float(budget_ratio),
        "num_questions": n_total,
        "num_videos": len({k[0] for k in sorted_keys}),
        "strict_l2": strict_summary,
        "append_l2": append_summary,
        "archived_baselines": {
            "Ablation_Fixed15": {"correct": int(np.sum(fixed15_correct)), "acc": float(np.mean(fixed15_correct))},
            "Ablation_wo_UncRecall": {"correct": int(np.sum(wo_unc_correct)), "acc": float(np.mean(wo_unc_correct))},
            "Ablation_RandomRecall": rand_archived_summary,
        },
        "matched_k_random_simulation": {
            "matched_k": target_k,
            "n_seeds": int(n_seeds),
            "base_seed": int(seed),
            "mean_acc": float(np.mean(sim_accs)),
            "std_acc": float(np.std(sim_accs)),
            "min_acc": float(np.min(sim_accs)),
            "max_acc": float(np.max(sim_accs)),
            "mean_net_gain_vs_pass1": float(np.mean(sim_nets)),
            "strict_l2_acc": float(np.mean(strict_correct)),
            "strict_l2_net_gain_vs_pass1": int(strict_summary["net_gain"]),
            "gate_minus_matched_random_pp": float((np.mean(strict_correct) - np.mean(sim_accs)) * 100.0),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate_audit.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    sim = summary["matched_k_random_simulation"]
    md = [
        "# Path 0 Gate & Recall Calibration Audit (#20 / #22)",
        "",
        f"- Dataset: `{n_total}` questions across `{summary['num_videos']}` videos (`budget_ratio={budget_ratio:g}`)",
        f"- `DeconfoundedMemoryCompressor` (strict): `{strict_summary['pass1_correct']}/{n_total}` ({strict_summary['pass1_acc']:.3f}) -> `{strict_summary['pass2_correct']}/{n_total}` ({strict_summary['pass2_acc']:.3f}), triggered `{target_k}`, `W->R={strict_summary['wrong_to_right']}`, `R->W={strict_summary['right_to_wrong']}`, `net={strict_summary['net_gain']:+d}`",
        f"- `Deconfounded_AppendRecall`: `{append_summary['pass1_correct']}/{n_total}` -> `{append_summary['pass2_correct']}/{n_total}`, triggered `{append_summary['triggered']}`, `W->R={append_summary['wrong_to_right']}`, `R->W={append_summary['right_to_wrong']}`, `net={append_summary['net_gain']:+d}`",
        f"- `Ablation_Fixed15`: `{int(np.sum(fixed15_correct))}/{n_total}` ({np.mean(fixed15_correct):.3f}) | `Ablation_wo_UncRecall`: `{int(np.sum(wo_unc_correct))}/{n_total}` ({np.mean(wo_unc_correct):.3f})",
        f"- Archived `Ablation_RandomRecall` (triggered `{rand_archived_summary['triggered']}`): `{rand_archived_summary['pass1_correct']}/{n_total}` -> `{rand_archived_summary['pass2_correct']}/{n_total}`, `W->R={rand_archived_summary['wrong_to_right']}`, `R->W={rand_archived_summary['right_to_wrong']}`, `net={rand_archived_summary['net_gain']:+d}`",
        f"- Matched-K (`K={target_k}`, `{n_seeds}` seeds) random proxy: mean acc `{sim['mean_acc']:.4f}` ± `{sim['std_acc']:.4f}` (range `[{sim['min_acc']:.4f}, {sim['max_acc']:.4f}]`), mean net `{sim['mean_net_gain_vs_pass1']:+.2f}`, gate diff `{sim['gate_minus_matched_random_pp']:+.2f}` pp",
        "",
        "## Entropy-Binned Pass-1 Error Rate & Pass-2 Recall Gain (`DeconfoundedMemoryCompressor`)",
        "",
        "| Pass-1 Entropy Bin | Questions | Triggered | Pass-1 Acc | Pass-1 Err | Pass-2 Acc | W->R | R->W | Net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in strict_summary["bins"]:
        p1_a = "-" if b["pass1_acc"] is None else f"{b['pass1_acc']:.3f}"
        p1_e = "-" if b["pass1_err_rate"] is None else f"{b['pass1_err_rate']:.3f}"
        p2_a = "-" if b["pass2_acc"] is None else f"{b['pass2_acc']:.3f}"
        md.append(
            f"| `{b['bin']}` | {b['total']} | {b['triggered']} | {p1_a} | {p1_e} | {p2_a} | "
            f"{b['wrong_to_right']} | {b['right_to_wrong']} | {b['net_gain']:+d} |"
        )
    (out_dir / "GATE_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def _load_qwen_model(model_name: str, dtype_name: str, attn_implementation: str | None) -> tuple[Any, Any, Any, dict[str, int], int, int]:
    """Loads processor, Qwen-VL model, submodules, option token IDs, image_token_id, and spatial_merge_size."""
    import torch
    from transformers import AutoProcessor

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map.get(dtype_name, torch.bfloat16)
    try:
        from transformers import AutoModelForImageTextToText

        model_cls: Any = AutoModelForImageTextToText
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_cls = Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_name)
    load_kwargs: dict[str, Any] = {"dtype": torch_dtype, "device_map": "auto"}
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation
    model = model_cls.from_pretrained(model_name, **load_kwargs)
    model.eval()
    submods = _resolve_qwen_vl_submodules(model)
    tok = processor.tokenizer
    option_token_ids = {letter: tok.encode(letter, add_special_tokens=False)[-1] for letter in OPTION_LETTERS}
    image_token_id = getattr(model.config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = tok.convert_tokens_to_ids("<|image_pad|>")
    spatial_merge_size = int(getattr(getattr(model.config, "vision_config", None), "spatial_merge_size", 2))
    return processor, model, submods, option_token_ids, int(image_token_id), spatial_merge_size


def _score_option_logits(logits: Any, option_token_ids: dict[str, int]) -> tuple[str, float, dict[str, float], bool]:
    opt_logits = {letter: float(logits[tok_id].item()) for letter, tok_id in option_token_ids.items()}
    try:
        pred, ent = extract_option_choice(opt_logits)
        return pred, ent, opt_logits, False
    except ValueError:
        return "INVALID", 1.0, opt_logits, True


def run_wallclock_benchmark(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    budget_ratio: float = 0.20,
    max_samples: int | None = None,
    methods: Sequence[str] = (
        "FullMemoryBaseline",
        "UniformTemporalPruner",
        "Deconfounded_ZeroProbe_SinglePass",
        "DeconfoundedMemoryCompressor",
    ),
    dtype_name: str = "bfloat16",
    probe_layer: int = 2,
    attn_implementation: str | None = None,
) -> dict[str, Any]:
    """Measures independent single-request wall-clock time (Cold Q1 & Cache-Hit Q2/Q3) (#05/#06)."""
    import inspect
    import torch
    from PIL import Image

    if not 0.0 < budget_ratio <= 1.0:
        raise ValueError(f"Invalid budget_ratio: {budget_ratio}")
    raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if max_samples is not None:
        items = items[: int(max_samples)]

    # Group strictly by video_id preserving first-seen video order so Q1 is cold and Q2/Q3 hit cache.
    by_video: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_video.setdefault(it["video_id"], []).append(it)
    ordered_items = [it for v_items in by_video.values() for it in v_items]

    processor, model, submods, option_token_ids, image_token_id, spatial_merge_size = _load_qwen_model(
        model_name, dtype_name, attn_implementation
    )
    torch_dtype = next(model.parameters()).dtype
    tok = processor.tokenizer
    try:
        lm_fwd_params = inspect.signature(submods["language_model"].forward).parameters
        cache_kwarg_name = "cache" if "cache" in lm_fwd_params else "past_key_values"
    except (TypeError, ValueError):
        cache_kwarg_name = "past_key_values"

    compressors: dict[str, Any] = {
        "FullMemoryBaseline": FullMemoryBaseline(),
        "UniformTemporalPruner": UniformTemporalPruner(),
        "Deconfounded_ZeroProbe_SinglePass": DeconfoundedMemoryCompressor(
            use_query_relevance=False,
            use_redundancy_suppression=True,
            use_action_grounding=True,
            use_uncertainty_recall=False,
            use_temporal_coverage=True,
            min_tokens_per_frame=1,
            defer_recall_to_external=False,
        ),
        "DeconfoundedMemoryCompressor": DeconfoundedMemoryCompressor(
            use_proportional_skeleton=False,
            use_structured_frame_budget=False,
            use_temporal_coverage=True,
            min_tokens_per_frame=1,
            defer_recall_to_external=True,
            uncertainty_threshold=0.78,
        ),
    }
    for m in methods:
        if m not in compressors:
            raise ValueError(f"Unsupported wallclock method {m!r}; choose from {list(compressors)}")

    # Determine the exact text-only prefix shared before <|vision_start|> so cache-hit Q2/Q3
    # splices new question tokens onto cached vision prefix without calling the image processor.
    marker = "__PATH0_SPLIT__"
    marker_chat = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": marker}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    user_prefix_str, _ = marker_chat.split(marker, 1)
    user_prefix_ids = tok.encode(user_prefix_str, add_special_tokens=False)
    vision_end_id = tok.convert_tokens_to_ids("<|vision_end|>")

    def _run_one_request(
        item: dict[str, Any],
        m_name: str,
        vision_cache: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        vid = item["video_id"]
        cache_hit = vid in vision_cache
        prompt_text = build_mcqa_prompt(item["question"], item["options"])

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        if not cache_hit:
            pil_frames = [Image.open(p).convert("RGB") for p in item["frame_paths"]]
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

            if hasattr(model, "get_image_features"):
                vis_out = model.get_image_features(pixel_values, image_grid_thw)
            else:
                vis_out = submods["visual"](pixel_values, grid_thw=image_grid_thw)
            vis_feats = _unwrap_visual_features(vis_out).to(device=model.device, dtype=torch_dtype)

            visual_mask_t = input_ids[0] == int(image_token_id)
            vis_pos = torch.nonzero(visual_mask_t, as_tuple=False).squeeze(1)
            last_vis = int(vis_pos[-1].item())
            prefix_end = last_vis + 2 if (last_vis + 1 < input_ids.shape[1] and int(input_ids[0, last_vis + 1].item()) == int(vision_end_id)) else last_vis + 1
            grid_np = image_grid_thw.detach().cpu().numpy() if image_grid_thw is not None else None
            timestamps_np, _ = _infer_visual_timestamps_checked(int(vis_feats.shape[0]), grid_np, spatial_merge_size)

            vision_cache[vid] = {
                "prefix_ids": input_ids[:, :prefix_end].detach().clone(),
                "vis_feats": vis_feats.detach().clone(),
                "image_grid_thw": image_grid_thw.detach().clone() if image_grid_thw is not None else None,
                "timestamps_np": timestamps_np,
            }
            del pixel_values, inputs
        else:
            cached = vision_cache[vid]
            vis_feats = cached["vis_feats"]
            image_grid_thw = cached["image_grid_thw"]
            timestamps_np = cached["timestamps_np"]
            q_chat = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            q_ids = tok.encode(q_chat, add_special_tokens=False)
            suffix_ids = q_ids[len(user_prefix_ids) :] if q_ids[: len(user_prefix_ids)] == user_prefix_ids else q_ids
            suffix_t = torch.tensor([suffix_ids], device=model.device, dtype=cached["prefix_ids"].dtype)
            input_ids = torch.cat([cached["prefix_ids"], suffix_t], dim=1)
            attention_mask = torch.ones_like(input_ids)

        inputs_embeds = submods["embed_tokens"](input_ids).clone()
        visual_mask_t = input_ids[0] == int(image_token_id)
        inputs_embeds[0, visual_mask_t] = vis_feats
        position_ids = _compute_rope_position_ids(
            submods["get_rope_index"],
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            visual_mask=visual_mask_t,
        )

        visual_mask_np = visual_mask_t.detach().cpu().numpy()
        num_vis = int(vis_feats.shape[0])
        dummy_tokens_np = np.zeros((num_vis, 1), dtype=np.float32)
        budget = max(1, int(round(num_vis * budget_ratio)))
        comp = compressors[m_name]

        if m_name == "FullMemoryBaseline":
            lm_out = submods["language_model"](
                inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
            )
            logits = submods["lm_head"](lm_out.last_hidden_state[:, -1:, :])[0, 0]
            pred, ent, _, is_invalid = _score_option_logits(logits, option_token_ids)
        elif m_name == "UniformTemporalPruner":
            batch = MemoryTokenBatch(tokens=dummy_tokens_np, timestamps=timestamps_np, attention_scores=np.ones(num_vis, dtype=np.float32))
            res = comp.compress(batch, budget=budget)
            keep_mask = build_keep_mask_from_visual_indices(visual_mask_np, res.kept_indices)
            keep_t = torch.from_numpy(keep_mask).to(device=inputs_embeds.device)
            comp_pos = position_ids[:, :, keep_t] if position_ids.ndim == 3 else position_ids[:, keep_t]
            lm_out = submods["language_model"](
                inputs_embeds=inputs_embeds[:, keep_t, :], attention_mask=attention_mask[:, keep_t], position_ids=comp_pos, use_cache=False
            )
            logits = submods["lm_head"](lm_out.last_hidden_state[:, -1:, :])[0, 0]
            pred, ent, _, is_invalid = _score_option_logits(logits, option_token_ids)
        elif m_name == "Deconfounded_ZeroProbe_SinglePass":
            vit_motion = _compute_frame_motion_weights_gpu(vis_feats, timestamps_np)
            vit_nov, vit_max = _compute_temporal_novelty_gpu(vis_feats, timestamps_np)
            vit_dist = _compute_visual_distinctiveness_gpu(vis_feats)
            batch = MemoryTokenBatch(
                tokens=dummy_tokens_np,
                timestamps=timestamps_np,
                attention_scores=vit_dist,
                action_weights=vit_motion,
                temporal_novelty=vit_nov,
                max_prior_sim=vit_max,
            )
            res = comp.compress(batch, budget=budget)
            keep_mask = build_keep_mask_from_visual_indices(visual_mask_np, res.kept_indices)
            keep_t = torch.from_numpy(keep_mask).to(device=inputs_embeds.device)
            comp_pos = position_ids[:, :, keep_t] if position_ids.ndim == 3 else position_ids[:, keep_t]
            lm_out = submods["language_model"](
                inputs_embeds=inputs_embeds[:, keep_t, :], attention_mask=attention_mask[:, keep_t], position_ids=comp_pos, use_cache=False
            )
            logits = submods["lm_head"](lm_out.last_hidden_state[:, -1:, :])[0, 0]
            pred, ent, _, is_invalid = _score_option_logits(logits, option_token_ids)
        else:
            # DeconfoundedMemoryCompressor (Layer-2 in-flight + strict common-prefix Pass-2 recall)
            motion_np = _compute_frame_motion_weights_gpu(vis_feats, timestamps_np)
            probe_hidden = _extract_shallow_layer_hidden(
                submods["language_model"], inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids, probe_layer=probe_layer
            )
            aligned_vis = probe_hidden[0, visual_mask_t]
            nov_np, max_np = _compute_temporal_novelty_gpu(aligned_vis, timestamps_np)
            vis_f = aligned_vis.float()
            vis_unit = vis_f / torch.clamp(torch.linalg.norm(vis_f, dim=1, keepdim=True), min=1e-8)
            vis_pos = np.flatnonzero(visual_mask_np)
            last_vis = int(vis_pos[-1]) if vis_pos.size > 0 else 0
            tail_mask = torch.zeros_like(visual_mask_t)
            tail_mask[last_vis + 1 :] = True
            q_t = probe_hidden[0, tail_mask].mean(dim=0).float()
            q_unit = q_t / torch.clamp(torch.linalg.norm(q_t), min=1e-8)
            query_rel = torch.matmul(vis_unit, q_unit).detach().cpu().numpy().astype(np.float32)
            anc_t = probe_hidden[0, ~visual_mask_t].mean(dim=0).float()
            anc_unit = anc_t / torch.clamp(torch.linalg.norm(anc_t), min=1e-8)
            attn_prior = (0.5 * (torch.matmul(vis_unit, anc_unit) + 1.0)).detach().cpu().numpy().astype(np.float32)
            batch = MemoryTokenBatch(
                tokens=dummy_tokens_np,
                timestamps=timestamps_np,
                attention_scores=attn_prior,
                action_weights=motion_np,
                query_attention_scores=query_rel,
                temporal_novelty=nov_np,
                max_prior_sim=max_np,
            )
            res1 = comp.compress(batch, budget=budget)
            p1_mask = build_keep_mask_from_visual_indices(visual_mask_np, res1.kept_indices)
            p1_t = torch.from_numpy(p1_mask).to(device=inputs_embeds.device)
            p1_pos = position_ids[:, :, p1_t] if position_ids.ndim == 3 else position_ids[:, p1_t]
            p1_len = int(p1_t.sum().item())
            logits1, kv1 = _run_layers_from_probe(
                submods["language_model"], submods["lm_head"], probe_hidden[:, p1_t, :], p1_pos,
                probe_layer + 1, past_key_values=None, cache_position=torch.arange(0, p1_len, device=inputs_embeds.device, dtype=torch.long),
                use_cache=True, cache_kwarg_name=cache_kwarg_name,
            )
            pred, ent, _, is_invalid = _score_option_logits(logits1, option_token_ids)
            if not is_invalid and ent >= comp.uncertainty_threshold:
                res2 = comp.compress(batch, budget=budget, external_uncertainty=ent)
                if res2.recall_triggered and res2.kept_indices.size > res1.kept_indices.size:
                    p2_mask = build_keep_mask_from_visual_indices(visual_mask_np, res2.kept_indices)
                    shared_len, trim_len, suffix_mask = compute_exact_recall_prefix_plan(p1_mask, p2_mask)
                    if trim_len > 0 and shared_len > 0 and hasattr(kv1, "crop"):
                        kv1.crop(-trim_len)
                        suf_t = torch.from_numpy(suffix_mask).to(device=inputs_embeds.device)
                        suf_pos = position_ids[:, :, suf_t] if position_ids.ndim == 3 else position_ids[:, suf_t]
                        suf_len = int(suf_t.sum().item())
                        logits2, _ = _run_layers_from_probe(
                            submods["language_model"], submods["lm_head"], probe_hidden[:, suf_t, :], suf_pos,
                            probe_layer + 1, past_key_values=kv1, cache_position=torch.arange(shared_len, shared_len + suf_len, device=inputs_embeds.device, dtype=torch.long),
                            use_cache=True, cache_kwarg_name=cache_kwarg_name,
                        )
                        pred, ent, _, is_invalid = _score_option_logits(logits2, option_token_ids)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t_start) * 1000.0
        peak_mib = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
        ans = str(item["answer"]).strip().upper()
        return {
            "video_id": vid,
            "question_id": item["question_id"],
            "duration": item["duration"],
            "method": m_name,
            "cache_hit": cache_hit,
            "wall_ms": wall_ms,
            "peak_allocated_mib": peak_mib,
            "answer": ans,
            "pred": pred,
            "correct": int(not is_invalid and pred == ans),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "wallclock_details.jsonl"
    all_rows: list[dict[str, Any]] = []

    with details_path.open("w", encoding="utf-8") as det_f, torch.inference_mode():
        # Warmup once per method on the first item (discarded)
        for m_name in methods:
            _run_one_request(ordered_items[0], m_name, {})
        for m_name in methods:
            method_cache: dict[str, dict[str, Any]] = {}
            for item in ordered_items:
                rec = _run_one_request(item, m_name, method_cache)
                all_rows.append(rec)
                det_f.write(json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
            method_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    method_summaries = []
    for m_name in methods:
        m_rows = [r for r in all_rows if r["method"] == m_name]
        cold = np.array([r["wall_ms"] for r in m_rows if not r["cache_hit"]], dtype=np.float64)
        warm = np.array([r["wall_ms"] for r in m_rows if r["cache_hit"]], dtype=np.float64)
        method_summaries.append(
            {
                "method": m_name,
                "accuracy": float(np.mean([r["correct"] for r in m_rows])),
                "cold_count": int(cold.size),
                "cold_mean_ms": float(np.mean(cold)) if cold.size else None,
                "cold_p50_ms": float(np.percentile(cold, 50)) if cold.size else None,
                "cold_p95_ms": float(np.percentile(cold, 95)) if cold.size else None,
                "warm_count": int(warm.size),
                "warm_mean_ms": float(np.mean(warm)) if warm.size else None,
                "warm_p50_ms": float(np.percentile(warm, 50)) if warm.size else None,
                "warm_p95_ms": float(np.percentile(warm, 95)) if warm.size else None,
                "peak_allocated_mib": float(np.max([r["peak_allocated_mib"] for r in m_rows])),
            }
        )

    summary = {"task": "wallclock", "model": model_name, "dtype": dtype_name, "budget_ratio": budget_ratio, "num_questions": len(ordered_items), "methods": method_summaries}
    (out_dir / "wallclock_summary.json").write_text(json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    md = [
        "# Path 0 Continuous Request Wall-Clock & Cache-Hit Report (#05 / #06)",
        "",
        f"- Model: `{model_name}` (`{dtype_name}`), questions: `{len(ordered_items)}`, budget: `{budget_ratio:.0%}`",
        "",
        "| Method | Acc | Cold mean / P50 / P95 (ms) | Cache-hit mean / P50 / P95 (ms) | Request peak allocated (MiB) |",
        "|---|---:|---|---|---:|",
    ]
    for r in method_summaries:
        c_str = "-" if r["cold_mean_ms"] is None else f"{r['cold_mean_ms']:.2f} / {r['cold_p50_ms']:.2f} / {r['cold_p95_ms']:.2f}"
        w_str = "-" if r["warm_mean_ms"] is None else f"{r['warm_mean_ms']:.2f} / {r['warm_p50_ms']:.2f} / {r['warm_p95_ms']:.2f}"
        md.append(f"| `{r['method']}` | {r['accuracy']:.3f} | {c_str} | {w_str} | {r['peak_allocated_mib']:.1f} |")
    (out_dir / "WALLCLOCK.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def run_visual_dependency_check(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    max_samples: int | None = None,
    dtype_name: str = "bfloat16",
    attn_implementation: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluates normal, text-only, mismatched-video, and shuffled-frames controls (#27)."""
    import torch
    from PIL import Image

    raw_items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(raw_items, require_frames=True)
    if max_samples is not None:
        items = items[: int(max_samples)]

    video_frames: dict[str, list[str]] = {}
    for it in items:
        video_frames.setdefault(it["video_id"], list(it["frame_paths"]))
    vids = list(video_frames.keys())
    if len(vids) < 2:
        raise ValueError("visual_dep requires at least 2 distinct videos for mismatched_video control")
    vid_to_next = {vids[i]: vids[(i + 1) % len(vids)] for i in range(len(vids))}
    rng = np.random.default_rng(seed)
    shuffled_by_vid = {
        v: [frames[idx] for idx in rng.permutation(len(frames))]
        for v, frames in video_frames.items()
    }

    processor, model, _, option_token_ids, _, _ = _load_qwen_model(model_name, dtype_name, attn_implementation)
    conditions = ("normal", "text_only", "mismatched_video", "shuffled_frames")

    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "visual_dep_details.jsonl"
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}

    with details_path.open("w", encoding="utf-8") as det_f, torch.inference_mode():
        for cond in conditions:
            for it in items:
                prompt_text = build_mcqa_prompt(it["question"], it["options"])
                if cond == "text_only":
                    chat_text = processor.apply_chat_template(
                        [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inputs = processor(text=[chat_text], padding=True, return_tensors="pt").to(model.device)
                else:
                    if cond == "normal":
                        fpaths = it["frame_paths"]
                    elif cond == "mismatched_video":
                        fpaths = video_frames[vid_to_next[it["video_id"]]]
                    else:
                        fpaths = shuffled_by_vid[it["video_id"]]
                    pil_frames = [Image.open(p).convert("RGB") for p in fpaths]
                    content = [{"type": "image", "image": img} for img in pil_frames]
                    content.append({"type": "text", "text": prompt_text})
                    chat_text = processor.apply_chat_template(
                        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
                    )
                    inputs = processor(text=[chat_text], images=pil_frames, padding=True, return_tensors="pt").to(model.device)

                out = model(**inputs, use_cache=False)
                pred, ent, _, is_invalid = _score_option_logits(out.logits[0, -1], option_token_ids)
                ans = str(it["answer"]).strip().upper()
                rec = {
                    "condition": cond,
                    "video_id": it["video_id"],
                    "question_id": it["question_id"],
                    "duration": it["duration"],
                    "answer": ans,
                    "pred": pred,
                    "correct": int(not is_invalid and pred == ans),
                    "entropy": ent,
                }
                by_cond[cond].append(rec)
                det_f.write(json.dumps(_sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
                del out, inputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    norm_rows = by_cond["normal"]
    group_ids = [r["video_id"] for r in norm_rows]
    norm_scores = [r["correct"] for r in norm_rows]
    norm_preds = [r["pred"] for r in norm_rows]
    cond_summaries = []
    for cond in conditions:
        rows = by_cond[cond]
        scores = [r["correct"] for r in rows]
        preds = [r["pred"] for r in rows]
        flip_rate = float(np.mean([p != np_p for p, np_p in zip(preds, norm_preds)])) if cond != "normal" else 0.0
        bs = grouped_paired_bootstrap(group_ids, scores, norm_scores, seed=seed) if cond != "normal" else None
        mc = exact_mcnemar_pvalue([x > 0.5 for x in scores], [x > 0.5 for x in norm_scores]) if cond != "normal" else None
        cond_summaries.append(
            {
                "condition": cond,
                "num_questions": len(rows),
                "correct": int(sum(scores)),
                "accuracy": float(np.mean(scores)),
                "flip_rate_vs_normal": flip_rate,
                "bootstrap_vs_normal": bs,
                "mcnemar_vs_normal": mc,
            }
        )

    summary = {"task": "visual_dep", "model": model_name, "dtype": dtype_name, "num_questions": len(items), "num_videos": len(vids), "conditions": cond_summaries}
    (out_dir / "visual_dep_summary.json").write_text(json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    md = [
        "# Path 0 Visual & Temporal Dependency Controls (#27)",
        "",
        f"- Model: `{model_name}` (`{dtype_name}`), questions: `{len(items)}` across `{len(vids)}` videos",
        "",
        "| Condition | Correct / Total | Acc | Flip vs normal | Mean ΔAcc vs normal | 95% CI | Perm p |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for c in cond_summaries:
        bs = c["bootstrap_vs_normal"]
        delta_s = "-" if bs is None else f"{bs['mean_delta']:+.3f}"
        ci_s = "-" if bs is None else f"[{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}]"
        p_s = "-" if bs is None else f"{bs['p_value']:.4f}"
        md.append(f"| `{c['condition']}` | {c['correct']} / {c['num_questions']} | {c['accuracy']:.3f} | {c['flip_rate_vs_normal']:.1%} | {delta_s} | {ci_s} | {p_s} |")
    (out_dir / "VISUAL_DEP.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Path 0 pre-diagnostic verification suite")
    parser.add_argument("--tasks", default="gate_audit", help="Comma-separated tasks: gate_audit,wallclock,visual_dep")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--budget-ratio", type=float, default=0.20)
    parser.add_argument("--run7-main", default=str(DEFAULT_RUN7_MAIN))
    parser.add_argument("--run7-ablation", default=str(DEFAULT_RUN7_ABL))
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--probe-layer", type=int, default=2)
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager", "flash_attention_2"], default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    valid = {"gate_audit", "wallclock", "visual_dep"}
    unknown = [t for t in tasks if t not in valid]
    if not tasks or unknown:
        raise ValueError(f"Invalid --tasks {tasks!r}; expected subset of {sorted(valid)}")

    out_dir = Path(args.out_dir)
    for task in tasks:
        if task == "gate_audit":
            res = run_gate_audit(
                run7_main_path=Path(args.run7_main),
                run7_ablation_path=Path(args.run7_ablation),
                out_dir=out_dir,
                budget_ratio=float(args.budget_ratio),
                n_seeds=int(args.n_seeds),
            )
            print(f"[path0:gate_audit] Completed -> {out_dir / 'GATE_AUDIT.md'} (net={res['strict_l2']['net_gain']:+d})")
        else:
            if not args.manifest or not args.model:
                raise ValueError(f"--manifest and --model are required for task {task!r}")
            if task == "wallclock":
                run_wallclock_benchmark(
                    manifest_path=Path(args.manifest),
                    model_name=args.model,
                    out_dir=out_dir,
                    budget_ratio=float(args.budget_ratio),
                    max_samples=args.max_samples,
                    dtype_name=args.dtype,
                    probe_layer=int(args.probe_layer),
                    attn_implementation=args.attn_implementation,
                )
                print(f"[path0:wallclock] Completed -> {out_dir / 'WALLCLOCK.md'}")
            elif task == "visual_dep":
                run_visual_dependency_check(
                    manifest_path=Path(args.manifest),
                    model_name=args.model,
                    out_dir=out_dir,
                    max_samples=args.max_samples,
                    dtype_name=args.dtype,
                    attn_implementation=args.attn_implementation,
                )
                print(f"[path0:visual_dep] Completed -> {out_dir / 'VISUAL_DEP.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
