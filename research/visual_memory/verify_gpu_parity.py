"""Cloud GPU logits parity verifier for Direction 3 (#04 in 纠错记录.md).

Verifies numerical equivalence on real Qwen2.5-VL weights across:
  1. Native `model(**inputs)` vs custom `embed + visual + language_model + lm_head` full forward;
  2. Layer-0 exact common-prefix KV crop+suffix reuse vs Layer-0 exact-order full recompute;
  3. Layer-2 in-flight exact common-prefix KV reuse vs Layer-2 in-flight exact-order recompute;
  4. Layer-2 in-flight approximate append recall vs Layer-2 in-flight exact-order recompute.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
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
    _extract_shallow_layer_hidden,
    _infer_visual_timestamps_checked,
    _measure_kv_cache_bytes,
    _resolve_qwen_vl_submodules,
    _run_layers_from_probe,
    _sanitize_json_value,
    _unwrap_visual_features,
    build_keep_mask_from_visual_indices,
    build_mcqa_prompt,
    compute_exact_recall_prefix_plan,
    extract_option_choice,
)
from research.visual_memory.compressor import DeconfoundedMemoryCompressor, MemoryTokenBatch  # noqa: E402
from research.visual_memory.prepare_videomme import validate_manifest_items  # noqa: E402


PARITY_COMPARISONS = (
    "native_vs_custom_full",
    "l0_prefix_vs_recompute",
    "l2_inflight_prefix_vs_recompute",
    "l2_append_vs_recompute",
)


def _select_stratified_items(items: Sequence[dict[str, Any]], max_samples: int) -> list[dict[str, Any]]:
    """Selects up to `max_samples` items by round-robin across short/medium/long durations."""
    if max_samples <= 0:
        return []
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        dur = str(item.get("duration", "unknown")).strip().lower()
        buckets.setdefault(dur, []).append(item)
    dur_order = [d for d in ("short", "medium", "long") if d in buckets]
    dur_order.extend(sorted(d for d in buckets if d not in dur_order))

    selected: list[dict[str, Any]] = []
    pos = {d: 0 for d in dur_order}
    while len(selected) < max_samples:
        progressed = False
        for d in dur_order:
            idx = pos[d]
            if idx < len(buckets[d]):
                selected.append(buckets[d][idx])
                pos[d] = idx + 1
                progressed = True
                if len(selected) >= max_samples:
                    break
        if not progressed:
            break
    return selected


def summarize_parity_records(
    records: Sequence[dict[str, Any]],
    *,
    atol: float = 0.05,
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Aggregates per-question logit parity records into summary stats and Markdown."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        grouped.setdefault(str(rec["comparison"]), []).append(rec)

    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    if expected_count is None:
        expected_count = max(map(len, grouped.values()), default=0)
    summary_rows: list[dict[str, Any]] = []
    md_lines = [
        "| Comparison | Checked / planned | Max absolute logit difference | Mean absolute logit difference | Answer match | Within tolerance | Status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for cname in PARITY_COMPARISONS:
        grp = grouped.get(cname, [])
        if not grp:
            summary_rows.append({"comparison": cname, "count": 0, "expected_count": expected_count, "status": "incomplete"})
            md_lines.append(f"| `{cname}` | 0 / {expected_count} | - | - | - | - | incomplete |")
            continue
        max_diffs = [float(r["max_abs_diff"]) for r in grp]
        mean_diffs = [float(r["mean_abs_diff"]) for r in grp]
        ans_matches = [bool(r["answer_match"]) for r in grp]
        within = [float(r["max_abs_diff"]) <= float(atol) for r in grp]
        if len(grp) != expected_count:
            status = "incomplete"
        elif not np.all(np.isfinite(max_diffs)) or not np.all(np.isfinite(mean_diffs)):
            status = "failed"
        elif cname == "l2_append_vs_recompute":
            status = "approximation"
        else:
            status = "passed" if all(within) and all(ans_matches) else "failed"
        row = {
            "expected_count": expected_count,
            "status": status,
            "comparison": cname,
            "count": len(grp),
            "max_abs_diff": float(max(max_diffs)),
            "mean_abs_diff": float(np.mean(mean_diffs)),
            "answer_match_rate": float(np.mean(ans_matches)),
            "within_atol_rate": float(np.mean(within)),
        }
        summary_rows.append(row)
        md_lines.append(
            f"| `{cname}` | {row['count']} / {expected_count} | {row['max_abs_diff']:.6f} | "
            f"{row['mean_abs_diff']:.6f} | {row['answer_match_rate']:.1%} | {row['within_atol_rate']:.1%} | {status} |"
        )

    return {
        "atol": float(atol),
        "passed": all(r["status"] in {"passed", "approximation"} for r in summary_rows),
        "comparisons": summary_rows,
        "markdown": "\n".join(md_lines),
    }


def _logit_diff_record(
    *,
    item: dict[str, Any],
    comparison: str,
    ref_logits: dict[str, float],
    cand_logits: dict[str, float],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    diffs = [abs(float(ref_logits[k]) - float(cand_logits[k])) for k in OPTION_LETTERS]
    ref_pred, _ = extract_option_choice(ref_logits)
    cand_pred, _ = extract_option_choice(cand_logits)
    rec: dict[str, Any] = {
        "question_id": item["question_id"],
        "video_id": item["video_id"],
        "comparison": comparison,
        "ref_pred": ref_pred,
        "cand_pred": cand_pred,
        "answer_match": ref_pred == cand_pred,
        "max_abs_diff": float(max(diffs)),
        "mean_abs_diff": float(np.mean(diffs)),
        "ref_logits": ref_logits,
        "cand_logits": cand_logits,
    }
    if extra:
        rec.update(extra)
    return rec


def run_gpu_parity_check(
    *,
    manifest_path: Path,
    model_name: str,
    out_dir: Path,
    max_samples: int = 15,
    budget_ratio: float = 0.20,
    dtype_name: str = "bfloat16",
    probe_layer: int = 2,
    atol: float = 0.05,
    stratified: bool = False,
    attn_implementation: str | None = None,
) -> dict[str, Any]:
    """Runs real GPU logits parity verification across native, Layer-0, and Layer-2 paths."""
    try:
        import torch
        import transformers
        from PIL import Image
        from transformers import AutoProcessor
    except ImportError as exc:
        raise RuntimeError("GPU parity verifier requires `torch`, `transformers`, and `Pillow`.") from exc

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = validate_manifest_items(items, require_frames=True)
    if max_samples < 1 or not 0 < budget_ratio <= 1 or not np.isfinite(atol) or atol < 0:
        raise ValueError("Expected positive max_samples, budget in (0, 1], and finite nonnegative atol")
    items = _select_stratified_items(items, int(max_samples)) if stratified else items[: int(max_samples)]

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
    tokenizer = processor.tokenizer
    option_token_ids = {
        letter: tokenizer.encode(letter, add_special_tokens=False)[-1] for letter in OPTION_LETTERS
    }
    image_token_id = getattr(model.config, "image_token_id", None)
    if image_token_id is None:
        image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    spatial_merge_size = int(getattr(getattr(model.config, "vision_config", None), "spatial_merge_size", 2))

    try:
        lm_fwd_params = inspect.signature(submods["language_model"].forward).parameters
        cache_kwarg_name = "cache" if "cache" in lm_fwd_params else "past_key_values"
    except (TypeError, ValueError):
        cache_kwarg_name = "past_key_values"

    comp = DeconfoundedMemoryCompressor(
        use_proportional_skeleton=False,
        use_structured_frame_budget=False,
        use_temporal_coverage=True,
        min_tokens_per_frame=1,
        defer_recall_to_external=True,
        uncertainty_threshold=0.78,
    )

    def _to_opt_dict(logits_vec: Any) -> dict[str, float]:
        return {letter: float(logits_vec[tok_id].item()) for letter, tok_id in option_token_ids.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "parity_details.jsonl"
    skipped = []
    all_records: list[dict[str, Any]] = []

    with details_path.open("w", encoding="utf-8") as det_f, torch.inference_mode():
        for item in items:
            pil_frames = [Image.open(p).convert("RGB") for p in item["frame_paths"]]
            prompt_text = build_mcqa_prompt(item["question"], item["options"])
            content = [{"type": "image", "image": img} for img in pil_frames]
            content.append({"type": "text", "text": prompt_text})
            chat_text = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
            inputs = processor(text=[chat_text], images=pil_frames, padding=True, return_tensors="pt").to(
                model.device
            )

            # 1. Native model forward vs custom full forward
            native_out = model(**inputs, use_cache=False)
            native_opt = _to_opt_dict(native_out.logits[0, -1])
            del native_out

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

            custom_full = submods["language_model"](
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
            custom_opt = _to_opt_dict(submods["lm_head"](custom_full.last_hidden_state[:, -1:, :])[0, 0])
            del custom_full

            rec_native = _logit_diff_record(
                item=item,
                comparison="native_vs_custom_full",
                ref_logits=native_opt,
                cand_logits=custom_opt,
            )
            all_records.append(rec_native)
            det_f.write(json.dumps(_sanitize_json_value(rec_native), ensure_ascii=False, allow_nan=False) + "\n")

            # Prepare compressor Pass-1 and forced Pass-2 indices
            visual_mask_np = visual_mask_t.detach().cpu().numpy()
            num_vis = int(vis_feats.shape[0])
            grid_np = image_grid_thw.detach().cpu().numpy() if image_grid_thw is not None else None
            timestamps_np, _ = _infer_visual_timestamps_checked(num_vis, grid_np, spatial_merge_size)
            motion_weights_np = _compute_frame_motion_weights_gpu(vis_feats, timestamps_np)

            vis_pos = np.flatnonzero(visual_mask_np)
            last_vis = int(vis_pos[-1]) if vis_pos.size > 0 else 0
            text_tail_mask = torch.zeros_like(visual_mask_t)
            text_tail_mask[last_vis + 1 :] = True

            probe_hidden = _extract_shallow_layer_hidden(
                submods["language_model"],
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                probe_layer=probe_layer,
            )
            aligned_visual_t = probe_hidden[0, visual_mask_t]
            nov_np, max_sim_np = _compute_temporal_novelty_gpu(aligned_visual_t, timestamps_np)
            vis_f = aligned_visual_t.float()
            vis_unit_t = vis_f / torch.clamp(torch.linalg.norm(vis_f, dim=1, keepdim=True), min=1e-8)
            q_t = probe_hidden[0, text_tail_mask].mean(dim=0).float()
            q_unit_t = q_t / torch.clamp(torch.linalg.norm(q_t), min=1e-8)
            q_rel_np = torch.matmul(vis_unit_t, q_unit_t).detach().cpu().numpy().astype(np.float32)
            anc_t = probe_hidden[0, ~visual_mask_t].mean(dim=0).float()
            anc_unit_t = anc_t / torch.clamp(torch.linalg.norm(anc_t), min=1e-8)
            attn_np = (0.5 * (torch.matmul(vis_unit_t, anc_unit_t) + 1.0)).detach().cpu().numpy().astype(np.float32)
            del aligned_visual_t, vis_f, vis_unit_t

            batch = MemoryTokenBatch(
                tokens=np.zeros((num_vis, 1), dtype=np.float32),
                timestamps=timestamps_np,
                attention_scores=attn_np,
                action_weights=motion_weights_np,
                query_attention_scores=q_rel_np,
                temporal_novelty=nov_np,
                max_prior_sim=max_sim_np,
            )
            budget = max(1, int(round(num_vis * budget_ratio)))
            res1 = comp.compress(batch, budget=budget)
            res2 = comp.compress(batch, budget=budget, external_uncertainty=0.95)
            km1 = build_keep_mask_from_visual_indices(visual_mask_np, res1.kept_indices)
            km2 = build_keep_mask_from_visual_indices(visual_mask_np, res2.kept_indices)
            recalled_extra = np.setdiff1d(res2.kept_indices, res1.kept_indices)
            shared_prefix_len, trim_len, suffix_mask = compute_exact_recall_prefix_plan(km1, km2)

            if recalled_extra.size > 0 and shared_prefix_len > 0:
                # 2. Layer-0 exact prefix reuse vs Layer-0 exact recompute
                km2_t = torch.from_numpy(km2).to(device=inputs_embeds.device)
                pos2 = position_ids[:, :, km2_t] if position_ids.ndim == 3 else position_ids[:, km2_t]
                l0_ref_out = submods["language_model"](
                    inputs_embeds=inputs_embeds[:, km2_t, :],
                    attention_mask=attention_mask[:, km2_t],
                    position_ids=pos2,
                    use_cache=False,
                )
                l0_ref_opt = _to_opt_dict(submods["lm_head"](l0_ref_out.last_hidden_state[:, -1:, :])[0, 0])
                del l0_ref_out

                km1_t = torch.from_numpy(km1).to(device=inputs_embeds.device)
                pos1 = position_ids[:, :, km1_t] if position_ids.ndim == 3 else position_ids[:, km1_t]
                l0_p1 = submods["language_model"](
                    inputs_embeds=inputs_embeds[:, km1_t, :],
                    attention_mask=attention_mask[:, km1_t],
                    position_ids=pos1,
                    use_cache=True,
                )
                kv0 = getattr(l0_p1, "past_key_values", None) or getattr(l0_p1, "cache", None)
                try:
                    kv0.crop(-trim_len)
                except ValueError:
                    kv0.crop(shared_prefix_len)
                suf_t = torch.from_numpy(suffix_mask).to(device=inputs_embeds.device)
                suf_pos = position_ids[:, :, suf_t] if position_ids.ndim == 3 else position_ids[:, suf_t]
                tot0 = shared_prefix_len + int(suf_t.sum().item())
                l0_inc = submods["language_model"](
                    inputs_embeds=inputs_embeds[:, suf_t, :],
                    attention_mask=torch.ones((1, tot0), dtype=attention_mask.dtype, device=attention_mask.device),
                    position_ids=suf_pos,
                    **{cache_kwarg_name: kv0},
                    cache_position=torch.arange(shared_prefix_len, tot0, device=inputs_embeds.device, dtype=torch.long),
                    use_cache=True,
                )
                l0_cand_opt = _to_opt_dict(submods["lm_head"](l0_inc.last_hidden_state[:, -1:, :])[0, 0])
                kv0_bytes, kv0_layers = _measure_kv_cache_bytes(kv0)
                del l0_p1, l0_inc, kv0

                rec_l0 = _logit_diff_record(
                    item=item,
                    comparison="l0_prefix_vs_recompute",
                    ref_logits=l0_ref_opt,
                    cand_logits=l0_cand_opt,
                    extra={"shared_prefix_len": shared_prefix_len, "suffix_len": tot0 - shared_prefix_len, "kv_bytes": kv0_bytes, "kv_layers": kv0_layers},
                )
                all_records.append(rec_l0)
                det_f.write(json.dumps(_sanitize_json_value(rec_l0), ensure_ascii=False, allow_nan=False) + "\n")

                # 3. Layer-2 in-flight exact prefix reuse vs Layer-2 in-flight exact recompute
                l2_ref_logits, _ = _run_layers_from_probe(
                    submods["language_model"],
                    submods["lm_head"],
                    probe_hidden[:, km2_t, :],
                    pos2,
                    probe_layer + 1,
                    use_cache=False,
                    cache_kwarg_name=cache_kwarg_name,
                )
                l2_ref_opt = _to_opt_dict(l2_ref_logits)

                _, kv2_exact = _run_layers_from_probe(
                    submods["language_model"],
                    submods["lm_head"],
                    probe_hidden[:, km1_t, :],
                    pos1,
                    probe_layer + 1,
                    cache_position=torch.arange(0, int(km1_t.sum().item()), device=inputs_embeds.device, dtype=torch.long),
                    use_cache=True,
                    cache_kwarg_name=cache_kwarg_name,
                )
                try:
                    kv2_exact.crop(-trim_len)
                except ValueError:
                    kv2_exact.crop(shared_prefix_len)
                l2_cand_logits, _ = _run_layers_from_probe(
                    submods["language_model"],
                    submods["lm_head"],
                    probe_hidden[:, suf_t, :],
                    suf_pos,
                    probe_layer + 1,
                    past_key_values=kv2_exact,
                    cache_position=torch.arange(shared_prefix_len, tot0, device=inputs_embeds.device, dtype=torch.long),
                    use_cache=True,
                    cache_kwarg_name=cache_kwarg_name,
                )
                l2_cand_opt = _to_opt_dict(l2_cand_logits)
                kv2_bytes, kv2_layers = _measure_kv_cache_bytes(kv2_exact)
                del kv2_exact

                rec_l2 = _logit_diff_record(
                    item=item,
                    comparison="l2_inflight_prefix_vs_recompute",
                    ref_logits=l2_ref_opt,
                    cand_logits=l2_cand_opt,
                    extra={"shared_prefix_len": shared_prefix_len, "suffix_len": tot0 - shared_prefix_len, "kv_bytes": kv2_bytes, "kv_layers": kv2_layers},
                )
                all_records.append(rec_l2)
                det_f.write(json.dumps(_sanitize_json_value(rec_l2), ensure_ascii=False, allow_nan=False) + "\n")

                # 4. Layer-2 in-flight approximate append recall vs Layer-2 in-flight exact recompute
                _, kv2_app = _run_layers_from_probe(
                    submods["language_model"],
                    submods["lm_head"],
                    probe_hidden[:, km1_t, :],
                    pos1,
                    probe_layer + 1,
                    cache_position=torch.arange(0, int(km1_t.sum().item()), device=inputs_embeds.device, dtype=torch.long),
                    use_cache=True,
                    cache_kwarg_name=cache_kwarg_name,
                )
                prefix_vis_len = int(np.sum(km1[: last_vis + 1]))
                tail_len = int(np.sum(km1[last_vis + 1 :]))
                try:
                    kv2_app.crop(-tail_len)
                except ValueError:
                    kv2_app.crop(prefix_vis_len)
                delta_np = np.zeros_like(km1)
                delta_np[vis_pos[recalled_extra]] = True
                delta_np[last_vis + 1 :] = True
                delta_t = torch.from_numpy(delta_np).to(device=inputs_embeds.device)
                delta_pos = position_ids[:, :, delta_t] if position_ids.ndim == 3 else position_ids[:, delta_t]
                tot_app = prefix_vis_len + int(delta_t.sum().item())
                l2_app_logits, _ = _run_layers_from_probe(
                    submods["language_model"],
                    submods["lm_head"],
                    probe_hidden[:, delta_t, :],
                    delta_pos,
                    probe_layer + 1,
                    past_key_values=kv2_app,
                    cache_position=torch.arange(prefix_vis_len, tot_app, device=inputs_embeds.device, dtype=torch.long),
                    use_cache=True,
                    cache_kwarg_name=cache_kwarg_name,
                )
                l2_app_opt = _to_opt_dict(l2_app_logits)
                del kv2_app

                rec_app = _logit_diff_record(
                    item=item,
                    comparison="l2_append_vs_recompute",
                    ref_logits=l2_ref_opt,
                    cand_logits=l2_app_opt,
                )
                all_records.append(rec_app)
                det_f.write(json.dumps(_sanitize_json_value(rec_app), ensure_ascii=False, allow_nan=False) + "\n")

            else:
                reason = "no additional recall tokens" if recalled_extra.size == 0 else "no common prefix"
                skipped.append({"video_id": item["video_id"], "question_id": item["question_id"], "reason": reason})

            del inputs, pixel_values, vis_feats, inputs_embeds, probe_hidden
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    agg = summarize_parity_records(all_records, atol=atol, expected_count=len(items))
    lm_cfg = getattr(submods["language_model"], "config", None)
    duration_counts: dict[str, int] = {}
    for it in items:
        d = str(it.get("duration", "unknown")).strip().lower()
        duration_counts[d] = duration_counts.get(d, 0) + 1
    summary = {
        "model": model_name,
        "dtype": dtype_name,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "attn_implementation": getattr(lm_cfg, "_attn_implementation", "unknown") if lm_cfg is not None else "unknown",
        "probe_layer": probe_layer,
        "num_questions": len(items),
        "stratified": stratified,
        "duration_counts": duration_counts,
        "atol": float(atol),
        "passed": agg["passed"],
        "skipped_recall": skipped,
        "budget_ratio": budget_ratio,
        "comparisons": agg["comparisons"],
    }
    (out_dir / "parity_summary.json").write_text(
        json.dumps(_sanitize_json_value(summary), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    md = "\n".join(
        [
            "# GPU Logits Parity Report",
            "",
            f"- Model: `{model_name}` (`{dtype_name}`), `torch={torch.__version__}`, `transformers={transformers.__version__}`, `attn={summary['attn_implementation']}`",
            f"- Questions checked: `{len(items)}` (`stratified={stratified}`, `durations={duration_counts}`), `probe_layer={probe_layer}`, `atol={atol}`",
            "",
            agg["markdown"],
            "",
        ]
    )
    (out_dir / "PARITY.md").write_text(md, encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cloud GPU logits parity verifier (#04)")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=15)
    parser.add_argument("--budget-ratio", type=float, default=0.20)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--probe-layer", type=int, default=2)
    parser.add_argument("--stratified", action="store_true", help="Sample round-robin across short/medium/long durations")
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager", "flash_attention_2"], default=None)
    parser.add_argument("--check", action="store_true", help="Exit with failure on incomplete or failed parity checks")
    parser.add_argument("--atol", type=float, default=0.05)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_gpu_parity_check(
        manifest_path=Path(args.manifest),
        model_name=args.model,
        out_dir=Path(args.out_dir),
        max_samples=int(args.max_samples),
        budget_ratio=float(args.budget_ratio),
        dtype_name=args.dtype,
        probe_layer=int(args.probe_layer),
        atol=float(args.atol),
        stratified=bool(args.stratified),
        attn_implementation=args.attn_implementation,
    )
    print(f"[parity] Completed {summary['num_questions']} questions -> {Path(args.out_dir) / 'PARITY.md'}")
    return int(args.check and not summary["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
