"""Option C v1: Hybrid-Backbone + Semantic-Band Causal Routing on 4-bit OQM KV.

Extends StreamingTOM's 4-bit Online Quantized Memory (OQM) bank in
``eval_streamingtom_oqm.py`` to overcome the two bottlenecks diagnosed in
``cycle2_g2_oqm/OQM_ANALYSIS.md``:
  1. Tight-budget temporal coverage collapse (``1900`` tokens): reserves a
     uniformly spaced temporal backbone ratio ``r_back`` of groups before
     allocating remaining budget by query score:
       G_sel = sort(B_uniform(k_back) union TopK(G \\ B_uniform, k - k_back))
  2. Shallow-layer mRoPE collision (``L00..L05``) & late-layer drift (``L27``):
     applies Total Direct Effect (TDE) causal debiasing
       s_causal^(l)(q, g) = s_raw^(l)(q, g) - alpha * s_null^(l)(g)
     selectively on the semantic mid-to-late band ``[layer_start, layer_end]``
     (default ``L09..L26``), and optionally aggregates z-normalized band scores
     into a cross-layer consensus routing vector:
       s_cons(q, g) = mean_{l in [L_s, L_e]} zscore(s_causal^(l)(q, g))

Provides 4 ablatable arms per budget on ``dev32`` under ``orig`` and ``T33``:
  - ``optc_hyb_raw_{cap}``: hybrid backbone + raw per-layer scoring
  - ``optc_sel_causal_{cap}``: pure retrieval + selective-band causal debiasing
  - ``optc_hyb_sel_causal_{cap}``: hybrid backbone + selective-band debiasing
  - ``optc_consensus_hyb_causal_{cap}``: hybrid backbone + semantic-band consensus routing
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
from research.visual_memory import eval_streamingtom_oqm as oqm
from research.visual_memory import eval_videomemcomp as vmc
from research.visual_memory.cloud_vlm import _build_4d_causal_mask_torch
from research.visual_memory.eval_position_controls import LETTERS, base, encode_video, load_dev32

DEFAULT_BUDGETS: tuple[int, ...] = oqm.DEFAULT_BUDGETS
ARM_STEMS: tuple[str, ...] = (
    "optc_hyb_raw",
    "optc_sel_causal",
    "optc_hyb_sel_causal",
    "optc_consensus_hyb_causal",
)


def select_hybrid_groups_np(
    scores: np.ndarray,
    k_groups: int,
    backbone_ratio: float = 0.5,
) -> np.ndarray:
    """Select ``k_groups`` ascending group indices mixing a uniform backbone + Top-K.

    Formula:
        k_back = min(round(k * backbone_ratio), k)
        B = unique(linspace(0, G - 1, k_back, dtype=int))
        R = Top_{k - |B|}(argmax_{g not in B} scores[g])
        return sort(B union R)
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or k_groups <= 0:
        raise ValueError(f"Invalid scores shape {arr.shape} or k_groups={k_groups}")
    if not 0.0 <= float(backbone_ratio) <= 1.0:
        raise ValueError(f"backbone_ratio must be in [0, 1], got {backbone_ratio}")

    num_groups = len(arr)
    k = min(int(k_groups), num_groups)
    if k >= num_groups:
        return np.arange(num_groups, dtype=np.int64)

    k_back = min(int(round(k * float(backbone_ratio))), k)
    if k_back > 0:
        back_idx = np.unique(np.linspace(0, num_groups - 1, num=k_back, dtype=np.int64))
    else:
        back_idx = np.empty(0, dtype=np.int64)

    rem = k - len(back_idx)
    if rem <= 0:
        return np.sort(back_idx[:k])

    taken = np.zeros(num_groups, dtype=bool)
    taken[back_idx] = True
    avail = np.flatnonzero(~taken)
    order = np.argsort(-arr[avail], kind="mergesort")[:rem]
    chosen = np.concatenate([back_idx, avail[order]])
    return np.sort(chosen.astype(np.int64))


def aggregate_band_scores_np(
    raw_scores_per_layer: Sequence[np.ndarray],
    null_scores_per_layer: Sequence[np.ndarray] | None,
    *,
    layer_start: int = 9,
    layer_end: int = 26,
    alpha: float = 1.0,
    zscore: bool = True,
) -> np.ndarray:
    """Aggregate TDE-debiased scores across semantic layer band ``[layer_start, layer_end]``.

    Formula per layer ``l in [layer_start, layer_end]``:
        s^(l) = raw^(l) - alpha * null^(l)
        z^(l) = (s^(l) - mean(s^(l))) / (std(s^(l)) + 1e-6)   if zscore else s^(l)
        s_cons = mean_{l} z^(l)
    """
    n_layers = len(raw_scores_per_layer)
    if n_layers == 0 or layer_start < 0 or layer_end >= n_layers or layer_start > layer_end:
        raise ValueError(f"Invalid layer band [{layer_start}, {layer_end}] for {n_layers} layers")
    if null_scores_per_layer is not None and len(null_scores_per_layer) != n_layers:
        raise ValueError(
            f"Layer count mismatch: raw={n_layers}, null={len(null_scores_per_layer)}"
        )

    band: list[np.ndarray] = []
    for l in range(layer_start, layer_end + 1):
        s = np.asarray(raw_scores_per_layer[l], dtype=np.float64)
        if s.ndim != 1 or len(s) == 0:
            raise ValueError(f"Layer {l} score must be non-empty 1D, got {s.shape}")
        if null_scores_per_layer is not None:
            s = c1.causal_debias_scores(s, null_scores_per_layer[l], alpha=alpha)
        if zscore:
            s = (s - float(s.mean())) / (float(s.std()) + 1e-6)
        band.append(s)
    return np.mean(np.stack(band, axis=0), axis=0)


def build_option_c_arms(budgets: Sequence[int] = DEFAULT_BUDGETS) -> list[str]:
    return [f"{stem}_{int(cap)}" for cap in budgets for stem in ARM_STEMS]


def summarize_option_c(
    rows: list[dict[str, Any]],
    keys: Sequence[tuple[str, str]],
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    *,
    seed: int = 55,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Summarize Option C accuracy, full-cost overhead, and paired bootstrap contrasts."""
    arms = build_option_c_arms(budgets)
    summary = epc.summarize(rows, keys, arms=arms, comparisons=[])

    paired: dict[tuple[str, str], dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        paired[(r["video_id"], r["question_id"])][(r["arm"], int(r["shift"]))] = r
        by_arm[r["arm"]].append(r)

    overhead = {
        arm: {
            "mean_write_ms": float(np.mean([x.get("write_ms", 0.0) for x in by_arm[arm]])),
            "mean_neutral_ms": float(np.mean([x["neutral_ms"] for x in by_arm[arm]])),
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
        c = int(cap)
        pairs = [
            (f"optc_hyb_sel_causal_{c}_minus_hyb_raw_{c}", f"optc_hyb_sel_causal_{c}", f"optc_hyb_raw_{c}"),
            (f"optc_hyb_sel_causal_{c}_minus_sel_causal_{c}", f"optc_hyb_sel_causal_{c}", f"optc_sel_causal_{c}"),
            (
                f"optc_consensus_hyb_causal_{c}_minus_hyb_sel_causal_{c}",
                f"optc_consensus_hyb_causal_{c}",
                f"optc_hyb_sel_causal_{c}",
            ),
            (
                f"optc_consensus_hyb_causal_{c}_minus_hyb_raw_{c}",
                f"optc_consensus_hyb_causal_{c}",
                f"optc_hyb_raw_{c}",
            ),
        ]
        cap_dict: dict[str, Any] = {}
        for cname, arm_a, arm_b in pairs:
            per_vid = []
            for v in vids:
                q_diffs = [
                    np.mean(
                        [paired[(v, q)][(arm_a, s)]["correct"] - paired[(v, q)][(arm_b, s)]["correct"] for s in range(4)]
                    )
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
        contrasts[str(c)] = cap_dict

    summary["overhead"] = overhead
    summary["option_c_contrasts"] = contrasts
    return summary


def _run_option_c_query(
    *,
    sub: dict[str, Any],
    bank: oqm.TorchQuantizedKVBank,
    suffix_embeds: Any,
    suffix_pos: Any,
    cap: int,
    option_ids: dict[str, int] | None,
    backbone_ratio: float = 0.0,
    null_group_scores: list[np.ndarray] | None = None,
    causal_layer_range: tuple[int, int] | None = None,
    alpha: float = 1.0,
    fixed_groups: np.ndarray | None = None,
) -> tuple[dict[str, float] | None, list[np.ndarray], float]:
    """Run Option C selective retrieval (per-layer or consensus fixed groups) + KV prefill."""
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
        if fixed_groups is None:
            normed = layer.input_layernorm(h)
            q_proj = layer.self_attn.q_proj(normed)
            num_heads = int(getattr(layer.self_attn, "num_heads", getattr(cfg, "num_attention_heads", 28)))
            head_dim = int(getattr(layer.self_attn, "head_dim", cfg.hidden_size // num_heads))
            q_vec = q_proj.view(1, q_len, num_heads, head_dim).transpose(1, 2)
            q_rot = vmc._apply_mrope_q(q_vec, cos_p, sin_p, mrope_section)

            gk = bank.get_merged_group_keys(l)
            raw_s = oqm.score_groups_gqa_np(q_rot.float().cpu().numpy(), gk.float().cpu().numpy())
            raw_scores_per_layer.append(raw_s)

            use_causal = (
                null_group_scores is not None
                and (causal_layer_range is None or causal_layer_range[0] <= l <= causal_layer_range[1])
            )
            eff_s = c1.causal_debias_scores(raw_s, null_group_scores[l], alpha=alpha) if use_causal else raw_s
            sel_groups = select_hybrid_groups_np(eff_s, k_groups, backbone_ratio=backbone_ratio)
        else:
            sel_groups = fixed_groups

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
    teacher_mode: str = "T33",
    chunk_tgrids: int = 32,
    group_size: int = 16,
    sliding_window_size: int = 1920,
    backbone_ratio: float = 0.5,
    causal_layer_start: int = 9,
    causal_layer_end: int = 26,
    alpha: float = 1.0,
) -> list[dict[str, Any]]:
    """Evaluate all 4 Option C v1 arms on one dev32 video over 4 cyclic permutations."""
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub)
    n = int(len(feats))
    tid = int(model.config.video_token_id)

    bank_4bit, write_ms, peak_write_kv = oqm.stream_write_video_kv(
        sub=sub,
        processor=processor,
        feats=feats,
        grid=grid,
        seconds=seconds,
        tid=tid,
        chunk_tgrids=chunk_tgrids,
        group_size=group_size,
        sliding_window_size=sliding_window_size,
    )
    kv_4bit_bytes, gk_bytes = bank_4bit.memory_bytes()
    band = (int(causal_layer_start), int(causal_layer_end))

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

    # Neutral query per-layer scores computed once per video for TDE causal debiasing
    null_embeds, null_pos = _build_suffix(c1.NEUTRAL_QUERY)
    _, null_scores, null_ms = _run_option_c_query(
        sub=sub,
        bank=bank_4bit,
        suffix_embeds=null_embeds,
        suffix_pos=null_pos,
        cap=max(budgets),
        option_ids=None,
        backbone_ratio=backbone_ratio,
        null_group_scores=None,
    )

    consensus_audit: dict[int, list[np.ndarray]] = {int(c): [] for c in budgets}
    rows: list[dict[str, Any]] = []

    def _make_row(arm_name: str, logits: dict[str, float], perm: dict[str, Any], item: dict[str, Any], kept_vis: int, read_ms: float):
        shift = int(perm["shift"])
        row = base._score_logits_record(
            logits,
            perm["answer"],
            experiment=f"optc_oqm_{teacher_mode}",
            arm=arm_name,
            item=item,
            extra=dict(
                shift=shift,
                original_answer=item["answer"],
                kept_vis=kept_vis,
                write_ms=write_ms,
                read_ms=read_ms,
                neutral_ms=null_ms if "causal" in arm_name else 0.0,
                kv_bytes=kv_4bit_bytes,
                group_key_bytes=gk_bytes,
                peak_write_kv=peak_write_kv,
            ),
        )
        if row["non_finite_logits"]:
            raise ValueError(f"Non-finite logits for {item['question_id']} {arm_name}")
        row["original_pred"] = LETTERS[(LETTERS.index(row["pred"]) - shift) % 4]
        return row

    for item in items:
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            shift = int(perm["shift"])
            suf_embeds, suf_pos = _build_suffix(base.build_mcqa_prompt(item["question"], perm["options"]))
            for cap in budgets:
                c = int(cap)
                k_groups = max(1, c // group_size)
                kept_vis = min(k_groups * group_size, n)

                # Arm 1: hybrid backbone + raw per-layer scoring
                logits_hyb_raw, _, ms_hyb_raw = _run_option_c_query(
                    sub=sub,
                    bank=bank_4bit,
                    suffix_embeds=suf_embeds,
                    suffix_pos=suf_pos,
                    cap=c,
                    option_ids=option_ids,
                    backbone_ratio=backbone_ratio,
                    null_group_scores=None,
                )
                rows.append(_make_row(f"optc_hyb_raw_{c}", logits_hyb_raw, perm, item, kept_vis, ms_hyb_raw))

                # Arm 2: pure retrieval + selective-band causal debiasing
                logits_sel_c, _, ms_sel_c = _run_option_c_query(
                    sub=sub,
                    bank=bank_4bit,
                    suffix_embeds=suf_embeds,
                    suffix_pos=suf_pos,
                    cap=c,
                    option_ids=option_ids,
                    backbone_ratio=0.0,
                    null_group_scores=null_scores,
                    causal_layer_range=band,
                    alpha=alpha,
                )
                rows.append(_make_row(f"optc_sel_causal_{c}", logits_sel_c, perm, item, kept_vis, ms_sel_c))

                # Arm 3: hybrid backbone + selective-band causal debiasing
                logits_hyb_c, raw_per_layer, ms_hyb_c = _run_option_c_query(
                    sub=sub,
                    bank=bank_4bit,
                    suffix_embeds=suf_embeds,
                    suffix_pos=suf_pos,
                    cap=c,
                    option_ids=option_ids,
                    backbone_ratio=backbone_ratio,
                    null_group_scores=null_scores,
                    causal_layer_range=band,
                    alpha=alpha,
                )
                rows.append(_make_row(f"optc_hyb_sel_causal_{c}", logits_hyb_c, perm, item, kept_vis, ms_hyb_c))

                # Arm 4: hybrid backbone + semantic-band consensus routing (Pass 2)
                cons_scores = aggregate_band_scores_np(
                    raw_per_layer,
                    null_scores,
                    layer_start=causal_layer_start,
                    layer_end=causal_layer_end,
                    alpha=alpha,
                    zscore=True,
                )
                cons_groups = select_hybrid_groups_np(cons_scores, k_groups, backbone_ratio=backbone_ratio)
                if shift == 0:
                    consensus_audit[c].append(cons_groups)
                logits_cons, _, ms_cons = _run_option_c_query(
                    sub=sub,
                    bank=bank_4bit,
                    suffix_embeds=suf_embeds,
                    suffix_pos=suf_pos,
                    cap=c,
                    option_ids=option_ids,
                    fixed_groups=cons_groups,
                )
                rows.append(
                    _make_row(
                        f"optc_consensus_hyb_causal_{c}",
                        logits_cons,
                        perm,
                        item,
                        kept_vis,
                        ms_hyb_c + ms_cons,
                    )
                )

    audit_payload: dict[str, Any] = dict(
        grid=grid.cpu().numpy(),
        null_scores=np.stack(null_scores, axis=0),
        kv_4bit_bytes=np.array([kv_4bit_bytes], dtype=np.int64),
        group_key_bytes=np.array([gk_bytes], dtype=np.int64),
        write_ms=np.array([write_ms], dtype=np.float64),
        peak_write_kv=np.array([peak_write_kv], dtype=np.int64),
    )
    for c, grp_list in consensus_audit.items():
        if grp_list:
            audit_payload[f"consensus_groups_{c}"] = np.stack(grp_list, axis=0).astype(np.int64)
    np.savez_compressed(audit_path, **audit_payload)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Option C v1: hybrid-backbone + semantic-band causal OQM on dev32.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(DEFAULT_BUDGETS))
    parser.add_argument("--teacher", choices=["orig", "T33"], default="T33")
    parser.add_argument("--chunk-tgrids", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--sliding-window-size", type=int, default=1920)
    parser.add_argument("--backbone-ratio", type=float, default=0.5)
    parser.add_argument("--causal-layer-start", type=int, default=9)
    parser.add_argument("--causal-layer-end", type=int, default=26)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if manifest_sha != a1.DEV32_MANIFEST_SHA256:
        raise ValueError(f"Option C dev32 check requires dev32 manifest ({a1.DEV32_MANIFEST_SHA256}), got {manifest_sha}")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups = load_dev32(args.manifest)
    keys = [(v, x["question_id"]) for v in sorted(groups) for x in groups[v]]
    arms = build_option_c_arms(args.budgets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        stage="option_c_oqm_v1",
        commit=base._git_head_short(base.REPO_ROOT),
        model=args.model_name,
        manifest_sha256=manifest_sha,
        budgets=list(args.budgets),
        teacher=args.teacher,
        chunk_tgrids=args.chunk_tgrids,
        group_size=args.group_size,
        sliding_window_size=args.sliding_window_size,
        backbone_ratio=args.backbone_ratio,
        causal_layer_start=args.causal_layer_start,
        causal_layer_end=args.causal_layer_end,
        alpha=args.alpha,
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
                    backbone_ratio=args.backbone_ratio,
                    causal_layer_start=args.causal_layer_start,
                    causal_layer_end=args.causal_layer_end,
                    alpha=args.alpha,
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x) + "\n" for x in batch), encoding="utf8")
                tmp.replace(path)
            epc.summarize(batch, [k for k in keys if k[0] == vid], arms=arms, comparisons=[])
            rows.extend(batch)
            print(f"[{i}/{len(groups)}] {vid} {len(rows)}/{len(keys) * len(arms) * 4}", flush=True)

    report = summarize_option_c(rows, keys, budgets=args.budgets)
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
