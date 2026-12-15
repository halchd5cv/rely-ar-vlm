"""C5 GPU probe. No C3 logits or answer choices enter the feature computation."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from research.visual_memory import c3_conditional_recovery as c3
from research.visual_memory.eval_position_controls import base, encode_video, load_dev32

SCORES = ("raw_cos", "raw_ll", "gap", "res_cos", "delta_ll")


def slots(n, backbone, vid):
    plans = c3.plans(n, backbone, vid)
    common = np.intersect1d(plans[0], plans[1])
    focal = np.stack([np.setdiff1d(row, common) for row in plans[:16]])
    if common.shape != (3300,) or focal.shape != (16, 500):
        raise ValueError("Wrong C3 candidate geometry")
    return common, focal


def reconstruct(focal, memory):
    """For each new token f, h is its cosine-nearest common token in this segment."""
    import torch.nn.functional as F

    sim = F.normalize(focal.float()) @ F.normalize(memory.float()).T
    best, indices = sim.max(dim=1)
    return memory[indices], (1 - best).mean()


def question_context(processor, sub, grid, seconds, tid, n, question):
    """Keep the native video delimiters. Append only the question after vision_end."""
    import torch

    device = grid.device
    ids = base._build_prompt_ids_from_video_meta(
        processor=processor, tokenizer=processor.tokenizer, video_tid=tid,
        prompt_text="", total_vis=n, device=device)
    visual = (ids[0] == tid).nonzero().flatten()
    start = int(visual[0])
    if len(visual) != n or int(visual[-1]) != start + n - 1:
        raise ValueError("Expected a contiguous video span")
    q = processor.tokenizer.encode(question.strip(), add_special_tokens=False)
    if not q or tid in q:
        raise ValueError("Invalid question tokens")
    target = torch.tensor(q, device=device)
    ids = torch.cat((ids[:, :start+n+1], target[None]), dim=1)
    positions = base._compute_video_rope_position_ids(
        sub["get_rope_index"], input_ids=ids, attention_mask=torch.ones_like(ids),
        video_grid_thw=grid, second_per_grid_ts=seconds, mm_token_type_ids=base._video_type_ids(ids, tid))
    prefix = sub["embed_tokens"](ids[0, :start])
    suffix = sub["embed_tokens"](ids[0, start+n:])
    return prefix, suffix, positions, target


def score(sub, context, indices, banks):
    """Return cosine and teacher-forced mean log p(q | visual), one per visual bank."""
    import torch
    import torch.nn.functional as F

    prefix, suffix, pos, target = context
    b = len(banks)
    idx = torch.as_tensor(indices, device=pos.device) + len(prefix)
    sparse = torch.cat([pos[:, :, :len(prefix)], pos.index_select(2, idx), pos[:, :, -len(suffix):]], dim=2)
    embeds = torch.cat([prefix.expand(b, -1, -1), banks, suffix.expand(b, -1, -1)], dim=1)
    lm = sub["language_model"](
        inputs_embeds=embeds, attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device),
        position_ids=sparse.expand(-1, b, -1).contiguous(), use_cache=False)
    # vision_end predicts the first question token. The last question state has no target.
    h = lm.last_hidden_state[:, -len(suffix):-1]
    logits = sub["lm_head"](h).float()
    loss = F.cross_entropy(logits.transpose(1, 2), target.expand(b, -1), reduction="none")
    cosine = F.cosine_similarity(banks.float(), suffix[1:].float().mean(0), dim=-1).mean(1)
    return cosine, -loss.mean(1)


def extract(items, neighbor, model, processor, sub):
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub, vision_prompt="Describe this video.")
    n, device = len(feats), feats.device
    vid = items[0]["video_id"]
    backbone, merged = base._run_candidate_selection_and_merge(
        vis_feats=feats, timestamps=base._build_timestamps_from_grid(n, grid),
        spatial_hw=base._infer_post_merge_hw(n, grid), num_tgrids=int(grid[0, 0]), cap=1900, merge_threshold=0.5)
    backbone = np.sort(backbone)
    common, focal = slots(n, backbone, vid)
    compact = merged[torch.as_tensor(backbone, device=device)]
    archive = c3.v2.FeatureArchive(feats, "int4")
    del feats, merged
    memory = c3.v2.blend_hybrid_features(archive, compact, common, backbone)
    contexts = [question_context(processor, sub, grid, seconds, int(model.config.video_token_id), n, x["question"])
                for x in [*items, *neighbor]]
    scores = torch.empty((3, 16, len(SCORES)), device=device)
    for g, idx in enumerate(focal):
        real = archive.read(torch.as_tensor(idx, device=device))
        local = memory[torch.as_tensor(common // (n // 16) == g, device=device)]
        estimate, gap = reconstruct(real, local)
        pair = torch.stack([real, estimate])
        residual = (real.float() - estimate.float())
        for i, ctx in enumerate(contexts[:3]):
            cos, ll = score(sub, ctx, idx, pair)
            q = ctx[1][1:].float().mean(0)
            match = torch.nn.functional.cosine_similarity(residual, q, dim=-1).mean()
            scores[i, g] = torch.stack([cos[0], ll[0], gap, match, ll[0]-ll[1]])
    # The neighbor contributes only to an alignment check, never to the scored features.
    pick = c3.a1.uniform_indices(len(common), 500)
    sample = memory[torch.as_tensor(pick, device=device)].unsqueeze(0)
    alignment = torch.stack([torch.cat(score(sub, ctx, common[pick], sample)) for ctx in contexts])
    return dict(video_id=vid, question_ids=[x["question_id"] for x in items],
                neighbor_id=neighbor[0]["video_id"], neighbor_questions=[x["question_id"] for x in neighbor],
                grid=grid.cpu().numpy(), backbone=backbone, common=common, focal=focal,
                scores=scores.cpu().numpy(), alignment=alignment.cpu().numpy())


def validate(z, items, neighbor):
    for batch, vk, qk in [(items, "video_id", "question_ids"), (neighbor, "neighbor_id", "neighbor_questions")]:
        if str(z[vk]) != batch[0]["video_id"] or list(z[qk]) != [x["question_id"] for x in batch]:
            raise ValueError("Video or question order changed")
    expected = slots(int(z["grid"].prod()) // 4, z["backbone"], str(z["video_id"]))
    for key, idx in zip(("common", "focal"), expected):
        if not np.array_equal(z[key], idx):
            raise ValueError(f"Invalid {key} positions")
    for key, shape in [("scores", (3, 16, len(SCORES))), ("alignment", (6, 2))]:
        if z[key].shape != shape or not np.isfinite(z[key]).all():
            raise ValueError(f"Invalid {key}")
    gap = z["scores"][:, :, SCORES.index("gap")]
    if not np.allclose(gap, gap[:1]) or gap.min() < -1e-4 or gap.max() > 2.0001:
        raise ValueError("Reconstruction gap must be question-independent and in [0,2]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != c3.a1.DEV32_MANIFEST_SHA256:
        raise ValueError("C5 only accepts the locked 512f dev32 manifest")
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups = load_dev32(args.manifest)
    vids = sorted(groups)
    folder = args.out_dir
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "run.json"
    meta = dict(stage="c5", commit=base._git_head_short(base.REPO_ROOT), model=args.model_name,
                manifest_sha256=c3.a1.DEV32_MANIFEST_SHA256, scores=list(SCORES), gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), transformers=transformers.__version__, attention="eager",
                precision="int4", positions="orig", alignment=["cosine", "log_probability"])
    if config.exists():
        if json.loads(config.read_text(encoding="utf8")) != meta:
            raise ValueError("Changed configuration. Use a fresh output directory.")
    elif any(folder.iterdir()):
        raise ValueError("Output directory lacks run.json")
    else:
        config.write_text(json.dumps(meta, indent=2), encoding="utf8")
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, dtype=torch.bfloat16, device_map="auto", attn_implementation="eager").eval()
    sub = base._resolve_qwen_vl_submodules(model)
    with torch.inference_mode():
        for i, vid in enumerate(vids, 1):
            items, neighbor = groups[vid], groups[vids[i % len(vids)]]
            path = folder / f"video_{i:02}.npz"
            temp = path.with_suffix(".tmp.npz")
            pending = not path.exists()
            if pending:
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = extract(items, neighbor, model, processor, sub)
                torch.cuda.synchronize()
                np.savez_compressed(temp, **result, seconds=time.perf_counter()-start,
                                    peak_allocated_bytes=torch.cuda.max_memory_allocated())
            with np.load(temp if pending else path) as z:
                validate(z, items, neighbor)
                print(f"[{i}/32] {vid} {float(z['seconds']):.1f}s peak {int(z['peak_allocated_bytes'])/2**30:.2f} GiB")
            if pending:
                temp.replace(path)
            if args.smoke:
                return


if __name__ == "__main__":
    main()
