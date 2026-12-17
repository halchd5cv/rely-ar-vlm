"""C33 label-assisted diagnostic. No test-set claims or compression training."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from research.visual_memory import c31_benchmark as b, c31_data as data31, c32_reserve as data32


SEEDS = (33, 133, 233)
DIVE = "770-3"
RUGBY = "776-3"


VIDEOS = {DIVE: "SrqTAg6n798", RUGBY: "7tLtu3QT2OI"}
HEIGHT = {DIVE: 6, RUGBY: 5}


def reference(root, q):
    # Read historical baselines only on the machine that holds the run.
    runs = (
        ("c32_reserve_44075af", "c32_reserve")
        if q == DIVE
        else ("c31_benchmark_87162e9", "c31_benchmark")
    )
    video = VIDEOS[q]
    for name in runs:
        folder = root / name
        path = folder / f"case_{video}.json"
        if not path.is_file():
            continue
        case = json.loads(path.read_bytes())
        meta = json.loads((folder / "run.json").read_bytes())
        if case["video"] != video or meta["commit"] != runs[0].split("_")[-1]:
            raise ValueError(f"Unexpected reference run in {folder}")
        return dict(
            frames=meta["frame_hashes"][video],
            indices=b.digest(json.dumps(case["indices"]["stc_gaussian_3500"]).encode()),
            anchors={
                a: [
                    r
                    for r in sorted(case["rows"], key=lambda r: r["shift"])
                    if r["arm"] == a and r["question_id"] == q
                ]
                for a in ("full", "stc_gaussian_3500")
            },
        )
    return None


def regions(q):
    # Local flattened coordinates, zero-based. Locations must be checked on GPU JPEGs.
    if q == DIVE:
        return [81, 110, 141, 142, 174, 175, 207, 208], [41, 42], [47, 48]
    if q == RUGBY:
        return [97, 98, 103, 104], [0], [1]
    raise ValueError(q)


def questions(item):
    q = item["question_id"]
    if q == DIVE:
        probes = [
            (
                "score",
                "What was the Chinese women's synchronized 10m pair's dive score in round 5?",
                ["55.80", "84.60", "86.40", "91.20"],
                "D",
            ),
            (
                "round",
                "In which round did the Chinese women's synchronized 10m pair receive a dive score of 84.60?",
                ["Second", "Third", "Fourth", "Fifth"],
                "B",
            ),
        ]
    else:
        probes = [
            (
                "score",
                "How many points did Fiji have immediately before their first try?",
                ["3", "5", "0", "7"],
                "C",
            ),
            (
                "team",
                "Which team was leading Fiji as the first half clock ran out?",
                ["New Zealand", "Australia", "France", "England"],
                "A",
            ),
        ]
    return [item] + [
        dict(question_id=name, question=text, options=opts, answer=a) for name, text, opts, a in probes
    ]


def inputs(root, q):
    if q == DIVE:
        folder = root / "c32_frames" / VIDEOS[q] / "f512_s280"
        frames = [str(folder / f"frame_{i:03d}.jpg") for i in range(512)]
        paths = [
            root / "c32_sources/metadata.parquet",
            root / "Video-MME" / data32.META,
            root / data32.META,
            Path("/root/video-storage/Video-MME") / data32.META,
        ]
        if os.getenv("PARQUET_PATH"):
            paths.insert(0, Path(os.environ["PARQUET_PATH"]))
        meta = next((p for p in paths if data32.matches(p, 405167, data32.META_SHA)), None)
        if not meta:
            raise FileNotFoundError("Set PARQUET_PATH to the verified C32 Video-MME parquet")
        row = next(r for r in data31.prep._load_metadata_rows(meta, "") if r["question_id"] == q)
        item = data31.prep.normalize_videomme_row(row, frames)
    else:
        path = Path(os.getenv("MANIFEST_512F", root / "videomme_unseen_long32_512f.jsonl"))
        if b.digest(path.read_bytes()) != data31.DEV32_MANIFEST_SHA256:
            raise ValueError("Expected original C31 dev32 manifest")
        item = next(
            r
            for r in map(json.loads, path.read_text(encoding="utf8").splitlines())
            if r["question_id"] == q
        )
    frames = item["frame_paths"]
    if item["video_id"] != VIDEOS[q] or len(frames) != 512:
        raise ValueError(f"{q}: invalid 512-frame input")
    return item


def contact_sheet(item, out):
    # Inspect the actual model input JPEGs, both frames of each grid.
    q = item["question_id"]
    times, A, B = regions(q)
    h = HEIGHT[q]
    sheet = Image.new("RGB", (1080, len(times) * h * 54))
    draw = ImageDraw.Draw(sheet)
    for row, t in enumerate(times):
        for k in (0, 1):
            x, y = k * 540, row * h * 54
            with Image.open(item["frame_paths"][2 * t + k]) as im:
                sheet.paste(im.resize((540, h * 54)), (x, y))
            for cells, color in [(A, "yellow"), (B, "magenta")]:
                for j in cells:
                    u, v = x + 54 * (j % 10), y + 54 * (j // 10)
                    draw.rectangle((u, v, u + 53, v + 53), outline=color, width=2)
            draw.text(
                (x + 5, y + h * 54 - 16),
                f"t={t} f={2*t+k}",
                fill="white",
                stroke_width=2,
                stroke_fill="black",
            )
    sheet.save(out / f"{q}.jpg", quality=95)


def plan(q, idx, seed):
    """Each factor swaps its own background slots. Unaffected STC slots stay fixed."""
    times, A, B = regions(q)
    size = HEIGHT[q] * 10
    n = 256 * size
    b.check_indices(idx, n, 3500)
    rng = np.random.default_rng(seed)
    arms = {k: set(idx.tolist()) for k in ("none", "a", "b", "ab", "sham")}
    permutation = {}
    for i, t in enumerate(times):
        left = [t * size + j for j in A]
        right = [t * size + j for j in B]
        target = set(left + right)
        slots = set(range(t * size, (t + 1) * size))
        existing = slots.intersection(idx)
        count = len(target)
        # AB uses all annotated slots; 00 exchanges them for disjoint background.
        common = rng.permutation(sorted(existing - target))[: len(existing) - count].tolist()
        spare = rng.permutation(sorted(slots - target - set(common))).tolist()
        for key, arm in arms.items():
            arm.difference_update(existing)
            arm.update(common)
            if key == "sham":
                arm.update(spare[count : 2 * count])
            else:
                arm.update(left if "a" in key else spare[: len(A)])
                arm.update(right if "b" in key else spare[len(A) : count])
        # Rotate one field’s features, with AB positions unchanged. Two grids per
        # later dive, so a two-grid rotation crosses round boundaries.
        other = times[(i + 2) % len(times)]
        permutation.update({t * size + j: other * size + j for j in (A if q == DIVE else B)})
    result = {}
    for key, arm in arms.items():
        pos = np.array(sorted(arm))
        b.check_indices(pos, n, 3500)
        np.testing.assert_array_equal(pos // size, idx // size)
        result[key] = (pos, pos)
    ab = result["ab"][0]
    src = np.array([permutation.get(j, j) for j in ab])
    np.testing.assert_array_equal(np.sort(src), ab)
    result["mismatch"] = (ab, src)
    return result


def metric(logits, answer):
    # Align cyclic shifts to semantic options BEFORE subtracting the best distractor.
    x = np.asarray(logits, float)
    if x.shape != (4, 4) or not np.isfinite(x).all():
        raise ValueError("Expected four complete cyclic scores")
    aligned = np.stack([np.roll(r, -i) for i, r in enumerate(x)])
    gt = b.LETTERS.index(answer)
    mean = aligned.mean(0)
    pred = "".join(b.LETTERS[(int(r.argmax()) - i) % 4] for i, r in enumerate(x))
    return dict(
        pred=pred,
        correct=pred.count(answer),
        gap=float(mean[gt] - np.delete(mean, gt).max()),
        strict=int((aligned[:, gt] > np.delete(aligned, gt, 1).max(1)).sum()),
    )


def contrasts(scores):
    m = {k: v["gap"] for k, v in scores.items()}
    return dict(
        interaction=m["ab"] - m["a"] - m["b"] + m["none"],
        over_single=m["ab"] - max(m["a"], m["b"]),
        over_sham=m["ab"] - m["sham"],
        over_mismatch=m["ab"] - m["mismatch"],
        over_none=m["ab"] - m["none"],
    )


def score(item, model, proc, sub, option_ids, feats, grid, seconds, arms):
    import torch

    tid = int(model.config.video_token_id)
    n = len(feats)
    results = {key: dict(logits=[], positions=[]) for key in arms}
    for perm in b.base.build_cyclic_option_permutations(item["options"], item["answer"]):
        prompt = b.base.build_mcqa_prompt(item["question"], perm["options"])
        ids = b.base._build_prompt_ids_from_video_meta(
            processor=proc,
            tokenizer=proc.tokenizer,
            video_tid=tid,
            prompt_text=prompt,
            total_vis=n,
            device=feats.device,
        )
        raw = (
            b.base._compute_video_rope_position_ids(
                sub["get_rope_index"],
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                video_grid_thw=grid,
                second_per_grid_ts=seconds,
                mm_token_type_ids=b.base._video_type_ids(ids, tid),
            )
            .cpu()
            .numpy()
        )
        vis = (ids[0] == tid).cpu().numpy()
        pos = b.apply_teacher_positions(raw, vis, "T33")
        for name, (idx, src) in arms.items():
            if name == "text":
                chat = proc.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                packed = torch.tensor(
                    [proc.tokenizer.encode(chat, add_special_tokens=False)], device=feats.device
                )
                coords = np.tile(np.arange(packed.shape[1]), (3, 1, 1))
            else:
                keep = ~vis
                keep[np.flatnonzero(vis)[idx]] = True
                packed = ids[:, torch.as_tensor(keep, device=ids.device)]
                coords = pos[:, :, keep].copy()
            vals, _ = b.base._run_lm_prefill_with_vis_embeds(
                submods=sub,
                input_ids=packed,
                video_tid=tid,
                vis_embeds=feats.index_select(0, torch.as_tensor(src, device=feats.device)),
                keep_mask=torch.ones_like(packed[0], dtype=torch.bool),
                position_ids=torch.as_tensor(coords, device=ids.device, dtype=torch.long),
                compact_pos=False,
                option_token_ids=option_ids,
            )
            results[name]["logits"].append([vals[x] for x in b.LETTERS])
            results[name]["positions"].append(b.digest(coords.tobytes()))
    for row in results.values():
        row.update(metric(row["logits"], item["answer"]))
    return results


def replay(q, results, answer, ref):
    delta = {}
    for name, refs in ref["anchors"].items():
        row = results[name]
        if row["positions"] != [r["position_hash"] for r in refs] or any(
            answer != r["answer"] for r in refs
        ):
            raise ValueError(f"{q} {name}: positions or label changed")
        delta[name] = float(np.max(np.abs(np.array(row["logits"]) - [r["logits"] for r in refs])))
    return delta


def evaluate(item, model, proc, sub, option_ids, out, smoke, ref):
    import torch

    q = item["question_id"]
    feats, grid, seconds = b.encode_video([item], model, proc, sub, vision_prompt="Describe this video.")
    if (
        grid.tolist() != [[256, HEIGHT[q] * 2, 20]]
        or len(feats) != np.prod([[256, HEIGHT[q] * 2, 20]]) // 4
    ):
        raise ValueError(f"{q}: visual geometry changed")
    idx = b.select(feats, grid, "stc_gaussian", 3500)
    if ref and b.digest(json.dumps(idx.tolist()).encode()) != ref["indices"]:
        raise ValueError(f"{q}: STC mask differs from frozen anchor. Check GPU and software.")
    times, A, B = regions(q)
    size = len(feats) // 256
    full = np.arange(len(feats))
    empty = np.array([], dtype=int)
    reduced = np.delete(full, [t * size + j for t in times for j in A + B])
    arms = {
        "full": (full, full),
        "stc_gaussian_3500": (idx, idx),
        "text": (empty, empty),
        "full_drop": (reduced, reduced),
    }
    seeds = SEEDS[:1] if smoke else SEEDS
    for seed in seeds:
        for name, pair in plan(q, idx, seed).items():
            arms[f"{seed}_{name}"] = pair
    b.save(
        out / f"{q}_slots.json",
        {k: dict(positions=p.tolist(), sources=s.tolist()) for k, (p, s) in arms.items()},
    )
    summary = {}
    for probe in questions(item)[: 1 if smoke else 3]:
        key = probe["question_id"]
        print(q, key, len(arms) * 4, "scores", flush=True)
        results = score(probe, model, proc, sub, option_ids, feats, grid, seconds, arms)
        stats = {}
        if key == q and ref:
            stats["anchor_max_abs_error"] = replay(q, results, item["answer"], ref)
            stats["exact_replay"] = not any(stats["anchor_max_abs_error"].values())
            if not stats["exact_replay"]:
                print("WARNING: anchor logits changed", stats, flush=True)
        diffs = []
        for seed in seeds:
            group = {k.split("_", 1)[1]: r for k, r in results.items() if k.startswith(f"{seed}_")}
            if group["ab"]["positions"] != group["mismatch"]["positions"]:
                raise ValueError("Mismatched position control")
            diffs.append(contrasts(group))
        stats["by_seed"] = dict(zip(map(str, seeds), diffs))
        stats["mean"] = {k: float(np.mean([d[k] for d in diffs])) for k in diffs[0]}
        stats["arms"] = {
            k: {j: r[j] for j in ("pred", "gap", "correct", "strict")} for k, r in results.items()
        }
        b.save(
            out / f"{q}_{key}.json",
            dict(
                question=probe["question"],
                options=probe["options"],
                answer=probe["answer"],
                results=results,
            ),
        )
        summary[key] = stats
        print(key, stats["mean"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    root = Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets"))
    items = [inputs(root, q) for q in (DIVE, RUGBY)]
    prior = Path(os.getenv("REFERENCE_ROOT", "/root/autodl-tmp/outputs"))
    refs = {q: reference(prior, q) for q in VIDEOS}
    hashes = {}
    for item in items:
        q = item["question_id"]
        hashes[q] = b.frame_digest(item["frame_paths"])
        if not refs[q]:
            print(f"{q}: historical output unavailable. Check downloaded results before interpretation.")
        elif hashes[q] != refs[q]["frames"]:
            raise ValueError(f"{q}: original 512-frame hash mismatch")
        contact_sheet(item, out)
    print("Recorded frame hashes. Inspect JPEGs in", out, flush=True)
    if args.prepare_only:
        return
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    np.random.seed(42)
    model_name = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(
        commit=b.base._git_head_short(b.base.REPO_ROOT),
        model=model_name,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        smoke=args.smoke,
        attention="sdpa",
        precision="bf16",
        positions="T33",
        seeds=list(SEEDS[:1] if args.smoke else SEEDS),
        frame_hashes=hashes,
        references={q: bool(ref) for q, ref in refs.items()},
        protocol=b.digest(Path(__file__).read_bytes()),
        inputs=b.digest(json.dumps(items, sort_keys=True).encode()),
    )
    if (out / "run.json").exists() and json.loads((out / "run.json").read_bytes()) != meta:
        raise ValueError("Run configuration changed. Use a separate OUTPUT_ROOT.")
    b.save(out / "run.json", meta)
    proc = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    sub = b.base._resolve_qwen_vl_submodules(model)
    opts = {k: int(proc.tokenizer.encode(k, add_special_tokens=False)[-1]) for k in b.LETTERS}
    summary = {}
    with torch.inference_mode():
        for item in items:
            q = item["question_id"]
            summary[q] = evaluate(item, model, proc, sub, opts, out, args.smoke, refs[q])
    b.save(out / "summary.json", summary)
    print(
        "C33 complete. Exact anchor replay:",
        {q: s[q].get("exact_replay", "unverified") for q, s in summary.items()},
    )


if __name__ == "__main__":
    main()
