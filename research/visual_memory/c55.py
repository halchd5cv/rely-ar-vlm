"""C55: pre-registered external validation of tde65_single on unseen Video-MME reserve videos."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from research.visual_memory import (
    c31_benchmark as bm,
    c31_data as data31,
    c32_reserve as res32,
    c39_pilot as pilot,
    c55_design as design,
)

C32_AUDIT_CSV = Path(__file__).resolve().parents[2] / "docs/research/c32-reserve/audit.csv"


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def mask_fingerprint(idx: np.ndarray) -> str:
    return digest(np.asarray(idx, dtype="<i8").tobytes())


def c32_video_ids(path: Path = C32_AUDIT_CSV) -> set[str]:
    with path.open(encoding="utf-8", newline="") as f:
        ids = {r["video"] for r in csv.DictReader(f) if r.get("video")}
    if len(ids) != 32:
        raise ValueError(f"Expected 32 C32 videos in {path}, found {len(ids)}")
    return ids


def unseen_reserve_ids(data_dir: Path, audit_csv: Path = C32_AUDIT_CSV) -> list[str]:
    """Return Video-MME reserve IDs disjoint from dev32, Run 39, Run 44, and C32."""
    excluded = c32_video_ids(audit_csv)
    pool = [vid for vid in data31.reserve_ids(data_dir) if vid not in excluded]
    if len(pool) < 32:
        raise ValueError(f"Insufficient unseen reserve videos: {len(pool)}")
    return sorted(pool, key=lambda v: digest(("C55/" + v).encode()))


def _save_json(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _purge_c55_mp4(cache: Path, vid: str) -> None:
    """Delete only C55's own cached .mp4 / .mp4.part inside c55_sources."""
    for suffix in (".mp4", ".mp4.part"):
        (cache / f"{vid}{suffix}").unlink(missing_ok=True)


def _extract_512(video_path: Path, folder: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from research.visual_memory.prepare_videomme import extract_uniform_frames; "
            "extract_uniform_frames(Path(sys.argv[1]), Path(sys.argv[2]), 512, 280)",
            str(video_path),
            str(folder),
        ],
        check=True,
        timeout=1200,
    )


def _ensure_frames_and_purge_mp4(vid: str, folder: Path, cache: Path, recover_fn, extract_fn) -> list[str]:
    """Extract 512 frames if missing, never re-download completed frames, and delete c55_sources/{vid}.mp4 immediately."""
    frames = [str(folder / "f512_s280" / f"frame_{i:03d}.jpg") for i in range(512)]
    if all(Path(fp).is_file() for fp in frames):
        _purge_c55_mp4(cache, vid)
        return frames
    video_path = recover_fn(vid)
    try:
        extract_fn(video_path, folder)
    except (ValueError, OSError, subprocess.SubprocessError):
        _purge_c55_mp4(cache, vid)
        raise
    _purge_c55_mp4(cache, vid)
    return frames


def prepare_unseen(data_dir: Path, manifest: Path, out: Path, n_videos: int = 32):
    """Download/verify n_videos unseen Video-MME long videos into a dedicated c55_frames cache."""
    cache = data_dir / "c55_sources"
    cache.mkdir(parents=True, exist_ok=True)
    with Path(res32.__file__).with_name("c32_sources.csv").open(encoding="utf-8") as f:
        sources = {r["video_id"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f)}

    allowed = unseen_reserve_ids(data_dir)
    if len(allowed) < n_videos or not set(allowed).issubset(sources):
        raise ValueError("Insufficient eligible unseen IDs or invalid source table")

    config = out / "run.json"
    frozen = json.loads(config.read_bytes())["targets"] if config.exists() else None
    if frozen is not None:
        if len(set(frozen)) != n_videos or not set(frozen).issubset(allowed):
            raise ValueError("Frozen C55 targets no longer eligible")
        allowed = frozen

    if data31.digest(manifest.read_bytes()) != data31.DEV32_MANIFEST_SHA256:
        raise ValueError("Expected original dev32 manifest for duplicate checks")
    dev = data31.load_dev32(manifest)
    known = [data31.fingerprint(items[0]["frame_paths"]) for items in dev.values()]
    candidates = data31.candidates(data_dir, allowed)

    meta_paths = [
        data_dir / "Video-MME" / res32.META,
        data_dir / res32.META,
        Path("/root/video-storage/Video-MME") / res32.META,
    ]
    if os.getenv("PARQUET_PATH"):
        meta_paths.insert(0, Path(os.environ["PARQUET_PATH"]))
    meta = next((p for p in meta_paths if res32.matches(p, 405167, res32.META_SHA)), None)
    if meta is None:
        meta = res32.fetch("lmms-lab/Video-MME/resolve/main/" + res32.META, cache / "metadata.parquet", 405167, res32.META_SHA)

    from collections import defaultdict
    from research.visual_memory import prepare_videomme as prep

    metadata = defaultdict(list)
    for row in prep._load_metadata_rows(meta, ""):
        vid = prep._extract_video_id(row)
        if vid in allowed and str(row.get("duration")).lower() == "long":
            metadata[vid].append(row)

    def recover(v):
        size, sha = sources[v]
        if v in candidates and res32.matches(candidates[v], size, sha):
            return candidates[v]
        return res32.fetch(f"yanlaiy/VideoMME/resolve/{res32.REVISION}/{v}.mp4", cache / (v + ".mp4"), size, sha)

    frames_root = data_dir / "c55_frames"
    frames_root.mkdir(parents=True, exist_ok=True)
    selected = {}
    rejected = {}

    # Pre-drain any complete .mp4 files left in c55_sources by a prior interrupted run to free disk space.
    for v in allowed:
        if len(metadata[v]) != 3:
            continue
        cached_mp4 = cache / f"{v}.mp4"
        if cached_mp4.is_file() and res32.matches(cached_mp4, *sources[v]):
            print(f"Draining existing {cached_mp4.name} into 512 frames", flush=True)
            try:
                _ensure_frames_and_purge_mp4(v, frames_root / v, cache, lambda _vid, p=cached_mp4: p, _extract_512)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                rejected[v] = f"decode:{type(exc).__name__}"
                _save_json(out / "excluded.json", rejected)

    # Sequential one-by-one download -> extract 512 frames -> immediate delete of c55_sources/{v}.mp4.
    for v in allowed:
        if len(selected) >= n_videos:
            break
        if v in rejected:
            continue
        if len(metadata[v]) != 3:
            rejected[v] = "metadata"
            _save_json(out / "excluded.json", rejected)
            continue
        try:
            frames = _ensure_frames_and_purge_mp4(v, frames_root / v, cache, recover, _extract_512)
            items = prep.validate_manifest_items(
                [prep.normalize_videomme_row(r, frames) for r in metadata[v]],
                require_frames=True,
            )
            items.sort(key=lambda item: item["question_id"])
            thumb = data31.fingerprint(frames)
            if len(np.unique(thumb, axis=0)) < 16 or any(np.abs(thumb - ref).mean() < 3 for ref in known):
                rejected[v] = "duplicate-or-static"
                _save_json(out / "excluded.json", rejected)
                continue
            known.append(thumb)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            rejected[v] = f"decode:{type(exc).__name__}"
            _save_json(out / "excluded.json", rejected)
            continue
        selected[v] = items
        print(f"Prepared {len(selected)}/{n_videos}: {v}", flush=True)

    # Clean up any leftover unused .mp4 / .mp4.part inside c55_sources (keep metadata.parquet).
    for pattern in ("*.mp4", "*.mp4.part"):
        for leftover in cache.glob(pattern):
            leftover.unlink(missing_ok=True)

    if len(selected) != n_videos:
        raise RuntimeError(f"Only {len(selected)}/{n_videos} unseen videos passed validation")
    ids = list(selected)
    if frozen is not None and ids != frozen:
        raise ValueError("Refusing changed target set on resume")
    return selected, dict(
        status="complete",
        targets=ids,
        metadata_sha256=res32.META_SHA,
        source_revision=res32.REVISION,
        video_sha256={v: sources[v][1] for v in ids},
    )


def evaluate_video(vid: str, items: list[dict], runtime):
    """Evaluate all C55 arms on a single 512-frame Video-MME video."""
    import torch

    model, proc, sub, option_ids = runtime

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    t0 = now()
    feats, grid, seconds = bm.encode_video(
        [{"frame_paths": items[0]["frame_paths"]}], model, proc, sub, vision_prompt="Describe this video."
    )
    encode_s = now() - t0
    n = len(feats)
    width = n // 256
    if int(grid[0, 0]) != 256 or n % 256 or width < 50:
        raise ValueError(f"Unexpected 512-frame layout: {vid} {grid} {n}")

    t1 = now()
    stc = bm.select(feats, grid, "stc_gaussian", design.BUDGET)
    core = bm.select(feats, grid, "stc_gaussian", design.CORE_BUDGET)
    x = torch.nn.functional.normalize(feats.float(), dim=-1).reshape(256, width, -1)
    mean = torch.nn.functional.normalize(x.mean(1), dim=1)
    sim = (mean @ mean.T).cpu().numpy().astype(float)
    priority = (x * mean[:, None, :]).sum(-1).cpu().numpy().ravel()
    del x, mean
    blind_salience = pilot.relevance(design.BLIND_PROMPT, runtime, feats, grid, seconds, stc)
    plan = dict(
        sim=sim.tolist(),
        priority=priority.tolist(),
        core=core.tolist(),
        stc=stc.tolist(),
        salience={"blind": blind_salience.tolist()},
    )
    plan_s = now() - t1

    tid = int(model.config.video_token_id)
    rows = []
    mask_hashes = {}
    key_map = {}
    query_times = {}
    prefill_times = {}

    for item in items:
        qid = str(item["question_id"])
        tq = now()
        # Question text ONLY — never options, preventing option leakage into token selection.
        s_q = pilot.relevance(item["question"], runtime, feats, grid, seconds, stc)
        query_times[qid] = now() - tq
        plan["salience"][qid] = s_q.tolist()

        masks, keys = design.masks(plan, qid)
        key_map[qid] = keys
        mask_hashes[qid] = {arm: mask_fingerprint(idx) for arm, idx in masks.items()}

        prompts = {}
        for perm in bm.base.build_cyclic_option_permutations(item["options"], item["answer"]):
            ids = bm.base._build_prompt_ids_from_video_meta(
                processor=proc,
                tokenizer=proc.tokenizer,
                video_tid=tid,
                prompt_text=bm.base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n,
                device=feats.device,
            )
            raw = bm.base._compute_video_rope_position_ids(
                sub["get_rope_index"],
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                video_grid_thw=grid,
                second_per_grid_ts=seconds,
                mm_token_type_ids=bm.base._video_type_ids(ids, tid),
            ).cpu().numpy()
            vis = (ids[0] == tid).cpu().numpy()
            pos = bm.apply_teacher_positions(raw, vis, "T33")
            prompts[int(perm["shift"])] = (ids, vis, pos)

        # Deduplicate identical masks within each question.
        unique_masks = {}
        for arm, idx in masks.items():
            h = mask_hashes[qid][arm]
            if h not in unique_masks:
                unique_masks[h] = idx

        cached = {}
        tp = now()
        for h, idx in unique_masks.items():
            bank = feats if len(idx) == n else feats.index_select(0, torch.as_tensor(idx, device=feats.device))
            per_shift = {}
            for shift, (ids, vis, pos) in prompts.items():
                keep = ~vis
                keep[np.flatnonzero(vis)[idx]] = True
                packed = ids[:, torch.as_tensor(keep, device=ids.device)]
                packed_pos = pos[:, :, keep].copy()
                logits, lm_ms = bm.base._run_lm_prefill_with_vis_embeds(
                    submods=sub,
                    input_ids=packed,
                    video_tid=tid,
                    vis_embeds=bank,
                    keep_mask=torch.ones_like(packed[0], dtype=torch.bool),
                    position_ids=torch.as_tensor(packed_pos, device=ids.device),
                    compact_pos=False,
                    option_token_ids=option_ids,
                )
                vals = np.array([logits[k] for k in bm.LETTERS], dtype=float)
                gt = (bm.LETTERS.index(item["answer"]) + shift) % 4
                margin = float(vals[gt] - np.delete(vals, gt).max())
                per_shift[shift] = dict(
                    logits=vals.tolist(),
                    margin=margin,
                    pred=bm.LETTERS[(int(vals.argmax()) - shift) % 4],
                    correct=int(vals.argmax() == gt),
                    strict_correct=int(margin > 0),
                    lm_ms=lm_ms,
                    position_hash=digest(packed_pos.tobytes()),
                )
            cached[h] = per_shift
            del bank
        prefill_times[qid] = now() - tp

        for arm in design.ARMS:
            h = mask_hashes[qid][arm]
            for shift in range(4):
                entry = cached[h][shift]
                rows.append(
                    dict(
                        video_id=vid,
                        question_id=qid,
                        shift=shift,
                        arm=arm,
                        answer=item["answer"],
                        tokens=len(masks[arm]),
                        mask_hash=h,
                        **entry,
                    )
                )

    return dict(
        video=vid,
        grid=grid.tolist(),
        n=n,
        encode_s=encode_s,
        plan_s=plan_s,
        query_s=query_times,
        prefill_s=prefill_times,
        mask_hashes=mask_hashes,
        keys=key_map,
        rows=rows,
    )


def _paired_stats(video_deltas: np.ndarray, seed: int = 55) -> dict:
    """Video-clustered paired bootstrap CI95 (10,000 draws) & two-sided sign-flip p (100,000 draws)."""
    n_v = len(video_deltas)
    obs = float(video_deltas.mean())
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_v, size=(10_000, n_v))
    boot = video_deltas[boot_idx].mean(axis=1)
    ci95 = np.percentile(boot, [2.5, 97.5]).tolist()

    signs = rng.choice((-1.0, 1.0), size=(100_000, n_v))
    null = (signs * video_deltas[None, :]).mean(axis=1)
    p_value = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    return dict(
        delta=obs,
        ci95=ci95,
        p_sign_flip=p_value,
        wins=int((video_deltas > 0).sum()),
        ties=int((video_deltas == 0).sum()),
        losses=int((video_deltas < 0).sum()),
    )


def summarize(cases: list[dict], seed: int = 55) -> dict:
    """Aggregate exact arm accuracies, alpha curve, and pre-registered paired tests."""
    by_video_arm = {}
    arm_totals = {arm: [0, 0, 0] for arm in design.ARMS}  # [correct, strict, total]
    q_correct = {arm: {} for arm in design.ARMS}

    for case in cases:
        vid = case["video"]
        for r in case["rows"]:
            arm = r["arm"]
            if arm not in arm_totals:
                raise ValueError(f"Unknown arm {arm}")
            arm_totals[arm][0] += int(r["correct"])
            arm_totals[arm][1] += int(r["strict_correct"])
            arm_totals[arm][2] += 1
            by_video_arm.setdefault((vid, arm), []).append(int(r["correct"]))
            q_correct[arm].setdefault((vid, r["question_id"]), []).append(int(r["correct"]))

    videos = sorted({c["video"] for c in cases})
    accuracy = {
        arm: dict(
            correct=c,
            strict_correct=s,
            total=t,
            accuracy=c / t if t else None,
            strict_accuracy=s / t if t else None,
        )
        for arm, (c, s, t) in arm_totals.items()
    }

    primary_vs = {}
    for ref in (*design.CONTROLS, "full"):
        deltas = np.array(
            [
                np.mean(by_video_arm[(v, design.PRIMARY)]) - np.mean(by_video_arm[(v, ref)])
                for v in videos
            ],
            dtype=float,
        )
        # Question-level flips (out of 4 cyclic shifts, mean > 0.5 or exact count comparison)
        q_wins = q_losses = 0
        for qk in q_correct[design.PRIMARY]:
            diff = sum(q_correct[design.PRIMARY][qk]) - sum(q_correct[ref][qk])
            if diff > 0:
                q_wins += 1
            elif diff < 0:
                q_losses += 1
        stats = _paired_stats(deltas, seed=seed)
        stats["question_wins"] = q_wins
        stats["question_losses"] = q_losses
        primary_vs[ref] = stats

    alpha_curve = [
        dict(arm=arm, alpha=alpha, accuracy=accuracy[arm]["accuracy"], strict_accuracy=accuracy[arm]["strict_accuracy"])
        for arm, alpha in design.ALPHAS.items()
    ]
    external_pass = all(
        primary_vs[ctrl]["delta"] > 0
        and primary_vs[ctrl]["ci95"][0] > 0
        and primary_vs[ctrl]["p_sign_flip"] < 0.05
        for ctrl in design.CONTROLS
    )
    return dict(
        primary=design.PRIMARY,
        controls=list(design.CONTROLS),
        n_videos=len(videos),
        accuracy=accuracy,
        primary_vs=primary_vs,
        alpha_curve=alpha_curve,
        external_pass=bool(external_pass),
    )


def audit(out: Path) -> dict:
    meta = json.loads((out / "run.json").read_bytes())
    cases = []
    for vid in meta["targets"]:
        case = json.loads((out / f"case_{vid}.json").read_bytes())
        if case["video"] != vid:
            raise ValueError("Video id mismatch " + vid)
        if len(case["rows"]) != 3 * 4 * len(design.ARMS):
            raise ValueError(f"Row count mismatch for {vid}: {len(case['rows'])}")
        for r in case["rows"]:
            if not np.all(np.isfinite(r["logits"])):
                raise ValueError(f"Non-finite logits in {vid} {r['question_id']} {r['arm']}")
            if r["arm"] != "full" and r["tokens"] != design.BUDGET:
                raise ValueError(f"Budget mismatch in {vid} {r['arm']}: {r['tokens']}")
        cases.append(case)
    summary = summarize(cases)
    saved = out / "summary.json"
    if saved.exists() and json.loads(saved.read_bytes()) != summary:
        raise ValueError("Audit summary mismatch")
    return summary


def run(out: Path, n_videos: int = 32):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    data_dir = Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets"))
    manifest = Path(os.getenv("MANIFEST_512F", str(data_dir / "videomme_unseen_long32_512f.jsonl")))
    out.mkdir(parents=True, exist_ok=True)
    selected, data_meta = prepare_unseen(data_dir, manifest, out, n_videos=n_videos)

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(55)
    model_path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(
        **data_meta,
        n_videos=n_videos,
        arms=list(design.ARMS),
        primary=design.PRIMARY,
        controls=list(design.CONTROLS),
        budget=design.BUDGET,
        core_budget=design.CORE_BUDGET,
        keyframes=design.KEYFRAMES,
        per_keyframe=design.PER_KEYFRAME,
        model=model_path,
        commit=os.environ["C55_COMMIT"],
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
    )
    config = out / "run.json"
    if config.exists() and json.loads(config.read_bytes()) != meta:
        raise ValueError("Resume config changed")
    _save_json(config, meta)

    proc = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    sub = bm.base._resolve_qwen_vl_submodules(model)
    option_ids = {x: int(proc.tokenizer.encode(x, add_special_tokens=False)[-1]) for x in bm.LETTERS}
    runtime = (model, proc, sub, option_ids)

    cases = []
    with torch.inference_mode():
        for i, (vid, items) in enumerate(selected.items(), 1):
            case_path = out / f"case_{vid}.json"
            if case_path.exists():
                print(f"[{i}/{n_videos}] resume {vid}", flush=True)
                case = json.loads(case_path.read_bytes())
            else:
                print(f"[{i}/{n_videos}] eval {vid}", flush=True)
                case = evaluate_video(vid, items, runtime)
                _save_json(case_path, case)
            cases.append(case)

    summary = summarize(cases)
    _save_json(out / "summary.json", summary)
    print("C55 DONE external_pass=", summary["external_pass"], flush=True)
    for arm, stats in summary["accuracy"].items():
        print(f"  {arm:14s}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.4f})", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="C55 external validation of tde65_single")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--n-videos", type=int, default=int(os.getenv("C55_VIDEOS", "32")))
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        summary = audit(args.out_dir)
        print("C55 audit verified; external_pass=", summary["external_pass"])
    else:
        run(args.out_dir, n_videos=args.n_videos)


if __name__ == "__main__":
    main()
