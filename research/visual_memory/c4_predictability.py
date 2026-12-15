"""C4: video-grouped offline prediction using the frozen C3 recovery scans."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from research.visual_memory import c3_conditional_recovery as c3

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "research/results/baselines_2026"
OUT = ROOT / "docs/research/c4-offline"
MODES = ("orig", "T33")


def top4(values):
    """Uniformly split four slots across ties at the boundary."""
    cutoff = np.sort(values, axis=-1)[..., -4:-3]
    high, tied = values > cutoff, values == cutoff
    return high + tied * ((4 - high.sum(-1, keepdims=True)) / tied.sum(-1, keepdims=True))


def ranks(x):
    return rankdata(x, axis=-1, method="average") - (x.shape[-1] + 1) / 2


def standardize(x):
    return (x - x.mean(-1, keepdims=True)) / np.maximum(x.std(-1, keepdims=True), 1e-12)


def features(attention, density):
    # Only quantities available before running QA on any candidate.
    time = np.broadcast_to(np.eye(16), attention.shape + (16,))
    log_a = np.log(np.maximum(attention, 1e-12))
    a = standardize(log_a)
    b = np.broadcast_to(standardize(density)[:, None, :], a.shape)
    residual = log_a - log_a.mean(axis=1, keepdims=True)

    def design(*cols):
        return np.concatenate([time, *(v[..., None] for v in cols)], axis=-1)

    return dict(time=time, coverage=design(b), attention=design(a),
                primary=design(a, b, a*b), multi=design(a, b, a*b, residual))


def predict(x, target, folds, test_x):
    """OOF scores. Folds index videos, never individual questions or segments."""
    scores = np.empty_like(target, dtype=float)
    for fold in np.unique(folds):
        test = folds == fold
        train_x = x[~test].reshape(-1, x.shape[-1])
        mu, sd = train_x.mean(0), train_x.std(0)
        sd[sd < 1e-12] = 1
        z = (train_x - mu) / sd
        y = target[~test].ravel()
        # argmin mean((Zw - y)^2) + 0.01 ||w||^2. Labels are centered per question.
        w = np.linalg.solve(z.T @ z + len(y)*0.01*np.eye(z.shape[1]), z.T @ y)
        scores[test] = ((test_x[test] - mu) / sd) @ w
    return scores


def load(mode, hashes):
    folder = DATA / f"c3_recovery_{mode}"
    for f in [folder / "run.json", folder / "summary.json", *sorted(folder.glob("video_*.npz"))]:
        if hashlib.sha256(f.read_bytes()).hexdigest() != hashes[f.relative_to(DATA).as_posix()]:
            raise ValueError(f"C3 input changed: {f}")
    meta = json.loads((folder / "run.json").read_text())
    if meta["teacher"] != mode or meta["arms"] != c3.ARMS or meta["commit"] != "fca0fe1":
        raise ValueError("Unexpected C3 run")
    ids, data, coverage = [], [], []
    for i in range(1, 33):
        with np.load(folder / f"video_{i:02}.npz") as z:
            ids.append((str(z["video_id"]), tuple(z["question_ids"]), tuple(z["answers"])))
            data.append((z["l26"], z["logits"].astype(float)))
            size = int(z["grid"].prod()) // 64
            coverage.append(np.bincount(z["idx_cand_1900"] // size, minlength=16) / size)
    if len(set(k[0] for k in ids)) != 32:
        raise ValueError("Video grouping mismatch")
    att, logits = map(np.stack, zip(*data))
    labels = np.array([[c3.LETTERS.index(a) for a in k[2]] for k in ids])
    gt = (labels[..., None] + np.arange(4)) % 4
    held = (logits[:, :, 1:].argmax(-1) == gt[:, :, 1:, None]).mean(2)
    z0 = logits[:, :, 0]
    mask = labels[..., None, None] == np.arange(4)
    margin = np.where(mask, z0, -np.inf).max(-1) - np.where(mask, -np.inf, z0).max(-1)
    utility = margin[..., :16] - margin[..., [c3.ARMS.index("uniform")]]
    # Post-hoc label stability check only. Never pass these margins into predict().
    other_mask = gt[:, :, 1:, None, None] == np.arange(4)
    other = logits[:, :, 1:, :16]
    held_margin = (np.where(other_mask, other, -np.inf).max(-1)
                   - np.where(other_mask, -np.inf, other).max(-1)).mean(2)
    return ids, att, features(att, np.stack(coverage)), utility, held, held_margin


def evaluate(scores, utility, held):
    top = scores == scores.max(-1, keepdims=True)
    acc = (held[..., :16]*top).sum(-1) / top.sum(-1)
    x, y = ranks(scores), ranks(utility)
    norm = np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
    rho = np.divide((x*y).sum(-1), norm, out=np.full_like(norm, np.nan), where=norm > 0)
    recall = (top4(scores)*top4(utility)).sum(-1) / 4
    return acc, rho, recall


def contrast(a, b, draws):
    delta = (a-b).mean(1)*100
    lo, hi = np.quantile(delta[draws].mean(1), [.025, .975])
    return [delta.mean(), lo, hi, int((delta > 1e-10).sum()), int((delta < -1e-10).sum())]


def archived_layers(mode, ids):
    """Supplement only: aligned v2 scores were produced on a different GPU."""
    name = f"fixed_optc_v2_int4_{mode}"
    package = DATA / (name + ".tar.gz")
    sums = OUT.parent / "cycle2-fixed-audit/SHA256SUMS"
    expected = {k: h for h, k in (line.split() for line in sums.read_text().splitlines())}
    if hashlib.sha256(package.read_bytes()).hexdigest() != expected[package.name]:
        raise ValueError("Historical archive checksum mismatch")
    raw, ratio = [], []
    with tarfile.open(package) as t:
        for i, (vid, questions, _) in enumerate(ids, 1):
            stem = f"video_{i:02}"
            with t.extractfile(f"{name}/{stem}.jsonl") as lines:
                if json.loads(lines.readline())["video_id"] != vid:
                    raise ValueError("Historical video mismatch")
            with np.load(DATA / f"c3_recovery_{mode}/{stem}.npz") as now:
                with np.load(io.BytesIO(t.extractfile(f"{name}/{stem}.npz").read())) as prev:
                    if (tuple(prev["question_ids"]) != questions
                            or not np.array_equal(prev["backbone_idx"], now["idx_cand_1900"])
                            or not np.array_equal(prev["segment_bounds"], now["segment_bounds"])):
                        raise ValueError("Historical question or slot mismatch")
                    a = np.log(prev["raw_mean"].astype(float) + 1e-12)
                    raw.append(standardize(a))
                    ratio.append(standardize(a - np.log(prev["null_mean"].astype(float) + 1e-12)))
    return {k: np.stack(v).swapaxes(-1, -2) for k, v in [("layers", raw), ("layers_ratio", ratio)]}


def main(archived=False):
    hashes = {k: h for h, k in (s.split() for s in (OUT.parent / "c3-audit/SHA256SUMS").read_text().splitlines())}
    runs = {m: load(m, hashes) for m in MODES}
    ids = runs["orig"][0]
    if ids != runs["T33"][0] or ids != sorted(ids):
        raise ValueError("Cross-position identity mismatch")
    folds = np.empty(32, int)
    folds[np.random.default_rng(55).permutation(32)] = np.arange(32) // 4
    draws = np.random.default_rng(55).integers(32, size=(10000, 32))
    metrics, pairs, per_video, diagnostics = [], [], [], []
    for mode, other in (MODES, MODES[::-1]):
        _, att, X, utility, held, held_margin = runs[mode]
        _, _, source, source_u, _, _ = runs[other]
        log_a = np.log(np.maximum(att, 1e-12))
        scores = {"l26": att, "video_mean": np.broadcast_to(att.mean(1, keepdims=True), att.shape),
                  "residual": log_a - log_a.mean(1, keepdims=True)}
        for key, x in X.items():
            scores[key] = predict(x, ranks(utility), folds, x)
        scores["margin"] = predict(X["primary"], utility-utility.mean(-1, keepdims=True), folds, X["primary"])
        scores["transfer"] = predict(source["primary"], ranks(source_u), folds, X["primary"])
        if archived:
            for name, x in archived_layers(mode, ids).items():
                scores[name] = predict(x, ranks(utility), folds, x)
        scores["oracle_gt"] = utility
        # Diagnostic: does the original-order target still rank segments on other permutations?
        for name, pred in {
            "same_question_gt": utility,
            "other_question_gt1": np.roll(utility, -1, axis=1),
            "other_question_gt2": np.roll(utility, -2, axis=1),
            "other_position_gt": source_u,
            "l26": att, "primary": scores["primary"],
        }.items():
            _, rho, recall = evaluate(pred, held_margin, held)
            top = pred == pred.max(-1, keepdims=True)
            unique = top.sum(-1) == 1
            same = unique.all(1) & top.all(1).any(-1)
            diagnostics.append([mode, name, np.nanmean(rho), recall.mean()*100,
                                unique.sum(), (unique & top[..., 0]).sum(), same.sum()])
        acc = {k: held[..., c3.ARMS.index(k)] for k in ("cand", "uniform", "v2_l26")}
        acc["segment_mean"] = held[..., :16].mean(-1)
        paired_methods = ["primary", "l26"] + (["layers", "layers_ratio"] if archived else [])
        for name in paired_methods:
            for j in (1, 2):
                scores[f"{name}_swap{j}"] = np.roll(scores[name], -j, axis=1)
        for name, pred in scores.items():
            a, rho, recall = evaluate(pred, utility, held)
            acc[name] = a
            metrics.append([mode, name, a.mean()*100, np.nanmean(rho) if np.isfinite(rho).any() else "",
                            np.isfinite(rho).sum(), recall.mean()*100])
        for name in paired_methods:
            acc[name+"_swap"] = (acc[name+"_swap1"]+acc[name+"_swap2"])/2
        for name, a in acc.items():
            if name not in scores:
                metrics.append([mode, name, a.mean()*100, "", "", ""])
            for i, row in enumerate(a):
                per_video.append([mode, i+1, folds[i], name, *row])
        ref = json.loads((DATA / f"c3_recovery_{mode}/summary.json").read_text())["accuracy"]
        for k in ("cand", "uniform", "v2_l26", "l26", "segment_mean", "conditional_gt", "swap_mean"):
            name = {"conditional_gt": "oracle_gt", "swap_mean": "l26_swap"}.get(k, k)
            np.testing.assert_allclose(acc[name].mean(), ref[k], atol=1e-12, rtol=0)
        comparisons = {
            "primary": ("l26", "primary_swap", "cand", "uniform", "time", "coverage", "attention", "segment_mean"),
            "l26": ("l26_swap",), "transfer": ("primary", "cand"), "multi": ("primary",),
            "residual": ("l26",), "margin": ("primary",),
        }
        for name in paired_methods[2:]:
            comparisons[name] = ("l26", name + "_swap", "cand", "uniform")
        for left, controls in comparisons.items():
            for right in controls:
                pairs.append([mode, left, right, *contrast(acc[left], acc[right], draws)])
    for filename, header, rows in [
        ("scores", "position,method,accuracy_pct,spearman,valid_questions,recall4_pct", metrics),
        ("paired", "position,left,right,delta_pp,low_pp,high_pp,positive_videos,negative_videos", pairs),
        ("per_video", "position,video_index,fold,method,q1,q2,q3", per_video),
        ("diagnostics", "position,method,rho_vs_held_margin,recall4_vs_held_pct,unique_top,first_unique,same_unique_triples", diagnostics),
    ]:
        with (OUT / (filename+".csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-layers", action="store_true")
    main(parser.parse_args().archived_layers)
