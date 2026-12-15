"""Local C9 audit. Legacy scores have no archived per-question identifiers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from research.visual_memory import c4_predictability as c4
from research.visual_memory import c9_common3300 as common
from research.visual_memory import c9_compression_anatomy as anatomy
from research.visual_memory import c9_external_retriever as sig

DATA = c4.DATA


def replay(mode, folder, high):
    root = DATA / f"c3_recovery_{mode}"
    meta = json.loads((folder / "run.json").read_text())
    if meta["manifest_sha256"] != sig.a1.DEV32_MANIFEST_SHA256:
        raise ValueError("Wrong dev32 manifest")
    if folder.name != "cycle2_c9_siglip" and meta.get("padding") != "max_length":
        raise ValueError("Require fixed-padding rerun")
    with np.load(folder / "scores.npz") as z:
        scores = dict(z)
    report = {}
    for key in meta["modes"]:
        pool = {k.split("__", 1)[1]: v for k, v in scores.items() if k.startswith(key+"__")}
        result = sig.evaluate_scores_against_c3(pool, root)
        fix = harm = same = 0
        rho, rho_a1, recall = [], [], []
        for i in range(32):
            name = f"video_{i+1:02}.npz"
            with np.load(root / name) as rec, np.load(anatomy.A1_BASE / mode / name) as a:
                vid = str(rec["video_id"])
                questions = list(rec["question_ids"])
                if "question_ids" in meta or folder.name != "cycle2_c9_siglip":
                    if meta["question_ids"][vid] != questions:
                        raise ValueError("SigLIP question mismatch")
                lines = (anatomy.A1_BASE / mode / name.replace(".npz",".jsonl")).read_text(encoding="utf8")
                ids = list(dict.fromkeys((r["video_id"],r["question_id"]) for r in
                                         map(json.loads, lines.splitlines())))
                if ids != [(vid,q) for q in questions]:
                    raise ValueError("A1 order mismatch")
                sc = pool[vid]
                top = sc == sc.max(1, keepdims=True)
                same += int(top.all(0).any() and (top.sum(1)==1).all())
                for j, answer in enumerate(rec["answers"]):
                    label = sig.LETTERS.index(answer)
                    z = rec["logits"][j]
                    margin = z[0,:16,label] - np.delete(z[0,:16],label,1).max(1)
                    rho.append(spearmanr(sc[j], margin).statistic)
                    rho_a1.append(spearmanr(sc[j], a["q_u_gt"][j]).statistic)
                    recall.append(sig.tie_split_top4_recall(sc[j], a["q_u_gt"][j]))
                    if high[i,j]:
                        ok = z[1:].argmax(-1) == (label+np.arange(1,4)[:,None])%4
                        delta = ok[:,:16][:,top[j]].mean(1)-ok[:,19]
                        fix += delta.clip(min=0).sum()
                        harm += (-delta).clip(min=0).sum()
        result.update(high_unc_fix_vs_uniform=fix, high_unc_harm_vs_uniform=harm,
                      same_triple_videos=same, spearman_vs_c3_utility=np.nanmean(rho),
                      spearman_vs_a1_qu_gt=np.nanmean(rho_a1), top4_recall_vs_a1_qu_gt=np.mean(recall))
        report[key] = result
    return report


def paired(mode, root):
    folder = root / "cycle2_c9_paired_sdpa" / mode
    if not folder.exists():
        folder = root / f"c9_paired_sdpa_{mode}"
    meta = json.loads((folder/"run.json").read_text())
    if meta.get("attention") != "sdpa":
        raise ValueError("Expected SDPA paired results, keep old eager runs separate")
    if (meta["teacher"],meta["stage"],meta["manifest_sha256"]) != (mode,"c9_paired",sig.a1.DEV32_MANIFEST_SHA256):
        raise ValueError("Wrong paired run")
    outcomes = []
    for i in range(1,33):
        name = f"video_{i:02}.npz"
        with np.load(folder/name) as z, np.load(DATA/f"c3_recovery_{mode}"/name) as old:
            items = [dict(video_id=str(old["video_id"]), question_id=q, answer=a)
                     for q,a in zip(old["question_ids"],old["answers"])]
            common.validate_record(z,items,True)
            gt = (np.array([sig.LETTERS.index(a) for a in z["answers"]])[:,None]+np.arange(1,4))%4
            outcomes.append([(z[k][:,1:].argmax(-1)==gt).astype(float)
                             for k in ("teacher","cand","logits","uniform")] + [z["selected_credit"]])
    teacher,cand,base,uniform,oracle = np.stack(outcomes,axis=1)
    broken = (teacher==1)&(cand==0)
    draws = np.random.default_rng(55).integers(32,size=(10000,32))
    result = dict(broken=int(broken.sum()), recovered=oracle[broken].sum(),
                  new_harm=((1-oracle)*cand).sum())
    for k, y in zip(("teacher","cand","common","uniform","oracle"), (teacher,cand,base,uniform,oracle)):
        d = (y-base).mean((1,2))*100
        result[k] = dict(accuracy=y.mean(), vs_common_pp=d.mean(),
                         ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist())
        if k in ("cand", "common", "uniform"):
            delta = (oracle-y).mean((1,2))*100
            result["oracle_minus_"+k] = dict(delta_pp=delta.mean(),
                ci95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                fix=((1-y)*oracle).sum(), harm=(y*(1-oracle)).sum())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--siglip",type=Path,default=DATA/"cycle2_c9_siglip")
    parser.add_argument("--paired-root",type=Path)
    args = parser.parse_args()
    for line in (anatomy.OUT_DIR/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((anatomy.REPO_ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Historical input changed: {name}")
    with (anatomy.OUT_DIR.parent/"c7-offline/questions.csv").open() as f:
        rows = list(csv.DictReader(f))
    report = {}
    for mode in c4.MODES:
        high = np.array([int(r["high"]) for r in rows if r["mode"]==mode]).reshape(32,3)
        report[mode] = replay(mode,args.siglip,high)
        folder = DATA/"cycle2_c9_common3300"/mode
        assert common.summarize_common3300_vs_c3(folder, DATA/f"c3_recovery_{mode}") == json.loads((folder/"summary.json").read_text())
        if args.paired_root:
            print(mode,json.dumps(paired(mode,args.paired_root),indent=2))
    if args.siglip.name == "cycle2_c9_siglip":
        prior = json.loads((args.siglip/"c3_eval.json").read_text())
        for m in report:
            for k, metrics in report[m].items():
                for key, v in metrics.items():
                    old = prior[m][k][key]
                    if isinstance(v,float):
                        np.testing.assert_allclose(v,old,atol=1e-10)
                    else:
                        assert v == old
        print("C9 legacy metrics reproduced")
    else:
        (args.siglip/"c3_eval.json").write_text(json.dumps(report,indent=2,allow_nan=False))
