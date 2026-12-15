"""Replay C9 SDPA checks and compare SigLIP modes on the original C3 pool."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[3]))
from research.visual_memory import c9_recheck as r

p = r.DATA
d = p / "cycle2_c9_paired_sdpa"
s = p / "cycle2_c9_siglip_fixed"
for line in (out/"SHA256SUMS").read_text().splitlines():
    digest, filename = line.split()
    assert hashlib.sha256((out.parents[3]/filename).read_bytes()).hexdigest() == digest
with np.load(s/"scores.npz") as z, np.load(p/"cycle2_c9_siglip/scores.npz") as old:
    fixed, prior = dict(z), dict(old)
assert fixed.keys() == prior.keys()
draws = np.random.default_rng(55).integers(32, size=(10000,32))
rows, comparisons = [], []
for mode in ("orig","T33"):
    result = r.paired(mode,p)
    a1, _, _ = r.anatomy._load_a1_setting(p/"cycle2_a1_headroom"/mode)
    held, ids = [], []
    for i in range(1,33):
        name = f"video_{i:02}.npz"
        with np.load(d/mode/name) as z, np.load(p/f"c3_recovery_{mode}"/name) as c, np.load(
                p/"cycle2_a1_headroom"/mode/name) as a, np.load(d/"orig"/name) as orig:
            vid = str(z["video_id"])
            ids.append(vid)
            for k in ("idx_cand_1900","common_3300","idx_cand_3800","grid"):
                np.testing.assert_array_equal(z[k],orig[k])
            idx = z["idx_cand_1900"]
            overlap = [len(np.intersect1d(idx,u["idx_cand_1900"])) for u in (a,c)]
            plans = r.sig.c3.plans(int(z["grid"].prod())//4, idx, vid)
            np.testing.assert_array_equal(z["common_3300"], np.intersect1d(plans[0],plans[1]))
            for j,(q,answer) in enumerate(zip(z["question_ids"],z["answers"])):
                label = "ABCD".index(answer)
                def ok(logits):
                    return (logits.argmax(-1)-np.arange(1,4))%4 == label
                held.append(ok(c["logits"][j,1:,:16].transpose(1,0,2)).mean(1))
                t,b,m,u = [ok(z[k][j,1:]) for k in ("teacher","cand","logits","uniform")]
                y = z["selected_credit"][j]
                count = len(r.common.winners(z["screen"][j],answer))
                np.testing.assert_allclose(y*count,np.rint(y*count))
                mismatch = [sum(a1[vid,q][arm,h+1]!=v[h] for h in range(3))
                            for arm,v in (("teacher",t),("cand_3800",b))]
                rows.append([mode,i,j+1,*overlap,*mismatch,int(z["peak_bytes"])/2**30,count,
                             t.sum(),b.sum(),m.sum(),u.sum(),y.sum(),(t&~b).sum(),y[t&~b].sum(),
                             (1-y[b]).sum(),y[~b&~t].sum(),y[~u&m].sum(),y[~u&~m].sum(),*y])
    block = np.array([row[1:] for row in rows[-96:]],float)
    for offset,key in enumerate(("teacher","cand","common","uniform","oracle"),8):
        np.testing.assert_allclose(block[:,offset].sum()/288,result[key]["accuracy"])
    np.testing.assert_allclose(block[:,14].sum(),result["recovered"])
    delta = (block[:,12]-block[:,9]).reshape(32,3).sum(1)*100/9
    np.testing.assert_allclose(np.quantile(delta[draws].mean(1),[.025,.975]),
                               result["oracle_minus_cand"]["ci95"])
    result["leave_one_video_out_range_pp"] = [float(f((delta.sum()-delta)/31)) for f in (min,max)]
    result["peak_GiB"] = float(block[:,6].max())
    broken, rescued = [block[:,j].reshape(32,3).sum(1) for j in (13,14)]
    n = broken[draws].sum(1)
    ratio = rescued[draws].sum(1)[n>0] / n[n>0]
    result["recovery_pct"] = 100*rescued.sum()/broken.sum()
    result["recovery_ci95_pct"] = np.quantile(100*ratio,[.025,.975]).tolist()
    result["fix_when_teacher_wrong"] = block[:,16].sum()
    result["fix_vs_uniform_by_common"] = dict(right=block[:,17].sum(), wrong=block[:,18].sum())
    np.testing.assert_allclose(block[:,17:19].sum(), result["oracle_minus_uniform"]["fix"])
    np.testing.assert_allclose(block[:,14].sum()+block[:,16].sum(), result["oracle_minus_cand"]["fix"])
    np.testing.assert_allclose(block[:,19:22].sum(1), block[:,12])
    (out/f"{mode}.json").write_text(json.dumps(result,indent=2)+"\n",newline="\n")
    for k in json.loads((s/"run.json").read_text())["modes"]:
        def picks(data):
            x = np.vstack([data[k+"__"+v] for v in ids])
            mask = x == x.max(1,keepdims=True)
            return mask, (mask*np.asarray(held)).sum(1)/mask.sum(1)
        first, v1 = picks(prior)
        last, v2 = picks(fixed)
        diff = (v2-v1).reshape(32,3).mean(1)*100
        ref = json.loads((s/"c3_eval.json").read_text())[mode][k]
        np.testing.assert_allclose(v2.mean(),ref["accuracy"]["retriever"])
        comparisons.append([mode,k,(first!=last).any(1).sum(),v1.mean()*100,v2.mean()*100,
                            diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])])
for name,header,data in [
    ("questions","mode video q overlap_a1 overlap_c3 mismatch_teacher mismatch_cand peak_GiB tied teacher cand common uniform oracle broken recovered harm extra_fix fix_common_right fix_common_wrong shift1 shift2 shift3",rows),
    ("siglip","mode method changed old_pct fixed_pct delta_pp low high",comparisons)]:
    with (out/f"{name}.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(header.split())
        w.writerows(data)
