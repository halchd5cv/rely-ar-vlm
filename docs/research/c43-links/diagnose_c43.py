"""Offline root-cause & next-step diagnostics on C43 manual reviewed.json."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from research.visual_memory import c39_links, c43_design

OUT = ROOT / ".rely-data/c43-analysis/c43_links_07157925844a"


def cap_blocks(sim, max_len=8):
    blocks = [[i] for i in range(256)]
    edges = np.diag(sim, 1)
    for edge in np.argsort(-edges, kind="stable"):
        if len(blocks) <= 64:
            break
        j = next(i for i, g in enumerate(blocks) if g[-1] == edge)
        if len(blocks[j]) + len(blocks[j + 1]) <= max_len:
            blocks[j : j + 2] = [blocks[j] + blocks[j + 1]]
    while len(blocks) > 64:
        j = min(
            range(len(blocks) - 1),
            key=lambda i: (len(blocks[i]) + len(blocks[i + 1]), -sim[blocks[i][-1], blocks[i + 1][0]]),
        )
        blocks[j : j + 2] = [blocks[j] + blocks[j + 1]]
    return blocks


def allocate_with_reps(sim, salience, reps):
    order = reps[np.argsort(-salience[reps], kind="stable")]
    anchors = list(map(int, order[:16]))
    single_tail = list(map(int, order[16:32]))
    partners = []
    for anchor in anchors:
        free = [int(j) for j in order[16:] if j not in partners]
        distant = [j for j in free if abs(j - anchor) >= 12]
        cands = [j for j in distant if sim[anchor, j] < 0.98] or distant
        partners.append(max(cands, key=lambda j: sim[anchor, j]))
    tails = c43_design.choose(sim, anchors, np.array(single_tail), np.array(partners))
    return {
        "single": anchors + single_tail,
        "pair": anchors + partners,
        "ours": anchors + tails["ours"],
    }


def main():
    rev = json.loads((OUT / "reviewed.json").read_bytes())
    meta = json.loads((OUT / "run.json").read_bytes())

    qmeta, cases = {}, {}
    for entry in meta["cohort"]:
        vid = entry["video"]
        cases[vid] = json.loads((OUT / f"case_{vid}.json").read_bytes())
        for it in entry["items"]:
            qmeta[it["id"]] = (vid, it)

    same_topd = 0
    med64_hits, cap64_hits = 0, 0
    corrs = []
    combo_hits = {
        "c43_baseline": {"single": 0, "pair": 0, "ours": 0},
        "deconf_only": {"single": 0, "pair": 0, "ours": 0},
        "cap8_only": {"single": 0, "pair": 0, "ours": 0},
        "cap8_deconf": {"single": 0, "pair": 0, "ours": 0},
    }

    for qid, (vid, it) in qmeta.items():
        plan = cases[vid]["plan"]
        sim = np.asarray(plan["sim"])
        prio = np.asarray(plan["priority"])
        width = len(prio) // 256
        core = np.asarray(plan["core"])
        wins = it["windows"]
        hit = lambda ks: int(all(any(w0 <= t <= w1 for t in ks) for w0, w1 in wins))

        s_q = np.asarray(plan["salience"][qid])
        s_b = np.asarray(plan["salience"]["blind"])
        corrs.append(float(np.corrcoef(s_q, s_b)[0, 1]))

        med64 = c39_links.medoids(sim)
        b_cap = cap_blocks(sim, 8)
        cap64 = np.array([g[int(sim[np.ix_(g, g)].sum(1).argmax())] for g in b_cap])
        med64_hits += hit(med64)
        cap64_hits += hit(cap64)

        # Verify top-k by d on outside partners equals ours exact grid set
        old = c39_links.allocate(sim, s_q, core, width, prio)
        anchors = old["pair"]["keys"][:16]
        single = list(old["single"]["keys"][16:])
        partners = list(old["pair"]["keys"][16:])
        aff = sim[np.ix_(anchors, partners)]
        d_vals = [aff[j, j] - max(aff[i, j] for i in range(16) if i != j) for j in range(16)]
        _, keys_c43 = c43_design.masks(plan, qid)
        inside = [t for t in keys_c43["ours"][16:] if t in single]
        k = 16 - len(inside)
        out_ranked = [partners[j] for j in np.argsort(-np.array(d_vals), kind="stable") if partners[j] not in single]
        if set(anchors + out_ranked[:k] + inside) == set(keys_c43["ours"]):
            same_topd += 1

        for cname, reps, sal in [
            ("c43_baseline", med64, s_q),
            ("deconf_only", med64, s_q - s_b),
            ("cap8_only", cap64, s_q),
            ("cap8_deconf", cap64, s_q - s_b),
        ]:
            res = allocate_with_reps(sim, sal, reps)
            for arm in ("single", "pair", "ours"):
                combo_hits[cname][arm] += hit(res[arm])

    recs = rev["records"]
    both35 = [r for r in recs if r["evidence"]["ours"]["both"]]
    f1_o0 = [r for r in recs if r["correct"]["full"] == 1 and r["correct"]["ours"] == 0]
    miss_med, miss_sel, hit_both = 0, 0, 0
    for r in f1_o0:
        vid, it = qmeta[r["id"]]
        reps = c39_links.medoids(np.asarray(cases[vid]["plan"]["sim"]))
        rep_ok = all(any(w0 <= t <= w1 for t in reps) for w0, w1 in it["windows"])
        ours_ok = r["evidence"]["ours"]["both"]
        if not rep_ok:
            miss_med += 1
        elif not ours_ok:
            miss_sel += 1
        else:
            hit_both += 1

    print(f"Top-k by d on outside == ours exact grid set: {same_topd}/128")
    print(f"64-grid pool dual-window upper bound: med64={med64_hits}/128 ({med64_hits/128*100:.1f}%), cap8_med64={cap64_hits}/128 ({cap64_hits/128*100:.1f}%)")
    print(f"Salience confounding corr(s_q, s_blind): mean={np.mean(corrs):.4f}, median={np.median(corrs):.4f}, min={np.min(corrs):.4f}, max={np.max(corrs):.4f}")
    print(
        f"Within 35 dual-hit questions for ours: full=1:{sum(r['correct']['full']==1 for r in both35)}, "
        f"ours=1:{sum(r['correct']['ours']==1 for r in both35)}, matched=1:{sum(r['correct']['matched']==1 for r in both35)}, "
        f"single=1:{sum(r['correct']['query_single']==1 for r in both35)}"
    )
    print(f"10 regressions (full=1 -> ours=0): lost_at_64medoids={miss_med}, lost_at_32select={miss_sel}, hit_both_still_wrong={hit_both}")
    for cname, d in combo_hits.items():
        print(f"  {cname:14s}: single={d['single']:2d}, pair={d['pair']:2d}, ours={d['ours']:2d} / 128")


if __name__ == "__main__":
    main()
