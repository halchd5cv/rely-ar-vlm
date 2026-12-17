import json, hashlib, csv, sys
from pathlib import Path

import pyarrow.parquet as pq
import numpy as np

src = Path("research/results/baselines_2026/c32_reserve_44075af")


meta = Path(sys.argv[1])
assert (
    hashlib.sha256(meta.read_bytes()).hexdigest()
    == json.loads((src / "run.json").read_bytes())["reserve"]["metadata_sha256"]
)
qs = {r["question_id"]: r for r in pq.read_table(meta).to_pylist()}
arms = [
    "full",
    "stc_gaussian_3500",
    "stream_3500",
    "uniform_3500",
    "coverage_3500",
    "stream_merge_3500",
    "coverage_merge_3500",
]
data = []
for path in sorted(src.glob("case_*.json")):
    c = json.loads(path.read_bytes())
    for q in sorted(set(r["question_id"] for r in c["rows"])):
        t = qs[q]
        assert t["videoID"] == c["video"]
        rows = {(r["arm"], r["shift"]): r for r in c["rows"] if r["question_id"] == q}
        assert all(r["answer"] == t["answer"] for r in rows.values())
        ps = ["".join(rows[a, i]["pred"] for i in range(4)) for a in arms]
        m = np.array([[rows[a, i]["margin"] for i in range(4)] for a in arms])
        y = np.array([[int(x == t["answer"]) for x in p] for p in ps])
        f, s = y[:2]
        l, g = f > s, s > f
        data.append((t, ps, m, y, l, g, rows))


def aligned(r):
    return np.array(
        [[np.roll(r[a, i]["logits"], -i) for i in range(4)] for a in arms]
    ).mean(1)


out = Path(__file__).resolve().parent


def write(name, rows):
    with (out / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


questions = []
flips = []
for t, p, m, y, l, g, r in sorted(data, key=lambda i: i[0]["question_id"]):
    q = t["question_id"]
    z = aligned(r)
    gt = "ABCD".index(t["answer"])
    avg = z[:, gt] - np.delete(z, gt, 1).max(1)
    questions.append(
        dict(
            q=q,
            video=t["videoID"],
            domain=t["domain"],
            task=t["task_type"],
            answer=t["answer"],
            **dict(zip(arms, p)),
            lost=l.sum(),
            gained=g.sum(),
            full_strict=(m[0] > 0).sum(),
            stc_strict=(m[1] > 0).sum(),
            full_avg_gap=avg[0],
            stc_avg_gap=avg[1],
            delta_margin=(m[1] - m[0]).mean(),
        )
    )
    for i in np.where(l | g)[0]:
        flips.append(
            dict(
                q=q,
                shift=i,
                change="lost" if l[i] else "gained",
                answer=t["answer"],
                full=p[0][i],
                stc=p[1][i],
                full_gap=m[0, i],
                stc_gap=m[1, i],
                peer_correct=y[2:, i].sum(),
                tie=int(0 in m[:2, i]),
                near=int(min(abs(m[:2, i])) <= 0.25),
            )
        )
assert len(questions) == 96 and len(flips) == 31
write("questions.csv", questions)
write("flips.csv", flips)
videos = []
for d in ["c32_reserve_44075af", "c31_benchmark"]:

    for path in sorted(Path("research/results/baselines_2026", d).glob("case_*.json")):
        c = json.loads(path.read_bytes())
        t, h, w = c["grid"][0]
        scores = []
        for arm in ["stc_gaussian_3500", "stream_3500"]:
            x = np.zeros(c["n"])
            x[c["indices"][arm]] = 1
            x = x.reshape(t, h // 2, w // 2)
            scores.extend(
                [
                    x.mean(0).std(),
                    (x[1:] * x[:-1]).sum() / x[1:].sum(),
                    x[:, 1:-1, 1:-1].mean(),
                    x[:, -1].mean(),
                ]
            )

        def vals(arm):
            return {
                (r["question_id"], r["shift"]): r for r in c["rows"] if r["arm"] == arm
            }

        f, s = vals("full"), vals("stc_gaussian_3500")
        diff = np.array([f[k]["correct"] - s[k]["correct"] for k in f])
        drop = np.array([f[k]["margin"] - s[k]["margin"] for k in f])
        videos.append(
            dict(
                video=c["video"],
                split=c["split"],
                stc_sd=scores[0],
                stream_sd=scores[4],
                stc_repeat=scores[1],
                stream_repeat=scores[5],
                stc_inside=scores[2],
                stream_inside=scores[6],
                stc_bottom=scores[3],
                stream_bottom=scores[7],
                lost=(diff > 0).sum(),
                gained=(diff < 0).sum(),
                full_correct=sum(r["correct"] for r in f.values()),
                mean_abs_margin_change=abs(drop).mean(),
            )
        )
write("masks.csv", videos)

# Approximate time alignment based on manual inspection, not ground-truth regions.
events = []
for vid, grids in [
    ("SrqTAg6n798", [110, 141, 142, 174, 175, 207, 208]),
    ("rSnQR7vGqMY", [3]),
]:
    c = json.loads((src / f"case_{vid}.json").read_bytes())
    assert c["grid"] == [[256, 12, 20]]
    for arm in arms:
        x = np.zeros(c["n"], int)
        x[c["indices"][arm]] = 1
        for i in grids:
            b = x.reshape(256, 6, 10)[i]
            events.append(
                dict(
                    video=vid,
                    arm=arm,
                    grid=i,
                    count=b.sum(),
                    row4="".join(map(str, b[4])),
                    left1=b[4, 1],
                    left2=b[4, 2],
                    right8=b[4, 8],
                    center=b[2:4, 2:8].sum(),
                )
            )
write("regions.csv", events)
