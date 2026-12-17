import json, hashlib, csv, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0, str(repo))
from research.visual_memory import c31_benchmark as b, c31_report as report

root = repo / "research/results/baselines_2026"
src = root / "c32_reserve_44075af"


def read(p):
    return json.loads(p.read_bytes())


m = read(src / "run.json")
assert m["commit"] == "44075af"
assert {p.name for p in src.glob("case_*.json")} == {
    f"case_{v}.json" for v in m["targets"]
}
dev = read(root / "c31_benchmark/run.json")
ids = m["targets"]
assert len(ids) == len(set(ids)) == 32 and ids == m["reserve"]["reserve"]
assert m["reserve"]["status"] == "complete" and not set(ids).intersection(
    dev["targets"]
)
assert len(set(m["frame_hashes"].values()) | set(dev["frame_hashes"].values())) == 64
for name, sha in m["code"].items():
    assert (
        hashlib.sha256(
            (repo / "research/visual_memory" / name)
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == sha
    ), name
with (repo / "research/visual_memory/c32_sources.csv").open() as f:
    sources = {r["video_id"]: r["sha256"] for r in csv.DictReader(f)}
assert {v: sources[v] for v in ids} == m["reserve"]["video_sha256"]
cases = []
a = "coverage_merge_3500"
ref = "stream_merge_3500"
for v in ids:
    c = read(src / f"case_{v}.json")
    b.validate(
        c, v, "reserve", [r for r in c["rows"] if r["arm"] == "full" and not r["shift"]]
    )
    cases.append(c)
with TemporaryDirectory() as tmp:
    s = report.summarize(cases, Path(tmp), "complete")
    assert s == read(src / "summary.json")
    assert list(csv.reader((src / "per_video.csv").read_text().splitlines())) == list(
        csv.reader((Path(tmp) / "per_video.csv").read_text().splitlines())
    )
s = s["reserve"]
for arm, p in s["means"].items():
    print(
        arm,
        *[
            round(p[k], 4)
            for k in [
                "accuracy",
                "strict_accuracy",
                "estimated_three_s",
                "keep_pct",
                "peak_gib",
                "post_encoder_peak_gib",
            ]
        ],
    )
for arm, p in s["paired"].items():
    print(arm, p["accuracy"], p["accuracy_ci95"], p["wins"], p["losses"], p.get("p"))
rows = []
for c in cases:
    scores = {(r["arm"], r["question_id"], r["shift"]): r["correct"] for r in c["rows"]}
    keys = sorted((q, i) for arm, q, i in scores if arm == a)
    for arm in c["profiles"]:
        y = np.array([scores[arm, q, i] for q, i in keys], int)
        x = np.array([scores[ref, q, i] for q, i in keys], int)
        rows.append(
            dict(
                video=c["video"],
                arm=arm,
                correct=y.sum(),
                fixed=(y > x).sum(),
                broken=(y < x).sum(),
            )
        )
with (out / "audit.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for arm in s["means"]:
    z = [r for r in rows if r["arm"] == arm]
    print(arm, *[int(sum(r[k] for r in z)) for k in ("correct", "fixed", "broken")])
print(s["paired"][a + " minus " + ref])

cases.sort(key=lambda c: c["video"])
# Exploratory paired contrasts. Keep all questions and shifts of each video together.
sample = np.random.default_rng(31).integers(32, size=(10000, 32))


def matrix(arm):
    return np.array(
        [
            [
                r["correct"]
                for r in sorted(c["rows"], key=lambda r: (r["question_id"], r["shift"]))
                if r["arm"] == arm
            ]
            for c in cases
        ],
        dtype=int,
    ).reshape(32, 3, 4)


def contrast(label, d):
    pp = d.mean(axis=(1, 2)) * 100
    print(
        label,
        pp.mean(),
        np.quantile(pp[sample].mean(1), [0.025, 0.975]),
        (d > 0).sum(),
        (d < 0).sum(),
        d.sum(axis=(0, 1)),
    )


y, x, u, v, full, stc = map(
    matrix, [a, ref, "coverage_3500", "stream_3500", "full", "stc_gaussian_3500"]
)
contrast("coverage vs stream", u - v)
contrast("stream merge effect", x - v)
contrast("coverage merge effect", y - u)
contrast("interaction", (y - u) - (x - v))
contrast("candidate vs full", y - full)
contrast("STC vs full", stc - full)
contrast("candidate vs STC", y - stc)
contrast("candidate vs stream merge", y - x)
print("primary by question", np.unique((y - x).sum(2), return_counts=True))
print("primary by video", np.unique((y - x).sum((1, 2)), return_counts=True))
print("net by full correctness", [(y - x)[full == i].sum().item() for i in (0, 1)])
