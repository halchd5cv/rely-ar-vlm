"""Make a local C80 review page. Only an allowlist of public question fields leaves Python."""
import csv
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

from frames import prepare

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / ".rely-data"
OUT = DATA / "c80-review"
RESULTS = ROOT / "research/results/baselines_2026"
C78 = RESULTS / "c78_uniform_slim_pareto_c47daf4d8239.tar.gz"
C79 = RESULTS / "c79_evidence_b4f89b090357.tar.gz"


def cohorts():
    # Preserve the earlier review order. Reconstruct from archives on a fresh checkout.
    forms = [DATA / "post78-grounding/blind-review-A.csv", DATA / "c79-analysis/blind-supplement-A.csv"]
    if all(f.exists() for f in forms):
        groups = []
        for f in forms:
            with f.open(encoding="utf-8-sig", newline="") as stream:
                groups.append([r[2].lstrip("'") for r in list(csv.reader(stream))[1:]])
        return groups
    import tempfile
    sys.path.insert(0, str(ROOT))
    from research.visual_memory import c79, post78_replay
    with tempfile.TemporaryDirectory() as temp:
        ids = Path(temp) / "blind.csv"
        post78_replay.replay(ids)
        with ids.open(encoding="utf-8", newline="") as stream:
            first = [r[1] for r in list(csv.reader(stream))[1:]]
    refs, _ = c79.references()
    extra = []
    with tarfile.open(C79) as archive:
        for vid in sorted(refs):
            case = json.load(archive.extractfile(f"{C79.name[:-7]}/case_{vid}.json"))
            scores = np.stack([c79.question_scores([case["arms"][f"iid.{s}"]["logits"]], refs[vid])
                               for s in c79.SEEDS])
            qids = list(dict.fromkeys(r["question_id"] for r in refs[vid]))
            extra.extend(q for q, col in zip(qids, scores.T, strict=True)
                         if q not in first and col.min() == 0 and col.max() == 1)
    return first, np.random.default_rng(79).permutation(extra).tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original = (DATA / "post78-grounding/lvb_val.json").read_bytes()
    if hashlib.sha256(original).hexdigest() != "d32bf2e0cbbdb4fa2e99666a5a49b5a19bca2ceec69222c9a7d3aad567d1fa23":
        raise ValueError("LongVideoBench validation source changed")
    records = {r["id"]: r for r in json.loads(original)}
    first, extra = cohorts()
    if (len(first), len(extra), len(set(first + extra))) != (22, 14, 36):
        raise ValueError("Unexpected or duplicate review items")
    zh = OUT / "zh.json"
    translations = json.loads(zh.read_bytes()) if zh.exists() else {}
    questions = []
    for qid in first + extra:
        row = records[qid]
        translated = translations.get(qid)
        if translated and len(translated) != len(row["candidates"]) + 1:
            raise ValueError(f"Translation mismatch: {qid}")
        questions.append(dict(id=qid, video=row["video_id"], duration=row["duration"],
                              en=[row["question"], *row["candidates"]], zh=translated))
    with tarfile.open(C78) as archive:
        meta = json.load(archive.extractfile(f"{C78.name[:-7]}/manifest_meta.json"))
    times = {}
    for vid in dict.fromkeys(q["video"] for q in questions):
        record = prepare(OUT / "videos" / f"{vid}.mp4", OUT / "preview", meta["video_sha256"][vid])
        times[vid] = record["times"]
    payload = json.dumps(dict(questions=questions, times=times), ensure_ascii=False).replace("<", "\\u003c")
    template = (HERE / "review.html").read_text(encoding="utf-8")
    (OUT / "index.html").write_text(template.replace("/*C80_DATA*/null", payload), encoding="utf-8")
    print(OUT / "index.html", len(questions), len(times))


if __name__ == "__main__":
    main()
