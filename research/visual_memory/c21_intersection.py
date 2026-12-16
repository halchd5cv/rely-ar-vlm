"""C21: C20 screening on shift 0, then 64 disjoint swaps on shifts 1-3."""
import csv
import hashlib
import json

import numpy as np

from research.visual_memory.c17_quota_offset import REFERENCES
from research.visual_memory.c20_localization import ENDPOINTS, FAMILIES


SCREEN_DIGESTS = {
    "068rdc75mHM": "869dc35bbe252a99c2bf76cce1abc39580a19a427a4ddd496c8b5e41de8d6928",
    "0bwyCF0HteE": "8477d6b0dd19428e8e84580b90d0dd1ea59abb7cc451cc672f70ab00ba490c97",
    "0eJvnKwGThw": "d19f90731374625f358cb81bda333b3c46f1d746a95e270a2b32a23d2a58c535",
    "0iED5BojTMI": "3ca5814936bc2dde08ba97a5d7f7c9b31fae9e4b6a6253fbd1c442fd0a3b953d",
    "0k2ey_okQ4E": "80bd9708dbed52be96325bbdf8530beeca0e8e5d3053d7b8cd82dde228d6cc66",
    "0kRsiSdDFYg": "bd2bba4b84abd529b85df6cfdae455b896872203b4d959db1fb231241845b963",
    "1NH5dJ9VRvU": "6a0a28fa22e24ad2f877e4f471f4076fddc5fe197aa72f0ea9b8f3f7ede07bc4",
    "1NYQf_OXDqI": "c119cd6784b5eed7bf5d1b631cc75336fada47e6acaffebdff1d1e482e1a68fd",
    "1O1TfTrEnss": "6f79de3f54f17b108f47f0ab8f69f3e099bc19cf42ac2b951187a6c857a3ea88",
    "1evyOuQz-jM": "3caed006800127e42837c070d6eca3815d5110ef351adcdc95b11831d10d2d60",
    "1wzgMHrkrys": "c6c6d04660fda2d12978b0217985247ccce5dacb95f29e86f8241f8197bf1916",
    "25Pt1AZO9EM": "a891bda20b82d102c229b134b5c628d2ae6fbcf76c204e0ac9ac44f3bb5e80a0",
    "2LDriAWltwM": "ccb9390c595115f561e7ea62605427dbd07e9a0eb37fd220eb22f78e1e444b56",
    "3HEYqZgC4ko": "c9c29d1eb7a07d1f2512dcd242caa7daeac90b6dbde89d7106179267a5bde5ae",
    "3MJNKd10kxM": "a3d144bfa8c1cc408ecb032c4375e9ee7502811ab710d407420de1157bc57b04",
    "4IenX7OHumk": "fca1244efd9cca097a5636dcf8bbdb69823ed68b93f83ee23221c29ff757dffe",
    "4iC9Qi3y9q8": "22d5b1d928f1ad152eb5cd744253ef188a67edbe88d7c46017141a8695ce2a81",
    "5KlS-p5eYH8": "c68937930d39f0005681ef5b62750cd6e5540d6b4eea39279f17ba64622e609a",
    "5LU_XY0z2ZY": "166fa38dd37a09fec0f21ec0b3f03e5452ac1e24aa540ed2301d44e8d364eb3b",
    "5WIdIs3A9Ok": "51014a91592461ff2e17ef2e68230844eb57687ff755d1fd6f05d9c513e9799c",
    "5Z2_uRf7ckY": "d387642f365a4862edc3c87f375859552010dbe326351806bfcb2363305fbc14",
    "5i5Be73ESUc": "d88844e43985503d5dade0c5f677764301e87c7fd306ae6fc4774a4f2aed2248",
    "5iA7wZfxglE": "bd65d1db7f78048607bcfec19c8f2808752975542f97ee0d54cda52503dfa8c5",
    "5y5_VyEwZhc": "df8eb31007e4efe1fcf70b5c4cce3548f7f9f73755ebff88517608864f5ba5c9",
    "6Pt3-NDxzRk": "487441d41c43895c8f40a77492c40dd3aa5d381ddf760395f6b93ccf85a5a79a",
    "6dmTmP4Dsw8": "7887ee08afd5608235a820900ecf230bf22dc9ba5766fa5c5609a548d608da69",
    "74TEQfw6L60": "afd21a77577ca081d46f2e6bd8dc60843a01d907eb4983867d0a30f52e7305e1",
    "7D-gxaie6UI": "425f5ecb7f72fc4d371607ac21300d1bdce6d657d61c0bd5b332fe25da70e65a",
    "7MFKy7DJsCY": "9e5ded17ec91d4a08b6a943ca3a6d6b1d4a5048f4a61071a1fe59ab96bb5af16",
    "7TydWUguPRU": "4fa2032a93e06c39cd61967ee972268732eb7223db0bc140bc2e90f785b47f57",
    "7tLtu3QT2OI": "90765bdacac798515e96828edba0dd2b0cf3ea2207e6be497b9b3e95134add94",
    "8IZvEF4Ui10": "5378de440ba894b4bf50211d51a5bd213e4d436d2285fe80dc6c22eb50bcd124"
}


def grid_schedule(specs, groups, endpoints):
    # Replay both anchors on all shifts for the C19 signature.
    arms = {a: (src, pos, range(4) if a in endpoints else (0,))
            for a, (src, pos) in specs.items()}
    for i, row in enumerate(groups["local"]):
        for k, col in enumerate(groups["spread"]):
            slots = np.intersect1d(row, col)
            for j, name in enumerate(endpoints):
                src, pos = specs[name]
                swapped = src.copy()
                swapped[slots] = specs[endpoints[1-j]][0][slots]
                if len(slots) != 25 or (src != swapped).sum() != 25 or np.unique(swapped).size != 3500:
                    raise ValueError("Expected 25 distinct replacements")
                arms[f"{j}_cell_{i}_{k}"] = swapped, pos, (1, 2, 3)
    return arms


def screen_digest(case):
    data = sorted((r["question_id"], r["arm"], r["logits"], r["position_hash"])
                  for r in case["rows"] if r["shift"] == 0)
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def contrasts(grid, rows, cols):
    # Average all tied winner pairs equally. Controls exclude only the current
    # winner in each pair, so an all-tied screen has zero expected advantage.
    values = []
    for i in rows:
        for k in cols:
            others = np.delete(grid, i, axis=0)
            values.append([grid[i,k], np.delete(grid[i], k).mean(), others[:,k].mean(),
                           np.delete(others, k, axis=1).mean()])
    hit, row, col, neither = np.mean(values, axis=0)
    return dict(hit=hit, same_row=row, same_col=col, neither=neither,
                gap=hit-(row+col)/2)


def analyze_video(case):
    video = case["video_id"]
    split = "replay8" if REFERENCES[video][0] else "dev24"
    scores = {(r["question_id"], r["shift"], r["arm"]): r for r in case["rows"]}
    for q in sorted({key[0] for key in scores}):
        def change(arm, shifts):
            pairs = [(scores[q,s,a], scores[q,s,f"{j}_{arm}"])
                     for j,a in enumerate(ENDPOINTS) for s in shifts]
            return np.mean([(abs(y["margin"]-x["margin"]), x["pred"] != y["pred"])
                            for x,y in pairs], axis=0)

        winners = []
        for family in FAMILIES:
            screen = np.array([change(f"{family}_{i}", (0,))[0] for i in range(8)])
            winners.append(np.flatnonzero(screen == screen.max()).tolist())
        grid = np.array([[change(f"cell_{i}_{k}", (1,2,3)) for k in range(8)] for i in range(8)])
        record = dict(video=video, split=split, question=q, rows=winners[0], cols=winners[1])
        for name, matrix in (("abs_margin", grid[:,:,0]), ("flip_pct", 100*grid[:,:,1])):
            record.update({f"{name}_{k}": v for k,v in contrasts(matrix, *winners).items()})
        yield record


def summarize(results, out):
    questions, videos = [], []
    for case in results:
        records = list(analyze_video(case))
        questions.extend(records)
        metrics = [k for k in records[0] if k.startswith(("abs_margin_", "flip_pct_"))]
        videos.append(dict(video=case["video_id"], split=records[0]["split"],
                           **{k: np.mean([r[k] for r in records]) for k in metrics}))
    for name, data in (("questions", questions), ("per_video", videos)):
        with (out/f"{name}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    summary = {}
    for split in ("dev24", "replay8"):
        group = [v for v in videos if v["split"] == split]
        if not group:
            continue
        stats = {k: float(np.mean([v[k] for v in group])) for k in metrics}
        gap = np.array([v["abs_margin_gap"] for v in group])
        stats.update(videos=len(group), hit_higher=int((gap > 1e-10).sum()))
        if split == "dev24" and len(group) == 24:
            rng = np.random.default_rng(21)
            boot = rng.choice(gap, size=(10000,24)).mean(1)
            null = (rng.choice([-1,1], size=(100000,24))*gap).mean(1)
            stats["gap_ci95"] = np.quantile(boot, [.025,.975]).tolist()
            stats["gap_p"] = (1+int((abs(null) >= abs(gap.mean())-1e-10).sum()))/100001
        summary[split] = stats
    return summary
