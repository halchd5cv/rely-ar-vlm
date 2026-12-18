"""Answer-blind, fixed-quota interventions and paired video-level inference."""
import numpy as np

CAPS = (2000, 3500, 5000, 8000)
MODES = ("random", "spatial", "repeat", "complement", "increase")


def recurrence(features, idx):
    """Maximum cosine to STC tokens in the preceding eight grids."""
    import torch
    x = torch.nn.functional.normalize(features.float(), dim=-1)
    width = len(x) // 256
    result = torch.zeros(len(x), device=x.device)
    for t in range(8, 256):
        span = slice(t * width, (t + 1) * width)
        lo, hi = np.searchsorted(idx, [(t - 8) * width, t * width])
        past = x.index_select(0, torch.as_tensor(idx[lo:hi], device=x.device))
        result[span] = (x[span] @ past.T).amax(dim=1)
    return result.cpu().numpy()


def swaps(idx, similarity, seed):
    width = len(similarity) // 256
    mask = np.zeros(len(similarity), bool)
    mask[idx] = True
    frequency = mask.reshape(256, width).sum(0)
    rng = np.random.default_rng(seed)
    orders = []
    for t in range(8, 256):
        block = np.arange(t * width, (t + 1) * width)
        kept = rng.permutation(block[mask[block]])
        free = rng.permutation(block[~mask[block]])
        spatial = kept[np.argsort(-frequency[kept % width], kind="stable")]
        repeated = kept[np.argsort(-similarity[kept], kind="stable")]
        novel = free[np.argsort(similarity[free], kind="stable")]
        orders.append(((kept, free), (spatial, free), (repeated, free),
                       (repeated, novel), (repeated[::-1], novel[::-1])))
    capacity = np.array([min(map(len, row[0])) for row in orders])
    for pct in (5, 10, 20):
        count = 35 * pct
        if capacity.sum() < count:
            raise ValueError("Not enough free slots for matched swaps")
        quotas = np.diff(np.rint(np.r_[0, capacity.cumsum()] * count / capacity.sum()).astype(int))
        for m, name in enumerate(MODES):
            changed = mask.copy()
            for row, k in zip(orders, quotas):
                remove, insert = row[m]
                changed[remove[:k]] = False
                changed[insert[:k]] = True
            out = np.flatnonzero(changed)
            np.testing.assert_array_equal(idx // width, out // width)
            if np.count_nonzero(changed ^ mask) != 2 * count:
                raise ValueError("Wrong swap count")
            yield f"{name}_{pct}_{seed}", out


def random_curve(masks, n, seed):
    rng = np.random.default_rng(seed)
    width = n // 256
    ranks = rng.random((256, width)).argsort(axis=1)
    for cap in CAPS:
        quota = np.bincount(masks[cap] // width, minlength=256)
        yield f"randomD_{cap}_{seed}", np.flatnonzero(ranks < quota[:, None])


def summarize(cases):
    """Fixed family of three comparisons. Resampling unit is one video."""
    vectors = []
    for case in cases:
        if case["split"] != "dev24":
            continue
        rows = list(case["scores"].values())
        def value(prefix):
            return np.mean([float(r["gap"] > 0) for row in rows for key, r in row.items()
                            if key == prefix or key.startswith(prefix + "_")])
        vectors.append([value("complement_10") - value("random_10"),
                        value("random_10") - value("increase_10"),
                        value("stc3500") - value("randomD_3500")])
    x = np.asarray(vectors)
    rng = np.random.default_rng(34)
    boots = x[rng.integers(len(x), size=(20000, len(x)))].mean(1)
    null = rng.choice([-1, 1], (99999, len(x))) @ x / len(x)
    p = (1 + (np.abs(null) >= np.abs(x.mean(0)) - 1e-12).sum(0)) / 100000
    order = p.argsort()
    adjusted = np.empty(3)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(3, 0, -1)))
    return {name: dict(delta_pp=float(x[:, i].mean()*100),
                       ci95_pp=(100*np.quantile(boots[:, i], [.025, .975])).tolist(),
                       holm=float(adjusted[i]), videos=len(x))
            for i, name in enumerate(("complement-random10", "random-increase10", "stc-random3500"))}
