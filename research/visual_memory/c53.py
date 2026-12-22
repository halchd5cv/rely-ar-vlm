"""C53: learn additive nonlinear token utilities from equal-budget interventions."""
import os
import sys
from pathlib import Path

import numpy as np

from research.visual_memory import c49, c49_design as design, c51
from research.visual_memory.c49 import b, checkpoint, data, fingerprint


def split(raw):
    _, held = c51.cohort(raw)
    groups = data.candidates(raw)
    used = {e["video"] for e in held}
    train = [dict(video=v, frames=s["frames"], items=[q for q in groups[v] if q["id"] in s["ids"]])
             for v, s in c49.SPLIT.items() if v not in used]
    if len(train) != 16 or sum(len(e["items"]) for e in train) != 60:
        raise ValueError("Training split drift")
    return train, held


def examples(out, entry):
    case = checkpoint(out, "train_"+entry["video"])
    for row in entry["items"]:
        q = row["id"]
        plan = case["plan"]
        old, grids, history = design.previous.masks(plan, q, trace=case["traces"][q])
        slots = list(design.slots(plan, grids, history))
        base = old["tde65_single"]
        masks, delta = design.trials(base, slots, q)
        scores = case["scores"][q]
        if any(scores[k]["mask"] != fingerprint(v) for k,v in masks.items()):
            raise ValueError("Teacher mask drift "+q)
        pool = np.concatenate([p for p,_,_ in slots])
        x = np.vstack([features for _,_,features in slots])
        # D[t,i] = +1 for inserted tokens, -1 for removed tokens, 0 otherwise.
        d = np.stack([np.isin(pool, idx) for idx in masks.values()]).astype(float)
        d -= np.isin(pool, base)
        if not np.allclose(d @ x, delta):
            raise ValueError("Token feature mismatch "+q)
        changed = d.any(axis=0)
        yield x[changed], d[:,changed], np.array([scores[k]["logp"] for k in masks])


def fit_mlp(rows, pair_gradient=None):
    # u(x) = tanh(z W + b) v. Center both D and teacher log p within each
    # question to remove difficulty. Minimize mean squared error of D u vs y.
    x = np.vstack([r[0] for r in rows])
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    z = (x-mean)/scale
    y = np.stack([r[2] for r in rows])
    y -= y.mean(1, keepdims=True)
    target_scale = max(y.std(), 1e-8)
    y /= target_scale
    # Sparse trial-token edges; accumulate forward scores and backward gradients.
    trial, token, sign = [], [], []
    offset = 0
    for i, (_, d, _) in enumerate(rows):
        t, j = np.nonzero(d)
        trial.append(t+i*len(d))
        token.append(j+offset)
        sign.append(d[t,j])
        offset += d.shape[1]
    t, j, s = map(np.concatenate, (trial, token, sign))
    rng = np.random.default_rng(53)
    w = rng.normal(0, .2, (z.shape[1], 8))
    bias = np.zeros(8)
    v = rng.normal(0, .02, 8)
    params = [w, bias, v]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    for step in range(1, 121):
        h = np.tanh(z @ w + bias)
        pred = np.bincount(t, weights=s*(h @ v)[j], minlength=y.size).reshape(y.shape)
        error = pred-pred.mean(1, keepdims=True)-y
        if pair_gradient is not None:
            # Convert the mean pair loss gradient to the MSE convention below.
            error += pair_gradient(pred, y) * (y.size/2)
        du = np.bincount(j, weights=s*error.ravel()[t], minlength=len(z)) * (2/y.size)
        dh = du[:,None]*v*(1-h*h)
        grads = (z.T @ dh, dh.sum(0), h.T @ du)
        # Full-batch Adam with a fixed schedule shared by all video folds.
        for p, g, m, r in zip(params, grads, first, second):
            m[:] = .9*m + .1*g
            r[:] = .999*r + .001*g*g
            p -= .005*(m/(1-.9**step))/(np.sqrt(r/(1-.999**step))+1e-8)
    # Compare all jackknife folds in the same log-probability units.
    return [a.tolist() for a in (mean, scale, w, bias, v*target_scale)]


def fit(out, train, pair_gradient=None):
    groups = [list(examples(out, e)) for e in train]
    rows = [r for group in groups for r in group]
    linear = design.fit([(d @ x, y) for x,d,y in rows])["learned"]
    models = [fit_mlp(rows, pair_gradient)]
    for i in range(len(groups)):
        models.append(fit_mlp([r for j, group in enumerate(groups) if i != j for r in group], pair_gradient))
    return dict(linear=linear, networks=models)


class Selector:
    SEED = 53
    PRIMARY = "mlp"
    CONTROL = "linear_matched"
    ARMS = ("tde65_single", "linear", CONTROL, PRIMARY, "mlp_gate")

    def __init__(self, models):
        self.linear = models["linear"]
        self.networks = [[np.asarray(a) for a in net] for net in models["networks"]]

    def proposals(self, x, cap):
        scores = np.column_stack([np.tanh((x-mu)/sd @ w + bias) @ v
                                  for mu,sd,w,bias,v in self.networks])
        low, high, k = design.order(scores[:, :1], cap, [1.])
        # C52 jackknife gate on nonlinear pair gains, with one SE penalty.
        gain = scores[high[:k]] - scores[low[:k]]
        active = gain[:,0] > np.sqrt(gain.shape[1]-2)*gain[:,1:].std(axis=1)
        return low[:k], high[:k], active

    def masks(self, plan, qid, *, features=None, trace=None, probe=None):
        old, grids, history = design.previous.masks(plan, qid, features=features, trace=trace, probe=probe)
        base = old["tde65_single"]
        swaps = {a:([], []) for a in self.ARMS[1:]}
        counts = []
        for pool, cap, x in design.slots(plan, grids, history):
            low, high, active = self.proposals(x, cap)
            k = len(low)
            left, right, n = design.order(x, cap, self.linear)
            counts.append(k)
            for name, drop, add in (("linear", left[:n], right[:n]), (self.CONTROL, left[:k], right[:k]),
                                    (self.PRIMARY, low[:k], high[:k]),
                                    ("mlp_gate", low[:k][active], high[:k][active])):
                swaps[name][0].extend(pool[drop])
                swaps[name][1].extend(pool[add])
        if trace is not None and trace["learned_counts"] != counts:
            raise ValueError("MLP allocation drift")
        masks = {name:design.pack(base, *pair) for name,pair in swaps.items()}
        masks["tde65_single"] = base
        return masks, grids, dict(history, learned_counts=counts)


def run(out):
    import torch
    import transformers
    default = Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets"))/"c41_d653521f5a6e"
    cache = Path(os.getenv("C49_PILOT_CACHE", str(default)))
    raw = (cache/"qa.json").read_bytes()
    train, held = split(raw)
    for entry in train+held:
        vid = entry["video"]
        if data.source.data.frame_digest(data.paths(cache, vid)) != entry["frames"]:
            raise ValueError("Frame drift "+vid)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(cohort=held, train=train, model=path, commit=os.environ["C53_COMMIT"],
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                transformers=transformers.__version__, numpy=np.__version__, qa=b.digest(raw))
    out.mkdir(parents=True, exist_ok=True)
    if checkpoint(out, "config", lambda: meta) != meta:
        raise ValueError("Resume config changed")
    (out/"qa.json").write_bytes(raw)
    runtime, encode = c49.c45.load_runtime(path, cache)
    with torch.inference_mode():
        for entry in train:
            print("teacher", entry["video"], flush=True)
            checkpoint(out, "train_"+entry["video"], lambda: c49.c46.compare(
                entry, runtime, encode, design.Selector(), None, c49.c48.probe, c49.teacher_masks))
        print("Fitting ridge and MLP", flush=True)
        models = checkpoint(out, "student", lambda: fit(out, train))
        b.save(out/"run.json", dict(meta, models=models))
        selector = Selector(models)
        for entry in held:
            print("held", entry["video"], flush=True)
            checkpoint(out, "case_"+entry["video"], lambda: c49.c46.compare(
                entry, runtime, encode, selector, None, c49.c48.probe, c51.score))
    summary, blind = c51.audit(out, Selector)
    b.save(out/"summary.json", summary)
    b.save(out/"blind_review.json", blind)
    print("Automatic only", summary["accuracy"])


if __name__ == "__main__":
    if sys.argv[1] == "--review":
        out = Path(sys.argv[2])
        result = c49.c46.apply_review(*c51.audit(out, Selector), Path(sys.argv[3]), Selector)
        b.save(out/"reviewed.json", result)
        print(result["accuracy"], result["baseline_to_mlp"])
    else:
        run(Path(sys.argv[1]))
