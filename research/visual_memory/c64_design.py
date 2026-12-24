"""C64: minimal high-compression operating-point scan on Video-MME dev32.

Zero new selection algorithms: compares full, uniform, stc, query_single, and
tde65_single across four budgets (512, 1024, 1500, 3500) with budget-matched
salience probing and tie-fraction primary scoring.
"""
import numpy as np

from research.visual_memory import c39_links, c44_design

SEED = 64
ALPHA = 0.65
BLIND_PROMPT = "Identify the people and events in this video."

BUDGETS = (512, 1024, 1500, 3500)
# (core_budget, keyframes, per_keyframe) where core_budget + keyframes * per_keyframe == B
BUDGET_SPECS = {
    512: (256, 8, 32),
    1024: (544, 12, 40),
    1500: (860, 16, 40),
    3500: (2220, 32, 40),
}
METHODS = ("uniform", "stc", "query_single", "tde65_single")
ARMS = ("full",) + tuple(f"{m}_{b}" for b in BUDGETS for m in METHODS)


def pack_budget(
    keys,
    core: np.ndarray,
    width: int,
    priority: np.ndarray,
    per_keyframe: int,
) -> np.ndarray:
    """Pack STC core plus top per_keyframe non-core tokens from each selected grid."""
    pieces = [np.asarray(core)]
    for t in keys:
        free = np.setdiff1d(np.arange(t * width, (t + 1) * width), core)
        if len(free) < per_keyframe:
            raise ValueError(f"Insufficient grid capacity at grid {t}: {len(free)} < {per_keyframe}")
        pieces.append(free[np.argsort(-priority[free], kind="stable")[:per_keyframe]])
    return np.sort(np.concatenate(pieces))


def masks_for_budget(
    plan_b: dict,
    qid: str,
    budget: int,
) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Build uniform, stc, query_single, and tde65_single masks for a single budget."""
    core_budget, keyframes, per_keyframe = BUDGET_SPECS[budget]
    if core_budget + keyframes * per_keyframe != budget:
        raise ValueError(f"Invalid BUDGET_SPECS for {budget}")

    sim = np.asarray(plan_b["sim"], dtype=float)
    priority = np.asarray(plan_b["priority"], dtype=float)
    width = len(priority) // 256
    core = np.asarray(plan_b["core"])
    uniform = np.asarray(plan_b["uniform"])
    stc = np.asarray(plan_b["stc"])
    s_q = np.asarray(plan_b["salience"][qid], dtype=float)
    s_b = np.asarray(plan_b["salience"]["blind"], dtype=float)

    if len(core) != core_budget:
        raise ValueError(f"Expected core length {core_budget}, got {len(core)}")

    reps = c39_links.medoids(sim)
    s_0 = c44_design.deconfound_salience(s_q, s_b, alpha=0.0)
    s_65 = c44_design.deconfound_salience(s_q, s_b, alpha=ALPHA)

    q_keys = list(map(int, reps[np.argsort(-s_0[reps], kind="stable")[:keyframes]]))
    t_keys = list(map(int, reps[np.argsort(-s_65[reps], kind="stable")[:keyframes]]))
    if len(set(q_keys)) != keyframes or len(set(t_keys)) != keyframes:
        raise ValueError(f"Duplicate keyframe in budget {budget}")

    result = {
        f"uniform_{budget}": uniform,
        f"stc_{budget}": stc,
        f"query_single_{budget}": pack_budget(q_keys, core, width, priority, per_keyframe),
        f"tde65_single_{budget}": pack_budget(t_keys, core, width, priority, per_keyframe),
    }
    keys = {
        f"query_single_{budget}": q_keys,
        f"tde65_single_{budget}": t_keys,
    }
    for name, idx in result.items():
        if (
            len(idx) != budget
            or not np.all(np.diff(idx) > 0)
            or int(idx[0]) < 0
            or int(idx[-1]) >= len(priority)
        ):
            raise ValueError(f"Invalid mask for {name}")
    return result, keys


def credit(logits, gt: int) -> tuple[float, int, int]:
    """Return (tie_fraction, strict, argmax) for 4-way MCQA logits."""
    v = np.asarray(logits, dtype=float)
    if v.shape != (4,) or not np.isfinite(v).all():
        raise ValueError("Invalid 4-way logits")
    top = v == v.max()
    tie_fraction = float(top[gt]) / int(top.sum())
    strict = int(bool(top[gt]) and int(top.sum()) == 1)
    argmax = int(int(v.argmax()) == gt)
    return tie_fraction, strict, argmax
