"""C55: zero-training partial counterfactual salience subtraction (tde65_single)."""
import numpy as np

from research.visual_memory import c39_links, c44_design

BUDGET = 3500
CORE_BUDGET = 2220
KEYFRAMES = 32
PER_KEYFRAME = 40
BLIND_PROMPT = "Identify the people and events in this video."

ALPHAS = {
    "query_single": 0.0,
    "tde35_single": 0.35,
    "tde50_single": 0.50,
    "tde65_single": 0.65,
    "tde80_single": 0.80,
    "tde100_single": 1.0,
}
PRIMARY = "tde65_single"
CONTROLS = ("query_single", "stc")
ARMS = ("full", "stc", *ALPHAS)


def masks(plan, qid: str):
    """Build C55 visual token masks using only the frozen visual plan and question id."""
    sim = np.asarray(plan["sim"], dtype=float)
    priority = np.asarray(plan["priority"])
    width = len(priority) // 256
    core = np.asarray(plan["core"])
    s_q = np.asarray(plan["salience"][qid], dtype=float)
    s_b = np.asarray(plan["salience"]["blind"], dtype=float)

    reps = c39_links.medoids(sim)
    keys = {}
    result = {
        "full": np.arange(len(priority)),
        "stc": np.asarray(plan["stc"]),
    }

    for name, alpha in ALPHAS.items():
        s_alpha = c44_design.deconfound_salience(s_q, s_b, alpha=alpha)
        order = reps[np.argsort(-s_alpha[reps], kind="stable")]
        klist = list(map(int, order[:KEYFRAMES]))
        if len(set(klist)) != KEYFRAMES:
            raise ValueError("Duplicate keyframe in " + name)
        keys[name] = klist
        result[name] = c44_design._pack(klist, core, width, priority)

    for name, idx in result.items():
        if (
            not np.all(np.diff(idx) > 0)
            or idx[0] < 0
            or idx[-1] >= len(priority)
            or (name != "full" and len(idx) != BUDGET)
        ):
            raise ValueError("Invalid grid selection " + name)
    return result, keys
