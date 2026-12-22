"""C57: pre-registered external validation design for foreground entity association.

Compares the C56 winning mechanism (fg_anchor_assoc == C56 c56_matched) and its
1-variable orthogonal ablations under the exact same 3500-token budget and zero
extra LLM forward passes.
"""
import numpy as np

from research.visual_memory import c39_links, c44_design, c56_design

SEED = 57
BUDGET = 3500
CORE_BUDGET = 2220
KEYFRAMES = 32
PER_KEYFRAME = 40
ALPHA = 0.65
BLIND_PROMPT = "Identify the people and events in this video."

PRIMARY = "fg_anchor_assoc"
CONTROLS = ("stc", "query_single", "tde65_single")
ARMS = (
    "full",
    "stc",
    "query_single",
    "tde65_single",
    "fg_single",
    "fg_bg_assoc",
    "fg_excl_assoc",
    "fg_anchor_assoc",
)

foreground_plan = c56_design.foreground_plan
bilateral_choose = c56_design.bilateral_choose


def masks(plan, qid: str) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Build all 8 C57 visual token masks from the frozen visual plan and question id."""
    sim = np.asarray(plan["sim"], dtype=float)
    fg_sim = np.asarray(plan["fg_sim"], dtype=float)
    priority = np.asarray(plan["priority"], dtype=float)
    fg_priority = np.asarray(plan["fg_priority"], dtype=float)
    core = np.asarray(plan["core"])
    stc = np.asarray(plan["stc"])
    s_q = np.asarray(plan["salience"][qid], dtype=float)
    s_b = np.asarray(plan["salience"]["blind"], dtype=float)
    width = len(priority) // 256

    if len(fg_priority) != len(priority):
        raise ValueError("priority and fg_priority length mismatch")

    reps_bg = c39_links.medoids(sim)
    s_0 = c44_design.deconfound_salience(s_q, s_b, alpha=0.0)
    s_65 = c44_design.deconfound_salience(s_q, s_b, alpha=ALPHA)

    q_order = reps_bg[np.argsort(-s_0[reps_bg], kind="stable")]
    tde_order = reps_bg[np.argsort(-s_65[reps_bg], kind="stable")]

    bg_sel = bilateral_choose(sim, s_65, reps_bg)
    fg_sel = bilateral_choose(fg_sim, s_65, reps_bg)

    keys = {
        "query_single": list(map(int, q_order[:KEYFRAMES])),
        "tde65_single": list(map(int, tde_order[:KEYFRAMES])),
        "fg_single": list(map(int, fg_sel["single"])),
        "fg_bg_assoc": list(map(int, bg_sel["ours"])),
        "fg_excl_assoc": list(map(int, fg_sel["ours"])),
        "fg_anchor_assoc": list(map(int, fg_sel["matched"])),
    }

    result = {
        "full": np.arange(len(priority)),
        "stc": stc,
    }
    for name, klist in keys.items():
        if len(set(klist)) != KEYFRAMES:
            raise ValueError("Duplicate keyframe in " + name)
        prio = priority if name in ("query_single", "tde65_single") else fg_priority
        result[name] = c44_design._pack(klist, core, width, prio)

    if set(keys["fg_single"]) - set(keys["fg_excl_assoc"]) != set(keys["fg_single"]) - set(keys["fg_anchor_assoc"]):
        raise ValueError("Deletion set mismatch between fg_excl_assoc and fg_anchor_assoc")

    for name, idx in result.items():
        if (
            not np.all(np.diff(idx) > 0)
            or idx[0] < 0
            or idx[-1] >= len(priority)
            or (name != "full" and len(idx) != BUDGET)
        ):
            raise ValueError("Invalid grid selection " + name)
    return result, keys
