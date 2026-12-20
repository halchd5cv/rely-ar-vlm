"""C44: Length-bounded keyframe pooling + prompt-deconfounded salience selection.

Mathematical formulation (zero extra VLM forward passes over C43):
1. Bounded adjacent merging (`bounded_medoids`, max segment length L=8):
   Prevent static background shots from absorbing >8 consecutive grids and
   starving brief evidence segments from the 64-representative candidate pool.
2. Prompt-deconfounded salience (causal subtraction of generic prompt prior):
       Delta_s(t) = s(t | q) - alpha * s(t | blind)
   In C43's 128 questions, Pearson corr(s_q, s_blind) has mean=0.8859, median=0.9136.
   Subtracting the shared blind-prompt score suppresses generic visual/position bias
   and isolates question-specific temporal relevance before anchor/partner selection.
3. Selective exclusivity gating (inherited from C43):
       d(a, j) = cos(a, j) - max_{b in A, b != a} cos(b, j) > 0
"""
import numpy as np
from research.visual_memory import c39_links, c43_design

REF_ARMS = ("full", "stc", "query_single", "query_pair", "c43_ours")
ABLATION_ARMS = (
    "deconf_ours",
    "cap8_ours",
    "cap8_deconf_single",
    "cap8_deconf_pair",
    "cap8_deconf_ours",
    "cap8_deconf_matched",
)
ARMS = (*REF_ARMS, *ABLATION_ARMS)


def bounded_medoids(sim: np.ndarray, k_segments: int = 64, max_len: int = 8) -> np.ndarray:
    """Merge adjacent grids into k_segments blocks with soft max_len cap, pick block medoid."""
    n = sim.shape[0]
    blocks = [[i] for i in range(n)]
    edges = np.diag(sim, 1)
    for edge in np.argsort(-edges, kind="stable"):
        if len(blocks) <= k_segments:
            break
        j = next(i for i, g in enumerate(blocks) if g[-1] == edge)
        if len(blocks[j]) + len(blocks[j + 1]) <= max_len:
            blocks[j : j + 2] = [blocks[j] + blocks[j + 1]]
    while len(blocks) > k_segments:
        j = min(
            range(len(blocks) - 1),
            key=lambda i: (len(blocks[i]) + len(blocks[i + 1]), -sim[blocks[i][-1], blocks[i + 1][0]]),
        )
        blocks[j : j + 2] = [blocks[j] + blocks[j + 1]]
    return np.array([g[int(sim[np.ix_(g, g)].sum(1).argmax())] for g in blocks])


def deconfound_salience(s_query: np.ndarray, s_blind: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Subtract blind-prompt prior bias: Delta_s = s_query - alpha * s_blind."""
    return np.asarray(s_query, dtype=float) - float(alpha) * np.asarray(s_blind, dtype=float)


def _select_keys(sim: np.ndarray, salience: np.ndarray, reps: np.ndarray):
    order = reps[np.argsort(-salience[reps], kind="stable")]
    anchors = list(map(int, order[:16]))
    single_tail = list(map(int, order[16:32]))
    partners = []
    for anchor in anchors:
        free = [int(j) for j in order[16:] if j not in partners]
        distant = [j for j in free if abs(j - anchor) >= 12]
        if not distant:
            raise ValueError("No distant candidate")
        cands = [j for j in distant if sim[anchor, j] < 0.98] or distant
        partners.append(max(cands, key=lambda j: sim[anchor, j]))
    tails = c43_design.choose(sim, anchors, np.array(single_tail), np.array(partners))
    return dict(
        single=anchors + single_tail,
        pair=anchors + partners,
        ours=anchors + tails["ours"],
        matched=anchors + tails["matched"],
    )


def _pack(keys, core: np.ndarray, width: int, priority: np.ndarray) -> np.ndarray:
    pieces = [core]
    for t in keys:
        free = np.setdiff1d(np.arange(t * width, (t + 1) * width), core)
        if len(free) < 40:
            raise ValueError(f"Insufficient grid capacity at grid {t}: {len(free)}")
        pieces.append(free[np.argsort(-priority[free], kind="stable")[:40]])
    return np.sort(np.concatenate(pieces))


def masks(plan, qid: str, alpha: float = 1.0, max_len: int = 8):
    """Build all 11 C44 visual token masks using only frozen visual plan & question id."""
    sim = np.asarray(plan["sim"], dtype=float)
    priority = np.asarray(plan["priority"])
    width = len(priority) // 256
    core = np.asarray(plan["core"])
    s_q = np.asarray(plan["salience"][qid], dtype=float)
    s_b = np.asarray(plan["salience"]["blind"], dtype=float)
    s_deconf = deconfound_salience(s_q, s_b, alpha=alpha)

    reps_raw = c39_links.medoids(sim)
    reps_cap = bounded_medoids(sim, k_segments=64, max_len=max_len)

    sel_raw = _select_keys(sim, s_q, reps_raw)
    sel_deconf = _select_keys(sim, s_deconf, reps_raw)
    sel_cap = _select_keys(sim, s_q, reps_cap)
    sel_both = _select_keys(sim, s_deconf, reps_cap)

    keys = {
        "query_single": sel_raw["single"],
        "query_pair": sel_raw["pair"],
        "c43_ours": sel_raw["ours"],
        "deconf_ours": sel_deconf["ours"],
        "cap8_ours": sel_cap["ours"],
        "cap8_deconf_single": sel_both["single"],
        "cap8_deconf_pair": sel_both["pair"],
        "cap8_deconf_ours": sel_both["ours"],
        "cap8_deconf_matched": sel_both["matched"],
    }

    result = {
        "full": np.arange(len(priority)),
        "stc": np.asarray(plan["stc"]),
    }
    for name, klist in keys.items():
        if len(set(klist)) != 32:
            raise ValueError("Duplicate keyframe in " + name)
        result[name] = _pack(klist, core, width, priority)

    for name, idx in result.items():
        if (
            not np.all(np.diff(idx) > 0)
            or idx[0] < 0
            or idx[-1] >= len(priority)
            or (name != "full" and len(idx) != 3500)
        ):
            raise ValueError("Invalid grid selection " + name)
    return result, keys
