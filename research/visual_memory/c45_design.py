"""C45: TDE partial counterfactual deconfounding on original medoids (zero extra forwards).

Motivation from C44 official manual blind review (128 questions, 628 unique responses):
- Full subtraction (alpha=1.0) + bounded medoids (cap8) strongly purified dual-window hits:
  both=1 conditional accuracy jumped from 39.39% (c43_ours) / 30.77% (query_single)
  to 55.88% (cap8_deconf_ours).
- However, alpha=1.0 over-subtracted generic visual/context priors on missed questions
  (both=0 dropped from 33.33% to 25.27%), and cap8 disrupted the original medoid pool.

Formulation (TDE-style partial counterfactual subtraction, keeping c39_links.medoids):
    Delta_s_alpha(t) = s(t | q) - alpha * s(t | blind),   alpha in {0.50, 0.65}
Offline replay on C44 saved plans (128 items) showed:
- alpha=0.50: single=32, pair=36, ours=38 (lost=3), matched=32, J(c43_ok)=0.789
- alpha=0.65: single=28, pair=37, ours=38 (lost=1), matched=31, J(c43_ok)=0.708
Both outperform alpha=0.00 (ours=34) and alpha=1.00 (ours=34, matched=34) on ours-vs-matched
dual-window separation while keeping >70% overlap with C43's strong both=0 fallback.
"""
import numpy as np
from research.visual_memory import c39_links, c44_design

REF_ARMS = ("full", "stc", "query_single", "c43_ours")
TDE50_ARMS = ("tde50_single", "tde50_pair", "tde50_ours", "tde50_matched")
TDE65_ARMS = ("tde65_single", "tde65_ours", "tde65_matched")
ARMS = (*REF_ARMS, *TDE50_ARMS, *TDE65_ARMS)


def masks(plan, qid: str):
    """Build all 11 C45 visual token masks using frozen visual plan & question id."""
    sim = np.asarray(plan["sim"], dtype=float)
    priority = np.asarray(plan["priority"])
    width = len(priority) // 256
    core = np.asarray(plan["core"])
    s_q = np.asarray(plan["salience"][qid], dtype=float)
    s_b = np.asarray(plan["salience"]["blind"], dtype=float)

    reps = c39_links.medoids(sim)
    s_50 = c44_design.deconfound_salience(s_q, s_b, alpha=0.50)
    s_65 = c44_design.deconfound_salience(s_q, s_b, alpha=0.65)

    sel_raw = c44_design._select_keys(sim, s_q, reps)
    sel_50 = c44_design._select_keys(sim, s_50, reps)
    sel_65 = c44_design._select_keys(sim, s_65, reps)

    keys = {
        "query_single": sel_raw["single"],
        "c43_ours": sel_raw["ours"],
        "tde50_single": sel_50["single"],
        "tde50_pair": sel_50["pair"],
        "tde50_ours": sel_50["ours"],
        "tde50_matched": sel_50["matched"],
        "tde65_single": sel_65["single"],
        "tde65_ours": sel_65["ours"],
        "tde65_matched": sel_65["matched"],
    }

    result = {
        "full": np.arange(len(priority)),
        "stc": np.asarray(plan["stc"]),
    }
    for name, klist in keys.items():
        if len(set(klist)) != 32:
            raise ValueError("Duplicate keyframe in " + name)
        result[name] = c44_design._pack(klist, core, width, priority)

    for name, idx in result.items():
        if (
            not np.all(np.diff(idx) > 0)
            or idx[0] < 0
            or idx[-1] >= len(priority)
            or (name != "full" and len(idx) != 3500)
        ):
            raise ValueError("Invalid grid selection " + name)
    return result, keys
