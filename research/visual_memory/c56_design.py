"""C56: Foreground entity association + bilateral incumbent-protected gate + pre-screening ablation.

Fixes three structural bottlenecks identified in C45 under the exact same 3500-token budget
and zero extra LLM forward passes:
  1. Spatio-temporal foreground novelty priority (replaces reversed +cos(x, frame_mean) packing):
       nu(t, u) = 1 - 0.5 * <x_{t,u}, mu_t> - 0.5 * <x_{t,u}, mu_vid>
  2. Static-background-orthogonalized foreground frame similarity:
       r_{t,u} = x_{t,u} - <x_{t,u}, mu_vid> * mu_vid  for top-M novel patches u in grid t
       f_tilde_t = normalize(mean_u r_{t,u}),  S_fg(a, b) = <f_tilde_a, f_tilde_b>
  3. Bilateral incumbent-protected exclusive-link gate:
       Protects incumbents in single[16:32] that already hold an exclusive distant link
       to any anchor, ranks outside exclusive nominees by D(a, j) = S(a, j) - max_{b != a} S(b, j),
       and evicts only unprotected incumbents from lowest salience upward.
"""
import numpy as np

from research.visual_memory import c39_links, c44_design, c45_design

SEED = 56
ALPHA = 0.65
FG_TOP_M = 16

BASE = ("full", "stc", "query_single", "c43_ours", "tde65_single", "tde65_ours", "tde65_matched")
NEW_ARMS = ("fg_single", "c56_bg_ours", "c56_ours", "c56_matched", "c56_fgmed_ours")
ARMS = (*BASE, *NEW_ARMS)
PRIMARY = "c56_ours"
CONTROL = "c56_matched"


def _normalize(arr: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    return arr / np.maximum(norms, eps)


def foreground_plan(features: np.ndarray) -> tuple[list[float], list[list[float]]]:
    """Compute spatio-temporal foreground novelty priority and orthogonalized foreground similarity.

    Args:
        features: Unit-normalized visual token embeddings of shape (256, width, d).
    Returns:
        (fg_priority, fg_sim): flat novelty array (256 * width,) and similarity matrix (256, 256).
    """
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] != 256 or x.shape[1] < 50:
        raise ValueError(f"Expected (256, width>=50, d) features, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite visual features")

    width = x.shape[1]
    mu_spat = _normalize(x.mean(axis=1))                      # (256, d)
    mu_vid = _normalize(x.reshape(-1, x.shape[2]).mean(axis=0, keepdims=True))  # (1, d)

    cos_spat = (x * mu_spat[:, None, :]).sum(axis=-1)         # (256, width)
    cos_vid = (x * mu_vid[None, :, :]).sum(axis=-1)           # (256, width)
    nu = 1.0 - 0.5 * cos_spat - 0.5 * cos_vid                 # (256, width)

    m = min(FG_TOP_M, width)
    top_idx = np.argsort(-nu, axis=1, kind="stable")[:, :m]   # (256, m)
    fg_tokens = np.take_along_axis(x, top_idx[:, :, None], axis=1)  # (256, m, d)

    # Remove static video-mean component so cross-grid matching tracks foreground entities.
    proj = (fg_tokens * mu_vid[:, None, :]).sum(axis=-1, keepdims=True)
    fg_res = fg_tokens - proj * mu_vid[:, None, :]
    fg_unit = _normalize(fg_res.mean(axis=1))                 # (256, d)

    fg_sim = np.clip((fg_unit @ fg_unit.T).astype(float), -1.0, 1.0)
    np.fill_diagonal(fg_sim, 1.0)
    fg_priority = nu.astype(float).ravel()

    if not np.isfinite(fg_priority).all() or not np.isfinite(fg_sim).all():
        raise ValueError("Non-finite foreground plan")
    return fg_priority.tolist(), fg_sim.tolist()


def bilateral_choose(sim: np.ndarray, salience: np.ndarray, reps: np.ndarray, *, bridge=False) -> dict[str, list[int]]:
    """Select 32 keyframes using bilateral incumbent-protected exclusive-link gating."""
    sim = np.asarray(sim, dtype=float)
    salience = np.asarray(salience, dtype=float)
    reps = np.asarray(reps, dtype=int)

    order = reps[np.argsort(-salience[reps], kind="stable")]
    anchors = list(map(int, order[:16]))
    single = list(map(int, order[16:32]))
    rest = list(map(int, order[16:]))

    # Sequential greedy distant non-duplicate partner nomination (same rule as C43-C45).
    partners = []
    for a in anchors:
        free = [j for j in rest if j not in partners]
        distant = [j for j in free if abs(j - a) >= 12]
        if not distant:
            raise ValueError("No distant candidate")
        cands = [j for j in distant if sim[a, j] < 0.98] or distant
        partners.append(max(cands, key=lambda j: sim[a, j]))

    aff = sim[np.ix_(anchors, partners)]
    own = aff[np.arange(16), np.arange(16)].copy()
    masked = aff.copy()
    masked[np.arange(16), np.arange(16)] = -np.inf
    d_nom = own - masked.max(axis=0)

    # Protect incumbents that already are exclusive nominees OR hold an exclusive distant link.
    protected = {partners[r] for r in range(16) if d_nom[r] > 0 and partners[r] in single}
    inc_aff = sim[np.ix_(anchors, single)]
    for col, s in enumerate(single):
        valid = [r for r, a in enumerate(anchors) if abs(s - a) >= 12 and sim[a, s] < 0.98]
        if valid:
            best_r = max(valid, key=lambda r: inc_aff[r, col])
            best_other = max(inc_aff[q, col] for q in range(16) if q != best_r)
            if inc_aff[best_r, col] - best_other > 0:
                protected.add(s)

    out_excl = [(float(d_nom[r]), partners[r]) for r in range(16) if d_nom[r] > 0 and partners[r] not in single]
    out_excl.sort(key=lambda pair: -pair[0])

    evictable = [s for s in reversed(single) if s not in protected]
    k = min(len(out_excl), len(evictable))
    admitted = [out_excl[i][1] for i in range(k)]
    dropped = set(evictable[:k])
    kept = [s for s in single if s not in dropped]

    out_raw = [j for j in partners if j not in single]
    result = dict(
        single=anchors + single,
        ours=anchors + admitted + kept,
        matched=anchors + out_raw[:k] + kept,
    )
    if bridge:
        eligible = {j for _, j in out_excl}
        result["bridge"] = anchors + [j for j in out_raw if j in eligible][:k] + kept
    return result


def masks(plan, qid: str) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Build all 12 C56 masks (7 C45 BASE + 5 C56 orthogonal ablation arms)."""
    old_masks, old_keys = c45_design.masks(plan, qid)
    result = {k: old_masks[k] for k in BASE}
    keys = {k: old_keys[k] for k in BASE if k in old_keys}

    sim = np.asarray(plan["sim"], dtype=float)
    fg_sim = np.asarray(plan["fg_sim"], dtype=float)
    fg_priority = np.asarray(plan["fg_priority"], dtype=float)
    core = np.asarray(plan["core"])
    width = len(fg_priority) // 256

    s_65 = c44_design.deconfound_salience(plan["salience"][qid], plan["salience"]["blind"], alpha=ALPHA)
    reps_bg = c39_links.medoids(sim)
    reps_fg = c39_links.medoids(fg_sim)

    bg_sel = bilateral_choose(sim, s_65, reps_bg)
    fg_sel = bilateral_choose(fg_sim, s_65, reps_bg)
    fgmed_sel = bilateral_choose(fg_sim, s_65, reps_fg)

    new_keys = {
        "fg_single": fg_sel["single"],
        "c56_bg_ours": bg_sel["ours"],
        "c56_ours": fg_sel["ours"],
        "c56_matched": fg_sel["matched"],
        "c56_fgmed_ours": fgmed_sel["ours"],
    }
    for name, klist in new_keys.items():
        if len(set(klist)) != 32:
            raise ValueError("Duplicate keyframe in " + name)
        keys[name] = klist
        result[name] = c44_design._pack(klist, core, width, fg_priority)

    if set(keys["fg_single"]) - set(keys["c56_ours"]) != set(keys["fg_single"]) - set(keys["c56_matched"]):
        raise ValueError("Deletion set mismatch between c56_ours and c56_matched")

    for name, idx in result.items():
        if (
            not np.all(np.diff(idx) > 0)
            or idx[0] < 0
            or idx[-1] >= len(fg_priority)
            or (name != "full" and len(idx) != 3500)
        ):
            raise ValueError("Invalid grid selection " + name)
    return result, keys
