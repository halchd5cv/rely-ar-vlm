"""C65: 512-token core share vs keyframe-granularity allocation sweep on Video-MME dev32.

Tests whether reallocating the fixed 512-token budget from heavy per-keyframe
packing (k=8, p=32) toward broader temporal coverage (higher core share or more
keyframes with fewer tokens each) improves TDE65 accuracy over stc_512.
"""
import numpy as np

from research.visual_memory import c39_links, c44_design, c64_design

SEED = 65
BUDGET = 512
ALPHA = 0.65
BLIND_PROMPT = "Identify the people and events in this video."

# arm -> (core_budget, keyframes, per_keyframe, alpha); core + k * p == 512
ALLOC_SPECS = {
    "query_c256_k8_p32": (256, 8, 32, 0.0),
    "tde65_c256_k8_p32": (256, 8, 32, 0.65),
    "tde65_c256_k16_p16": (256, 16, 16, 0.65),
    "tde65_c256_k32_p8": (256, 32, 8, 0.65),
    "tde65_c384_k8_p16": (384, 8, 16, 0.65),
    "tde65_c384_k16_p8": (384, 16, 8, 0.65),
    "tde65_c0_k32_p16": (0, 32, 16, 0.65),
    "tde65_c0_k16_p32": (0, 16, 32, 0.65),
}
TDE_ARMS = tuple(name for name in ALLOC_SPECS if name.startswith("tde65_"))
ARMS = ("full", "uniform_512", "stc_512", *ALLOC_SPECS)

credit = c64_design.credit


def masks(plan: dict, qid: str) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    """Build all 11 C65 masks at B=512 from the frozen visual plan and question id."""
    sim = np.asarray(plan["sim"], dtype=float)
    priority = np.asarray(plan["priority"], dtype=float)
    width = len(priority) // 256
    s_q = np.asarray(plan["salience"][qid], dtype=float)
    s_b = np.asarray(plan["salience"]["blind"], dtype=float)

    reps = c39_links.medoids(sim)
    s_by_alpha = {
        0.0: c44_design.deconfound_salience(s_q, s_b, alpha=0.0),
        ALPHA: c44_design.deconfound_salience(s_q, s_b, alpha=ALPHA),
    }
    order_by_alpha = {
        a: reps[np.argsort(-s[reps], kind="stable")] for a, s in s_by_alpha.items()
    }

    result = {
        "full": np.arange(len(priority), dtype=np.int64),
        "uniform_512": np.asarray(plan["uniform_512"], dtype=np.int64),
        "stc_512": np.asarray(plan["stc_512"], dtype=np.int64),
    }
    keys = {}

    for name, (core_b, k, per_k, alpha) in ALLOC_SPECS.items():
        if core_b + k * per_k != BUDGET:
            raise ValueError(f"Invalid ALLOC_SPECS for {name}")
        core = np.asarray(plan["cores"][str(core_b)], dtype=np.int64)
        if len(core) != core_b:
            raise ValueError(f"Expected core length {core_b} for {name}, got {len(core)}")
        klist = list(map(int, order_by_alpha[alpha][:k]))
        if len(set(klist)) != k:
            raise ValueError(f"Duplicate keyframe in {name}")
        keys[name] = klist
        result[name] = c64_design.pack_budget(klist, core, width, priority, per_k).astype(np.int64, copy=False)

    for name, idx in result.items():
        expected = len(priority) if name == "full" else BUDGET
        if (
            len(idx) != expected
            or not np.all(np.diff(idx) > 0)
            or int(idx[0]) < 0
            or int(idx[-1]) >= len(priority)
        ):
            raise ValueError(f"Invalid mask for {name}")
    return result, keys
