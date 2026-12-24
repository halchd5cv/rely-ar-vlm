"""C71: fine-grained visual-readout phase-transition scan across layers 8..14.

Directly tests the hypothesis raised by C70 (where L=7 scored 44.49% and L=14 jumped to
59.51% with <=0.43 pp difference between FastV, causal_tok, and causal_fg):
  At every single layer L in {8, 9, 10, 11, 12, 13, 14}, compare:
    - drop_all_L{L}:  0 visual tokens retained after layer L (100% visual KV eviction)
    - random512_L{L}: 512 deterministic random visual tokens retained
    - fastv512_L{L}:  512 top raw last-token post-mRoPE attention visual tokens retained
"""
import hashlib

import numpy as np

from research.visual_memory import c64_design

SEED = 71
BUDGET = 512
SCAN_LAYERS = (8, 9, 10, 11, 12, 13, 14)
VARIANTS = ("drop_all", "random512", "fastv512")

ARMS = (
    "full",
    *(f"{v}_L{layer}" for layer in SCAN_LAYERS for v in VARIANTS),
)

credit = c64_design.credit


def deterministic_random_indices(
    n_vis: int,
    budget: int = BUDGET,
    key: str = "",
    seed: int = SEED,
) -> np.ndarray:
    """Draw a deterministic sorted subset of size budget from [0, n_vis)."""
    if n_vis < budget or budget <= 0:
        raise ValueError(f"Invalid n_vis={n_vis}, budget={budget}")
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    rng_seed = int.from_bytes(digest[:4], byteorder="little", signed=False)
    rng = np.random.default_rng(rng_seed)
    return np.sort(rng.choice(n_vis, size=budget, replace=False)).astype(np.int64)


def select_layer_indices(
    q_tok_attn: np.ndarray,
    key: str,
    budget: int = BUDGET,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """Return drop_all (0), random512 (512), and fastv512 (512) visual indices for one layer."""
    q_arr = np.asarray(q_tok_attn, dtype=np.float64)
    if q_arr.ndim != 1 or len(q_arr) < budget:
        raise ValueError(f"Expected 1D attention with len >= {budget}, got shape {q_arr.shape}")
    if not np.isfinite(q_arr).all():
        raise ValueError("Non-finite token attention")
    if float(q_arr.min()) < -1e-12:
        raise ValueError("Negative token attention")

    q_pos = np.maximum(q_arr, 0.0)
    n_vis = len(q_pos)
    out = {
        "drop_all": np.empty(0, dtype=np.int64),
        "random512": deterministic_random_indices(n_vis, budget=budget, key=key, seed=seed),
        "fastv512": np.sort(np.argsort(-q_pos, kind="stable")[:budget]).astype(np.int64),
    }
    for name, idx in out.items():
        expected = 0 if name == "drop_all" else budget
        if len(idx) != expected:
            raise ValueError(f"Expected {expected} indices for {name}, got {len(idx)}")
        if expected > 0 and (
            not np.all(np.diff(idx) > 0) or int(idx[0]) < 0 or int(idx[-1]) >= n_vis
        ):
            raise ValueError(f"Invalid indices for {name}")
    return out
