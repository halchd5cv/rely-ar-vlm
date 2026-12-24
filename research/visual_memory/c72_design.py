"""C72: upper-curve visual-readout phase-transition scan (L in {14, 15, 16, 17, 18, 20}).

Extends C71 upward with L=14 as exact parity anchor (including random512_L14 via C71's seed)
to complete the full L=8..20 phase-transition S-curve and locate the statistically lossless
eviction layer for both B=0 (100% visual KV eviction) and B=512 (FastV / random).
"""
from research.visual_memory import c71_design

SEED = 72
BUDGET = 512
SCAN_LAYERS = (14, 15, 16, 17, 18, 20)
VARIANTS = c71_design.VARIANTS

ARMS = (
    "full",
    *(f"{v}_L{layer}" for layer in SCAN_LAYERS for v in VARIANTS),
)

credit = c71_design.credit
select_layer_indices = c71_design.select_layer_indices
