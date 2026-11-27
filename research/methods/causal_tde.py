"""Training-Free Counterfactual Causal TDE (Total Direct Effect) for Open-Set Product VLM.

Structural Causal Model (SCM):
    Y -> X_fg -> Z   (direct causal path from product category to foreground appearance)
    C -> X_ctx -> Z  (confounding path from background/human context C)
    C <-> Y          (spurious correlation between wearing context and category)

Given saliency mask M from u2netp.onnx, we construct:
    1. x_full : original opaque RGB image
    2. x_fg   : foreground-intervened crop with neutral studio fill (cuts C -> X_ctx)
    3. x_ctx  : counterfactual context-only image with foreground erased (estimates C bias)

Counterfactual TDE logits:
    z_TDE(x) = alpha * z(x_fg) + (1 - alpha) * z(x_full) - beta * z_tilde(x_ctx)
where z(v) = logit_scale * cos(E_v(v), E_t) and z_tilde(x_ctx) = z(x_ctx) - mean(z(x_ctx)).
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from product_vision import MODEL_DIR, PROMPTS, ProductClassifier, opaque_image, salient_mask, unit


@dataclass(frozen=True)
class CausalTDEConfig:
    alpha: float = 0.65
    beta: float = 0.35
    logit_scale: float = 100.0
    min_fg_area: float = 0.015
    max_fg_area: float = 0.92
    center_context: bool = True
    pad_ratio: float = 0.08


def extract_three_views(image, mask_fn=salient_mask, min_area=0.015, max_area=0.92, pad_ratio=0.08):
    """Build (x_full, x_fg, x_ctx, fg_reliable, fg_area) from a PIL Image."""
    rgb = opaque_image(image)
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]

    mask = np.asarray(mask_fn(rgb), dtype=bool)
    area = float(mask.mean())
    if not (min_area <= area <= max_area):
        return rgb, rgb, rgb, False, area

    # Neutral studio fill color from outer border median (avoids harsh artificial edges)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    fill_color = np.median(border, axis=0).astype(np.uint8)

    # 1. Foreground-intervened view x_fg: mask out context + tight crop around product
    fg_arr = np.where(mask[:, :, None], arr, fill_color[None, None, :])
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_y = max(4, int((y1 - y0) * pad_ratio))
    pad_x = max(4, int((x1 - x0) * pad_ratio))
    fg_crop = fg_arr[max(0, y0 - pad_y):min(h, y1 + pad_y), max(0, x0 - pad_x):min(w, x1 + pad_x)]
    fg_img = Image.fromarray(fg_crop)

    # 2. Counterfactual context-only view x_ctx: erase foreground with blurred/neutral fill
    blurred = np.asarray(rgb.filter(ImageFilter.GaussianBlur(radius=max(6, min(h, w) // 20))), dtype=np.uint8)
    ctx_fill = ((blurred.astype(np.int16) + fill_color.astype(np.int16)[None, None, :]) // 2).astype(np.uint8)
    ctx_arr = np.where(mask[:, :, None], ctx_fill, arr)
    ctx_img = Image.fromarray(ctx_arr)

    return rgb, fg_img, ctx_img, True, area


def compute_tde_logits(cos_full, cos_fg, cos_ctx, fg_reliable, config=CausalTDEConfig()):
    """Compute counterfactual TDE logits from per-view cosine similarity vectors."""
    z_full = config.logit_scale * np.asarray(cos_full, dtype=np.float64)
    if not fg_reliable:
        return z_full
    z_fg = config.logit_scale * np.asarray(cos_fg, dtype=np.float64)
    z_ctx = config.logit_scale * np.asarray(cos_ctx, dtype=np.float64)
    if config.center_context:
        z_ctx = z_ctx - float(np.mean(z_ctx))
    return config.alpha * z_fg + (1.0 - config.alpha) * z_full - config.beta * z_ctx


class CausalTDEExtractor:
    """Extracts 3-view CLIP embeddings and cosine similarities using ONNXRuntime."""

    def __init__(self, classifier=None, mask_fn=salient_mask):
        self.classifier = classifier if classifier is not None else ProductClassifier(MODEL_DIR)
        self.mask_fn = mask_fn
        self.categories = list(PROMPTS)
        self._offsets = np.cumsum([0] + [len(items) for items in PROMPTS.values()])

    def encode_embedding(self, rgb_image):
        """Return L2-normalized 512-d CLIP image embedding for an RGB PIL image."""
        from PIL import ImageOps
        self.classifier.load()
        padding = tuple(int(x) for x in np.median(np.asarray(rgb_image.resize((16, 16)))[[0, -1]], axis=(0, 1)))
        square = ImageOps.pad(rgb_image, (224, 224), method=Image.Resampling.BICUBIC, color=padding)
        pixels = np.asarray(square).astype(np.float32) / 255.0
        pixels = (pixels - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
        vec = self.classifier.vision.run(
            ["image_embeds"], {"pixel_values": pixels.transpose(2, 0, 1)[None].astype(np.float32)}
        )[0]
        return unit(vec)[0]

    def cos_from_embedding(self, emb):
        """Compute max cosine similarity per category group from a normalized visual embedding."""
        self.classifier.load()
        sims = (np.asarray(emb, dtype=np.float32)[None, :] @ self.classifier.text.T)[0]
        return np.maximum.reduceat(sims, self._offsets[:-1])

    def extract(self, image, config=CausalTDEConfig()):
        """Run 3-view extraction and return raw cosine vectors, embeddings, and TDE logits."""
        rgb, fg_img, ctx_img, reliable, area = extract_three_views(
            image, mask_fn=self.mask_fn, min_area=config.min_fg_area, max_area=config.max_fg_area, pad_ratio=config.pad_ratio
        )
        emb_full = self.encode_embedding(rgb)
        cos_full = self.cos_from_embedding(emb_full)
        if reliable:
            emb_fg = self.encode_embedding(fg_img)
            cos_fg = self.cos_from_embedding(emb_fg)
            emb_ctx = self.encode_embedding(ctx_img)
            cos_ctx = self.cos_from_embedding(emb_ctx)
        else:
            emb_fg = emb_full
            cos_fg = cos_full
            cos_ctx = np.zeros_like(cos_full)

        z_tde = compute_tde_logits(cos_full, cos_fg, cos_ctx, reliable, config=config)
        return {
            "categories": self.categories,
            "cos_full": cos_full,
            "cos_fg": cos_fg,
            "cos_ctx": cos_ctx,
            "z_tde": z_tde,
            "fg_reliable": reliable,
            "fg_area": area,
            "emb_full": emb_full,
            "emb_fg": emb_fg,
        }
