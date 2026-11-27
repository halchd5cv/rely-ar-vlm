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


def synthesize_context_background(size, rng, donor_images=None):
    """Create a realistic cluttered background (donor crop/blur or multi-scale procedural scene)."""
    w, h = size
    if donor_images and rng.random() < 0.70:
        donor = donor_images[int(rng.integers(0, len(donor_images)))]
        dw, dh = donor.size
        crop_scale = float(rng.uniform(0.45, 0.95))
        cw, ch = max(16, int(dw * crop_scale)), max(16, int(dh * crop_scale))
        x0 = int(rng.integers(0, max(1, dw - cw + 1)))
        y0 = int(rng.integers(0, max(1, dh - ch + 1)))
        bg = donor.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.BILINEAR)
        if rng.random() < 0.5:
            bg = bg.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(1.0, 3.5))))
        arr = np.asarray(bg, dtype=np.float32)
        arr = np.clip(arr * float(rng.uniform(0.75, 1.2)) + float(rng.uniform(-18, 18)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    # Procedural multi-band indoor/outdoor/skin-tone scene texture
    palettes = [
        ([180, 145, 120], [110, 85, 70]),   # warm skin / wood indoor
        ([95, 105, 115], [160, 165, 170]),  # asphalt / urban concrete
        ([70, 105, 65], [135, 165, 120]),   # outdoor foliage / park
        ([55, 65, 85], [120, 130, 150]),    # dark indoor / denim studio
    ]
    c1, c2 = palettes[int(rng.integers(0, len(palettes)))]
    gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    mix = 0.5 * gx + 0.5 * gy if rng.random() < 0.5 else gx
    base = (1.0 - mix) * np.array(c1, dtype=np.float32) + mix * np.array(c2, dtype=np.float32)
    noise = rng.normal(0.0, 18.0, size=(max(8, h // 8), max(8, w // 8), 3)).astype(np.float32)
    noise_img = Image.fromarray(np.clip(128.0 + noise, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
    arr = np.clip(base + (np.asarray(noise_img, dtype=np.float32) - 128.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def compose_counterfactual_context(image, mask_fn=salient_mask, rng=None, donor_images=None, canvas_size=224):
    """Build counterfactual cluttered pair (x_ccc, x_bg) by compositing foreground onto random context.

    Simulates real-world context domain shifts (background clutter + smaller product scale + off-center placement)
    so L_inv distills genuine context invariance into the 1-view adapter.
    """
    rng = rng if rng is not None else np.random.default_rng()
    rgb = opaque_image(image)
    arr = np.asarray(rgb, dtype=np.uint8)
    mask = np.asarray(mask_fn(rgb), dtype=bool)
    area = float(mask.mean())
    bg = synthesize_context_background((canvas_size, canvas_size), rng, donor_images=donor_images)
    if not (0.015 <= area <= 0.92):
        return rgb.resize((canvas_size, canvas_size), Image.Resampling.BICUBIC), bg

    ys, xs = np.where(mask)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    fg_crop = Image.fromarray(arr[y0:y1, x0:x1])
    mask_crop = Image.fromarray((mask[y0:y1, x0:x1].astype(np.uint8)) * 255)

    # Scale product to 38%-82% of canvas and place with random offset
    scale = float(rng.uniform(0.38, 0.82))
    fw, fh = fg_crop.size
    ratio = min((canvas_size * scale) / max(fw, 1), (canvas_size * scale) / max(fh, 1))
    nw, nh = max(12, int(fw * ratio)), max(12, int(fh * ratio))
    fg_resized = fg_crop.resize((nw, nh), Image.Resampling.BICUBIC)
    mask_resized = mask_crop.resize((nw, nh), Image.Resampling.BILINEAR)

    ox = int(rng.integers(0, max(1, canvas_size - nw + 1)))
    oy = int(rng.integers(0, max(1, canvas_size - nh + 1)))
    ccc = bg.copy()
    ccc.paste(fg_resized, (ox, oy), mask=mask_resized)
    return ccc, bg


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
