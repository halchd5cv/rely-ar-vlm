"""On-device server inference and material extraction from a product photograph."""
import io
from functools import lru_cache
import os
from pathlib import Path
from threading import Lock

from inference_contract import check_feature_contract, onnx_feature_contract

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.signal import find_peaks
from skimage.measure import approximate_polygon, find_contours
from skimage.morphology import convex_hull_image
from skimage.segmentation import felzenszwalb


MODEL_DIR = Path(os.getenv("RELY_MODEL_DIR", Path(__file__).resolve().parent / ".rely-models"))
PROMPTS = {
    "top": ["a t-shirt", "a shirt or blouse", "a sweater or hoodie", "a jacket or coat", "a tank top"],
    "pants": ["a pair of trousers", "a pair of denim jeans", "a pair of shorts", "a pair of leggings"],
    "shoe": ["a sneaker or running shoe", "a pair of shoes", "a boot", "a sandal or slipper", "a high heel shoe"],
    "earrings": ["a pair of earrings", "a drop earring", "stud earrings"],
    "necklace": ["a chain necklace", "a pendant necklace", "a string of pearls worn around the neck"],
    "ring": ["a finger ring", "a gemstone engagement ring", "a wedding band for a finger"],
    "glasses": ["a pair of eyeglasses", "a pair of sunglasses", "eyeglass frames"],
    "other": ["a person without a particular product", "an animal", "food or a beverage", "a landscape",
              "a room or furniture", "an electronic device", "a bag or backpack", "a bracelet or wristwatch",
              "a hat or cap", "a belt", "a skirt or dress", "a logo, drawing, or text", "a toy or sports ball",
              "an automobile or bicycle", "a book or sheet of paper", "a plant or flower", "a household object"],
}


class ModelUnavailable(Exception):
    pass


class Unrecognized(Exception):
    pass


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


class ProductClassifier:
    def __init__(self, directory, mode=None, adapter_path=None, preprocess=None, use_fp32=None):
        self.directory = Path(directory)
        self.mode = mode or os.getenv("RELY_CLASSIFIER_MODE", "zeroshot")
        self.adapter_path = adapter_path or os.getenv("RELY_ADAPTER_PATH")
        self.preprocess = preprocess
        self.use_fp32 = use_fp32
        self.adapter = None
        self.loading = Lock()
        self.vision = None

    def load(self):
        with self.loading:
            if self.vision is not None:
                return
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
                options = ort.SessionOptions()
                options.intra_op_num_threads = min(4, os.cpu_count() or 1)
                def session(name):
                    return ort.InferenceSession(str(self.directory / name), options, providers=["CPUExecutionProvider"])

                fp32_vision = self.directory / "vision_model_fp32.onnx"
                fp32_text = self.directory / "text_embeds_fp32.npy"
                want_fp32 = (self.mode == "causal_adapter") if self.use_fp32 is None else bool(self.use_fp32)
                use_fp32 = want_fp32 and fp32_vision.exists() and fp32_text.exists()

                if want_fp32 and not use_fp32:
                    raise FileNotFoundError("Requested FP32 model is incomplete")
                if use_fp32:
                    text = unit(np.load(fp32_text).astype(np.float32))
                    vision = session("vision_model_fp32.onnx")
                    preprocess = self.preprocess or "crop"
                else:
                    encoder = session("text_model_quantized.onnx")
                    tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
                    prompts = ["a photo of " + item for items in PROMPTS.values() for item in items]
                    inputs = encoder.get_inputs()
                    vectors = []
                    for start in range(0, len(prompts), 8):
                        rows = [tokens.ids for tokens in tokenizer.encode_batch(prompts[start:start + 8])]
                        size = max(len(row) for row in rows)
                        ids = np.array([row + [49407] * (size - len(row)) for row in rows], dtype=np.int64)
                        mask = (np.arange(size) < np.array([len(row) for row in rows])[:, None]).astype(np.int64)
                        feed = {"input_ids": ids, "attention_mask": mask}
                        vectors.extend(encoder.run(["text_embeds"], {spec.name: feed[spec.name] for spec in inputs})[0])
                    text = unit(np.asarray(vectors))
                    vision = session("vision_model_quantized.onnx")
                    preprocess = self.preprocess or "pad"

                adapter = None
                if self.mode == "causal_adapter":
                    if not self.adapter_path:
                        raise ValueError("Missing adapter path")
                    with np.load(self.adapter_path, allow_pickle=False) as data:
                        adapter = {k: data[k] for k in data.files}
                    hidden, dim = adapter["w1"].shape
                    if (dim != text.shape[1] or adapter["w2"].shape != (dim, hidden)
                            or adapter["b1"].shape != (hidden,) or adapter["b2"].shape != (dim,)):
                        raise ValueError("Adapter dimensions disagree with encoder")
                    for key in ("prior_src", "prior_zs"):
                        if key in adapter and adapter[key].shape != (len(PROMPTS) - 1,):
                            raise ValueError(f"Invalid class prior shape: {key}")
                contract = onnx_feature_contract(use_fp32, preprocess)
                if adapter is not None:
                    check_feature_contract(adapter, contract)
                self.text, self.adapter, self.preprocess = text, adapter, preprocess
                self.vision = vision
            except Exception as exc:
                raise ModelUnavailable("商品识别模型未就绪，请检查服务器模型安装。") from exc

    def _adapt_embedding(self, emb):
        if self.adapter is None:
            return emb
        h = np.maximum(0.0, emb @ self.adapter["w1"].T + self.adapter["b1"])
        delta = h @ self.adapter["w2"].T + self.adapter["b2"]
        scale = float(self.adapter.get("res_scale", 1.0))
        return unit(emb + scale * delta)

    def _encode_image(self, image):
        rgb = opaque_image(image)
        self.load()
        if self.preprocess == "crop":
            w0, h0 = rgb.size
            scale = 224.0 / max(1, min(w0, h0))
            resized = rgb.resize((round(w0 * scale), round(h0 * scale)), Image.Resampling.BICUBIC)
            left = (resized.width - 224) // 2
            top = (resized.height - 224) // 2
            square = resized.crop((left, top, left + 224, top + 224))
        else:
            padding = tuple(int(x) for x in np.median(np.asarray(rgb.resize((16, 16)))[[0, -1]], axis=(0, 1)))
            square = ImageOps.pad(rgb, (224, 224), method=Image.Resampling.BICUBIC, color=padding)
        pixels = np.asarray(square).astype(np.float32) / 255
        pixels = (pixels - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
        try:
            vector = self.vision.run(["image_embeds"], {"pixel_values": pixels.transpose(2, 0, 1)[None].astype(np.float32)})[0]
        except Exception as exc:
            raise ModelUnavailable("商品识别模型运行失败。") from exc
        return unit(vector)

    def _group_scores(self, emb):
        similarities = (emb @ self.text.T)[0]
        offsets = np.cumsum([0] + [len(items) for items in PROMPTS.values()])
        return np.maximum.reduceat(similarities, offsets[:-1])

    def _gla_ens_predict(self, emb_zs):
        """1-view GLA-Ens + Open-Set Knownness decision matching research/eval/eval_adapter.py."""
        categories = list(PROMPTS)
        known = [c for c in categories if c != "other"]
        known_idx = [categories.index(c) for c in known]
        other_idx = categories.index("other")

        cos_zs = self._group_scores(emb_zs)
        cos_ft = self._group_scores(self._adapt_embedding(emb_zs))
        w = self.adapter
        scale = float(w.get("logit_scale", 100.0))
        gamma_src_infer = float(w.get("gamma_src_infer", w.get("gamma_src", 0.8)))
        gamma_zs = float(w.get("gamma_zs", 0.5))
        lam_zs = float(w.get("lambda_zs", 1.0))

        z_ft_k = scale * cos_ft[known_idx]
        z_zs_k = 100.0 * cos_zs[known_idx]
        if "prior_src" in w and gamma_src_infer != 0.0:
            z_ft_k = z_ft_k - gamma_src_infer * np.log(np.clip(w["prior_src"], 1e-6, None))
        if "prior_zs" in w and gamma_zs != 0.0:
            z_zs_k = z_zs_k - gamma_zs * np.log(np.clip(w["prior_zs"], 1e-6, None))

        z_known = (z_ft_k + lam_zs * z_zs_k) / (1.0 + lam_zs)
        z_other = (scale * cos_ft[other_idx] + lam_zs * 100.0 * cos_zs[other_idx]) / (1.0 + lam_zs)

        temp = float(w.get("temperature", 1.35))
        z_cal = z_known / max(temp, 1e-6)
        shifted = z_cal - np.max(z_cal)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        msp = float(np.max(probs))
        sorted_p = np.sort(probs)
        margin = float(sorted_p[-1] - sorted_p[-2])

        e_known = float(np.max(z_cal) + np.log(np.sum(np.exp(shifted))))
        energy_temp = float(w.get("energy_temp", 1.5))
        diff = np.clip((e_known - z_other / max(temp, 1e-6)) / max(energy_temp, 1e-6), -40.0, 40.0)
        energy_prob = float(1.0 / (1.0 + np.exp(-diff)))
        w_msp = float(w.get("w_msp", 0.6))
        knownness = w_msp * msp + (1.0 - w_msp) * energy_prob

        tau_ood = float(w.get("tau_ood", 0.48))
        min_margin = float(w.get("min_margin", 0.025))
        if knownness < tau_ood or margin < min_margin:
            return None, dict(zip(known, probs.tolist())), knownness
        return known[int(np.argmax(probs))], dict(zip(known, probs.tolist())), knownness

    def __call__(self, image):
        rgb = opaque_image(image)
        if np.max(np.std(np.array(rgb.resize((32, 32))), axis=(0, 1))) < 4:
            raise Unrecognized()
        if self.mode == "causal_adapter" and self.adapter_path:
            emb_zs = self._encode_image(image)
            if self.adapter is not None:
                category, _, _ = self._gla_ens_predict(emb_zs)
                if category is None:
                    raise Unrecognized()
                return category
        scores = self.scores(image)
        winner, second = np.argsort(scores)[-2:][::-1]
        category = list(PROMPTS)[winner]
        if category == "other" or scores[winner] < 0.195 or scores[winner] - scores[second] < 0.012:
            raise Unrecognized()
        return category

    def scores(self, image):
        """Best prompt cosine similarity for each category, in PROMPTS order."""
        emb = self._adapt_embedding(self._encode_image(image))
        return self._group_scores(emb)


def read_image(upload):
    if upload is None:
        raise ValueError("请上传一张商品图片。")
    try:
        with Image.open(upload.stream) as src:
            if src.format not in {"JPEG", "PNG", "WEBP", "AVIF", "MPO"}:
                raise ValueError("请选择 JPEG、PNG、WebP 或 AVIF 图片。")
            if src.width * src.height > 24_000_000 or min(src.size) < 24:
                raise ValueError("图片尺寸不合适，请选择长宽均至少 24 像素、总像素不超过 2400 万的图片。")
            image = ImageOps.exif_transpose(src).convert("RGBA")
            image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            return image
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("图片无法读取，请重新选择。") from exc


def opaque_image(image):
    canvas = Image.new("RGB", image.size, "white")
    canvas.paste(image, mask=image.getchannel("A"))
    return canvas


@lru_cache(maxsize=1)
def segmenter():
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    return ort.InferenceSession(str(MODEL_DIR / "u2netp.onnx"), options, providers=["CPUExecutionProvider"])


def salient_mask(image):
    try:
        session = segmenter()
        square = np.asarray(image.resize((320, 320), Image.Resampling.LANCZOS)).astype(np.float32)
        square /= max(1., square.max())
        tensor = ((square - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)
        pred = session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: tensor})[0][0, 0]
        norm = (pred - pred.min()) / max(1e-6, pred.max() - pred.min())
        return np.asarray(Image.fromarray(norm).resize(image.size, Image.Resampling.BILINEAR)) > .5
    except Exception as exc:
        raise ModelUnavailable("商品轮廓模型未就绪，请检查服务器模型安装。") from exc


def foreground(image, category=None):
    small = image.copy()
    small.thumbnail((320, 320), Image.Resampling.LANCZOS)
    rgba = np.asarray(small)
    rgb = np.asarray(opaque_image(small))
    if (rgba[:, :, 3] < 64).mean() > 0.045:
        mask = rgba[:, :, 3] >= 100
    else:
        mask = salient_mask(Image.fromarray(rgb))
        if category in {"ring", "glasses", "earrings", "necklace"}:
            # Saliency often fills openings in jewelry. Recover enclosed background regions.
            border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(float)
            bg = np.median(border, axis=0)
            variation = np.percentile(np.linalg.norm(border - bg, axis=-1), 75)
            if variation < 48:
                different = np.linalg.norm(rgb.astype(float) - bg, axis=-1) > max(15., variation * 1.4)
                different = ndimage.binary_closing(different, iterations=1)
                gaps = ndimage.binary_fill_holes(different) & ~different
                mask &= ~gaps
    labelled, count = ndimage.label(mask)
    if count:
        sizes = np.bincount(labelled.ravel())
        keep = sizes >= max(8, np.max(sizes[1:]) * .035)
        keep[0] = False
        mask = keep[labelled]
    reliable = bool(.008 < mask.mean() < .94)
    if not reliable:
        # Busy backgrounds support a material estimate only. Do not emit a spurious outline.
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        h, w = mask.shape
        mask[h // 4:3 * h // 4, w // 4:3 * w // 4] = True
    ys, xs = np.where(mask)
    y, x = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    return rgb[y, x], mask[y, x], reliable


def shape_descriptor(mask, reliable):
    h, w = mask.shape
    widths = []
    for row in np.linspace(.05, .95, 9):
        xs = np.flatnonzero(mask[round(row * (h - 1))])
        widths.append(round((int(xs[-1] - xs[0]) + 1) / w, 3) if xs.size else 0)
    contours = []
    if reliable:
        for loop in find_contours(np.pad(mask, 1), .5):
            coords = approximate_polygon(loop - .5, tolerance=max(0.85, max(w, h) / 180))
            if len(coords) < 4:
                continue
            xy = np.clip(coords[:-1, ::-1] / [w, h], 0, 1)
            x, y = xy.T
            signed_area = (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
            if abs(signed_area) >= .0015:
                contours.append((abs(signed_area), {"hole": bool(signed_area < 0), "points": np.round(xy, 4).tolist()}))
    contours.sort(key=lambda pair: pair[0], reverse=True)
    return {"aspect": round(w / h, 3), "widths": widths, "contours": [item for _, item in contours[:24]], "reliable": reliable}


def image_bytes(image, size):
    image = image.copy()
    image.thumbnail(size, Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=90)
    return output.getvalue()


def color_hex(color):
    return "#" + "".join(f"{int(value):02x}" for value in color)


def lens_geometry(rgb, mask):
    # The two thickest zones of the filled silhouette locate the lenses even
    # when a temple arm extends far to one side in a three-quarter photograph.
    h, w = mask.shape
    solid = ndimage.binary_fill_holes(mask)
    distance = ndimage.distance_transform_edt(np.pad(solid, 1))[1:-1, 1:-1]
    column = distance.max(axis=0)
    peaks, _ = find_peaks(column, distance=max(1, w * .17), prominence=max(2., h * .07))
    centers = sorted(sorted(peaks, key=lambda x: column[x], reverse=True)[:2])
    if len(centers) < 2 or min(column[centers]) < h * .17:
        return {"lenses": []}
    regions = felzenszwalb(rgb, scale=65, sigma=1.2, min_size=20)
    openings, _ = ndimage.label(solid & ~mask)
    lenses = []
    rims = np.zeros_like(mask)
    for cx in centers:
        cy = np.argmax(distance[:, cx])
        opening = openings[cy, cx]
        lens = openings == opening if opening else regions == regions[cy, cx]
        radius = column[cx]
        ys, xs = np.where(lens)
        if (len(xs) < mask.size * .025 or np.ptp(xs) > w * .49 or np.ptp(ys) < h * .25
                or np.ptp(xs) < w * .09 or np.ptp(ys) > h * .94):
            return {"lenses": []}
        if not opening:
            # A highlight sometimes splits one lens into two adjacent bands.
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            neighbors = np.unique(regions[ndimage.binary_dilation(lens, iterations=2) & ~lens])
            base = np.mean(rgb[lens], axis=0)
            for label in neighbors:
                part = regions == label
                yy, xx = np.where(part)
                if (len(xx) < len(xs) * .16 or len(xx) > len(xs) * .85 or mask[part].mean() < .8
                        or abs(xx.mean() - cx) > radius * .5 or xx.min() < x0 - radius * .20
                        or xx.max() > x1 + radius * .2 or xx.max() - xx.min() < (x1 - x0) * .65
                        or yy.min() < y0 - radius * .65 or yy.max() > y1 + radius * .65):
                    continue
                tone = np.mean(rgb[part], axis=0)
                if np.linalg.norm(tone / max(tone.sum(), 1) - base / max(base.sum(), 1)) < .1:
                    lens |= part
        lens = convex_hull_image(lens)
        points = shape_descriptor(lens, True)["contours"][0]["points"]
        tone = np.median(rgb[lens], axis=0)
        background_level = np.percentile(rgb[~mask], 70) if (~mask).any() else 230
        opacity = float(np.clip(1 - np.mean(tone) / max(1, background_level), .06, .72))
        lenses.append({"points": points, "color": color_hex(tone), "opacity": round(opacity, 2)})
        rims |= ndimage.binary_dilation(lens, iterations=max(2, round(radius * .17))) & ~lens & mask
    frame = rgb[rims]
    if len(frame) == 0:
        return {"lenses": lenses}
    chroma = np.ptp(frame.astype(float), axis=1)
    return {"lenses": lenses, "frameColor": color_hex(np.median(frame[chroma >= np.percentile(chroma, 60)], axis=0))}


def appearance(image, detail=None, category=None):
    rgb, mask, reliable = foreground(image, category)
    # Pick two common foreground tones, using actual pixels instead of bin centers.
    pixels = rgb[mask]
    bins = pixels.astype(int) // 32
    quantized = bins @ np.array([64, 8, 1])
    values, counts = np.unique(quantized, return_counts=True)
    order = np.argsort(counts)[::-1]
    palette = [np.median(pixels[quantized == values[i]], axis=0).astype(np.uint8) for i in order[:16]]
    primary = palette[0]
    weights = np.sqrt(counts[order[:len(palette)]] / counts.max())
    accents = np.linalg.norm(np.asarray(palette, dtype=float) - primary, axis=1) * weights
    secondary = palette[np.argmax(accents)]
    front = rgb.copy()
    front[~mask] = primary
    fabric, fabric_mask, _ = foreground(detail) if detail is not None else (rgb, mask, reliable)
    interior = ndimage.distance_transform_edt(np.pad(fabric_mask, 1))[1:-1, 1:-1]
    cy, cx = np.unravel_index(np.argmax(interior), interior.shape)
    radius = max(1, int(interior[cy, cx] * .69))
    patch = fabric[max(0, cy-radius):cy+radius+1, max(0, cx-radius):cx+radius+1]
    descriptor = {"shape": shape_descriptor(mask, reliable), "color": color_hex(primary), "secondary": color_hex(secondary)}
    if category == "glasses" and reliable:
        descriptor["shape"].update(lens_geometry(rgb, mask))
    textures = {"texture": image_bytes(Image.fromarray(patch), (192, 192)), "frontTexture": image_bytes(Image.fromarray(front), (320, 320)),
                "thumbnail": image_bytes(opaque_image(image), (384, 384))}
    return descriptor, textures
