"""E19: control the title pixel histogram and compare same-grid rescues."""
import hashlib
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from research.visual_memory.donor_controls import SLOTS


TITLES = {"redraw": "GRAVITATIONAL LENSING", "neutral": "ASTRONOMICAL IMAGING",
          "alternative": "DETECTION OF DARK ENERGY", "reversed": "LANOITATIVARG GNISNEL"}
SHUFFLES = [f"shuffle{i}" for i in range(3)]
IMAGES = ["sham", "title", "shift", "mirror", *SHUFFLES, *TITLES]
ARMS = ["3800", *IMAGES, *(f"restore_{s}" for s in SLOTS)]
TITLE_HASH = "a0977bd9e95ae00166dc61b35ef513ea0766fb677cd7892e1f28eb68938e7718"
RESTORE_HASH = "54d5879592dd546324a7b9d0485e7a1c4215b00283fd9131db208703d9297216"


def redraw(patch, text):
    """Use a glyph template only for ordering pixels; preserve every RGB triplet."""
    font = ImageFont.load_default(size=64)
    l, t, r, b = font.getbbox(text)
    glyphs = Image.new("L", (r-l, b-t))
    ImageDraw.Draw(glyphs).text((-l, -t), text, font=font, fill=255)
    weight = np.zeros(patch.shape[:2], dtype=np.uint8)
    weight[3:16, 3:223] = glyphs.resize((220, 13), Image.Resampling.LANCZOS)
    rgb = patch.reshape(-1, 3)
    ordered = np.empty_like(rgb)
    ordered[np.argsort(weight.ravel(), kind="stable")] = rgb[np.argsort(rgb.sum(1), kind="stable")]
    return ordered.reshape(patch.shape)


def make_controls(path, out, expected_hash, names=IMAGES):
    with Image.open(path) as src:
        original = np.array(src.convert("RGB"))
    if hashlib.sha256(original.tobytes()).hexdigest() != expected_hash:
        raise ValueError("Expected the E15 frame 292 pixels")
    region = np.s_[121:140, 27:253]
    patch = original[region]
    variants = dict(sham=patch, title=np.zeros_like(patch), shift=np.roll(patch, 2, axis=0),
                    mirror=patch[:, ::-1])
    # Shuffle two-column strips as units. Each strip preserves all rows and channels.
    strips = patch.reshape(19, 113, 2, 3)
    for seed, name in enumerate(SHUFFLES):
        variants[name] = strips[:, np.random.default_rng(seed).permutation(113)].reshape(patch.shape)
    for name, text in TITLES.items():
        variants[name] = redraw(patch, text)
    for name, pixels in variants.items():
        if name not in names:
            continue
        frame = original.copy()
        frame[region] = pixels
        Image.fromarray(frame).save(out / (name+".png"))


def variants(banks):
    yield from banks.items()
    kept, original = banks["3800"]
    if tuple(sorted(kept[kept // 60 == 146])) != SLOTS:
        raise ValueError("Different grid from E18")
    for slot in SLOTS:
        x = banks["title"][1].clone()
        x[slot] = original[slot]
        yield f"restore_{slot}", (kept, x)


def compare(cells):
    loss = {a: np.array(c["loss"]) for a, c in cells.items()}
    rescue = {s: float(np.mean(loss["title"] - loss[f"restore_{s}"])) for s in SLOTS}
    return dict(shuffle_minus_redraw=[(loss[a]-loss["redraw"]).tolist() for a in SHUFFLES],
                reversed_minus_redraw=(loss["reversed"]-loss["redraw"]).tolist(),
                neutral_minus_redraw=(loss["neutral"]-loss["redraw"]).tolist(),
                alternative_minus_redraw=(loss["alternative"]-loss["redraw"]).tolist(),
                mean_rescue=rescue)


def preview_ocr(groups, out):
    """Export original-size development frames and prompts without answer keys."""
    prompts = {}
    for vid, items in groups.items():
        for item in items:
            if item["task_type"] == "OCR Problems":
                prompts.setdefault(vid, []).append({k: item[k] for k in ("question_id", "question", "options")})
    if {x["question_id"] for group in prompts.values() for x in group} != {"648-1", "648-3", "776-3"}:
        raise ValueError("Unexpected dev32 OCR inventory")
    out.mkdir(exist_ok=True)
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2), encoding="utf8")
    for vid in sorted(prompts):
        paths = groups[vid][0]["frame_paths"]
        with Image.open(paths[0]) as im:
            w, h = im.size
        for start in range(0, 512, 32):
            sheet = Image.new("RGB", (4*w, 8*(h+18)))
            draw = ImageDraw.Draw(sheet)
            for i in range(32):
                x, y = i%4*w, i//4*(h+18)
                with Image.open(paths[start+i]) as im:
                    sheet.paste(im, (x, y+18))
                draw.text((x+4, y+2), str(start+i), fill="white")
            sheet.save(out / f"{vid}_{start:03}.jpg", quality=95, subsampling=0)
