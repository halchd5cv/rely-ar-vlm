"""Extract clean dataset photo crops and build CVPR-style visual panels + charts."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[4]
SHEETS = ROOT / "research/results/rely-diag-v2-audit/sheets"
EARRING_IMGS = ROOT / "research/data/raw/earring-dev-20261130/images"
OUT_DIR = Path(__file__).resolve().parent
CROPS_DIR = OUT_DIR / "crops"
CROPS_DIR.mkdir(parents=True, exist_ok=True)


def crop_sheet_tile(sheet_num: int, row: int, col: int, trim_white: bool = True) -> Image.Image:
    """Crop a 5x5 contact-sheet tile (0-indexed row, col) excluding its bottom caption."""
    im = Image.open(SHEETS / f"{sheet_num}.jpg").convert("RGB")
    w, h = im.size  # 850 x 760
    cw = w / 5.0
    rh = h / 5.0
    x0 = int(round(col * cw)) + 4
    x1 = int(round((col + 1) * cw)) - 4
    y0 = int(round(row * rh)) + 3
    y1 = int(round((row + 1) * rh)) - 22  # strip caption bar
    tile = im.crop((x0, y0, x1, y1))
    if trim_white:
        arr = np.asarray(tile)
        # Trim pure-white margins left by aspect-ratio padding in contact sheet
        col_content = np.mean(np.any(arr < 238, axis=2), axis=0) > 0.15
        row_content = np.mean(np.any(arr < 238, axis=2), axis=1) > 0.15
        if np.any(col_content) and np.any(row_content):
            xs = np.where(col_content)[0]
            ys = np.where(row_content)[0]
            tx0, tx1 = int(xs.min()) + 1, int(xs.max())
            ty0, ty1 = int(ys.min()) + 1, int(ys.max())
            if (tx1 - tx0) > 40 and (ty1 - ty0) > 40:
                tile = tile.crop((tx0, ty0, tx1, ty1))
    return tile


def square_center_crop(im: Image.Image, pad_white: bool = False) -> Image.Image:
    w, h = im.size
    if pad_white:
        side = max(w, h)
        bg = Image.new("RGB", (side, side), (248, 250, 252))
        bg.paste(im, ((side - w) // 2, (side - h) // 2))
        return bg
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return im.crop((left, top, left + side, top + side))


def extract_all_crops():
    specs = {
        "clean_top.png":     (crop_sheet_tile(0, 1, 3), True),   # #9 navy sweater
        "clean_pants.png":   (crop_sheet_tile(2, 0, 0), True),   # #51 jeans
        "clean_ring.png":    (crop_sheet_tile(10, 0, 4), True),  # #255 ring
        "clean_glasses.png": (crop_sheet_tile(12, 1, 0), True),  # #306 glasses
        "clean_neck.png":    (crop_sheet_tile(7, 2, 2), True),   # #188 necklace
        "ctx_street.png":    (crop_sheet_tile(3, 1, 3, True), False),  # #84 street wearing
        "ctx_shoe.png":      (crop_sheet_tile(5, 1, 3, True), False),  # #134 sneaker on brick
        "ctx_ring.png":      (crop_sheet_tile(10, 1, 1, True), False), # #257 hand wearing ring
        "ood_bag.png":       (crop_sheet_tile(15, 2, 3), True),  # #389 backpack
        "ood_wrist.png":     (crop_sheet_tile(14, 2, 2), True),  # #363 wrist cuff
        "ood_mug.png":       (crop_sheet_tile(16, 1, 4), False), # #410 mug
    }
    for fname, (tile, pad) in specs.items():
        sq = square_center_crop(tile, pad_white=pad).resize((240, 240), Image.Resampling.LANCZOS)
        sq.save(CROPS_DIR / fname)

    # Full-res earring dev photos
    e_multi = Image.open(EARRING_IMGS / "ear-dev-003.jpg").convert("RGB")
    # Crop upper portrait squarely so glasses + earrings + black top are prominent
    w, h = e_multi.size
    e_multi_sq = e_multi.crop((0, 0, w, w)).resize((360, 360), Image.Resampling.LANCZOS)
    e_multi_sq.save(CROPS_DIR / "ctx_multi_wear.png")

    e_clear = Image.open(EARRING_IMGS / "ear-dev-001.jpg").convert("RGB")
    cw, ch = e_clear.size
    side = min(cw, ch)
    e_clear.crop(((cw - side) // 2, 0, (cw + side) // 2, side)).resize((240, 240), Image.Resampling.LANCZOS).save(CROPS_DIR / "ear_clear.png")

    # Small target example (020.jpg full image vs small crop)
    e_small = Image.open(EARRING_IMGS / "020.jpg").convert("RGB")
    e_small.resize((240, 240), Image.Resampling.NEAREST).save(CROPS_DIR / "ear_small_roi.png")


if __name__ == "__main__":
    extract_all_crops()
    print("Extracted crops to", CROPS_DIR)
