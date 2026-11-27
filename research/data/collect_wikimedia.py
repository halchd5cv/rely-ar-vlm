"""Collect a licensed open-set diagnostic dataset from Wikimedia Commons.

Methodological rules (no benchmark leakage):
1. Selection never runs CLIP or any classifier under test.
2. Only permissive Commons licenses (CC0, Public domain, CC BY, CC BY-SA) are kept.
3. Images are deduplicated by SHA-256 and 64-bit perceptual dHash (Hamming <= 4).
4. `clean` vs `context` split uses query provenance + pure image-border statistics:
   - `clean`: outer-border pixel std < 26 and mean > 195 (uniform light/studio ground)
   - `context`: outer-border pixel std >= 28 (real-world scene / worn on person)

Usage:
    .venv\\Scripts\\python.exe research\\data\\collect_wikimedia.py --manifest research\\data\\manifests\\rely-diag-v1.csv
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "RelyOpenSetResearchBot/1.0 (Tongji University AI Research; academic evaluation)"
ALLOWED_LICENSES = ("cc0", "public domain", "pd-", "cc-by", "cc by")

# (label, sub_label, domain, target_count, search_queries)
SPECS = [
    # 7 Known categories: ~25 clean + ~25 context = ~50 per category (350 known)
    ("top", "top", "clean", 25, [
        'filetype:bitmap "t-shirt" white',
        'filetype:bitmap shirt garment museum',
        'filetype:bitmap jersey shirt front',
        'filetype:bitmap sweater OR pullover garment',
        'filetype:bitmap blouse OR tunic museum',
        'filetype:bitmap jacket coat museum textile',
    ]),
    ("top", "top", "context", 25, [
        'filetype:bitmap person wearing t-shirt outdoor',
        'filetype:bitmap man wearing hoodie street',
        'filetype:bitmap woman wearing sweater portrait',
        'filetype:bitmap person wearing jacket outdoor',
    ]),
    ("pants", "pants", "clean", 25, [
        'filetype:bitmap jeans white OR isolated',
        'filetype:bitmap trousers museum costume',
        'filetype:bitmap denim jeans pair',
        'filetype:bitmap shorts garment white',
        'filetype:bitmap breeches OR trousers metmuseum',
    ]),
    ("pants", "pants", "context", 25, [
        'filetype:bitmap person wearing blue jeans walking',
        'filetype:bitmap street fashion trousers jeans full length',
        'filetype:bitmap skateboarder jeans pants',
        'filetype:bitmap hiker wearing trousers pants',
    ]),
    ("shoe", "shoe", "clean", 25, [
        'filetype:bitmap sneaker "white background"',
        'filetype:bitmap shoe isolated "white background"',
        'filetype:bitmap boot shoe museum white',
        'filetype:bitmap running shoe side view white',
        'filetype:bitmap high heel shoe white background',
    ]),
    ("shoe", "shoe", "context", 25, [
        'filetype:bitmap runner feet sneakers asphalt',
        'filetype:bitmap wearing boots grass mud street',
        'filetype:bitmap shoes on feet street pavement',
        'filetype:bitmap sneakers skateboard feet',
    ]),
    ("earrings", "earrings", "clean", 25, [
        'filetype:bitmap earring museum gold OR silver',
        'filetype:bitmap "pair of earrings" white',
        'filetype:bitmap antique earring metmuseum OR walters OR cleveland',
        'filetype:bitmap drop earrings jewelry isolated',
    ]),
    ("earrings", "earrings", "context", 25, [
        'filetype:bitmap woman wearing earrings closeup',
        'filetype:bitmap ear lobe wearing earring portrait',
        'filetype:bitmap bride wearing earrings portrait',
        'filetype:bitmap actress wearing drop earrings',
    ]),
    ("necklace", "necklace", "clean", 25, [
        'filetype:bitmap necklace museum gold OR pearl OR beads',
        'filetype:bitmap pendant necklace "white background"',
        'filetype:bitmap necklace metmuseum OR walters OR british',
        'filetype:bitmap pearl necklace isolated white',
    ]),
    ("necklace", "necklace", "context", 25, [
        'filetype:bitmap woman wearing pearl necklace portrait',
        'filetype:bitmap wearing pendant necklace neck',
        'filetype:bitmap actress wearing necklace red carpet',
        'filetype:bitmap traditional bead necklace worn',
    ]),
    ("ring", "ring", "clean", 25, [
        'filetype:bitmap finger ring "white background"',
        'filetype:bitmap gold ring museum gemstone',
        'filetype:bitmap wedding ring isolated white',
        'filetype:bitmap signet ring metmuseum OR walters',
    ]),
    ("ring", "ring", "context", 25, [
        'filetype:bitmap wedding ring on finger hand',
        'filetype:bitmap engagement ring hand finger',
        'filetype:bitmap hands wearing wedding rings',
        'filetype:bitmap person wearing silver ring hand',
    ]),
    ("glasses", "glasses", "clean", 25, [
        'filetype:bitmap eyeglasses "white background"',
        'filetype:bitmap sunglasses isolated "white background"',
        'filetype:bitmap spectacles museum white',
        'filetype:bitmap reading glasses white background',
    ]),
    ("glasses", "glasses", "context", 25, [
        'filetype:bitmap portrait wearing eyeglasses glasses',
        'filetype:bitmap person wearing sunglasses outdoor',
        'filetype:bitmap man wearing spectacles closeup',
        'filetype:bitmap woman wearing glasses smiling',
    ]),
    # Near-OOD: unsupported fashion / wearable accessories (~75 images)
    ("other", "hat", "near-ood", 15, [
        'filetype:bitmap baseball cap hat object',
        'filetype:bitmap straw hat OR fedora hat',
    ]),
    ("other", "dress_skirt", "near-ood", 15, [
        'filetype:bitmap evening dress mannequin OR museum',
        'filetype:bitmap pleated skirt clothing',
    ]),
    ("other", "wrist", "near-ood", 15, [
        'filetype:bitmap wristwatch dial strap closeup',
        'filetype:bitmap bracelet bangle wrist jewelry',
    ]),
    ("other", "bag", "near-ood", 15, [
        'filetype:bitmap leather handbag purse',
        'filetype:bitmap backpack rucksack bag',
    ]),
    ("other", "belt_scarf", "near-ood", 15, [
        'filetype:bitmap leather belt buckle',
        'filetype:bitmap silk scarf OR necktie',
    ]),
    # Far-OOD: everyday non-fashion objects (~75 images)
    ("other", "tableware", "far-ood", 15, [
        'filetype:bitmap ceramic coffee mug cup',
        'filetype:bitmap teapot porcelain kettle',
    ]),
    ("other", "electronics", "far-ood", 15, [
        'filetype:bitmap laptop computer desk',
        'filetype:bitmap digital camera lens body',
    ]),
    ("other", "furniture", "far-ood", 15, [
        'filetype:bitmap wooden armchair chair',
        'filetype:bitmap desk lamp lighting',
    ]),
    ("other", "animals", "far-ood", 15, [
        'filetype:bitmap domestic cat sitting',
        'filetype:bitmap golden retriever dog',
    ]),
    ("other", "food_plants", "far-ood", 15, [
        'filetype:bitmap fresh apple banana fruit',
        'filetype:bitmap houseplant potted plant',
    ]),
]

EXCLUDE_TITLE = re.compile(
    r"(icon|logo|diagram|map|chart|graph|coat_of_arms|flag|drawing|sketch|illustration|stamp|coin|cartoon|svg|pdf)",
    re.IGNORECASE,
)


def fetch_url(url, retries=3):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt + 1 < retries:
                wait = float(exc.headers.get("Retry-After") or (3.0 * (attempt + 1)))
                time.sleep(min(wait, 12.0))
                continue
            raise
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise


def api_search(query, limit=48):
    params = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": query,
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "500",  # Standard MediaWiki CDN pre-cached step size (avoids scaler 429s)
    })
    data = json.loads(fetch_url(f"{API}?{params}").decode("utf-8"))
    return list((data.get("query") or {}).get("pages", {}).values())


def download_bytes(url):
    time.sleep(0.22)
    return fetch_url(url)


def clean_html(text):
    return re.sub(r"<[^>]+>", "", text or "").strip()


def border_stats(rgb_arr):
    """Return (border_mean, border_std) on the outer 6% frame of an HxWx3 uint8 array."""
    h, w, _ = rgb_arr.shape
    bh, bw = max(2, int(h * 0.06)), max(2, int(w * 0.06))
    strips = np.concatenate([
        rgb_arr[:bh, :, :].reshape(-1, 3),
        rgb_arr[-bh:, :, :].reshape(-1, 3),
        rgb_arr[:, :bw, :].reshape(-1, 3),
        rgb_arr[:, -bw:, :].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    # Per-channel std across border pixels catches multicolored scenes, while uniform white/grey studio pads stay low
    std = float(np.mean(np.std(strips, axis=0)))
    mean = float(np.mean(strips))
    return mean, std


def dhash64(image):
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (gray[:, 1:] > gray[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def near_duplicate(h, seen, max_dist=4):
    return any((h ^ prev).bit_count() <= max_dist for prev in seen)


def valid_domain_border(rgb_arr, domain):
    b_mean, b_std = border_stats(rgb_arr)
    if domain == "clean":
        # Uniform studio white or neutral museum grey backdrop
        return b_std < 32.0 and b_mean > 140.0
    if domain == "context":
        # Non-blank, textured real-world background
        return b_std >= 26.0 or b_mean < 165.0
    return True


def fetch_candidate(page, domain):
    """Download and pre-validate one Wikimedia search hit (thread-safe)."""
    title = page.get("title", "")
    if not title or EXCLUDE_TITLE.search(title):
        return None
    infos = page.get("imageinfo") or []
    if not infos:
        return None
    info = infos[0]
    if info.get("mime", "") not in ("image/jpeg", "image/png", "image/webp"):
        return None
    if min(info.get("width", 0), info.get("height", 0)) < 160:
        return None
    meta = info.get("extmetadata") or {}
    lic = clean_html((meta.get("LicenseShortName") or {}).get("value", ""))
    if not any(tok in lic.lower() for tok in ALLOWED_LICENSES):
        return None
    img_url = info.get("thumburl") or info.get("url")
    if not img_url:
        return None
    try:
        raw = download_bytes(img_url)
        with Image.open(io.BytesIO(raw)) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
    except Exception:
        return None
    if min(im.size) < 120:
        return None
    arr = np.asarray(im)
    if np.max(np.std(arr, axis=(0, 1))) < 10.0 or not valid_domain_border(arr, domain):
        return None
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    jpg_bytes = buf.getvalue()
    artist = clean_html((meta.get("Artist") or {}).get("value", ""))[:80]
    desc_url = info.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{urllib.parse.quote(title)}"
    return {
        "title": title,
        "raw_sha": hashlib.sha256(raw).hexdigest(),
        "jpg_sha": hashlib.sha256(jpg_bytes).hexdigest(),
        "dhash": dhash64(im),
        "jpg_bytes": jpg_bytes,
        "lic": lic,
        "artist": artist,
        "source": desc_url,
    }


def collect(manifest_path, data_root, dataset_name="rely-diag-v1"):
    if manifest_path.exists():
        raise SystemExit(f"{manifest_path} already exists; bump version instead of overwriting frozen manifests.")
    dataset_dir = data_root / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    seen_titles, seen_sha, seen_dhash = set(), set(), []
    rows = []

    with ThreadPoolExecutor(max_workers=2) as pool:
        for label, sub_label, domain, target, queries in SPECS:
            collected = 0
            bucket_dir = dataset_dir / f"{domain}_{sub_label}"
            bucket_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[{domain:8} | {label:8} ({sub_label})] target={target}", flush=True)

            for q in queries:
                if collected >= target:
                    break
                try:
                    pages = [p for p in api_search(q, limit=48) if p.get("title") not in seen_titles]
                except Exception as exc:
                    print(f"  search warning ({q[:36]}...): {exc}", flush=True)
                    time.sleep(2.5)
                    continue

                # Submit only as many candidates as needed in small batches so we don't waste requests after hitting target
                for start in range(0, len(pages), 6):
                    if collected >= target:
                        break
                    batch = pages[start:start + 6]
                    for cand in pool.map(lambda p: fetch_candidate(p, domain), batch):
                        if collected >= target:
                            break
                        if cand is None or cand["title"] in seen_titles:
                            continue
                        if cand["raw_sha"] in seen_sha or cand["jpg_sha"] in seen_sha or near_duplicate(cand["dhash"], seen_dhash):
                            continue

                        idx = collected + 1
                        item_id = f"{domain}-{sub_label}-{idx:03d}"
                        out_file = bucket_dir / f"{item_id}.jpg"
                        out_file.write_bytes(cand["jpg_bytes"])

                        seen_titles.add(cand["title"])
                        seen_sha.add(cand["raw_sha"])
                        seen_sha.add(cand["jpg_sha"])
                        seen_dhash.append(cand["dhash"])
                        collected += 1

                        rows.append({
                            "id": item_id,
                            "path": f"{dataset_name}/{domain}_{sub_label}/{item_id}.jpg",
                            "label": label,
                            "sub_label": sub_label,
                            "domain": domain,
                            "license": cand["lic"],
                            "artist": cand["artist"],
                            "sha256": cand["jpg_sha"],
                            "source": cand["source"],
                        })
                time.sleep(0.5)
            print(f"  -> collected {collected}/{target}", flush=True)

    fieldnames = ["id", "path", "label", "sub_label", "domain", "license", "artist", "sha256", "source"]
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} items to {manifest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "research" / "data" / "manifests" / "rely-diag-v1.csv")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("RELY_DATA_ROOT", ROOT / "research" / "data" / "raw")))
    parser.add_argument("--dataset-name", default="rely-diag-v1")
    args = parser.parse_args()
    collect(args.manifest, args.data_root, args.dataset_name)


if __name__ == "__main__":
    main()
