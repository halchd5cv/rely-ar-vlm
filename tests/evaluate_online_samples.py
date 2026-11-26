"""Evaluate the current classifier on the fixed online sample set."""

from pathlib import Path
import sys
import time

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from product_vision import MODEL_DIR, ProductClassifier, Unrecognized


SAMPLES = {
    "01-top.jpg": "top",
    "02-pants.jpg": "pants",
    "03-shoe.jpg": "shoe",
    "04-earrings.jpg": "earrings",
    "05-necklace.jpg": "necklace",
    "06-ring.jpg": "ring",
    "07-glasses.jpg": "glasses",
    "08-other-backpack.jpg": "other",
    "09-other-mug.jpg": "other",
    "10-other-banana.jpg": "other",
}


def main():
    classifier = ProductClassifier(MODEL_DIR)
    sample_dir = ROOT / "tests" / "fixtures" / "online-2026-11-26"
    correct = 0

    print(f"{'file':28} {'expected':10} {'result':12} {'ms':>8} status")
    for filename, expected in SAMPLES.items():
        with Image.open(sample_dir / filename) as source:
            image = source.convert("RGBA")
        started = time.perf_counter()
        try:
            result = classifier(image)
        except Unrecognized:
            result = "other"
        elapsed_ms = (time.perf_counter() - started) * 1000
        passed = result == expected
        correct += passed
        print(f"{filename:28} {expected:10} {result:12} {elapsed_ms:8.1f} {'PASS' if passed else 'FAIL'}")

    print(f"\nAccuracy: {correct}/{len(SAMPLES)} ({correct / len(SAMPLES):.0%})")
    raise SystemExit(0 if correct == len(SAMPLES) else 1)


if __name__ == "__main__":
    main()
